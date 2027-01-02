//! Picks kernels for an entry: covers, then ops over values.

mod cover;
mod emit;
mod fit;
mod report;
mod trace;

use cover::{Cover, EDGE, reads};
use emit::Emit;
pub use report::{Rejection, Report};
use report::{finish_report, refusals, scan_cover};
pub use tessera_steps::{Home, Op, Selected, Val, Value};
pub use tessera_steps::{QSA_SCREEN_TAG, qsa_screen_kept};
pub use trace::report_to;

use crate::cost::Device;
use crate::error::Uncovered;
use crate::form;
use crate::pack_shape;
use crate::rule::{Read, Rule, RuleBuckets, linked};
use crate::tree::{T, Term, Tree, Wants};
use crate::{Error, Unsupported};
use std::collections::{BTreeSet, HashMap};
use tessera_graph::{DimName, Graph};

/// Names node `t`, its root, and its refused rules.
fn uncovered(tree: &Tree, t: T, root: T, refused: Vec<Rejection>) -> Unsupported {
    let node = tree.node(t);
    Unsupported::Uncovered(Box::new(Uncovered {
        term: node.term.clone(),
        shape: node.shape.clone(),
        reads: node
            .args
            .iter()
            .map(|a| tree.node(*a).shape.clone())
            .collect(),
        under: (t != root).then(|| tree.node(root).term.clone()),
        refused,
    }))
}

/// Chooses kernels for `entry`, sized by `sizes`, costed by `device`.
pub fn select(
    g: &Graph,
    entry: usize,
    sizes: &[(DimName, u64)],
    device: &Device,
) -> Result<Selected, Error> {
    Ok(select_with(g, entry, Wants::ALL, sizes, &[], device, false)?.0)
}

/// With `upto` read at launch, and a report if `explain`.
pub(crate) fn select_with(
    g: &Graph,
    entry: usize,
    wants: Wants,
    sizes: &[(DimName, u64)],
    upto: &[DimName],
    device: &Device,
    explain: bool,
) -> Result<(Selected, Option<Report>), Error> {
    let rules = device.rules();
    linked(&rules)?;
    let (parts, rank) = (device.division(), device.rank);
    let mut tree = Tree::upto_with_knobs(
        g,
        entry,
        wants,
        sizes,
        upto,
        &device.stored_pins(g, sizes),
        device.kept,
        &parts,
        rank,
        &device.knobs,
    )?
    .with_compute(device.compute);
    tree.config = device.config.clone();
    tree.chip = device.platform.arch.clone();
    tree.units = device.platform.units;
    tree.is_cuda = device.platform.backend == "cuda";
    tree.group_bytes = device.platform.limits.group_bytes;
    tree.msl_bfloat = device.platform.limits.msl_bfloat;
    tree.tensor_ops = device.platform.limits.tensor_ops;
    tree.favored = device.favored().map(str::to_owned);
    tree.barred = device.barred().to_vec();
    tree.scoped = device.scoped.clone();
    tree.knobs = match explain {
        true => device
            .knobs
            .for_plan_traced(tree.size(DimName::Rows), &tree.chip),
        false => device.knobs.for_plan(tree.size(DimName::Rows), &tree.chip),
    };
    tree.index_rings(crate::ring_slack_cap(&device.knobs));
    tree.lanes = device.platform.limits.lanes;
    let backend = tessera_engine_settings::Backend::named(&device.platform.backend);
    // Devices without matrix tiles fall back to split lanes.
    let is_host = device.platform.backend == tessera_platform::platform::LowerPlatform::HOST;
    tree.tile_lanes = match (device.platform.tile().is_some(), is_host, backend) {
        (false, _, _) => 0,
        (true, true, _) => tree.lanes,
        (true, false, Some(b)) => tessera_codegen::tile_lanes(b, tree.lanes),
        (true, false, None) => tessera_codegen::TILE_LANES,
    };
    tree.kept_rows = device.kept_rows;
    tree.kept_alloc_rows = device.kept_alloc_rows;
    tree.index_rows = device.index_rows;
    let labels = (device.scoped() || !g.regions.is_empty()).then(|| crate::recipe::labels(g));
    if let Some(labels) = &labels {
        if device.scoped() {
            tree.computes = labels.iter().map(|l| device.compute_at(l)).collect();
        }
        if !device.scoped.is_empty() {
            tree.labels = labels.clone();
        }
    }
    let zone_count = cover::zones(device).len();
    let has_gpu =
        cover::zones(device).any(|z| device.cluster.kind(z as usize) == tessera_sim::ZoneKind::Gpu);
    let has = |r: &&'static Rule| backend.is_none_or(|b| !r.propose.lacks().contains(&b));
    let gpu_rules: Vec<&'static Rule> = rules.iter().copied().filter(has).collect();
    let cpu_rules: Vec<&'static Rule> = rules
        .iter()
        .copied()
        .filter(|r| r.propose.lacks().is_empty())
        .collect();
    let active_rules = if has_gpu { &gpu_rules } else { &cpu_rules };
    let whole: Vec<&Rule> = active_rules
        .iter()
        .copied()
        .filter(|r| r.propose.regions())
        .collect();
    tree.end_regions(&whole);
    let nodes = (0..tree.len() as u32).map(T);
    let (cpu_buckets, gpu_buckets) = (
        RuleBuckets::build(&cpu_rules, &rules),
        RuleBuckets::build(&gpu_rules, &rules),
    );
    let favorite = rules.iter().copied().find(|r| device.favors(r.name));
    let streams = device.streams(tree.weight_bytes(&device.pins));
    let weight_spans = if streams {
        (0..tree.len() as u32)
            .map(|i| {
                tree.weighed(T(i))
                    .then(|| tree.weight_span(T(i), &device.pins))
            })
            .collect()
    } else {
        Vec::new()
    };
    let fav_memo =
        std::cell::RefCell::new(vec![0u8; usize::from(favorite.is_some()) * tree.len() * 3]);
    let offered_seen = vec![false; rules.len()];
    let mut cover = Cover {
        tree: &tree,
        device,
        favorite,
        rules,
        gpu_rules,
        cpu_rules,
        cpu_buckets,
        gpu_buckets,
        zone_count,
        best: (0..tree.len() * zone_count).map(|_| None).collect(),
        wanted: vec![Vec::new(); tree.len()],
        bare: Vec::new(),
        streams,
        weight_spans,
        fav_memo,
        labels,
        priced: explain.then(HashMap::new),
        trace: trace::sink().map(|_| trace::Trace::default()),
        offered: BTreeSet::new(),
        offered_seen,
        can_cast: tessera_steps::KernelRef::new(crate::kernels::Widen {
            len: 1,
            form: form::BF16_FORM,
        })
        .fits(&device.platform),
    };
    for (t, _) in &tree.outputs {
        cover.wanted[t.0 as usize].push(EDGE);
    }
    cover.solve_bottom_up();
    let knob_reads = if explain {
        tree.knobs.take_reads()
    } else {
        Vec::new()
    };
    // Roots get buffers. So does whatever a chosen cover reads.
    let mut own: Vec<Option<u32>> = vec![None; tree.len()];
    // A chosen cover computes the roots inside it.
    let mut absorbed = vec![false; tree.len()];
    for t in nodes.clone().rev().filter(|t| !tree.leaf(*t)) {
        if absorbed[t.0 as usize] {
            continue;
        }
        let live = tree.appends(t) || !cover.wanted[t.0 as usize].is_empty();
        let zone = match (tree.root(t), own[t.0 as usize]) {
            (true, _) if live => cover.settle(t),
            (true, _) => continue,
            (false, placed) => placed,
        };
        let Some(zone) = zone else {
            if tree.root(t) {
                let found = cover.uncovered(t);
                trace::write(&cover, entry, sizes, Some((found, t)));
                return Err(uncovered(&tree, found, t, refusals(&cover, found)).into());
            }
            continue;
        };
        own[t.0 as usize] = Some(zone);
        for r in cover.absorbed(t, zone) {
            absorbed[r.0 as usize] = true;
            own[r.0 as usize] = None;
        }
        for (r, z) in cover.below(t, zone) {
            if tree.root(r) {
                cover.wanted[r.0 as usize].push(zone);
            } else if !absorbed[r.0 as usize] {
                own[r.0 as usize] = Some(z);
            }
        }
    }
    let winners: Vec<_> = own
        .iter()
        .enumerate()
        .map(|(i, z)| {
            let c = cover.get_best(T(i as u32), (*z)?)?;
            let pf = c.drafts.iter().find_map(|d| {
                let s = d.if_chosen.as_ref()?;
                s.3.map(|(f, w)| (s.0, s.1, f.name(), w))
            });
            c.builtin.then_some((c.rule, (*z)?, pf))
        })
        .collect();
    for (i, &z) in own.iter().enumerate() {
        let Some(zone) = z else { continue };
        if let Some(c) = cover.best_mut(T(i as u32), zone) {
            for d in &mut c.drafts {
                if let Some((at, rule, fast, form)) = d.if_chosen.take()
                    && let Some((wr, wz, pf)) = winners[at.0 as usize]
                    && (wr, wz) == (rule, zone)
                    && form.is_none_or(|(f, w)| pf == Some((T(i as u32), c.rule, f.name(), !w)))
                {
                    (d.kernel, d.write_form) = (fast, form.and_then(|(f, w)| w.then_some(f)));
                }
            }
        }
    }
    trace::write(&cover, entry, sizes, None);
    let scan = explain.then(|| scan_cover(&cover, &own));
    let mut e = Emit::with_labels(cover.labels.as_deref());
    e.out.dynamic_kept = tree.kept_alloc_rows.is_some();
    let steps = tree
        .g
        .entries
        .iter()
        .filter(|en| en.kind == tessera_graph::EntryKind::Step);
    e.out.split_kept = steps.count() > 1 || crate::tree::yoco_tail(tree.g, entry) > 0;
    e.out.offered = std::mem::take(&mut cover.offered);
    for (port, (len, shape, form)) in tree.ports.iter().enumerate() {
        let val = e.value(
            *len,
            Home::Input(port as u32),
            EDGE,
            *form,
            pack_shape(shape, *len),
        );
        e.out.inputs.push(val);
    }
    let (best, zc) = (&mut cover.best, cover.zone_count);
    let mut take_best = |t: T, zone: u32| {
        let choice = best[t.0 as usize * zc + zone as usize].take();
        choice.flatten().expect("solved above")
    };
    // In traced order, so equal graphs give equal plans.
    let mut vals: Vec<Option<Val>> = vec![None; tree.len()];
    for t in nodes {
        let n = tree.node(t);
        let val = |a: T| vals[a.0 as usize].expect("arguments come first");
        let made = match (&n.term, own[t.0 as usize]) {
            (Term::Leaf(Home::Input(port)), _) => e.out.inputs[*port as usize],
            (Term::Leaf(home), _) => {
                let len = tree.elements(t);
                let val = e.value(len, *home, EDGE, n.form, pack_shape(&n.shape, len));
                let share = tree.share(t);
                e.out.values[val.0 as usize].share = share;
                if let Home::Weight(w) = *home {
                    let weight = &tree.g.weights[w as usize].path;
                    // A widened slot keeps the size of its own form.
                    let stored = device.pins.form(weight).name() == n.form.name();
                    let path = tessera_graph::PathSeg::dotted(weight);
                    let mixed = device.pins.mixed_bytes(&path, share, &n.shape);
                    // Plain8 experts make a `fitq_mix` set larger than `bytes(len)`.
                    let most = n.form.bytes_shape(&n.shape);
                    let over = (most > n.form.bytes(len)).then_some(most);
                    e.out.values[val.0 as usize].bytes = mixed.or(over).filter(|_| stored);
                }
                val
            }
            (_, None) => continue,
            _ if tree.alias(t) => val(n.args[0]),
            (Term::Op(tessera_graph::Op::Append(index)), Some(zone)) => {
                let choice = take_best(t, zone);
                if choice.drafts.is_empty() {
                    if choice.offered.len() > 1 {
                        e.out.contested.extend(&choice.offered);
                    }
                    let args = [n.args[0], n.args[1], n.args[2]].map(val);
                    e.append(&tree, t, *index, args)?
                } else {
                    emit_choice(&mut e, &tree, t, choice, zone, Some(*index), &mut vals)?
                }
            }
            (_, Some(zone)) => {
                let choice = take_best(t, zone);
                emit_choice(&mut e, &tree, t, choice, zone, None, &mut vals)?
            }
        };
        vals[t.0 as usize] = Some(made);
    }
    let mut cast = HashMap::new();
    for (idx, ((t, shape), &want)) in tree.outputs.iter().zip(&tree.output_forms).enumerate() {
        let val = vals[t.0 as usize].expect("outputs have values");
        let val = e.bring(val, EDGE);
        let val = *cast
            .entry((val, want.name()))
            .or_insert_with(|| e.as_form(val, want));
        if tree.early_outputs.get(idx).copied().unwrap_or(false) {
            e.out.early_outputs.push(val);
        }
        e.out.outputs.push((val, shape.clone()));
    }
    if let Some(favor) = device.required_favor()
        && !e.out.ops.iter().any(|op| op.rule == favor)
    {
        return Err(Error::FavoredUnused(favor.to_string()));
    }
    e.out.ranks = tree.parts.ranks() as u32;
    e.out.rank = tree.rank;
    let report = scan.map(|s| finish_report(s, &cover, &e.out, knob_reads));
    Ok((e.out, report))
}

/// Emits one chosen cover's drafts, optionally targeting kept rows.
fn emit_choice(
    e: &mut Emit<'_>,
    tree: &Tree,
    t: T,
    choice: cover::Choice,
    zone: u32,
    append: Option<u32>,
    vals: &mut [Option<Val>],
) -> Result<Val, Error> {
    if choice.offered.len() > 1 {
        e.out.contested.extend(&choice.offered);
    }
    for (rule, way) in choice.ways {
        let ways = e.out.ways.entry(rule).or_default();
        match way {
            cover::WayKernels::One(k) => {
                if !ways.contains(&[k][..]) {
                    ways.insert(vec![k]);
                }
            }
            cover::WayKernels::Many(ks) => {
                ways.insert(ks);
            }
        }
    }
    let n = tree.node(t);
    let covers = tree.covered_with(t, &reads(&choice.drafts), &cover::writes(&choice.drafts));
    let mut made: Vec<Val> = Vec::with_capacity(choice.drafts.len());
    let mut written = Vec::new();
    let last = choice.drafts.len() - 1;
    for (i, d) in choice.drafts.into_iter().enumerate() {
        let site = cover::graph_site(tree, e.labels, d.writes.unwrap_or(t));
        let mut args = Vec::with_capacity(d.reads.len());
        for r in &d.reads {
            args.push(match r {
                Read::Node(a) => vals[a.0 as usize].ok_or_else(|| {
                    Error::MissingRead(choice.rule, t.0, a.0, tree.size(DimName::Rows))
                })?,
                Read::Draft(at) => made[*at],
                Read::Kept(index) => {
                    if tree.swa_ring(*index).is_some_and(|r| r.staged()) {
                        return Err(Unsupported::StagedRing(*index).into());
                    }
                    e.kept(tree, *index)?
                }
            });
        }
        // The last launch writes the node's own type.
        let (f, shape) = match d.writes {
            Some(w) => (tree.node(w).form, pack_shape(&tree.node(w).shape, d.len)),
            None if i == last => (n.form, pack_shape(&n.shape, d.len)),
            None => (form::F32_FORM, pack_shape(&[d.len], d.len)),
        };
        let form = d.write_form.unwrap_or(f);
        let mut swa_commits = Vec::new();
        let target = match append {
            Some(index) if i == last => {
                Some(e.append_target(tree, t, index, zone, vals, &mut swa_commits)?)
            }
            _ => match d.writes {
                Some(w) => match tree.node(w).term {
                    Term::Op(tessera_graph::Op::Append(index)) => {
                        Some(e.append_target(tree, w, index, zone, vals, &mut swa_commits)?)
                    }
                    _ => None,
                },
                None => None,
            },
        };
        let writes = d.writes;
        let also_nodes: Vec<T> = d.also.iter().map(|(w, _)| *w).collect();
        let mut also_specs = Vec::with_capacity(d.also.len());
        for &(w, len) in &d.also {
            let node = tree.node(w);
            let kept = match node.term {
                Term::Op(tessera_graph::Op::Append(index)) => {
                    Some(e.append_target(tree, w, index, zone, vals, &mut swa_commits)?)
                }
                _ => None,
            };
            also_specs.push((len, node.form, pack_shape(&node.shape, len), kept));
        }
        let (primary, extras) = e.op(
            d,
            choice.rule,
            Some(site.as_str()),
            args,
            &covers,
            zone,
            form,
            shape,
            &also_specs,
            target,
        );
        for commit in swa_commits {
            e.swa_finish(tree, commit);
        }
        made.push(primary);
        if let Some(w) = writes {
            written.push((w, made[i]));
        }
        for (w, v) in also_nodes.into_iter().zip(extras) {
            written.push((w, v));
        }
    }
    let mut own = *made.last().expect("a rule proposes at least one launch");
    for (w, v) in written {
        match w == t {
            true => own = v,
            false => vals[w.0 as usize] = Some(v),
        }
    }
    Ok(own)
}

/// Concise human description of tree node `t`.
pub(crate) fn site_label(tree: &Tree<'_>, t: T) -> String {
    let n = tree.node(t);
    match &n.term {
        Term::Op(tessera_graph::Op::Matmul) => {
            let (x, w) = (tree.node(n.args[0]), tree.node(n.args[1]));
            format!("matmul {:?} x {:?} ({})", x.shape, w.shape, w.form.name())
        }
        Term::Op(tessera_graph::Op::Attend(a)) => {
            let q = tree.node(n.args[0]);
            let k = tree.node(n.args[1]);
            let kind = match (a.ragged, a.picked) {
                (true, true) => "attend ragged+listed",
                (true, false) => "attend ragged",
                (false, true) => "attend listed",
                (false, false) => "attend",
            };
            format!("{kind} {:?} k={:?} ({})", q.shape, k.shape, k.form.name())
        }
        Term::Op(op) => format!("{op:?} {:?} ({})", n.shape, n.form.name()),
        Term::Stage(s) => format!("{s:?} {:?} ({})", n.shape, n.form.name()),
        Term::Leaf(_) => format!("leaf {:?} ({})", n.shape, n.form.name()),
    }
}

/// Stable graph location for `t`: region, weight, and node id.
pub(crate) fn graph_site(tree: &Tree<'_>, labels: Option<&[String]>, t: T) -> String {
    let n = tree.node(t);
    let id = n.from.0;
    let region = labels
        .filter(|_| !tree.g.regions.is_empty())
        .and_then(|l| l.get(id as usize))
        .map(String::as_str);
    let weight = n.args.iter().find_map(|&a| match tree.node(a).term {
        Term::Leaf(Home::Weight(w) | Home::Part(w, _)) => {
            let p = &tree.g.weights[w as usize].path;
            (!p.is_empty()).then(|| tessera_graph::PathSeg::dotted(p))
        }
        _ => None,
    });
    match (region, weight) {
        (Some(r), Some(w)) => format!("{r}:{w}@n{id}"),
        (Some(r), None) => format!("{r}@n{id}"),
        (None, Some(w)) => format!("{w}@n{id}"),
        (None, None) => format!("n{id}"),
    }
}
