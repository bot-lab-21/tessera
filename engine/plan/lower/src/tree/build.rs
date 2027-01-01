//! Builds a tree from one graph entry.

use super::{Node, T, Term, Tree, Wants, lookup, mla, own, pin};
use crate::Extent;
use crate::form::{F32_FORM, Load, Pins};
use crate::recipe::{Compute, Knobs};
use crate::select::Home;
use crate::{Error, Size, Unsupported};
use std::collections::HashMap;
use tessera_codegen::kept::Layout;
use tessera_graph::{
    Composite, DimName, Graph, NodeId, Op, Parts, Placement, Port, Role, Select, Shape, Stage, View,
};

/// Input port storage form, honoring `pins.ple` on aligned PLE ports.
fn input_form(port: &Port, shape: &[usize], pins: &Pins) -> &'static dyn Load {
    if port.role == Role::Ple
        && port.ty.dtype.is_float()
        && let Some(f) = pins.ple
        && shape.last().is_some_and(|&d| d.is_multiple_of(f.align()))
    {
        return f;
    }
    tessera_codegen::form::of(port.ty.dtype)
}

/// Which graph nodes lie inside a MoE region.
fn moe_nodes(g: &Graph) -> Vec<bool> {
    let mut mask = vec![false; g.nodes.len()];
    for region in &g.regions {
        if region.kind == Composite::Moe {
            for slot in &mut mask[region.start.0 as usize..region.end.0 as usize] {
                *slot = true;
            }
        }
    }
    mask
}

/// Whether `ids` is a causal `top_k` covering every key.
fn all_causal(tree: &Tree, args: &[T]) -> bool {
    let [_, k, _, _, positions, ids] = *args else {
        return false;
    };
    let Some(&most) = tree.node(k).shape.get(1) else {
        return false;
    };
    let top = tree.node(ids);
    if !matches!(
        top.term,
        Term::Op(Op::Select(tessera_graph::Select::TopK { .. }))
    ) {
        return false;
    }
    if !top.shape.last().is_some_and(|&picks| most <= picks) {
        return false;
    }
    let seen = tree.node(top.args[0]);
    matches!(seen.term, Term::Stage(Stage::Causal))
        && seen.shape.last() == Some(&most)
        && seen.args.get(1) == Some(&positions)
}

/// Each axis of `s`, fixed or affine in `upto`.
fn sized(
    g: &Graph,
    sizes: &[(DimName, u64)],
    upto: &[DimName],
    s: &Shape,
) -> Result<Vec<Extent>, Error> {
    // `e` with `vary` at `value`, other sizes as given.
    let at = |e: &tessera_graph::DimExpr, vary: DimName, value: u64| {
        let size = |name| match name == vary {
            true => Some(value),
            false => lookup(sizes, name),
        };
        e.value(&g.dims, &size).map(|v| v as i64)
    };
    let most = |e: &tessera_graph::DimExpr| {
        let size = |name| lookup(sizes, name);
        e.value(&g.dims, &size).map(|n| n as usize)
    };
    let dim = |e: &tessera_graph::DimExpr| -> Option<Extent> {
        let most = most(e)?;
        let mut runtime = None;
        for name in upto {
            let (v0, v1, v2) = (at(e, *name, 0)?, at(e, *name, 1)?, at(e, *name, 2)?);
            if v0 == v1 && v1 == v2 {
                continue;
            }
            // At most one runtime dimension, entering linearly.
            let (mul, add) = (v1 - v0, v0);
            if v2 - v1 != mul || mul < 0 || runtime.is_some() {
                return None;
            }
            runtime = Some(Extent::Dim {
                name: *name,
                mul: mul as usize,
                add,
                most,
            });
        }
        Some(runtime.unwrap_or(Extent::Fixed(most)))
    };
    let all: Option<Vec<Extent>> = s.0.iter().map(dim).collect();
    all.ok_or_else(|| Size::Shape(s.clone()).into())
}

impl<'a> Tree<'a> {
    /// Views `entry` at these sizes, one node per row stage.
    pub fn new(
        g: &'a Graph,
        entry: usize,
        sizes: &[(DimName, u64)],
        pins: &Pins,
        kept: &'static dyn Layout,
    ) -> Result<Self, Error> {
        let parts = &Parts::even(1);
        Self::upto(g, entry, Wants::ALL, sizes, &[], pins, kept, parts, 0)
    }

    /// The same, `upto` read at launch, as `rank` of `parts`.
    #[allow(clippy::too_many_arguments, reason = "one view, every way it varies")]
    pub fn upto(
        g: &'a Graph,
        entry: usize,
        wants: Wants,
        sizes: &[(DimName, u64)],
        upto: &[DimName],
        pins: &Pins,
        kept: &'static dyn Layout,
        parts: &Parts,
        rank: u32,
    ) -> Result<Self, Error> {
        let d = Knobs::default();
        Self::upto_with_knobs(g, entry, wants, sizes, upto, pins, kept, parts, rank, &d)
    }

    /// The same, honoring `knobs` for KV rotation planning.
    #[allow(clippy::too_many_arguments, reason = "one view, every way it varies")]
    pub(crate) fn upto_with_knobs(
        g: &'a Graph,
        entry: usize,
        wants: Wants,
        sizes: &[(DimName, u64)],
        upto: &[DimName],
        pins: &Pins,
        kept: &'static dyn Layout,
        parts: &Parts,
        rank: u32,
        knobs: &Knobs,
    ) -> Result<Self, Error> {
        let Some(e) = g.entries.get(entry) else {
            return Err(Unsupported::Entry(entry).into());
        };
        if e.outputs.len() > 31
            && !matches!(wants, Wants::ALL | Wants::NONE | Wants::EARLY)
            && (wants.0 & (1 << 30)) != 0
        {
            return Err(Unsupported::Wants(entry).into());
        }
        let wanted = e.outputs.iter().enumerate().filter(|(i, _)| wants.has(*i));
        let outputs: Vec<usize> = wanted.clone().map(|(_, o)| o.node.0 as usize).collect();
        let all: Vec<usize> = e.outputs.iter().map(|o| o.node.0 as usize).collect();
        let full = match all.is_empty() {
            true => pin::entry_owned(g, entry),
            false => g.reachable(all),
        };
        let mut roots = outputs.clone();
        if wants == Wants::EARLY {
            roots.extend(pin::early_keeps(g, &full));
        } else if wants.0 != u32::MAX {
            // Keep every append a full launch would make.
            roots.extend((0..g.nodes.len()).filter(|&i| {
                full[i]
                    && (g.nodes[i].op.keeps()
                        || matches!(g.nodes[i].op, Op::Qsa(q) if q.block_cache.is_some()))
            }));
        }
        let needed = match wants.0 == u32::MAX {
            true => full.clone(),
            false => g.reachable(roots),
        };
        let base_pins = pins;
        let labels = (!pins.spots.is_empty()).then(|| crate::recipe::labels(g));
        let mut spotted: HashMap<&str, Pins> = HashMap::new();
        let (roles, role_clash, post_f32) =
            pin::output_roles(g, entry, base_pins, labels.as_deref(), &mut spotted);
        let in_moe = moe_nodes(g);
        let exact = pin::exact_f32(g);
        let masked_topk = pin::masked_topk_f32(g, &full, parts.ranks());
        let kv_rot_mode = crate::kv_rot(knobs);
        let kv_wht_block = crate::kv_wht_block(knobs);
        let kv_rad_on = crate::kv_rad(knobs);
        let is_quant = |f: &'static dyn Load| {
            matches!(f.name(), "int4" | "nvfp4")
                || (matches!(kv_rot_mode, 3 | 4) && f.name() == "fp8")
        };
        let wants_int4 =
            is_quant(pins.kept) || pins.spots.iter().any(|s| s.kept.is_some_and(is_quant));
        let k_only = (pins.kept.name() == "nvfp4" && kv_rot_mode == 1)
            || (pins.kept.name() == "fp8" && kv_rot_mode == 4);
        let want_mla =
            pins.kept.name() == "int4" || (pins.kept.name() == "fp8" && kv_rot_mode == 3);
        let mla_int4 = if wants_int4 {
            mla::mla_int4_plan(g, sizes, entry, &needed, k_only, want_mla)
        } else {
            mla::MlaInt4Plan::default()
        };
        let kept_forms = pin::kept_forms(g, base_pins, labels.as_deref(), &mut spotted, &mla_int4);
        let mut tree = Tree {
            g,
            input_scales: pins.input_scales.clone(),
            nodes: Vec::with_capacity(g.nodes.len()),
            elements: Vec::with_capacity(g.nodes.len()),
            readers: Vec::new(),
            use_off: Vec::new(),
            use_dst: Vec::new(),
            is_output: Vec::new(),
            roots: Vec::new(),
            outputs: Vec::new(),
            output_forms: Vec::new(),
            early_outputs: Vec::new(),
            f32_wires: Vec::new(),
            ports: Vec::new(),
            sizes: sizes.to_vec(),
            kept,
            kept_form: pins.kept,
            act_dtypes: pins.act_dtypes,
            prefill_shadow: pins.prefill_shadow,
            kept_forms,
            kept_rows: None,
            kept_alloc_rows: None,
            index_rows: None,
            compute: Compute::default(),
            computes: Vec::new(),
            knobs: Knobs::default(),
            group_bytes: usize::MAX,
            msl_bfloat: false,
            tensor_ops: false,
            is_cuda: false,
            favored: None,
            barred: Vec::new(),
            scoped: Vec::new(),
            labels: Vec::new(),
            chip: String::new(),
            units: 0,
            lanes: crate::module::LANES,
            tile_lanes: tessera_codegen::TILE_LANES,
            config: None,
            parts: parts.clone(),
            rank,
            shares: Vec::with_capacity(g.nodes.len()),
            at: Vec::new(),
            ends: Vec::new(),
            regions_at: HashMap::new(),
            kept_appends: Vec::new(),
            sparse_kept: Vec::new(),
            kept_rings: Vec::new(),
            screens: Vec::new(),
            screen_node: None,
            kv_rad: Vec::with_capacity(g.nodes.len()),
        };
        for port in &e.inputs {
            let extents = sized(g, sizes, upto, &port.ty.shape)?;
            let shape: Vec<usize> = extents.iter().map(Extent::most).collect();
            let len = shape.iter().product();
            let form = input_form(port, &shape, base_pins);
            tree.ports.push((len, shape, form));
        }
        // Each graph node's value, as a view node.
        let mut at: Vec<Option<T>> = vec![None; g.nodes.len()];
        // A rotated weight's leaves: codes, `suh`, `svh`.
        let mut turned: Vec<Option<[T; 3]>> = vec![None; g.nodes.len()];
        // Sliced views of replicated nodes for owned readers.
        let mut sliced: HashMap<(T, usize, usize), T> = HashMap::new();
        for i in (0..g.nodes.len()).filter(|i| needed[*i]) {
            let pins = pin::pins_for(i, base_pins, labels.as_deref(), &mut spotted);
            let n = &g.nodes[i];
            let mut extents = sized(g, sizes, upto, &n.ty.shape)?;
            let share = own::split_extents(n, &mut extents, parts, rank)?;
            let full_row = extents.first().copied();
            own::own_extents(n, &mut extents, parts, rank)?;
            let shape: Vec<usize> = extents.iter().map(Extent::most).collect();
            let from = NodeId(i as u32);
            let missing = || Error::from(Unsupported::Unread { node: i });
            let args: Result<Vec<T>, Error> =
                (n.args.iter().map(|a| at[a.0 as usize].ok_or_else(missing))).collect();
            let mut args = args?;
            if !matches!(&n.op, Op::Row(_))
                || n.args.first().is_some_and(
                    |a| matches!(g.node(*a).ty.placement, Placement::Owned { axis } if axis > 0),
                )
            {
                own::slice_owned_args(&mut tree, g, n, &mut args, &mut sliced);
            }
            own::slice_matmul_k(&mut tree, g, n, &mut args);
            own::slice_bias_heads(&mut tree, g, n, &mut args);
            let form = match &n.op {
                Op::Weight(w) => base_pins.form(&g.weights[*w as usize].path),
                Op::Input { entry: en, port } if *en as usize == entry => {
                    tree.ports[*port as usize].2
                }
                Op::Input { .. } => tessera_codegen::form::of(n.ty.dtype),
                Op::View(View::Reshape(_)) => tree.node(args[0]).form,
                _ if !n.ty.dtype.is_float() => tessera_codegen::form::of(n.ty.dtype),
                Op::Append(k) if matches!(pins.kept.name(), "int4" | "nvfp4") => {
                    pin::kept_quant(&mla_int4, *k, pins.kept)
                }
                Op::Append(_) => pins.kept,
                _ if exact[i] || role_clash[i] => F32_FORM,
                Op::Mask(_) | Op::View(_) | Op::Select(Select::Gather | Select::Take)
                    if masked_topk[i].is_some() =>
                {
                    F32_FORM
                }
                op if let Some(f) =
                    pin::gather_view_form(&tree, op, n.ty.placement, &args, roles[i]) =>
                {
                    f
                }
                op => pin::pinned_form(pins, op, None, roles[i], in_moe[i]),
            };
            // Kernels read whole blocks, so a row holds whole ones.
            let split = matches!(n.ty.placement, Placement::Split { .. })
                && !matches!(
                    &n.op,
                    Op::View(View::Reshape(_)) | Op::Weight(_) | Op::Input { .. }
                );
            let form = match &n.op {
                Op::Row(_) => form,
                _ => pin::fit_align(form, &shape, split, n.ty.dtype.is_float(), i)?,
            };
            if tree.propagate_turn(i, (&shape, &extents), &mut at, &mut turned) {
                continue;
            }
            let rotated = |a: &NodeId| turned[a.0 as usize].is_some();
            let read = |(j, a): (usize, &NodeId)| rotated(a) && (n.op != Op::Matmul || j != 1);
            if n.args.iter().enumerate().any(read) {
                return Err(Unsupported::Turned { node: i }.into());
            }
            if let (Op::Weight(w), Some(screen)) = (&n.op, form.screen()) {
                at[i] = Some(tree.screened(*w, (&shape, &extents), share, screen, from)?);
                continue;
            }
            if let (Op::Weight(w), Some(codes)) = (&n.op, form.codes()) {
                let parts = tree.turned(*w, (&shape, &extents), share, form, codes, from)?;
                at[i] = Some(parts[0]);
                turned[i] = Some(parts);
                continue;
            }
            let weight = n.args.get(1).filter(|_| n.op == Op::Matmul);
            if let Some(parts) = weight.and_then(|w| turned[w.0 as usize]) {
                at[i] = Some(tree.turn(args[0], parts, (&shape, &extents), form, from));
                continue;
            }
            let int4_active = match pins.kept.name() {
                "int4" => mla_int4.has_mla_kept || mla_int4.has_gqa_rot,
                "nvfp4" => matches!(kv_rot_mode, 1 | 2) && mla_int4.has_gqa_rot,
                "fp8" => {
                    matches!(kv_rot_mode, 3 | 4) && (mla_int4.has_mla_kept || mla_int4.has_gqa_rot)
                }
                _ => false,
            };
            let gqa_wht = |gqa_w: u16| {
                let blk = if kv_wht_block == 256 && gqa_w == 256 {
                    256
                } else {
                    128
                };
                if gqa_w == 0 {
                    (128, false)
                } else {
                    (blk, kv_rad_on)
                }
            };
            if int4_active {
                if mla_int4.rot_arg0[i] {
                    let (blk, rad) = gqa_wht(mla_int4.rot_arg0_gqa_w[i]);
                    args[0] = tree.add_hadamard_kv(args[0], from, blk, rad);
                } else if mla_int4.rot_prefix_arg0[i] {
                    args[0] = tree.rotate_mla(args[0], from);
                }
            }
            let bypass = matches!(
                &n.op,
                Op::Attend(a) if a.ragged && a.picked && !a.tree && a.mask == tessera_graph::Mask::Causal
            ) && all_causal(&tree, &args);
            let mut push = |term: Term, args: Vec<T>, node_form: &'static dyn Load| {
                let (shape, extents) = (shape.clone(), extents.clone());
                let node = Node::new(term, args, (shape, extents), node_form, from);
                tree.add(node, share.filter(|_| matches!(n.op, Op::Weight(_))))
            };
            let mut built = match &n.op {
                Op::Input { entry: e, port } if *e as usize == entry => {
                    push(Term::Leaf(Home::Input(*port)), args, form)
                }
                Op::Weight(w) => push(Term::Leaf(Home::Weight(*w)), args, form),
                Op::Input { .. } => return Err(Unsupported::EntryInput.into()),
                Op::Row(r) => pin::lower_row(
                    &mut tree,
                    g,
                    i,
                    r,
                    &args,
                    (&shape, &extents),
                    full_row,
                    (
                        pins,
                        roles[i],
                        role_clash[i],
                        masked_topk[i],
                        exact[i] || post_f32[i],
                        in_moe[i],
                    ),
                    &mut sliced,
                )?,
                Op::Attend(a) if bypass => {
                    let mut plain = a.clone();
                    plain.picked = false;
                    let mut kept = args[..5].to_vec();
                    let extra = [a.sinks_arg(), a.rel_bias_arg(), a.slot_bias_arg()];
                    for i in extra.into_iter().flatten() {
                        kept.push(args[i]);
                    }
                    push(Term::Op(Op::Attend(plain)), kept, form)
                }
                op => push(Term::Op(op.clone()), args, form),
            };
            if int4_active {
                if mla_int4.rot_out[i] {
                    let (blk, rad) = gqa_wht(mla_int4.rot_out_gqa_w[i]);
                    built = tree.add_hadamard_kv(built, from, blk, rad);
                } else if mla_int4.rot_prefix_out[i] {
                    built = tree.rotate_mla(built, from);
                }
            }
            at[i] = Some(built);
        }
        tree.at = at;
        for (i, r) in g.regions.iter().enumerate() {
            if let Some(t) = tree.anchor(r) {
                tree.regions_at.entry(t).or_default().push(i);
            }
        }
        let len = tree.nodes.len();
        (tree.ends, tree.readers, tree.is_output) =
            (vec![false; len], vec![0; len], vec![false; len]);
        tree.index_kept();
        for (_, out) in wanted {
            let o = out.node.0 as usize;
            let t = tree.at[o].expect("outputs are needed");
            (tree.readers[t.0 as usize], tree.is_output[t.0 as usize]) =
                (tree.readers[t.0 as usize] + 1, true);
            let shape = sized(g, sizes, upto, &g.nodes[o].ty.shape)?;
            let ps = (base_pins, labels.as_deref(), &spotted);
            let f = pin::output_form(&tree, out, &role_clash, &masked_topk, &exact, ps)?;
            tree.outputs
                .push((t, shape.iter().map(Extent::most).collect()));
            tree.output_forms.push(f);
            tree.early_outputs.push(out.role == Role::Taps);
        }
        if tree.outputs.len() <= 1 {
            tree.early_outputs.clear();
        }
        (tree.use_off, tree.use_dst) =
            pin::build_users(&tree.nodes, &mut tree.readers, &tree.is_output);
        tree.roots = (0..len)
            .map(|i| {
                let t = T(i as u32);
                tree.leaf(t) || tree.appends(t) || tree.readers[i] > 1 || tree.is_output[i]
            })
            .collect();
        if wants.is_screened() {
            let logits: Vec<T> = e
                .outputs
                .iter()
                .enumerate()
                .filter(|(i, o)| wants.has(*i) && o.role == Role::Logits)
                .filter_map(|(_, o)| tree.at[o.node.0 as usize])
                .collect();
            if let [t] = logits[..]
                && tree.readers[t.0 as usize] == 1
                && tree.node(t).term == Term::Op(Op::Matmul)
            {
                tree.screen_node = Some(t);
            }
        }
        Ok(tree)
    }
}
