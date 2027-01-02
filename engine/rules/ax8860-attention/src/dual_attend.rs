//! Dual-bank sparse and window attention lowering rule for the NPU.

use crate::chunk::{Built, Chunk, Picks, TimedKernel};
use crate::passes::{Reach, RowPasses, core_rows};
use crate::tiles::{Bank, tile_table};
use crate::{ATTEND_INCLUDES, PRODUCT_KEYS};
use std::cell::Cell;
use tessera_ax8860_axk::{
    AxKernel, Axk, Const, KeptKernel, KeptOut, LACKS, case_cycles, fp32_flag, pick_cores,
};
use tessera_graph::{Op, View};
use tessera_lower::form::{F32_FORM, Load as Stored, kv_read, plain, writable};
use tessera_lower::{Draft, Read, T, Term, Tree, plan_target};

static KERNEL: Axk = Axk::including(include_str!("dual_attend.axk"), ATTEND_INCLUDES);
/// Minimum head width alignment in elements.
const DIM_STEP: usize = 16;
/// Elements of the mark of a picked key.
const MARK: usize = 8;

tessera_lower::knob_table! {
    kernel "ax8860_dual_attend" as DualTune;
    // Query rows of one pass.
    q_tile = 32, knob 1..=u32::MAX as u64;
    // Window key products per segment.
    products = 4, knob 1..=1024;
    // Picked key products per segment.
    pick_products = 4, knob 1..=1024;
    // Minimum heads to split across cores.
    core_heads = 4, knob 1..=1024;
    // Minimum rows to split across cores.
    core_rows = 4, knob 1..=1024;
    // Split rows across cores instead of heads.
    by_row = 1, knob 0..=1;
    // Key split: 0 never, 1 if faster, 2 always.
    by_key = 1, knob 0..=2;
    // Whole bank scores: 0 never, 1 if faster, 2 always.
    whole_bank = 1, knob 0..=2;
    // Picked tiles of one bank tile that need whole scores.
    whole_gain = 16, knob 1..=u32::MAX as u64;
    // Fill levels of the context for the time.
    fills = 2, knob 1..=1024;
    // Most unrolled passes over rows, if a loop fits.
    row_passes = 4, knob 0..=u32::MAX as u64;
    // Least score and value elements for each vector unit.
    unit_work = 6144, knob 1..=u32::MAX as u64;
    // Maximum cores for one launch.
    max_cores = 4, knob 1..=4;
}

/// How the cores divide the work.
#[derive(Clone, Copy, PartialEq)]
enum Split {
    Heads,
    Rows,
    Keys,
}

/// Two bf16 numbers in each word, from 0 to 255.
pub(crate) fn byte_values() -> Vec<i32> {
    let high = |n: u16| f32::from(n).to_bits() >> 16;
    let word = |n: u16| high(2 * n) | high(2 * n + 1) << 16;
    (0..128).map(|n| word(n).cast_signed()).collect()
}

/// Resolves a compressed KV cache input from `Append` or `CacheComp`.
fn resolve_comp(
    tree: &Tree,
    id: T,
    seqs: usize,
    dim: usize,
    ratio: usize,
) -> Option<(usize, Read, Option<Read>, &'static dyn Stored)> {
    let node = tree.node(id);
    let (ki, read, dep, form, want_w) = if let Term::Op(Op::Append(k)) = node.term {
        (k, Read::Node(id), None, kv_read(node.form), dim)
    } else if let Term::Op(Op::CacheComp(c)) = node.term {
        let form = kv_read(tree.kept_row_form(c.kept));
        (
            c.kept,
            Read::Kept(c.kept),
            Some(Read::Node(id)),
            form,
            dim / ratio,
        )
    } else {
        return None;
    };
    let (_, layout, ctx) = tree.kept_layout(ki)?;
    let kept_shape = tree.fixed_kept(ki)?;
    if layout.name() != "dense"
        || ctx == 0
        || kept_shape.first().copied() != Some(seqs)
        || kept_shape.last().copied() != Some(want_w)
    {
        return None;
    }
    Some((ctx, read, dep, form))
}

/// Whether each row of `ids` has different keys.
fn distinct(tree: &Tree, ids: T) -> bool {
    match &tree.node(ids).term {
        Term::Op(Op::SparseIndex(c)) => c.cand_topk == 0,
        Term::Op(Op::View(View::Slice { start, .. })) => {
            let from = tree.node(ids).args[0];
            let first = start.value(&tree.g.dims, &|d| tree.size(d));
            let Term::Op(Op::SparseIndex(c)) = &tree.node(from).term else {
                return false;
            };
            first == Some(0) && tree.node(ids).shape.last() <= Some(&(c.topk as usize))
        }
        _ => false,
    }
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let Term::Op(Op::DualAttend(cfg)) = &node.term else {
        return None;
    };
    let (&q, &swa, &comp, &ids) = (
        node.args.first()?,
        node.args.get(1)?,
        node.args.get(2)?,
        node.args.get(3)?,
    );
    let sinks = if cfg.no_sinks {
        None
    } else {
        Some(*node.args.get(4)?)
    };
    let off = 5 - usize::from(cfg.no_sinks);
    let id_stride = *tree.node(ids).shape.last()?;
    if tree.node(ids).form.name() != "u32"
        || cfg.ratio == 0
        || cfg.window == 0
        || !cfg.scale.is_finite()
    {
        return None;
    }
    let topk = if cfg.topk > 0 {
        (cfg.topk as usize).min(id_stride)
    } else {
        id_stride
    };
    let ratio = cfg.ratio as usize;
    let window = cfg.window as usize;

    let (
        seqs,
        batch,
        heads,
        dim,
        swa_ctx,
        swa_keys,
        ring_swa,
        comp_ctx,
        comp_read,
        dep,
        swa_form,
        comp_form,
    ) = if cfg.ragged {
        let &[rows, h, d] = &tree.node(q).shape[..] else {
            return None;
        };
        let sn = tree.node(swa);
        let &[s, _, s_kv, s_d] = &sn.shape[..] else {
            return None;
        };
        if s_kv != 1 || s_d != d || !d.is_multiple_of(ratio) {
            return None;
        }
        let Term::Op(Op::Append(swa_i)) = sn.term else {
            return None;
        };
        let (_, swa_kept, s_ctx) = tree.kept_layout(swa_i)?;
        let ring = swa_kept.name() == "ring";
        if (!ring && swa_kept.name() != "dense") || s_ctx == 0 || (ring && s_ctx < window) {
            return None;
        }
        let (c_ctx, c_read, dep, c_form) = resolve_comp(tree, comp, s, d, ratio)?;
        if !c_ctx.is_multiple_of(ratio) {
            return None;
        }
        let s_keys = sn.extents[1].most().min(s_ctx);
        (
            s,
            rows,
            h,
            d,
            s_ctx,
            s_keys,
            ring,
            c_ctx,
            c_read,
            dep,
            kv_read(sn.form),
            c_form,
        )
    } else {
        let &[s, ctx, h, d] = &tree.node(q).shape[..] else {
            return None;
        };
        if tree.node(swa).shape != [s, ctx, 1, d] || tree.node(comp).shape != [s, ctx, d] {
            return None;
        }
        (
            s,
            ctx,
            h,
            d,
            ctx,
            ctx,
            false,
            ctx,
            Read::Node(comp),
            None,
            plain(tree.node(swa).form),
            plain(tree.node(comp).form),
        )
    };
    if seqs == 0
        || batch == 0
        || heads == 0
        || dim == 0
        || !dim.is_multiple_of(DIM_STEP)
        || swa_keys == 0
        || comp_ctx == 0
        || (topk > 0 && id_stride == 0)
    {
        return None;
    }
    let q_form = plain(tree.node(q).form);
    let out_form = writable(node.form);
    let (fq, fs, fc, fo) = (
        fp32_flag(q_form)?,
        fp32_flag(swa_form)?,
        fp32_flag(comp_form)?,
        fp32_flag(out_form)?,
    );
    let fsk = match sinks {
        Some(sk) => {
            if tree.node(sk).shape != [heads] {
                return None;
            }
            fp32_flag(plain(tree.node(sk).form))?
        }
        None => 1,
    };
    let (sl, pos) = if cfg.ragged {
        let [s, p] = [*node.args.get(off)?, *node.args.get(off + 1)?];
        if tree.node(s).form.name() != "u32" || tree.node(p).form.name() != "u32" {
            return None;
        }
        (Some(s), Some(p))
    } else {
        (None, None)
    };
    let total_rows = if cfg.ragged { batch } else { seqs * batch };
    let tune = DualTune::at(&tree.knobs, plan_target(tree, total_rows));
    let head_cores = pick_cores(heads, tune.core_heads(), tune.max_cores());
    let key_cores = pick_cores(heads.max(PRODUCT_KEYS), 1, tune.max_cores());
    let row_cores = pick_cores(total_rows, tune.core_rows(), tune.max_cores());
    let want_row = tune.by_row() != 0 && row_cores > 1;
    let consts = |slots: usize| {
        let bank = Bank {
            slots,
            keys: swa_keys,
            ring: ring_swa,
        };
        let row = dim * (2 + 2 * fs);
        let rows = [(swa_ctx, row), (0, 0), (0, 0)];
        Some([
            ("scale", Const::Value(cfg.scale)),
            ("byte_values", Const::Words(byte_values())),
            ("tile_tbl", Const::Words(tile_table(&bank, rows)?)),
        ])
    };
    let (all_slots, one_slot) = (consts(seqs)?, consts(1)?);
    // Each row reads only its window of the kept keys.
    let near = swa_keys.min(window.saturating_add(PRODUCT_KEYS));
    let max_prods = near.div_ceil(PRODUCT_KEYS).min(tune.products()).max(1);
    let max_pick = topk
        .max(1)
        .div_ceil(PRODUCT_KEYS)
        .min(tune.pick_products())
        .max(1);
    let bank = Bank {
        slots: seqs,
        keys: swa_keys,
        ring: ring_swa,
    };
    let places = if ring_swa { comp_ctx } else { swa_keys };
    let reach = Reach {
        bank: &bank,
        earlier: Some(window - 1),
        batch: total_rows,
        // Each position of the context is equally frequent.
        starts: cfg
            .ragged
            .then_some(0..places.saturating_sub(batch.div_ceil(seqs)) + 1),
    };
    let fastest = Cell::new(f64::INFINITY);
    let compile_mode = |split: Split, whole: usize| {
        let cores = match split {
            Split::Heads => head_cores,
            Split::Rows => row_cores,
            Split::Keys => key_cores,
        };
        let base = |slots: usize| {
            vec![
                ("n_cores", cores),
                ("by_row", usize::from(split == Split::Rows)),
                ("by_key", usize::from(split == Split::Keys)),
                ("ragged", usize::from(cfg.ragged)),
                ("slots", slots),
                ("batch", batch),
                ("heads", heads),
                ("dim", dim),
                ("swa_ctx", swa_ctx),
                ("swa_keys", swa_keys),
                ("ring_swa", usize::from(ring_swa)),
                ("comp_ctx", comp_ctx),
                ("window", window),
                ("ratio", ratio),
                ("id_stride", id_stride),
                ("topk", topk),
                ("no_sinks", usize::from(cfg.no_sinks)),
                ("fp32_q", fq),
                ("fp32_swa", fs),
                ("fp32_comp", fc),
                ("fp32_sinks", fsk),
                ("fp32_out", fo),
                ("whole_bank", whole),
                ("unit_work", tune.unit_work()),
            ]
        };
        let shared = if split == Split::Keys { cores } else { 1 };
        let own_r = if split == Split::Rows {
            total_rows.div_ceil(cores)
        } else {
            total_rows
        };
        let mut qt = own_r.min(tune.q_tile());
        while qt > 0 {
            let of_cores = match split {
                Split::Rows => core_rows(total_rows, cores),
                _ => vec![0..total_rows; cores],
            };
            let row_passes = RowPasses {
                cores: of_cores,
                size: qt,
            };
            // With more rows, each core can have rows.
            if split == Split::Keys && row_passes.most() > 1 && tune.by_key() < 2 {
                return None;
            }
            if row_passes.most() > tune.row_passes().max(1) && fastest.get().is_finite() {
                return None;
            }
            let first_pass = usize::from(row_passes.most() > 1);
            let mut pp = max_pick.div_ceil(shared);
            while pp > 0 {
                let sizes = |slots, only_pass, only_keys| {
                    let mut p = base(slots);
                    p.extend([("q_tile", qt), ("pick_products", pp)]);
                    p.extend([("only_pass", only_pass), ("only_keys", only_keys)]);
                    p
                };
                let most = max_prods.div_ceil(shared);
                let p = sizes(seqs, first_pass, 0);
                let hit = KERNEL.largest_with(tree, &p, &all_slots, "products", most);
                if let Some((first, prods)) = hit {
                    let exact = |mut p: Vec<(&'static str, usize)>, consts| {
                        p.push(("products", prods));
                        KERNEL.exact_with(tree, &p, consts)
                    };
                    let time_at = |level: &Reach| {
                        let filled = level.filled(own_r);
                        let filled = filled.map_or(0, |places| (places / ratio).max(1));
                        let timed_text = |pass| {
                            if whole == 1 {
                                exact(sizes(1, pass, filled), &one_slot)
                            } else {
                                exact(sizes(seqs, pass, filled), &all_slots)
                            }
                        };
                        row_passes.parts(level, timed_text, |core, tiles| {
                            // A key split gives each core one tile.
                            let own = (tiles + shared - 1 - core % shared) / shared;
                            own.div_ceil(prods)
                        })
                    };
                    let levels = reach.levels(tune.fills());
                    let timed: Vec<_> = levels.iter().map(time_at).collect::<Option<_>>()?;
                    // A long program must be faster than the others.
                    let time = case_cycles(&timed);
                    if first_pass > 0 && time >= fastest.get() {
                        return None;
                    }
                    let text = if first_pass > 0 {
                        exact(sizes(seqs, 0, 0), &all_slots)?
                    } else {
                        first
                    };
                    fastest.set(fastest.get().min(time));
                    let halves = total_rows.div_ceil(qt).min(2);
                    let lines = halves * cores * qt * heads.max(2);
                    let scratch = if split == Split::Keys {
                        lines * (dim + 2)
                    } else {
                        whole * cores * qt * (comp_ctx / ratio + 1) * MARK
                    };
                    return Some(Built {
                        text,
                        timed,
                        scratch,
                    });
                }
                pp /= 2;
            }
            qt /= 2;
        }
        None
    };
    let picked_bank = comp_ctx / ratio;
    let one_list = cfg.ragged && picked_bank > 0 && distinct(tree, ids);
    let chunk = Chunk {
        params: vec![
            ("batch", batch),
            ("heads", heads),
            ("k_width", dim),
            ("v_width", dim),
            ("out_width", dim),
            ("slots", seqs),
            ("context", swa_ctx),
            ("keys", swa_keys),
            ("window", window - 1),
            ("ring_kv", usize::from(ring_swa)),
            ("one_bank", 1),
            ("has_sinks", usize::from(!cfg.no_sinks)),
            ("picks", topk),
            ("id_stride", id_stride),
            ("pick_keys", picked_bank),
            ("ratio", ratio),
            ("checked", 1),
            ("places", places),
            ("fp32_q", fq),
            ("fp32_k", fs),
            ("fp32_picked", fc),
            ("fp32_sinks", fsk),
            ("fp32_out", fo),
        ],
        scale: cfg.scale,
        batch,
        heads,
        kv_heads: 1,
        k_width: dim,
        out_width: dim,
        one_bank: true,
        bank: &bank,
        window: window - 1,
        starts: reach.starts.clone(),
        rows: [(swa_ctx, dim * (2 + 2 * fs)), (0, 0)],
        ends: [fq, fo].map(|long| heads * dim * (2 + 2 * long)),
        picks: Some((
            Picks {
                count: topk,
                stride: id_stride,
                keys: picked_bank,
                ratio,
            },
            dim * (2 + 2 * fc),
        )),
        tree,
    };
    let by_key = || {
        let splits = tune.by_key() != 0 && key_cores > 1;
        splits.then(|| compile_mode(Split::Keys, 0)).flatten()
    };
    let compile = |whole| {
        let by_row = want_row.then(|| compile_mode(Split::Rows, whole));
        by_row
            .flatten()
            .or_else(|| compile_mode(Split::Heads, whole))
    };
    let others = || {
        let mut kernels = Vec::new();
        if one_list && window > 1 {
            kernels = chunk.build();
        }
        if chunk.always() && !kernels.is_empty() {
            return kernels;
        }
        for looped in &kernels {
            fastest.set(fastest.get().min(case_cycles(&looped.timed)));
        }
        // Many rows together pick more keys than the bank has.
        let many = match tune.whole_bank() {
            0 => false,
            1 => total_rows * topk > picked_bank,
            _ => true,
        };
        let whole = (many && one_list).then(|| compile(1)).flatten();
        // A bank this small always needs less work.
        let pass = total_rows.div_ceil(row_cores).min(tune.q_tile());
        let picked_tiles = pass * topk.div_ceil(PRODUCT_KEYS);
        let bank_tiles = picked_bank.div_ceil(PRODUCT_KEYS);
        let small = picked_bank <= topk || picked_tiles >= bank_tiles * tune.whole_gain();
        let none = whole.is_none() && fastest.get().is_infinite();
        if none || !many || (!small && tune.whole_bank() < 2) {
            kernels.extend(compile(0));
        }
        kernels.extend(whole);
        if tune.by_key() == 1 {
            kernels.extend(by_key());
        }
        kernels
    };
    let mut kernels = Vec::new();
    if tune.by_key() > 1 {
        kernels.extend(by_key());
    }
    if kernels.is_empty() {
        kernels = others();
    }
    if kernels.is_empty() {
        return None;
    }

    let mut reads = vec![Read::Node(q), Read::Node(swa), comp_read, Read::Node(ids)];
    let mut read_forms = vec![q_form, swa_form, comp_form, tree.node(ids).form];
    if let Some(sk) = sinks {
        reads.push(Read::Node(sk));
        read_forms.push(plain(tree.node(sk).form));
    }
    if let (Some(s), Some(p)) = (sl, pos) {
        reads.extend([Read::Node(s), Read::Node(p)]);
        read_forms.extend([tree.node(s).form, tree.node(p).form]);
    }
    let skip_tail = usize::from(dep.is_some());
    if let Some(d) = dep {
        reads.push(d);
        read_forms.push(tree.node(comp).form);
    }
    let seen = swa_keys + topk;
    let out_len = total_rows * heads * dim;
    let mut drafts = Vec::new();
    for (choice, built) in (0..).zip(kernels) {
        let Built {
            text,
            timed,
            scratch,
        } = built;
        let mut writes = vec![out_form];
        if scratch > 0 {
            writes.push(F32_FORM);
        }
        let run = KeptKernel {
            base: AxKernel {
                name: "ax8860_dual_attend",
                text,
                sizes: vec![seqs, total_rows, heads, dim, swa_keys, topk],
                work: out_len * seen * 2,
                reads: read_forms.clone(),
                writes,
            },
            kept_out: KeptOut::None,
            skip_tail,
            passes: 1.into(),
            commit_text: None,
        };
        let draft = Draft::new(TimedKernel { run, timed }, reads.clone(), out_len);
        drafts.push(draft.scratch(scratch).choice(choice));
    }
    Some(drafts)
}

tessera_lower::rule!("ax8860_dual_attend", propose, lacks = LACKS);
