//! Dual-bank sparse and window attention lowering rule for the NPU.

use crate::tiles::{Bank, tile_table};
use crate::{ATTEND_INCLUDES, PRODUCT_KEYS};
use tessera_ax8860_axk::{AxKernel, Axk, Const, KeptKernel, KeptOut, LACKS, fp32_flag, pick_cores};
use tessera_graph::{Op, View};
use tessera_lower::form::{F32_FORM, Load as Stored, kv_read, plain, writable};
use tessera_lower::{Draft, Kernel, Launch, Load, Read, Shape, Step, T, Term, Tree, plan_target};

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

/// A kernel that reads few blocks of its banks.
#[derive(Clone, Debug, Kernel)]
#[launch(
    name = self.run.name(),
    sizes = self.run.sizes(),
    work = self.run.base.work,
    guess = self.run.guess(),
    shape = Shape::grid((1, 1), 1),
    needs = self.run.needs(),
    accepts = self.run.accepts(input, form),
    emits = self.run.emits(form),
    emits_at = self.run.emits_at(output, form),
    source = self.run.source(),
    launches = launches,
    load = load,
)]
struct DualKernel {
    run: KeptKernel,
    /// The kernel with one slot of the whole bank.
    timed: &'static str,
}

fn launches(k: &DualKernel, step: &Step) -> Vec<Launch> {
    k.run.launches(step)
}

fn load(k: &DualKernel, len: usize) -> Option<Load> {
    let mut timed = k.run.clone();
    timed.base.text = k.timed;
    timed.load(len)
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
    let row_cores = pick_cores(total_rows, tune.core_rows(), tune.max_cores());
    let key_cores = pick_cores(heads.max(PRODUCT_KEYS), 1, tune.max_cores());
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
            let mut pp = max_pick.div_ceil(shared);
            while pp > 0 {
                let mut p = base(seqs);
                p.extend([("q_tile", qt), ("pick_products", pp)]);
                let most = max_prods.div_ceil(shared);
                let hit = KERNEL.largest_with(tree, &p, &all_slots, "products", most);
                if let Some((text, prods)) = hit {
                    let timed = if whole == 1 {
                        let mut p = base(1);
                        p.extend([("q_tile", qt), ("pick_products", pp), ("products", prods)]);
                        KERNEL.exact_with(tree, &p, &one_slot)?
                    } else {
                        text
                    };
                    // The rows of a pass are in `banks` slots.
                    let banks = (qt * seqs.min(total_rows)).div_ceil(total_rows);
                    let range = swa_keys.min(near + qt / banks);
                    let tiles = banks * range.div_ceil(PRODUCT_KEYS);
                    let passes = tiles.div_ceil(prods * shared);
                    let halves = total_rows.div_ceil(qt).min(2);
                    let lines = halves * cores * qt * heads.max(2);
                    let scratch = if split == Split::Keys {
                        lines * (dim + 2)
                    } else {
                        whole * cores * qt * (comp_ctx / ratio + 1) * MARK
                    };
                    return Some((text, timed, passes, scratch));
                }
                pp /= 2;
            }
            qt /= 2;
        }
        None
    };
    let compile = |whole| {
        let by_row = want_row.then(|| compile_mode(Split::Rows, whole));
        by_row
            .flatten()
            .or_else(|| compile_mode(Split::Heads, whole))
    };
    // Many rows together pick more keys than the bank has.
    let bank = comp_ctx / ratio;
    let many = match tune.whole_bank() {
        0 => false,
        1 => total_rows * topk > bank,
        _ => true,
    };
    let many = many && cfg.ragged && bank > 0 && distinct(tree, ids);
    let whole = many.then(|| compile(1)).flatten();
    // A bank this small always needs less work.
    let picked = if whole.is_some() && (bank <= topk || tune.whole_bank() > 1) {
        None
    } else {
        Some(compile(0)?)
    };
    let by_key = (tune.by_key() != 0 && key_cores > 1)
        .then(|| compile_mode(Split::Keys, 0))
        .flatten();
    let kernels = if by_key.is_some() && tune.by_key() > 1 {
        by_key.into_iter().collect()
    } else {
        picked
            .into_iter()
            .chain(whole)
            .chain(by_key)
            .collect::<Vec<_>>()
    };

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
    for (choice, (text, timed, passes, scratch)) in (0..).zip(kernels) {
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
            passes: passes.into(),
            commit_text: None,
        };
        let draft = Draft::new(DualKernel { run, timed }, reads.clone(), out_len);
        drafts.push(draft.scratch(scratch).choice(choice));
    }
    Some(drafts)
}

tessera_lower::rule!("ax8860_dual_attend", propose, lacks = LACKS);
