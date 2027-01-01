//! Sparse top-k indexer (`Op::SparseIndex`) lowering rule for the NPU.

use crate::{ATTEND_INCLUDES, BEAT_BYTES, PRODUCT_KEYS};
use tessera_ax8860_axk::{AxKernel, Axk, Const, KeptKernel, KeptOut, LACKS, fp32_flag};
use tessera_graph::Op;
use tessera_lower::form::{Load as Stored, U32_FORM, kv_read, plain};
use tessera_lower::{Draft, Load, Ops, Read, T, Term, Tree, plan_target};

static KERNEL: Axk = Axk::including(include_str!("sparse_index.axk"), ATTEND_INCLUDES);
const DIM_STEP: usize = 16;

tessera_lower::knob_table! {
    kernel "ax8860_sparse_index" as SparseIndexTune;
    // Key products scored per tile.
    products = 4, knob 1..=64;
    // Binary search steps for threshold refinement.
    bsearch_steps = 28, knob 16..=40;
    // Parallel vector units per core.
    teng_units = 4, knob 1..=4;
    // Rows batched per vector reduction.
    row_batch = 8, knob 1..=8;
    // Row groups processed per loop pass.
    groups_per_pass = 1, knob 1..=8;
    // Instruction buffer size in kilobytes.
    prog_kb = 1536, knob 256..=4096;
    // Minimum rows to split across cores.
    core_rows = 4, knob 1..=1024;
    // Maximum cores for one launch.
    max_cores = 4, knob 1..=4;
}

fn kept_comp(
    tree: &Tree,
    id: T,
    seqs: usize,
    want_w: usize,
) -> Option<(usize, Read, Option<Read>, &'static dyn Stored)> {
    let node = tree.node(id);
    let (ki, read, dep, form) = if let Term::Op(Op::CacheComp(c)) = node.term {
        let form = kv_read(tree.kept_row_form(c.kept));
        (c.kept, Read::Kept(c.kept), Some(Read::Node(id)), form)
    } else if let Term::Op(Op::Append(k)) = node.term {
        (k, Read::Node(id), None, kv_read(node.form))
    } else {
        return None;
    };
    let (_, layout, ctx) = tree.kept_layout(ki)?;
    let shape = tree.fixed_kept(ki)?;
    if layout.name() != "dense"
        || ctx == 0
        || shape.first().copied() != Some(seqs)
        || shape.last().copied() != Some(want_w)
    {
        return None;
    }
    Some((ctx, read, dep, form))
}

fn checked_i32(val: usize) -> Option<i32> {
    i32::try_from(val).ok()
}

struct StepStrides {
    q_row: usize,
    w_row: usize,
    out_row: usize,
    cand_row: usize,
    ragged: bool,
}

fn build_steps(
    hw_cores: usize,
    active: usize,
    total_rows: usize,
    rpp: usize,
    max_passes: usize,
    strides: &StepStrides,
) -> Option<Vec<i32>> {
    let base = total_rows / active;
    let rem = total_rows % active;
    let mut words = vec![0i32; hw_cores * (max_passes + 1) * 8];
    for c in 0..hw_cores {
        let tbl = c * (max_passes + 1);
        if c >= active {
            words[tbl * 8 + 7] = 1;
            continue;
        }
        let c_start = c * base + c.min(rem);
        let c_len = base + usize::from(c < rem);
        let c_end = c_start + c_len;
        let c_passes = c_len.div_ceil(rpp);
        for p in 0..c_passes {
            let r = (c_start + p * rpp).min(c_end - rpp);
            let at = (tbl + p) * 8;
            words[at] = checked_i32(r.checked_mul(strides.q_row)?)?;
            words[at + 1] = checked_i32(r.checked_mul(strides.w_row)?)?;
            words[at + 2] = if strides.ragged {
                checked_i32(r.checked_mul(4)?)?
            } else {
                checked_i32(r)?
            };
            words[at + 3] = if strides.ragged {
                checked_i32(r.checked_mul(4)?)?
            } else {
                0
            };
            words[at + 4] = checked_i32(r.checked_mul(strides.out_row)?)?;
            words[at + 5] = checked_i32(r.checked_mul(strides.cand_row)?)?;
            words[at + 6] = checked_i32((tbl + p + 1).checked_mul(BEAT_BYTES)?)?;
            words[at + 7] = 0;
        }
        words[(tbl + c_passes) * 8 + 7] = 1;
    }
    Some(words)
}

fn out_mask_words() -> Vec<i32> {
    let mut words = vec![0x00ff_00ff_u32 as i32; 256];
    for k in 0..128i32 {
        words[128 + k as usize] = (2 * k) | ((2 * k + 1) << 16);
    }
    words
}

fn slot_offsets(slots: usize, slot_bytes: usize) -> Option<Vec<i32>> {
    let mut words = vec![0i32; slots * 8];
    for s in 0..slots {
        words[s * 8] = checked_i32(s.checked_mul(slot_bytes)?)?;
    }
    Some(words)
}

fn pick_units_batch(min_core: usize, max_u: usize, max_rb: usize) -> (usize, usize) {
    let units = if min_core >= 2 && max_rb >= 2 {
        (min_core / 2).min(max_u).max(1)
    } else {
        min_core.min(max_u).max(1)
    };
    let rb = (min_core / units).min(max_rb).max(1);
    (units, rb)
}

fn compile_best(
    tree: &Tree,
    base: &[(&'static str, usize)],
    k_offs: &[i32],
    shape: [usize; 6],
    knobs: [usize; 3],
    strides: &StepStrides,
) -> Option<&'static str> {
    let [hw_cores, active, total_rows, min_core, max_core, max_prods] = shape;
    let [max_u, max_rb, max_gpp] = knobs;
    let mask_tbl = out_mask_words();
    let (init_u, init_rb) = pick_units_batch(min_core, max_u, max_rb);
    let mut units = init_u;
    while units > 0 {
        let mut rb = init_rb.min(min_core / units).max(1);
        while rb > 0 {
            let mut gpp = max_gpp.min(min_core / (units * rb)).max(1);
            while gpp > 0 {
                let rpp = units * rb * gpp;
                let max_passes = max_core.div_ceil(rpp);
                if let Some(steps) =
                    build_steps(hw_cores, active, total_rows, rpp, max_passes, strides)
                {
                    let mut params = base.to_vec();
                    params.extend([
                        ("teng_units", units),
                        ("row_batch", rb),
                        ("groups_per_pass", gpp),
                        ("max_passes", max_passes),
                    ]);
                    let consts = [
                        ("step_words", Const::Words(steps)),
                        ("k_slot_offs", Const::Words(k_offs.to_vec())),
                        ("out_mask_words", Const::Words(mask_tbl.clone())),
                    ];
                    if let Some((text, _)) =
                        KERNEL.largest_with(tree, &params, &consts, "products", max_prods)
                    {
                        return Some(text);
                    }
                }
                gpp /= 2;
            }
            if rb == 1 {
                break;
            }
            rb /= 2;
        }
        units /= 2;
    }
    None
}

fn live_cand_len(tree: &Tree, c: T, cand_stride: usize, cand_off: usize) -> usize {
    let raw = cand_stride - cand_off;
    let Term::Op(Op::SparseIndex(src)) = tree.node(c).term else {
        return raw;
    };
    if src.has_cand || src.cand_topk == 0 || cand_off < src.topk as usize || src.ratio == 0 {
        return raw;
    }
    let Some(&sk) = tree.node(c).args.get(2) else {
        return raw;
    };
    let sctx = if src.ragged {
        let &[ss, _, skd] = &tree.node(sk).shape[..] else {
            return raw;
        };
        let Some((k_ctx, _, _, _)) = kept_comp(tree, sk, ss, skd) else {
            return raw;
        };
        k_ctx
    } else if let Some(&c_dim) = tree.node(sk).shape.get(1) {
        c_dim
    } else {
        return raw;
    };
    let blks = (sctx / src.ratio as usize).div_ceil(src.block_size.max(1) as usize);
    let live = blks.saturating_sub(cand_off - src.topk as usize);
    raw.min(live.max(1))
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let Term::Op(Op::SparseIndex(cfg)) = &node.term else {
        return None;
    };
    let ratio = cfg.ratio as usize;
    let topk = cfg.topk as usize;
    let ctopk = cfg.cand_topk as usize;
    let bs = cfg.block_size.max(1) as usize;
    if ratio == 0 || topk == 0 || (cfg.has_cand && ctopk > 0) {
        return None;
    }
    let (&q, &w, &k) = (node.args.first()?, node.args.get(1)?, node.args.get(2)?);
    let (seqs, total_rows, ctx, ih, id, k_read, dep, k_form) = if cfg.ragged {
        let &[rows, h, d] = &tree.node(q).shape[..] else {
            return None;
        };
        let &[s, _, kd] = &tree.node(k).shape[..] else {
            return None;
        };
        if !d.is_multiple_of(ratio) || kd != d / ratio {
            return None;
        }
        let (k_ctx, rd, dp, kf) = kept_comp(tree, k, s, kd)?;
        if !k_ctx.is_multiple_of(ratio) {
            return None;
        }
        (s, rows, k_ctx, h, d, rd, dp, kf)
    } else {
        let &[s, c, h, d] = &tree.node(q).shape[..] else {
            return None;
        };
        if tree.node(k).shape != [s, c, d] {
            return None;
        }
        (
            s,
            s.checked_mul(c)?,
            c,
            h,
            d,
            Read::Node(k),
            None,
            plain(tree.node(k).form),
        )
    };
    if seqs == 0
        || total_rows == 0
        || ctx < ratio
        || ih == 0
        || id == 0
        || !id.is_multiple_of(DIM_STEP)
    {
        return None;
    }
    let q_form = plain(tree.node(q).form);
    let w_form = plain(tree.node(w).form);
    let (fq, fw, fk) = (fp32_flag(q_form)?, fp32_flag(w_form)?, fp32_flag(k_form)?);
    let (cand, cand_stride, cand_off, cand_len) = if cfg.has_cand {
        let c = *node.args.get(3)?;
        if tree.node(c).form.name() != "u32" {
            return None;
        }
        let stride = *tree.node(c).shape.last()?;
        let off = (cfg.cand_off as usize).min(stride);
        if stride <= off {
            return None;
        }
        let len = live_cand_len(tree, c, stride, off);
        (Some(c), stride, off, len)
    } else {
        (None, 1, 0, 1)
    };
    let (sl, pos) = if cfg.ragged {
        let off = 3 + usize::from(cfg.has_cand);
        let [s, p] = [*node.args.get(off)?, *node.args.get(off + 1)?];
        if tree.node(s).form.name() != "u32" || tree.node(p).form.name() != "u32" {
            return None;
        }
        (Some(s), Some(p))
    } else {
        (None, None)
    };

    let tune = SparseIndexTune::at(&tree.knobs, plan_target(tree, total_rows));
    let active = if total_rows >= 2 && tune.max_cores() >= 2 && total_rows >= tune.core_rows() {
        total_rows.min(tune.max_cores())
    } else {
        1
    };
    let hw_cores = if active > 1 { 4 } else { 1 };
    let min_core = total_rows / active;
    let max_core = total_rows.div_ceil(active);
    let max_comp = ctx / ratio;
    let max_cols = if cfg.has_cand {
        cand_len * bs
    } else {
        max_comp
    };
    let max_prods = max_cols.div_ceil(PRODUCT_KEYS).min(tune.products()).max(1);
    let out_w = cfg.out_len() as usize;
    let k_elem = if fk == 1 { 4 } else { 2 };
    let slot_rows = if cfg.ragged { max_comp } else { ctx };
    let k_offs = slot_offsets(seqs, slot_rows.checked_mul(id)?.checked_mul(k_elem)?)?;
    let strides = StepStrides {
        q_row: ih
            .checked_mul(id)?
            .checked_mul(if fq == 1 { 4 } else { 2 })?,
        w_row: ih.checked_mul(if fw == 1 { 4 } else { 2 })?,
        out_row: out_w.checked_mul(4)?,
        cand_row: if cfg.has_cand {
            cand_stride.checked_mul(4)?
        } else {
            0
        },
        ragged: cfg.ragged,
    };
    let base = [
        ("n_cores", hw_cores),
        ("active_cores", active),
        ("ragged", usize::from(cfg.ragged)),
        ("slots", seqs),
        ("batch", total_rows),
        ("ctx", ctx),
        ("ih", ih),
        ("id", id),
        ("ratio", ratio),
        ("topk", topk),
        ("cand_topk", ctopk),
        ("bs", bs),
        ("has_cand", usize::from(cfg.has_cand)),
        ("cand_stride", cand_stride),
        ("cand_off", cand_off),
        ("cand_len", cand_len),
        ("fp32_q", fq),
        ("fp32_w", fw),
        ("fp32_k", fk),
        ("bsearch_steps", tune.bsearch_steps()),
        ("prog_kb", tune.prog_kb()),
    ];
    let text = compile_best(
        tree,
        &base,
        &k_offs,
        [hw_cores, active, total_rows, min_core, max_core, max_prods],
        [tune.teng_units(), tune.row_batch(), tune.groups_per_pass()],
        &strides,
    )?;

    let mut reads = vec![Read::Node(q), Read::Node(w), k_read];
    let mut read_forms = vec![q_form, w_form, k_form];
    if let Some(c) = cand {
        reads.push(Read::Node(c));
        read_forms.push(U32_FORM);
    }
    if let (Some(s), Some(p)) = (sl, pos) {
        reads.extend([Read::Node(s), Read::Node(p)]);
        read_forms.extend([U32_FORM, U32_FORM]);
    }
    let skip_tail = usize::from(dep.is_some());
    if let Some(d) = dep {
        reads.push(d);
        read_forms.push(tree.node(k).form);
    }
    let out_len = total_rows * out_w;
    let load = Load {
        flight: BEAT_BYTES as f64,
        reads: vec![
            q_form.bytes(total_rows * ih * id) as f64,
            k_form.bytes(seqs.min(total_rows) * max_cols * id) as f64,
        ],
        trip: Ops {
            float: (2 * PRODUCT_KEYS * ih) as f64,
            loads: 1.0,
            width: BEAT_BYTES as f64,
            fresh: 1.0,
            ..Ops::default()
        },
        trips: (total_rows * max_cols * ih).div_ceil(PRODUCT_KEYS * active) as f64,
        group: 1,
        threads: active,
        written: U32_FORM.bytes(out_len) as f64,
        ..Load::default()
    };
    let kernel = KeptKernel {
        base: AxKernel {
            name: "ax8860_sparse_index",
            text,
            sizes: vec![seqs, total_rows, max_cols, ih, id, topk, ctopk],
            work: total_rows * max_cols * ih * id * 2,
            reads: read_forms,
            writes: vec![U32_FORM],
            load,
        },
        kept_out: KeptOut::None,
        skip_tail,
        commit_text: None,
    };
    Some(vec![Draft::new(kernel, reads, out_len)])
}

tessera_lower::rule!("ax8860_sparse_index", propose, lacks = LACKS);
