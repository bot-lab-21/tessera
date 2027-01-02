//! Compressed group indexer (`Op::GroupIndex`) rule for the NPU.

use crate::BEAT_BYTES;
use crate::rope_util::{ROPE_COMMON_AXK, core_split, exact_offset, swap_words, turn_words};
use tessera_ax8860_axk::{
    AxKernel, Axk, Const, IDS_AXK, INT_MATH_AXK, KeptKernel, KeptOut, LACKS, fp32_flag,
};
use tessera_graph::Op;
use tessera_lower::form::{F32_FORM, U32_FORM, kv_read, plain};
use tessera_lower::{Draft, Keeping, Read, T, Term, Tree, plan_target};
use tessera_sites::GroupIndex;

static KERNEL: Axk = Axk::including(
    include_str!("group_index.axk"),
    &[
        ("ids.axk", IDS_AXK),
        ("int_math.axk", INT_MATH_AXK),
        ("attend_common.axk", include_str!("attend_common.axk")),
        ("rope_common.axk", ROPE_COMMON_AXK),
    ],
);
const PRODUCT_GROUPS: usize = 128;
const DIM_STEP: usize = 16;

tessera_lower::knob_table! {
    kernel "ax8860_group_index" as GroupIndexTune;
    // Compressed group products scored per tile.
    products = 4, knob 1..=64;
    // Most kilobytes of OCM for a program.
    prog_kb = 1536, knob 1..=7089;
    // Kilobytes for a program to try first.
    least_kb = 360, knob 360..=7089;
    // Minimum rows to split across cores.
    core_rows = 4, knob 1..=1024;
    // Maximum cores for one launch.
    max_cores = 4, knob 1..=4;
}

/// Converts a byte offset to a signed 32-bit word.
fn word_i32(val: usize) -> Option<i32> {
    i32::try_from(val).ok()
}

/// Builds the step-offset table for ragged key pooling.
fn pool_step_words(ragged: bool, rows: usize, kv_row: usize, kg_row: usize) -> Option<Vec<i32>> {
    if !ragged {
        return Some(vec![0; 16]);
    }
    let mut out = vec![0i32; (rows + 1) * 8];
    for r in 0..rows {
        let base = r * 8;
        out[base] = word_i32(r.checked_mul(4)?)?;
        out[base + 1] = word_i32(r.checked_mul(kv_row)?)?;
        out[base + 2] = word_i32(r.checked_mul(kg_row)?)?;
        out[base + 6] = word_i32((r + 1).checked_mul(BEAT_BYTES)?)?;
    }
    out[rows * 8 + 7] = 1;
    Some(out)
}

/// Builds the per-core row-offset table for candidate selection.
fn pick_step_words(
    n_cores: usize,
    active: usize,
    total_pick: usize,
    strides: [usize; 3],
) -> Option<(usize, Vec<i32>)> {
    let mut max_p = 1usize;
    for c in 0..n_cores {
        let lo = c.min(active) * total_pick / active;
        let hi = (c + 1).min(active) * total_pick / active;
        max_p = max_p.max(hi - lo);
    }
    let [q_row, hw_row, out_row] = strides;
    let mut out = vec![0i32; n_cores * (max_p + 1) * 8];
    for c in 0..n_cores {
        let tbl = c * (max_p + 1);
        let lo = c.min(active) * total_pick / active;
        let hi = (c + 1).min(active) * total_pick / active;
        for p in 0..(hi - lo) {
            let r = lo + p;
            let at = (tbl + p) * 8;
            out[at] = word_i32(r.checked_mul(q_row)?)?;
            out[at + 1] = word_i32(r.checked_mul(hw_row)?)?;
            out[at + 2] = word_i32(r.checked_mul(4)?)?;
            out[at + 3] = word_i32(r.checked_mul(out_row)?)?;
            out[at + 6] = word_i32((tbl + p + 1).checked_mul(BEAT_BYTES)?)?;
        }
        out[(tbl + (hi - lo)) * 8 + 7] = 1;
    }
    Some((max_p, out))
}

/// Compiles `KERNEL` across loop modes by halving `products`.
fn compile_kernel(
    tree: &Tree,
    base: &[(&'static str, usize)],
    consts: &[(&'static str, Const)],
    [max_prods, least_kb]: [usize; 2],
    modes: &[usize],
) -> Option<&'static str> {
    for &outer in modes {
        let mut p = base.to_vec();
        p.push(("loop_outer", outer));
        if let Some((text, products)) = KERNEL.largest_with(tree, &p, consts, "products", max_prods)
        {
            p.push(("products", products));
            let small = KERNEL.least_with(tree, &p, consts, ("prog_kb", least_kb));
            return Some(small.unwrap_or(text));
        }
    }
    None
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let Term::Op(Op::GroupIndex(cfg)) = &node.term else {
        return None;
    };
    if cfg.tree {
        return None;
    }
    let site: GroupIndex = tree.site(at)?;
    let ratio = cfg.ratio as usize;
    let rope = (cfg.rope as usize).min(site.dim);
    let pick_rows = site.rows.most();
    let pool_rows = site.pool_rows.most();
    if ratio == 0
        || cfg.candidate_topk == 0
        || site.seqs == 0
        || site.context == 0
        || !site.context.is_multiple_of(ratio)
        || pick_rows == 0
        || pool_rows == 0
        || site.heads == 0
        || site.dim == 0
        || !site.dim.is_multiple_of(DIM_STEP)
        || !cfg.eps.is_finite()
        || (rope > 0
            && (rope > 128
                || !rope.is_multiple_of(DIM_STEP)
                || !cfg.theta.is_finite()
                || cfg.theta <= 0.0))
    {
        return None;
    }
    let [q, hw, kv, kg, ape, kn] = site.reads;
    let forms = [q, hw, kv, kg, ape, kn].map(|t| plain(tree.node(t).form));
    let flags = [
        fp32_flag(forms[0])?,
        fp32_flag(forms[1])?,
        fp32_flag(forms[2])?,
        fp32_flag(forms[3])?,
        fp32_flag(forms[4])?,
        fp32_flag(forms[5])?,
    ];
    let ragged = site.state.is_some();
    let (grp_form, fgrp, kept_ctx) = match site.state {
        Some(([_, gk], _)) => {
            let (_, layout, ctx) = tree.kept_layout(gk)?;
            if layout.name() != "dense" || ctx < site.context || !ctx.is_multiple_of(ratio) {
                return None;
            }
            let gf = kv_read(tree.kept_row_form(gk));
            (gf, fp32_flag(gf)?, ctx)
        }
        None => (F32_FORM, 1, site.context),
    };
    let max_groups = (site.context / ratio).max(1);
    let kept_groups = (kept_ctx / ratio).max(1);
    if ragged
        && !exact_offset(
            site.seqs.checked_mul(kept_groups)?,
            site.dim.checked_mul(2 + 2 * fgrp)?,
        )
    {
        return None;
    }
    let keeping = site.state.map(|_| tree.keeping());
    let total_pick = if ragged {
        pick_rows
    } else {
        site.seqs * pick_rows
    };
    let tune = GroupIndexTune::at(&tree.knobs, plan_target(tree, total_pick));
    let (active_cores, n_cores) = core_split(total_pick, tune.core_rows(), tune.max_cores());
    let kv_row = site.dim.checked_mul(2 + 2 * flags[2])?;
    let kg_row = site.dim.checked_mul(2 + 2 * flags[3])?;
    let q_row = site
        .heads
        .checked_mul(site.dim)?
        .checked_mul(2 + 2 * flags[0])?;
    let hw_row = site.heads.checked_mul(2 + 2 * flags[1])?;
    let out_row = (cfg.candidate_topk as usize).checked_mul(4)?;
    let pool_words = pool_step_words(ragged, pool_rows, kv_row, kg_row)?;
    let (max_passes, step_words) =
        pick_step_words(n_cores, active_cores, total_pick, [q_row, hw_row, out_row])?;
    let always_fit = (cfg.include_complete_cur && max_groups <= cfg.group_topk as usize)
        || (!cfg.include_complete_cur && max_groups < cfg.group_topk as usize);
    let base = [
        ("n_cores", n_cores),
        ("active_cores", active_cores),
        ("ragged", usize::from(ragged)),
        ("slots", site.seqs),
        ("pick_rows", pick_rows),
        ("pool_rows", pool_rows),
        ("ctx", site.context),
        ("kept_ctx", kept_ctx),
        ("heads", site.heads),
        ("dim", site.dim),
        ("ratio", ratio),
        ("rope", rope),
        ("rope_leading", usize::from(cfg.rope_leading)),
        ("layer_norm", usize::from(cfg.layer_norm)),
        ("has_norm", usize::from(cfg.eps >= 0.0)),
        ("inc_cur", usize::from(cfg.include_complete_cur)),
        ("group_topk", cfg.group_topk as usize),
        ("cand_topk", cfg.candidate_topk as usize),
        ("has_pick_ids", usize::from(site.pick_ids.is_some())),
        ("fp32_q", flags[0]),
        ("fp32_hw", flags[1]),
        ("fp32_kv", flags[2]),
        ("fp32_kg", flags[3]),
        ("fp32_ape", flags[4]),
        ("fp32_kn", flags[5]),
        ("fp32_grp", fgrp),
        ("max_passes", max_passes),
        ("prog_kb", tune.prog_kb()),
    ];
    let consts = [
        ("inv_dim", Const::Value(1.0 / site.dim as f32)),
        ("eps_val", Const::Value(cfg.eps.max(0.0))),
        (
            "turn_words",
            Const::Words(turn_words(rope, rope, rope / 2, cfg.theta, false)),
        ),
        ("swap_words", Const::Words(swap_words(rope, rope, false))),
        ("pool_words", Const::Words(pool_words)),
        ("step_words", Const::Words(step_words)),
    ];
    let max_prods = max_groups
        .div_ceil(PRODUCT_GROUPS)
        .min(tune.products())
        .max(1);
    let modes: &[usize] = if always_fit {
        &[1]
    } else if ragged {
        &[0, 1]
    } else {
        &[0]
    };
    let text = compile_kernel(tree, &base, &consts, [max_prods, tune.least_kb()], modes)?;
    let commit_text = (keeping == Some(Keeping::Peeks)).then_some(text);

    let mut reads: Vec<Read> = site.reads.into_iter().map(Read::Node).collect();
    let mut read_forms = forms.to_vec();
    let mut writes = vec![U32_FORM];
    if let Some(([rk, gk], sl)) = site.state {
        reads.extend([Read::Node(sl), Read::Node(site.positions)]);
        read_forms.extend([U32_FORM, U32_FORM]);
        if let Some([ps, pp]) = site.pick_ids {
            reads.extend([Read::Node(ps), Read::Node(pp)]);
            read_forms.extend([U32_FORM, U32_FORM]);
        }
        // Raw state sits last for peek spare routing.
        reads.extend([Read::Kept(gk), Read::Kept(rk)]);
        read_forms.extend([grp_form, F32_FORM]);
        writes.extend([F32_FORM, grp_form]);
    } else {
        reads.push(Read::Node(site.positions));
        read_forms.push(U32_FORM);
    }
    let out_len = site.out();
    let work = total_pick * max_groups * site.heads * site.dim * 2;
    let kernel = KeptKernel {
        base: AxKernel {
            name: "ax8860_group_index",
            text,
            sizes: vec![site.seqs, total_pick, max_groups, site.heads, site.dim],
            work,
            reads: read_forms,
            writes,
        },
        kept_out: keeping.map_or(KeptOut::None, KeptOut::Pair),
        skip_tail: 0,
        passes: 1.into(),
        commit_text,
    };
    Some(vec![Draft::new(kernel, reads, out_len)])
}

tessera_lower::rule!("ax8860_group_index", propose, lacks = LACKS);
