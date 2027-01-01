//! Compressed group indexer (`Op::GroupIndex`) rule for the NPU.

use crate::rope_util::{ROPE_COMMON_AXK, swap_words, turn_words};
use tessera_ax8860_axk::{
    AxKernel, Axk, Const, IDS_AXK, INT_MATH_AXK, KeptKernel, KeptOut, LACKS, fp32_flag,
};
use tessera_graph::Op;
use tessera_lower::form::{F32_FORM, U32_FORM, kv_read, plain};
use tessera_lower::{Draft, Keeping, Load, Ops, Read, T, Term, Tree, plan_target};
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
const BEAT_BYTES: usize = 32;
const DIM_STEP: usize = 16;

tessera_lower::knob_table! {
    kernel "ax8860_group_index" as GroupIndexTune;
    products = 4, knob 1..=64;
    seg_picks = 8, knob 1..=1024;
    seg_expand = 8, knob 1..=1024;
    core_rows = 4, knob 1..=1024;
    max_cores = 4, knob 1..=4;
}

/// Active cores in `1..=4` and launch core count.
fn core_split(rows: usize, tune: &GroupIndexTune) -> (usize, usize) {
    let active = if rows >= tune.core_rows() {
        rows.min(tune.max_cores()).clamp(1, 4)
    } else {
        1
    };
    let n_cores = if active > 1 { 4 } else { 1 };
    (active, n_cores)
}

/// Checks if byte offsets fit exact fp32 integers.
fn exact_offset(rows: usize, stride: usize) -> bool {
    let Some(bytes) = rows.checked_mul(stride) else {
        return false;
    };
    let odd = stride >> stride.trailing_zeros();
    bytes <= i32::MAX as usize && rows.saturating_mul(odd) < (1 << 23)
}

/// Compiles `KERNEL` by halving `seg_picks`, `seg_expand`, and `products`.
fn compile_kernel(
    tree: &Tree,
    base: &[(&'static str, usize)],
    consts: &[(&'static str, Const)],
    [max_sp, max_se, max_prods]: [usize; 3],
) -> Option<&'static str> {
    let mut sp = max_sp.max(1);
    loop {
        let mut se = max_se.max(1);
        loop {
            let mut p = base.to_vec();
            p.extend([("seg_picks", sp), ("seg_expand", se)]);
            if let Some((text, _)) = KERNEL.largest_with(tree, &p, consts, "products", max_prods) {
                return Some(text);
            }
            if se == 1 {
                break;
            }
            se /= 2;
        }
        if sp == 1 {
            break;
        }
        sp /= 2;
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
    let (grp_form, fgrp) = match site.state {
        Some(([_, gk], _)) => {
            let (_, layout, ctx) = tree.kept_layout(gk)?;
            if layout.name() != "dense" || ctx != site.context {
                return None;
            }
            let gf = kv_read(tree.kept_row_form(gk));
            (gf, fp32_flag(gf)?)
        }
        None => (F32_FORM, 1),
    };
    let max_groups = (site.context / ratio).max(1);
    if ragged
        && !exact_offset(
            site.seqs.checked_mul(max_groups)?,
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
    let (active_cores, n_cores) = core_split(total_pick, &tune);
    let base = [
        ("n_cores", n_cores),
        ("active_cores", active_cores),
        ("ragged", usize::from(ragged)),
        ("slots", site.seqs),
        ("pick_rows", pick_rows),
        ("pool_rows", pool_rows),
        ("ctx", site.context),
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
    ];
    let consts = [
        ("inv_dim", Const::Value(1.0 / site.dim as f32)),
        ("eps_val", Const::Value(cfg.eps.max(0.0))),
        (
            "turn_words",
            Const::Words(turn_words(rope, rope, rope / 2, cfg.theta, false)),
        ),
        ("swap_words", Const::Words(swap_words(rope, rope, false))),
    ];
    let max_prods = max_groups
        .div_ceil(PRODUCT_GROUPS)
        .min(tune.products())
        .max(1);
    let max_sp = tune.seg_picks().min((cfg.group_topk as usize).max(1));
    let max_se = tune.seg_expand().min(cfg.group_topk as usize + 1);
    let text = compile_kernel(tree, &base, &consts, [max_sp, max_se, max_prods])?;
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
    let load = Load {
        flight: BEAT_BYTES as f64,
        reads: vec![
            forms[0].bytes(total_pick * site.heads * site.dim) as f64,
            grp_form.bytes(site.seqs * max_groups * site.dim) as f64,
        ],
        trip: Ops {
            float: (2 * PRODUCT_GROUPS * site.heads) as f64,
            loads: 1.0,
            width: BEAT_BYTES as f64,
            fresh: 1.0,
            ..Ops::default()
        },
        trips: (total_pick * max_groups * site.heads).div_ceil(PRODUCT_GROUPS * active_cores)
            as f64,
        group: 1,
        threads: active_cores,
        written: U32_FORM.bytes(out_len) as f64,
        ..Load::default()
    };
    let kernel = KeptKernel {
        base: AxKernel {
            name: "ax8860_group_index",
            text,
            sizes: vec![site.seqs, total_pick, max_groups, site.heads, site.dim],
            work,
            reads: read_forms,
            writes,
            load,
        },
        kept_out: keeping.map_or(KeptOut::None, KeptOut::Pair),
        skip_tail: 0,
        commit_text,
    };
    Some(vec![Draft::new(kernel, reads, out_len)])
}

tessera_lower::rule!("ax8860_group_index", propose, lacks = LACKS);
