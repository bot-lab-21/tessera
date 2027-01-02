//! Fused partial-RoPE tail lowering rule using cos/sin tables.

use crate::rope_util::{ROPE_COMMON_AXK, dup_words, swap_words};
use tessera_ax8860_axk::{
    AxKernel, Axk, Const, IDS_AXK, INT_MATH_AXK, LACKS, fp32_flag, pick_cores,
};
use tessera_composites::rope_tail::match_rope_tail;
use tessera_lower::{Draft, T, Tree, plan_target};

static KERNEL: Axk = Axk::including(
    include_str!("rope_tail.axk"),
    &[
        ("ids.axk", IDS_AXK),
        ("int_math.axk", INT_MATH_AXK),
        ("rope_common.axk", ROPE_COMMON_AXK),
    ],
);
const STEP: usize = 16;

tessera_lower::knob_table! {
    kernel "ax8860_rope_tail" as RopeTailTune;
    core_work = 4, knob 1..=1024;
    max_cores = 4, knob 1..=4;
    row_tile = 16, knob 1..=256;
    head_tile = 16, knob 1..=64;
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let m = match_rope_tail(tree, at)?;
    let (batch, heads, nope, half) = (m.rows.most(), m.heads, m.nope, m.half);
    let rope = 2 * half;
    if batch == 0
        || heads == 0
        || nope == 0
        || half == 0
        || !nope.is_multiple_of(STEP)
        || !half.is_multiple_of(STEP)
        || rope > 128
    {
        return None;
    }
    let cos_rows = tree.elements(m.cos).checked_div(half)?;
    let sin_rows = tree.elements(m.sin).checked_div(half)?;
    if cos_rows < m.cos_off.checked_add(batch)? || sin_rows < m.cos_off.checked_add(batch)? {
        return None;
    }
    let (xf, cf, sf, of) = (
        tree.node(m.x_t).form,
        tree.node(m.cos).form,
        tree.node(m.sin).form,
        tree.node(at).form,
    );
    let (fx, fc, fs, fo) = (
        fp32_flag(xf)?,
        fp32_flag(cf)?,
        fp32_flag(sf)?,
        fp32_flag(of)?,
    );

    let tune = RopeTailTune::at(&tree.knobs, plan_target(tree, batch));
    let max_cores = tune.max_cores();
    let split_heads = heads > 1
        && (batch < max_cores
            || (!batch.is_multiple_of(max_cores) && heads.is_multiple_of(max_cores)));
    let (cores, r_own, h_own) = if split_heads {
        let c = pick_cores(heads, tune.core_work(), max_cores);
        (c, batch, heads.div_ceil(c))
    } else {
        let c = pick_cores(batch, tune.core_work(), max_cores);
        (c, batch.div_ceil(c), heads)
    };

    let base = [
        ("n_cores", cores),
        ("batch", batch),
        ("heads", heads),
        ("nope", nope),
        ("half", half),
        ("cos_rows", cos_rows),
        ("sin_rows", sin_rows),
        ("cos_off", m.cos_off),
        ("inv", usize::from(m.inv)),
        ("fp32_x", fx),
        ("fp32_c", fc),
        ("fp32_s", fs),
        ("fp32_out", fo),
        ("split_heads", usize::from(split_heads)),
    ];
    let consts = [
        ("dup_words", Const::Words(dup_words(half))),
        ("swap_words", Const::Words(swap_words(rope, rope, false))),
    ];

    let max_rt = r_own.min(tune.row_tile()).max(1);
    let mut ht = h_own.min(tune.head_tile()).max(1);
    let text = loop {
        let mut params = base.to_vec();
        params.push(("head_tile", ht));
        if let Some((text, _)) = KERNEL.largest_with(tree, &params, &consts, "row_tile", max_rt) {
            break text;
        }
        if ht == 1 {
            return None;
        }
        ht /= 2;
    };

    let out_len = batch * heads * (nope + rope);
    let kernel = AxKernel {
        name: "ax8860_rope_tail",
        text,
        sizes: vec![batch, heads, nope, half],
        work: out_len,
        reads: vec![xf, cf, sf],
        writes: vec![of],
    };
    Some(vec![Draft::new(kernel, [m.x_t, m.cos, m.sin], out_len)])
}

tessera_lower::rule!("ax8860_rope_tail", propose, lacks = LACKS);
