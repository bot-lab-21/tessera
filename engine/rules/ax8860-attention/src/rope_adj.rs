//! Adjacent-pair RoPE (`Pairs::Adjacent`) lowering rule for the NPU.

use crate::rope_util::{
    ROPE_COMMON_AXK, RopeSpec, build_rope_draft, byte_bf16_words, swap_words, turn_words,
};
use tessera_ax8860_axk::{Axk, Const, INT_MATH_AXK, LACKS, fp32_flag, pick_cores};
use tessera_graph::{Pairs, Stage};
use tessera_lower::{Draft, T, Tree, plan_target, sites};

static KERNEL: Axk = Axk::including(
    include_str!("rope_adj.axk"),
    &[
        ("int_math.axk", INT_MATH_AXK),
        ("rope_common.axk", ROPE_COMMON_AXK),
    ],
);
const WIDTH_STEP: usize = 16;

tessera_lower::knob_table! {
    kernel "ax8860_rope_adj" as RopeAdjTune;
    // Rows of one segment or loop pass per core.
    row_tile = 512, knob 1..=u32::MAX as u64;
    core_rows = 4, knob 1..=1024;
    max_cores = 4, knob 1..=4;
    // Minimum passes per core to use a segment loop.
    loop_blocks = 2, knob 2..=64;
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if tree.lanes != 16 {
        return None;
    }
    let site: sites::Stage = tree.site(at)?;
    let Stage::Rope {
        theta,
        pairs: Pairs::Adjacent,
        turned,
    } = site.stage
    else {
        return None;
    };
    let ((pos, batch), width) = (site.operand?, site.width);
    if tree.node(pos).form.name() != "u32"
        || batch == 0
        || width == 0
        || width > 128
        || !width.is_multiple_of(WIDTH_STEP)
        || !theta.is_finite()
        || theta <= 0.0
    {
        return None;
    }
    let denom = batch.checked_mul(width)?;
    if !site.len.is_multiple_of(denom) {
        return None;
    }
    let shape = &tree.node(site.x).shape;
    let mut prefix = 1usize;
    let mut batch_aligned = false;
    for &d in &shape[..shape.len().saturating_sub(1)] {
        prefix = prefix.checked_mul(d)?;
        if prefix == batch {
            batch_aligned = true;
            break;
        }
    }
    if !batch_aligned {
        return None;
    }
    let heads = site.len / denom;
    if heads == 0 {
        return None;
    }
    let (xf, of) = (tree.node(site.x).form, tree.node(at).form);
    let (fx, fo) = (fp32_flag(xf)?, fp32_flag(of)?);
    let tune = RopeAdjTune::at(&tree.knobs, plan_target(tree, batch));
    let cores = pick_cores(batch, tune.core_rows(), tune.max_cores());
    let turned = turned.map_or(width / 2, |t| t as usize);
    let base = [
        ("n_cores", cores),
        ("batch", batch),
        ("heads", heads),
        ("width", width),
        ("fp32_rows", fx),
        ("fp32_results", fo),
    ];
    let consts = [
        (
            "turn_words",
            Const::Words(turn_words(width, width, turned, theta, false)),
        ),
        ("swap_words", Const::Words(swap_words(width, width, false))),
        ("byte_bf16", Const::Words(byte_bf16_words())),
    ];
    let draft = build_rope_draft(
        &KERNEL,
        tree,
        RopeSpec {
            name: "ax8860_rope_adj",
            base: &base,
            consts: &consts,
            tile_param: "row_tile",
            shape: [batch, heads, width],
            loop_cfg: [cores, batch, tune.row_tile(), tune.loop_blocks()],
            reads: vec![xf, tree.node(pos).form],
            out_form: of,
            from: vec![site.x, pos],
        },
    )?;
    Some(vec![draft])
}

tessera_lower::rule!("ax8860_rope_adj", propose, lacks = LACKS);
