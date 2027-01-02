//! Rotary positions, alone or after an RMS norm.

use crate::rope_util::{RopeSpec, build_rope_draft, byte_bf16_words};
use std::f64::consts::TAU;
use tessera_ax8860_axk::{Axk, Const, LACKS, is_bf16, pick_cores};
use tessera_graph::{Pairs, Stage};
use tessera_kernels::rope::fused_norm;
use tessera_lower::form::{Load as Stored, plain};
use tessera_lower::{Draft, T, Tree, plan_target, sites};

static KERNEL: Axk = Axk::new(include_str!("rope.axk"));
/// The chip multiplies by each byte of a position.
const DIGIT: f64 = 256.0;
const DIGITS: usize = 3;
/// Fraction bits of turns with exact digit products.
const EXACT_BITS: i32 = 14;
/// Words are exact in fp32 without these bits.
const LOW_BITS: u32 = (1 << 9) - 1;

tessera_lower::knob_table! {
    kernel "ax8860_rope" as RopeTune;
    // Rows of one segment or loop pass per core.
    row_tile = 512, knob 1..=u32::MAX as u64;
    // Minimum rows to split across 4 cores.
    core_rows = 4, knob 1..=1024;
    // Maximum cores for one launch.
    max_cores = 4, knob 1..=4;
    // Minimum passes per core to use a segment loop.
    loop_blocks = 2, knob 2..=64;
}

/// Turns of each digit: exact parts, then rests.
fn turn_words(theta: f32, width: usize, turned: usize) -> Vec<i32> {
    let pairs = width / 2;
    let mut words = vec![0; 2 * DIGITS * pairs];
    for digit in 0..DIGITS {
        for pair in 0..pairs.min(turned) {
            let rate = 1.0 / theta.powf((2 * pair) as f32 / width as f32);
            let turns = f64::from(rate) / TAU * DIGIT.powi(digit as i32);
            let turns = turns - turns.round();
            let scale = f64::from(EXACT_BITS).exp2();
            let exact = (turns * scale).round() / scale;
            let rest = ((turns - exact) as f32).to_bits();
            let at = digit * pairs + pair;
            words[at] = (exact as f32).to_bits() as i32;
            words[DIGITS * pairs + at] = ((rest + LOW_BITS / 2) & !LOW_BITS) as i32;
        }
    }
    words
}

/// The norm before a rotation: its weight and epsilon.
type Norm = (Option<T>, f32);

/// The rotation of `x`, after `norm` if there is one.
fn draft(tree: &Tree, at: T, site: &sites::Stage, x: T, norm: Option<Norm>) -> Option<Draft> {
    let Stage::Rope {
        theta,
        pairs: Pairs::Halves,
        turned,
    } = site.stage
    else {
        return None;
    };
    let ((position, batch), width) = (site.operand?, site.width);
    let heads = site.len.checked_div(batch * width)?;
    let ids = tree.node(position).form;
    if ids.name() != "u32" || !width.is_multiple_of(2) || heads * batch * width != site.len {
        return None;
    }
    let turned = turned.map_or(width / 2, |t| t as usize);
    let mut consts = vec![
        ("turn_words", Const::Words(turn_words(theta, width, turned))),
        ("byte_bf16", Const::Words(byte_bf16_words())),
    ];
    let (x_form, form) = (tree.node(x).form, tree.node(at).form);
    let mut from = vec![x, position];
    let mut reads: Vec<&'static dyn Stored> = vec![x_form, ids];
    let mut fp32_weight = 0;
    if let Some((weight, epsilon)) = norm {
        consts.push(("mean", Const::Value(1.0 / width as f32)));
        consts.push(("epsilon", Const::Value(epsilon)));
        if let Some(weight) = weight {
            let w_form = plain(tree.node(weight).form);
            fp32_weight = usize::from(!is_bf16(w_form)?);
            from.push(weight);
            reads.push(w_form);
        }
    }
    let tune = RopeTune::at(&tree.knobs, plan_target(tree, batch));
    let cores = pick_cores(batch, tune.core_rows(), tune.max_cores());
    let base = [
        ("n_cores", cores),
        ("batch", batch),
        ("heads", heads),
        ("width", width),
        ("fp32_rows", usize::from(!is_bf16(x_form)?)),
        ("fp32_results", usize::from(!is_bf16(form)?)),
        ("norm", usize::from(norm.is_some())),
        ("weighted", from.len() - 2),
        ("fp32_weight", fp32_weight),
    ];
    let name = if norm.is_some() {
        "ax8860_norm_rope"
    } else {
        "ax8860_rope"
    };
    build_rope_draft(
        &KERNEL,
        tree,
        RopeSpec {
            name,
            base: &base,
            consts: &consts,
            tile_param: "rows",
            shape: [batch, heads, width],
            loop_cfg: [cores, batch, tune.row_tile(), tune.loop_blocks()],
            reads,
            out_form: form,
            from,
        },
    )
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if tree.lanes != 16 {
        return None;
    }
    let site: sites::Stage = tree.site(at)?;
    let mut drafts = vec![draft(tree, at, &site, site.x, None)?];
    if let Some((x, weight, epsilon)) = fused_norm(tree, site.x, site.width) {
        let fused = draft(tree, at, &site, x, Some((weight, epsilon)));
        drafts.extend(fused.map(|d| d.choice(1)));
    }
    Some(drafts)
}

tessera_lower::rule!("ax8860_rope", propose, lacks = LACKS);
