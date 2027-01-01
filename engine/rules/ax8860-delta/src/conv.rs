//! Causal depthwise Conv1D lowering rule for AX8860P.

use crate::{BEAT_BYTES, MAX_SLOTS, Stream, WIDTH_STEP, shrink_fit, stream_draft};
use tessera_ax8860_axk::{Axk, IDS_AXK, INT_MATH_AXK, LACKS, fp32_flag, pick_cores};
use tessera_graph::Op;
use tessera_lower::{Draft, Keeping, T, Term, Tree, plan_target};

const TAPS_AXK: &str = include_str!("conv_taps.axk");
static WHOLE: Axk = Axk::including(include_str!("conv.axk"), &[("conv_taps.axk", TAPS_AXK)]);
static ROWS: Axk = Axk::including(
    include_str!("conv_rows.axk"),
    &[
        ("ids.axk", IDS_AXK),
        ("int_math.axk", INT_MATH_AXK),
        ("conv_taps.axk", TAPS_AXK),
    ],
);

tessera_lower::knob_table! {
    kernel "ax8860_conv" as ConvTune;
    tile_c = 2048, knob 16..=4096;
    row_tile = 256, knob 1..=1024;
    row_groups = 8, knob 1..=128;
    core_groups = 4, knob 1..=1024;
    max_cores = 4, knob 1..=4;
}

/// One of the two kernels and its knobs.
struct Build {
    kernel: &'static Axk,
    tile_c: usize,
    rows_knob: &'static str,
    rows: usize,
}

fn compile_conv(
    tree: &Tree,
    params: &[(&'static str, usize)],
    build: &Build,
) -> Option<&'static str> {
    shrink_fit(build.tile_c, 1, |c, _| {
        let mut p = params.to_vec();
        p.push(("tile_c", c));
        build
            .kernel
            .largest(tree, &p, build.rows_knob, build.rows)
            .map(|(text, _)| text)
    })
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let Term::Op(Op::Conv(cfg)) = node.term else {
        return None;
    };
    if cfg.tree {
        return None;
    }
    let dilation = cfg.dilation as usize;
    let (&x, &w) = (node.args.first()?, node.args.get(1)?);
    let (xn, wn) = (tree.node(x), tree.node(w));
    let taps = *wn.shape.last()?;
    if taps < 2 || dilation == 0 {
        return None;
    }
    let dynamic = wn.shape.len() > 2;
    let (ragged, seqs, batch, width, state_idx, extra) = match cfg.state {
        Some(idx) => {
            let &[rows, c] = &xn.shape[..] else {
                return None;
            };
            let [slots, pos] = [*node.args.get(2)?, *node.args.get(3)?];
            if tree.node(slots).form.name() != "u32" || tree.node(pos).form.name() != "u32" {
                return None;
            }
            let seqs = *tree.fixed_kept(idx)?.first()?;
            let hist = (taps - 1).checked_mul(dilation)?;
            if rows >= MAX_SLOTS || seqs.checked_mul(hist)? >= MAX_SLOTS {
                return None;
            }
            (true, seqs, rows, c, Some(idx), Some([slots, pos]))
        }
        None => {
            let &[s, ctx, c] = &xn.shape[..] else {
                return None;
            };
            (false, s, ctx, c, None, None)
        }
    };
    if width == 0 || seqs == 0 || batch == 0 {
        return None;
    }
    let (fx, fw, fo) = (
        fp32_flag(xn.form)?,
        fp32_flag(wn.form)?,
        fp32_flag(node.form)?,
    );
    let row_bytes = width * if fx * fo == 1 { 4 } else { 2 };
    if ragged && !row_bytes.is_multiple_of(BEAT_BYTES) {
        return None;
    }
    let tune = ConvTune::at(&tree.knobs, plan_target(tree, batch));
    let groups = width.div_ceil(WIDTH_STEP);
    let cores = pick_cores(groups, tune.core_groups(), tune.max_cores());
    let keeping = state_idx.map(|_| tree.keeping());
    let copy_state = usize::from(keeping == Some(Keeping::Peeks));
    let tile_c = tune.tile_c().min(width.next_multiple_of(WIDTH_STEP));
    let build = if ragged {
        Build {
            kernel: &ROWS,
            tile_c,
            rows_knob: "row_groups",
            rows: tune.row_groups().min(batch.div_ceil(8)),
        }
    } else {
        Build {
            kernel: &WHOLE,
            tile_c,
            rows_knob: "row_tile",
            rows: tune.row_tile().min(batch),
        }
    };
    let base = [
        ("n_cores", cores),
        ("slots", seqs),
        ("batch", batch),
        ("width", width),
        ("taps", taps),
        ("dilation", dilation),
        ("dynamic", usize::from(dynamic)),
        ("fp32_x", fx),
        ("fp32_w", fw),
        ("fp32_out", fo),
    ];
    let kept = [&base[..], &[("copy_state", copy_state)]].concat();
    let text = compile_conv(tree, if ragged { &kept } else { &base }, &build)?;
    let commit_text = if keeping == Some(Keeping::Peeks) {
        let commit = [&base[..], &[("copy_state", 0)]].concat();
        Some(compile_conv(tree, &commit, &build)?)
    } else {
        None
    };

    let total = if ragged { batch } else { seqs * batch } * width;
    Some(stream_draft(
        tree,
        Stream {
            name: "ax8860_conv",
            text,
            commit_text,
            keeping,
            sizes: vec![seqs, batch, width, taps, dilation],
            work: total * taps * 2,
            passes: 1,
            inputs: vec![x, w],
            state: state_idx.zip(extra),
            out: node.form,
            out_len: total,
        },
    ))
}

tessera_lower::rule!("ax8860_conv", propose, lacks = LACKS);
