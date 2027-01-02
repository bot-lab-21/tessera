//! Causal depthwise Conv1D lowering rule for the NPU.

use crate::{
    BEAT_BYTES, MAX_SLOTS, SCAN_LOOP_AXK, Stream, WIDTH_STEP, fit_row_tile, scan_loop_consts,
    shrink_fit, step_table, stream_draft,
};
use tessera_ax8860_axk::{Axk, Const, IDS_AXK, INT_MATH_AXK, LACKS, fp32_flag, pick_cores};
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
        ("scan_loop.axk", SCAN_LOOP_AXK),
        ("conv_multi.axk", include_str!("conv_multi.axk")),
    ],
);

tessera_lower::knob_table! {
    kernel "ax8860_conv" as ConvTune;
    tile_c = 4096, knob 16..=4096;
    row_tile = 64, knob 1..=1024;
    row_groups = 8, knob 1..=128;
    teng_units = 4, knob 1..=4;
    teng_work = 4096, knob 16..=65536;
    core_groups = 4, knob 1..=1024;
    core_work = 1, knob 1..=1048576;
    dist_batch_max = 16, knob 1..=u32::MAX as u64;
    max_cores = 4, knob 1..=4;
    unroll_fallback = 1, knob 0..=1;
}

struct ConvRagged {
    seqs: usize,
    batch: usize,
    dynamic: bool,
    beat_ok: bool,
    dist_one: bool,
    c_own: usize,
    unroll_fallback: bool,
    slot_stride: usize,
    strides: [usize; 7],
    tile_c: usize,
    row_tile: usize,
    row_groups: usize,
}

fn ragged_consts(
    cfg: &ConvRagged,
    chunk_t: usize,
    gen_loop: bool,
    dist_one: bool,
) -> Option<Vec<(&'static str, Const)>> {
    let mut consts = scan_loop_consts(
        cfg.seqs,
        cfg.slot_stride,
        cfg.batch,
        cfg.strides[2],
        true,
        gen_loop,
    )?;
    let fast_steps = if cfg.batch > 1 && !cfg.dynamic {
        step_table(1, cfg.batch, chunk_t, cfg.strides)?
    } else {
        vec![0; 16]
    };
    let gen_steps = if cfg.batch > 1 && (gen_loop || dist_one) {
        step_table(1, cfg.batch, 1, cfg.strides)?
    } else {
        vec![0; 16]
    };
    consts.push(("fast_steps", Const::Words(fast_steps)));
    consts.push(("gen_steps", Const::Words(gen_steps)));
    Some(consts)
}

fn compile_ragged_mode(
    tree: &Tree,
    params: &[(&'static str, usize)],
    cfg: &ConvRagged,
    gen_loop: bool,
) -> Option<(&'static str, usize)> {
    shrink_fit(cfg.tile_c, 1, |c, _| {
        let dist = cfg.dist_one && c >= cfg.c_own;
        let mut p = params.to_vec();
        p.extend([
            ("tile_c", c),
            ("dist_one", usize::from(dist)),
            ("loop_gen", usize::from(gen_loop)),
        ]);
        if !gen_loop {
            if cfg.dynamic {
                p.push(("row_tile", 1));
                let consts = ragged_consts(cfg, 1, false, dist)?;
                let (text, _) =
                    ROWS.largest_with(tree, &p, &consts, "row_groups", cfg.row_groups)?;
                return Some((text, 1));
            }
            return fit_row_tile(cfg.row_tile, cfg.batch, |rt| {
                let mut pr = p.clone();
                pr.push(("row_tile", rt));
                let consts = ragged_consts(cfg, rt, false, dist)?;
                let (text, _) =
                    ROWS.largest_with(tree, &pr, &consts, "row_groups", cfg.row_groups)?;
                Some((text, cfg.batch.div_ceil(rt)))
            });
        }
        p.push(("row_groups", 1));
        fit_row_tile(cfg.row_tile, cfg.batch, |rt| {
            let consts = ragged_consts(cfg, rt, true, dist)?;
            let (text, got) = ROWS.largest_with(tree, &p, &consts, "row_tile", rt)?;
            (got == rt).then_some((text, cfg.batch.div_ceil(rt)))
        })
    })
}

fn compile_ragged(
    tree: &Tree,
    params: &[(&'static str, usize)],
    cfg: &ConvRagged,
) -> Option<(&'static str, usize)> {
    if cfg.batch > 1
        && cfg.beat_ok
        && cfg.unroll_fallback
        && let Some(hit) = compile_ragged_mode(tree, params, cfg, false)
    {
        return Some(hit);
    }
    compile_ragged_mode(tree, params, cfg, true)
}

fn compile_whole(
    tree: &Tree,
    params: &[(&'static str, usize)],
    tile_c: usize,
    row_tile: usize,
) -> Option<&'static str> {
    shrink_fit(tile_c, 1, |c, _| {
        let mut p = params.to_vec();
        p.push(("tile_c", c));
        WHOLE
            .largest_with(tree, &p, &[], "row_tile", row_tile)
            .map(|(text, _)| text)
    })
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if tree.lanes != 16 {
        return None;
    }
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
    let tune = ConvTune::at(&tree.knobs, plan_target(tree, batch));
    let groups = width.div_ceil(WIDTH_STEP);
    let work_elems = batch.saturating_mul(width).saturating_mul(taps);
    let work_cores = work_elems
        .div_ceil(tune.core_work())
        .clamp(1, tune.max_cores());
    let cores = pick_cores(groups, tune.core_groups(), work_cores);
    let keeping = state_idx.map(|_| tree.keeping());
    let copy_state = usize::from(keeping == Some(Keeping::Peeks));
    let tile_c = tune.tile_c().min(width.next_multiple_of(WIDTH_STEP));
    let row_tile = tune.row_tile().min(batch);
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
    let (text, commit_text, passes) = if ragged {
        let hist = (taps - 1).checked_mul(dilation)?;
        let elem = |f: usize| if f == 1 { 4 } else { 2 };
        let w_stride = if dynamic {
            width.checked_mul(taps)?.checked_mul(elem(fw))?
        } else {
            0
        };
        let beat_ok = (width * if fx * fo == 1 { 4 } else { 2 }).is_multiple_of(BEAT_BYTES);
        let c_own = groups.div_ceil(cores) * WIDTH_STEP;
        let dist_one =
            !dynamic && seqs >= 2 && batch >= 2 && batch <= seqs && batch <= tune.dist_batch_max();
        let tu = batch
            .saturating_mul(c_own.min(tile_c))
            .div_ceil(tune.teng_work())
            .clamp(1, tune.teng_units());
        let rcfg = ConvRagged {
            seqs,
            batch,
            dynamic,
            beat_ok,
            dist_one,
            c_own,
            unroll_fallback: tune.unroll_fallback() != 0,
            slot_stride: width.checked_mul(hist)?.checked_mul(4)?,
            strides: [
                width.checked_mul(elem(fx))?,
                w_stride,
                width.checked_mul(elem(fo))?,
                0,
                0,
                0,
                4,
            ],
            tile_c,
            row_tile,
            row_groups: tune.row_groups().min(batch.div_ceil(8)),
        };
        let kept = [&base[..], &[("copy_state", copy_state), ("teng_units", tu)]].concat();
        let (text, passes) = compile_ragged(tree, &kept, &rcfg)?;
        let commit_text = if keeping == Some(Keeping::Peeks) {
            let commit = [&base[..], &[("copy_state", 0), ("teng_units", tu)]].concat();
            Some(compile_ragged(tree, &commit, &rcfg)?.0)
        } else {
            None
        };
        (text, commit_text, passes)
    } else {
        (compile_whole(tree, &base, tile_c, row_tile)?, None, 1)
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
            passes,
            inputs: vec![x, w],
            state: state_idx.zip(extra),
            out: node.form,
            out_len: total,
        },
    ))
}

tessera_lower::rule!("ax8860_conv", propose, lacks = LACKS);
