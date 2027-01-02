//! Products with an optional norm, scale and bias.

use crate::FILES;
use crate::layout::{STEP, largest, push_choice};
use tessera_ax8860_axk::{Axk, Const, LACKS, fp32_flag, pick_cores};
use tessera_composites::hyper::{ScaleBias, scale_bias};
use tessera_graph::{Op, Stage};
use tessera_lower::{Draft, T, Term, Tree, plan_target};

static KERNEL: Axk = Axk::including(include_str!("project.axk"), FILES);
static CONV: Axk = Axk::including(include_str!("project_conv.axk"), FILES);
/// Hardware output channels of one conv.bf16 unit.
const CONV_MAX_K: usize = 128;

tessera_lower::knob_table! {
    kernel "npu_hc_project" as ProjectTune;
    // Most columns. The program grows with the columns.
    max_k = 32_768, knob 1..=1_048_576;
    // Most rows and columns with bf16 weights on TENG.
    bf16_m = 12, knob 0..=65_536;
    bf16_k = 256, knob 0..=1_048_576;
    // Elements of one TENG product.
    tile_n = 1280, knob 16..=65_536;
    // Product tiles grouped into one wide TENG load.
    load_subs = 4, knob 1..=8;
    // Inputs per conv.bf16 tile.
    conv_tile_n = 384, knob 16..=4096;
    // Conv sub-tiles grouped into one wide load.
    conv_subs = 4, knob 1..=16;
    // Rows of one conv.bf16 segment.
    conv_tile_m = 128, knob 1..=256;
    // CONV units in flight.
    conv_slots = 4, knob 1..=4;
    // Maximum rows for block-diagonal packed conv.
    pack_max_m = 16, knob 0..=128;
    // RMS fold count per packed chunk.
    pack_sq_subs = 8, knob 1..=16;
    // Rows of one TENG segment.
    tile_m = 8, knob 1..=1024;
    // Loaded chunks in OCM.
    ahead = 4, knob 1..=64;
    // Widest row that a sum job reads.
    sum_n = 160, knob 16..=65_536;
    // Maximum cores for one launch.
    max_cores = 4, knob 1..=4;
}

/// Largest 16-aligned divisor of `total` at most `limit`.
fn best_sq_w(total: usize, limit: usize) -> usize {
    let mut w = limit.min(total) / STEP * STEP;
    while w >= STEP {
        if total.is_multiple_of(w) {
            return w;
        }
        w -= STEP;
    }
    STEP
}

/// Picks an aligned tile avoiding tail chunks when possible.
fn pick_tile(n: usize, subs: usize, max_tile: usize, min_tile: usize, align: usize) -> usize {
    let cap = max_tile.min(n);
    if cap < align || !n.is_multiple_of(align) {
        let base = cap / align * align;
        return if base >= min_tile {
            base
        } else {
            cap.next_multiple_of(STEP)
        };
    }
    let top = cap / align * align;
    let low = min_tile.min(top).max(align);
    let mut t = top;
    while t >= low {
        if n.is_multiple_of(t * subs) {
            return t;
        }
        t -= align;
    }
    let mut t = top;
    while t >= low {
        if n.is_multiple_of(t) {
            return t;
        }
        t -= align;
    }
    top
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if tree.lanes != 16 {
        return None;
    }
    let scaled = scale_bias(tree, at);
    let product = scaled.map_or(at, |m| tree.strip_reshapes(m.mixes));
    let &[x, w] = &tree.node(product).args[..] else {
        return None;
    };
    if tree.node(product).term != Term::Op(Op::Matmul) {
        return None;
    }
    if product != at && tree.root(product) {
        return None;
    }
    let [k, n] = tree.node(w).shape[..] else {
        return None;
    };
    let out_len = tree.elements(at);
    if k == 0 || n == 0 || out_len == 0 || tree.node(at).shape.last() != Some(&k) {
        return None;
    }
    let rows = out_len / k;
    let tune = ProjectTune::at(&tree.knobs, plan_target(tree, rows));
    let inner = tree.strip_reshapes(x);
    let (x, rms) = match tree.node(inner).term {
        Term::Stage(Stage::Rms { eps })
            if !tree.root(inner) && tree.node(inner).shape.last() == Some(&n) =>
        {
            (tree.strip_reshapes(tree.node(inner).args[0]), Some(eps))
        }
        _ => (inner, None),
    };
    if tree.elements(x) != rows * n {
        return None;
    }
    let flag = |t: T| fp32_flag(tree.node(t).form);
    let (fx, fw, fo) = (flag(x)?, flag(w)?, flag(at)?);
    let short = fw == 0;
    let can_conv = fx == 0 && fw == 0 && n.is_multiple_of(STEP) && k <= CONV_MAX_K;
    let can_teng = k <= tune.max_k() && (!short || (rows <= tune.bf16_m() && k <= tune.bf16_k()));
    if !can_conv && !can_teng {
        return None;
    }
    let mut base_params = vec![
        ("rows", rows),
        ("k", k),
        ("n", n),
        ("rms", usize::from(rms.is_some())),
        ("fp32_out", fo),
        ("sum_n", tune.sum_n()),
    ];
    let mut reads = vec![x, w];
    if let Some(ScaleBias {
        scale, base, span, ..
    }) = scaled
    {
        reads.extend([scale, base]);
        base_params.extend([
            ("span", span),
            ("scales", tree.elements(scale)),
            ("fp32_s", flag(scale)?),
            ("fp32_b", flag(base)?),
        ]);
    }
    let consts = match rms {
        Some(eps) => vec![
            ("inv_width", Const::Value(1.0 / n as f32)),
            ("eps", Const::Value(eps)),
        ],
        None => Vec::new(),
    };
    let strides = [tree.node(x).form.bytes(n), tree.node(at).form.bytes(k)];
    let mut drafts = Vec::new();
    let mut push = |text: &'static str, passes: usize| {
        let sizes = vec![rows, k, n, reads.len(), usize::from(rms.is_some())];
        push_choice(
            &mut drafts,
            tree,
            at,
            &reads,
            ("npu_hc_project", text, passes),
            (sizes, rows * k * n, out_len),
        );
    };

    if can_conv {
        let max_c = tune.max_cores().clamp(1, 4);
        let c_tile = pick_tile(
            n,
            tune.conv_subs().clamp(1, 4),
            tune.conv_tile_n(),
            128,
            STEP,
        );
        let k_cores = pick_cores(k, 1, max_c);
        // Packed block-diagonal conv for small row counts.
        let own_max = k.div_ceil(k_cores);
        let stride_g = own_max.next_multiple_of(8);
        let max_group = (CONV_MAX_K / stride_g).min(16).min(n / c_tile);
        if rows <= tune.pack_max_m() && max_group >= 2 {
            let chunk_n = max_group * c_tile;
            let sq_w = best_sq_w(chunk_n, (chunk_n / tune.pack_sq_subs().max(1)).max(STEP));
            let all = [
                &base_params[..],
                &[
                    ("n_cores", k_cores),
                    ("by_rows", 0),
                    ("tile_n", c_tile),
                    ("conv_subs", 1),
                    ("pack_group", max_group),
                    ("stride_g", stride_g),
                    ("slots", tune.conv_slots().clamp(1, 4)),
                    ("sq_w", sq_w),
                ],
            ]
            .concat();
            if let Some((text, passes)) = largest(
                &CONV,
                tree,
                (&all, &consts),
                [rows, 1],
                tune.pack_max_m().min(rows),
                &strides,
            ) {
                push(text, passes);
            }
        }
        // Wide-load pipelined conv for multi-row prefill.
        let try_wide = |by_rows: bool, cores: usize| -> Option<(&'static str, usize)> {
            let mut slots = tune.conv_slots().clamp(1, 4);
            while slots >= 1 {
                let mut tile = c_tile;
                let split = if by_rows { [rows, cores] } else { [rows, 1] };
                loop {
                    let subs = tune.conv_subs().min((n / tile).max(1)).clamp(1, 16);
                    let sq_w = best_sq_w(tile, (tile / 2).max(STEP));
                    let all = [
                        &base_params[..],
                        &[
                            ("n_cores", cores),
                            ("by_rows", usize::from(by_rows)),
                            ("tile_n", tile),
                            ("conv_subs", subs),
                            ("pack_group", 1),
                            ("stride_g", 8),
                            ("slots", slots),
                            ("sq_w", sq_w),
                        ],
                    ]
                    .concat();
                    if let Some(built) = largest(
                        &CONV,
                        tree,
                        (&all, &consts),
                        split,
                        tune.conv_tile_m(),
                        &strides,
                    ) {
                        return Some(built);
                    }
                    if tile == STEP {
                        break;
                    }
                    tile = (tile / 2).next_multiple_of(STEP);
                }
                if slots == 1 {
                    break;
                }
                slots /= 2;
            }
            None
        };
        if rows >= 4 && max_c >= 4 {
            if let Some((text, passes)) = try_wide(true, 4) {
                push(text, passes);
            }
        } else if let Some((text, passes)) = try_wide(false, k_cores) {
            push(text, passes);
        }
    }

    if can_teng {
        let mut params = base_params;
        params.extend([
            ("n_cores", pick_cores(k, 1, tune.max_cores())),
            ("fp32_x", fx),
            ("fp32_w", fw),
        ]);
        let t64 = pick_tile(n, tune.load_subs(), tune.tile_n(), 256, 64);
        let t16 = pick_tile(n, tune.load_subs(), tune.tile_n(), 256, STEP);
        let mut tiles = vec![t64];
        if t16 != t64 {
            tiles.push(t16);
        }
        let fallback = (n / 2).min(tune.tile_n()) / 64 * 64;
        if !n.is_multiple_of(t64) && fallback >= 256 && !tiles.contains(&fallback) {
            tiles.push(fallback);
        }
        let mut built_tiles = Vec::new();
        for mut tile in tiles {
            loop {
                if built_tiles.contains(&tile) {
                    break;
                }
                let subs = tune.load_subs().min((n / tile / 2).max(1)).clamp(1, 8);
                let chunks = n.div_ceil(tile * subs);
                let ahead = tune.ahead().min(chunks.max(1));
                let all = [
                    &params[..],
                    &[("tile_n", tile), ("load_subs", subs), ("ahead", ahead)],
                ]
                .concat();
                let most = tune.tile_m();
                if let Some((text, passes)) =
                    largest(&KERNEL, tree, (&all, &consts), [rows, 1], most, &strides)
                {
                    built_tiles.push(tile);
                    push(text, passes);
                    break;
                }
                if tile == STEP {
                    break;
                }
                tile = (tile / 2).next_multiple_of(STEP);
            }
        }
    }

    (!drafts.is_empty()).then_some(drafts)
}

tessera_lower::rule!("npu_hc_project", propose, lacks = LACKS);
