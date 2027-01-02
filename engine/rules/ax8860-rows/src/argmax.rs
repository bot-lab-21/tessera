//! The positions of the largest values in each row.

use tessera_ax8860_axk::{AxKernel, Axk, LACKS, is_bf16};
use tessera_lower::form::F32_FORM;
use tessera_lower::sites::Top;
use tessera_lower::{Draft, T, Tree, plan_target};

static KERNEL: Axk = Axk::new(include_str!("argmax.axk"));
/// Bytes that a unit reads in one cycle.
const BEAT_BYTES: usize = 32;
/// TENG units of a core.
const UNITS: usize = 4;
/// Values of the smallest chunk.
const CHUNK_MIN: usize = 16;
/// Largest index representable with exact fp32 packing.
const MAX_WHOLE: usize = (1 << 23) - (1 << 16);

tessera_lower::knob_table! {
    kernel "ax8860_argmax" as ArgmaxTune;
    // A row has chunks of 16 << folds values.
    folds = 6, knob 0..=18;
    // Rows in OCM at one time for k > 1.
    ahead = 3, knob 1..=1024;
    // Streaming tile budget in bytes for k == 1.
    tile_bytes = 262_144, knob 16_384..=4_194_304;
    // Streaming double-buffer depth in OCM for k == 1.
    bufs = 2, knob 1..=4;
    // Cycles of the short jobs for one row.
    row_cycles = 4000, knob 0..=1_048_576;
    // Cycles that pay for the launch of 4 cores.
    core_cycles = 16_000, knob 0..=u32::MAX as u64;
    // Minimum row bytes for 4-core split when k == 1.
    coop_bytes = 1_048_576, knob 0..=u32::MAX as u64;
    // Maximum cores for one launch.
    max_cores = 4, knob 1..=4;
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if tree.lanes != 16 {
        return None;
    }
    let site: Top = tree.site(at)?;
    let (rows, width, k) = (site.rows, site.width, site.k);
    if rows == 0
        || width == 0
        || k == 0
        || site.whole > MAX_WHOLE
        || site.first.saturating_add(width) > site.whole
    {
        return None;
    }
    let (form, out) = (tree.node(site.x).form, tree.node(at).form);
    let narrow = is_bf16(form)?;
    let tune = ArgmaxTune::at(&tree.knobs, plan_target(tree, rows));
    // Wide rows have 16 chunks or more.
    let folds = if width >= CHUNK_MIN {
        let most_folds = (width / CHUNK_MIN).div_ceil(CHUNK_MIN).ilog2() as usize;
        tune.folds().min(most_folds)
    } else {
        0
    };
    let chunk = CHUNK_MIN << folds;
    let row_bytes = form.bytes(width);
    let can_coop = k == 1
        && tune.max_cores() >= 4
        && rows < 4
        && width >= 4 * chunk
        && rows.saturating_mul(row_bytes) >= tune.coop_bytes();
    let row_beats = if k == 1 {
        row_bytes.div_ceil(BEAT_BYTES)
    } else {
        2 * k * row_bytes.div_ceil(BEAT_BYTES)
    };
    let cycles = rows * (k * tune.row_cycles() + row_beats / UNITS);
    let (cores, coop) = if can_coop {
        (4, 1)
    } else if tune.max_cores() >= 4 && rows >= 4 && cycles >= tune.core_cycles() {
        (4, 0)
    } else {
        (1, 0)
    };
    let base = [
        ("n_cores", cores),
        ("coop", coop),
        ("rows", rows),
        ("width", width),
        ("k", k),
        ("first_id", site.first),
        ("whole_width", site.whole),
        ("fp32_rows", usize::from(!narrow)),
        ("folds", folds),
    ];
    let most = if coop == 1 {
        rows
    } else {
        rows.div_ceil(cores)
    };
    let text = if k == 1 && width >= CHUNK_MIN {
        let chunk_bytes = form.bytes(chunk).max(1);
        let mut tile_c = (tune.tile_bytes() / chunk_bytes)
            .clamp(8, 1024)
            .next_multiple_of(8);
        let mut bufs = tune.bufs();
        loop {
            let params = [
                &base[..],
                &[("ahead", 1), ("tile_c", tile_c), ("bufs", bufs)],
            ]
            .concat();
            if let Some((text, _)) = KERNEL.largest(tree, &params, "tile", most) {
                break text;
            }
            if bufs > 1 {
                bufs -= 1;
            } else if tile_c > 8 {
                tile_c = (tile_c / 2).next_multiple_of(8);
            } else {
                return None;
            }
        }
    } else {
        // Fewer rows in OCM let a wider row fit.
        (1..=tune.ahead().min(most))
            .rev()
            .find_map(|ahead| {
                let params = [&base[..], &[("ahead", ahead), ("tile_c", 8), ("bufs", 1)]].concat();
                KERNEL.largest(tree, &params, "tile", most)
            })?
            .0
    };
    let out_len = rows * k;
    let scratch = if coop == 1 { rows * 2 * 32 } else { 0 };
    let mut writes = vec![out];
    if scratch > 0 {
        writes.push(F32_FORM);
    }
    let kernel = AxKernel {
        name: "ax8860_argmax",
        text,
        sizes: vec![rows, width, k, row_bytes],
        work: rows * width * k,
        reads: vec![form],
        writes,
    };
    let draft = Draft::new(kernel, [site.x], out_len);
    Some(vec![if scratch > 0 {
        draft.scratch(scratch)
    } else {
        draft
    }])
}

tessera_lower::rule!("ax8860_argmax", propose, lacks = LACKS);
