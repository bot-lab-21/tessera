//! The position of the largest value in each row.

use tessera_ax8860_axk::{AxKernel, Axk, LACKS, is_bf16};
use tessera_lower::sites::Top;
use tessera_lower::{Draft, Load, Ops, T, Tree, plan_target};

static KERNEL: Axk = Axk::new(include_str!("argmax.axk"));
/// Bytes that a unit reads in one cycle.
const BEAT_BYTES: usize = 32;
/// TENG units of a core.
const UNITS: usize = 4;
/// Values of the smallest chunk.
const CHUNK_MIN: usize = 16;

tessera_lower::knob_table! {
    kernel "ax8860_argmax" as ArgmaxTune;
    // A row has chunks of 16 << folds values.
    folds = 6, knob 0..=18;
    // Rows in OCM at one time.
    ahead = 3, knob 1..=1024;
    // Cycles of the short jobs for one row.
    row_cycles = 4000, knob 0..=1_048_576;
    // Cycles that pay for the launch of 4 cores.
    core_cycles = 16_000, knob 0..=u32::MAX as u64;
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site: Top = tree.site(at)?;
    let (rows, width) = (site.rows, site.width);
    // Parts of a row need a second launch.
    if site.k != 1 || site.first != 0 || site.whole != width || width < CHUNK_MIN {
        return None;
    }
    let (form, out) = (tree.node(site.x).form, tree.node(at).form);
    let narrow = is_bf16(form)?;
    let tune = ArgmaxTune::at(&tree.knobs, plan_target(tree, rows));
    // Wide rows have 16 chunks or more.
    let most_folds = (width / CHUNK_MIN).div_ceil(CHUNK_MIN).ilog2() as usize;
    let folds = tune.folds().min(most_folds);
    // Two passes read the row.
    let row_beats = 2 * form.bytes(width).div_ceil(BEAT_BYTES);
    let cycles = rows * (tune.row_cycles() + row_beats / UNITS);
    let cores = match rows >= 4 && cycles >= tune.core_cycles() {
        true => 4,
        false => 1,
    };
    let params = [
        ("n_cores", cores),
        ("rows", rows),
        ("width", width),
        ("fp32_rows", usize::from(!narrow)),
        ("folds", folds),
    ];
    let most = rows.div_ceil(cores);
    // Fewer rows in OCM let a wider row fit.
    let (text, _) = (1..=tune.ahead().min(most)).rev().find_map(|ahead| {
        let params = [&params[..], &[("ahead", ahead)]].concat();
        KERNEL.largest(tree, &params, "tile", most)
    })?;
    let threads = cores * UNITS;
    let kernel = AxKernel {
        name: "ax8860_argmax",
        text,
        sizes: vec![rows, width, form.bytes(width)],
        work: rows * width,
        reads: vec![form],
        writes: vec![out],
        load: Load {
            reads: vec![form.bytes(rows * width) as f64],
            trip: Ops {
                float: (BEAT_BYTES / form.bytes(1)) as f64,
                loads: 1.0,
                width: BEAT_BYTES as f64,
                fresh: 1.0,
                ..Ops::default()
            },
            trips: (rows * row_beats).div_ceil(threads) as f64,
            group: 1,
            threads,
            written: out.bytes(rows) as f64,
            flight: BEAT_BYTES as f64,
            ..Load::default()
        },
    };
    Some(vec![Draft::new(kernel, [site.x], rows)])
}

tessera_lower::rule!("ax8860_argmax", propose, lacks = LACKS);
