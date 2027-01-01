//! Logits that a mask does not allow become -inf.

use tessera_ax8860_axk::{AxKernel, Axk, Const, LACKS, is_bf16};
use tessera_graph::Stage as Row;
use tessera_lower::sites::Stage;
use tessera_lower::{Draft, T, Tree, plan_target};

static KERNEL: Axk = Axk::new(include_str!("allow.axk"));
/// Bytes that a unit reads in one cycle.
const BEAT_BYTES: usize = 32;
/// TENG units of a core.
const UNITS: usize = 4;
/// Cores of the chip.
const CORES: usize = 4;
/// Columns of one group. A product has 128 results.
const GROUP: usize = 128;
/// The bf16 bits of -2^127 and 1.0.
const MASKED: u32 = 0xff00;
const UNIT: u32 = 0x3f80;
/// Jobs for each group: 8 lookups, a product, a sum.
const JOBS: usize = 10;

tessera_lower::knob_table! {
    kernel "ax8860_allow" as AllowTune;
    // Most groups of 128 columns in one segment.
    tile = u32::MAX as usize, knob 1..=u32::MAX as u64;
    // Cycles that pay for the launch of 4 cores.
    core_cycles = 16_000, knob 0..=u32::MAX as u64;
}

/// Pairs of bf16 values as words.
fn words(values: impl Iterator<Item = u32>) -> Vec<i32> {
    let values: Vec<u32> = values.collect();
    let pairs = values.chunks(2).map(|p| (p[1] << 16 | p[0]) as i32);
    pairs.collect()
}

/// Table b gives 0 for bit b, else -2^127.
fn tables() -> Const {
    let bits = (0..8u32).flat_map(|b| (0..256u32).map(move |code| (code >> b) & 1));
    Const::Words(words(bits.map(|bit| if bit == 1 { 0 } else { MASKED })))
}

/// Result `8j + b` reads input `16b + j`.
fn order() -> Const {
    let entry = |at: usize| {
        let (result, input) = (at / GROUP, at % GROUP);
        match input == 16 * (result % 8) + result / 8 {
            true => UNIT,
            false => 0,
        }
    };
    Const::Words(words((0..GROUP * GROUP).map(entry)))
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site: Stage = tree.site(at)?;
    let (Row::Allow, Some((bits, all))) = (&site.stage, site.operand) else {
        return None;
    };
    let (first, whole) = tree.row_share(site.x);
    let width = site.width;
    let rows = site.len.checked_div(width)?;
    if rows == 0 || !site.len.is_multiple_of(width) || !all.is_multiple_of(rows) {
        return None;
    }
    let stride = all / rows;
    // Packed edits need a scatter.
    if stride != whole.div_ceil(32) || tree.node(bits).form.name() != "u32" {
        return None;
    }
    let (form, out) = (tree.node(site.x).form, tree.node(at).form);
    let fp32 = |form| is_bf16(form).map(|short| usize::from(!short));
    let tune = AllowTune::at(&tree.knobs, plan_target(tree, rows));
    let groups = width.div_ceil(GROUP);
    let beats = rows * groups * GROUP * size_of::<f32>() / BEAT_BYTES;
    let cores = match rows * groups >= CORES && beats * JOBS / UNITS >= tune.core_cycles() {
        true => CORES,
        false => 1,
    };
    let params = [
        ("n_cores", cores),
        ("rows", rows),
        ("width", width),
        ("stride", stride),
        ("first", first),
        ("fp32_logits", fp32(form)?),
        ("fp32_results", fp32(out)?),
    ];
    let consts = [("tables", tables()), ("order", order())];
    // Each core needs a part of a row.
    let parts = cores.div_ceil(rows);
    let most = groups.div_ceil(parts).min(tune.tile());
    let (text, _) = KERNEL.largest_with(tree, &params, &consts, "tile", most)?;
    let kernel = AxKernel {
        name: "ax8860_allow",
        text,
        sizes: vec![rows, width],
        work: rows * width,
        reads: vec![form, tree.node(bits).form],
        writes: vec![out],
    };
    Some(vec![Draft::new(kernel, [site.x, bits], rows * width)])
}

tessera_lower::rule!("ax8860_allow", propose, lacks = LACKS);
