//! Products of each row with its listed table rows.

use tessera_ax8860_axk::{AxKernel, Axk, LACKS, is_bf16};
use tessera_lower::{Draft, T, Tree, plan_target};
use tessera_sites::Matmul;

static KERNEL: Axk = Axk::new(include_str!("scores.axk"));
/// Cores of the chip.
const CORES: usize = 4;
/// Results of one product.
const PRODUCT: usize = 128;

tessera_lower::knob_table! {
    kernel "ax8860_scores" as ScoresTune;
    // Most parts of 128 candidates in one segment.
    tile = 8, knob 1..=u32::MAX as u64;
    // Candidate rows that pay for the launch of 4 cores.
    core_picks = 512, knob 0..=u32::MAX as u64;
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site: Matmul = tree.site(at)?;
    let pick = site.picked?;
    // One listed row of one table for each result.
    let one_row = pick.stride == 1 && pick.offset == 0 && pick.first.is_none();
    if !one_row || site.n != 1 || !site.m.is_multiple_of(pick.repeat) {
        return None;
    }
    if tree.node(pick.ids).form.name() != "u32" {
        return None;
    }
    let (rows, picks, width) = (site.m.checked_div(pick.repeat)?, pick.repeat, site.k);
    if rows == 0 || width == 0 {
        return None;
    }
    let forms = [site.x, site.w, pick.ids].map(|t| tree.node(t).form);
    let out = tree.node(at).form;
    let fp32 = |form| is_bf16(form).map(|short| usize::from(!short));
    let tune = ScoresTune::at(&tree.knobs, plan_target(tree, rows));
    let chunks = picks.div_ceil(PRODUCT);
    let cores = match rows * chunks >= CORES && rows * picks >= tune.core_picks() {
        true => CORES,
        false => 1,
    };
    let params = [
        ("n_cores", cores),
        ("rows", rows),
        ("picks", picks),
        ("table_rows", pick.count),
        ("width", width),
        ("fp32_rows", fp32(forms[0])?),
        ("fp32_table", fp32(forms[1])?),
        ("fp32_results", fp32(out)?),
    ];
    // Each core needs a part of a row.
    let most = chunks.div_ceil(cores.div_ceil(rows)).min(tune.tile());
    let (text, _) = KERNEL.largest(tree, &params, "tile", most)?;
    let listed = rows * picks;
    let kernel = AxKernel {
        name: "ax8860_scores",
        text,
        sizes: vec![rows, picks, width],
        work: listed * width,
        reads: forms.to_vec(),
        writes: vec![out],
    };
    Some(vec![Draft::new(kernel, [site.x, site.w, pick.ids], listed)])
}

tessera_lower::rule!("ax8860_scores", propose, lacks = LACKS);
