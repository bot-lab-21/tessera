//! Axis reduction rules (`Mix`, `Mean`, `Max`) for AX8860P.

use crate::pick_cores;
use tessera_ax8860_axk::{AxKernel, Axk, Const, LACKS, is_bf16};
use tessera_graph::Op;
use tessera_lower::{Draft, T, Term, Tree, plan_target};

static KERNEL: Axk = Axk::new(include_str!("reduce.axk"));
static ROW_MEAN: Axk = Axk::new(include_str!("row_mean.axk"));
/// Inner tile alignment in elements.
const INNER_STEP: usize = 16;
/// Cores of the device.
const CORES: usize = 4;

tessera_lower::knob_table! {
    kernel "ax8860_reduce" as ReduceTune;
    // Outer rows per segment on one core.
    tile_o = 16, knob 1..=1024;
    // Inner elements per segment.
    tile_i = 2048, knob 16..=65536;
    // Outer rows needed to split across 4 cores.
    core_rows = 4, knob 1..=1024;
    // Maximum Neutron cores for one launch.
    max_cores = 4, knob 1..=4;
    // Rows of one job in a mean of rows.
    row_group = 8, knob 1..=8;
    // Row groups with inputs in OCM.
    row_ahead = 8, knob 1..=1024;
    // Rows of one segment in a mean of rows.
    row_tile = 256, knob 1..=65536;
    // Input bytes that pay for 4 cores.
    row_bytes = 131_072, knob 0..=u32::MAX as u64;
}

/// The mean of each row.
fn row_mean(tree: &Tree, at: T, [rows, width]: [usize; 2]) -> Option<Vec<Draft>> {
    let x = tree.node(at).args[0];
    let (from, to) = (tree.node(x).form, tree.node(at).form);
    let wide = |form| is_bf16(form).map(|short| usize::from(!short));
    let tune = ReduceTune::at(&tree.knobs, plan_target(tree, rows));
    let bytes = from.bytes(rows * width);
    let cores = match bytes >= tune.row_bytes() {
        true => pick_cores(rows, CORES, tune.max_cores()),
        false => 1,
    };
    let most = rows.div_ceil(cores);
    let mut params = vec![
        ("n_cores", cores),
        ("rows", rows),
        ("width", width),
        ("fp32_x", wide(from)?),
        ("fp32_out", wide(to)?),
    ];
    let consts = [("inv_count", Const::Value(1.0 / width as f32))];
    let fixed = params.len();
    let mut group = tune.row_group().min(most);
    let mut ahead = tune.row_ahead().min(most.div_ceil(group));
    let text = loop {
        params.extend([("group", group), ("ahead", ahead)]);
        let tile = tune.row_tile().min(most);
        if let Some((text, _)) = ROW_MEAN.largest_with(tree, &params, &consts, "tile", tile) {
            break text;
        }
        params.truncate(fixed);
        match (group, ahead) {
            (1, 1) => return None,
            (1, _) => ahead /= 2,
            _ => group /= 2,
        }
    };
    let kernel = AxKernel {
        name: "ax8860_row_mean",
        text,
        sizes: vec![rows, width],
        work: rows * width,
        reads: vec![from],
        writes: vec![to],
    };
    Some(vec![Draft::new(kernel, vec![x], rows)])
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let (axis, mode, name, w_opt) = match node.term {
        Term::Op(Op::Mix(ax)) => (ax as usize, 0usize, "ax8860_mix", Some(*node.args.get(1)?)),
        Term::Op(Op::Mean(ax)) => (ax as usize, 1usize, "ax8860_mean", None),
        Term::Op(Op::Max(ax)) => (ax as usize, 2usize, "ax8860_max", None),
        _ => return None,
    };
    let x = node.args[0];
    let xn = tree.node(x);
    if axis >= xn.shape.len() {
        return None;
    }
    let outer: usize = xn.shape[..axis].iter().product();
    let count = xn.shape[axis];
    let inner: usize = xn.shape[axis + 1..].iter().product();
    if outer == 0 || count == 0 || inner == 0 {
        return None;
    }
    let fp32 = |form| is_bf16(form).map(|short| usize::from(!short));
    let (fx, fo) = (fp32(xn.form)?, fp32(node.form)?);
    if inner == 1
        && mode == 1
        && let Some(drafts) = row_mean(tree, at, [outer, count])
    {
        return Some(drafts);
    }
    let fw = match w_opt {
        Some(w) => {
            let wn = tree.node(w);
            if wn.shape.len() != axis + 1 || wn.shape != xn.shape[..=axis] {
                return None;
            }
            fp32(wn.form)?
        }
        None => 1,
    };
    let inv = 1.0f32 / count as f32;
    if !inv.is_finite() {
        return None;
    }
    let tune = ReduceTune::at(&tree.knobs, plan_target(tree, outer));
    let cores = pick_cores(outer, tune.core_rows(), tune.max_cores());
    let base = [
        ("n_cores", cores),
        ("outer", outer),
        ("count", count),
        ("inner", inner),
        ("mode", mode),
        ("fp32_x", fx),
        ("fp32_w", fw),
        ("fp32_out", fo),
    ];
    let consts = [("inv_count", Const::Value(inv))];
    let max_o = tune.tile_o().min(outer.div_ceil(cores)).max(1);
    let mut tile_i = tune.tile_i().min(inner.next_multiple_of(INNER_STEP));
    let text = loop {
        let mut params = base.to_vec();
        params.push(("tile_i", tile_i));
        if let Some((text, _)) = KERNEL.largest_with(tree, &params, &consts, "tile_o", max_o) {
            break text;
        }
        if tile_i <= INNER_STEP {
            return None;
        }
        tile_i = (tile_i / 2).next_multiple_of(INNER_STEP);
    };

    let mut reads = vec![x];
    let mut read_forms = vec![xn.form];
    if let Some(w) = w_opt {
        let wf = tree.node(w).form;
        reads.push(w);
        read_forms.push(wf);
    }
    let out_len = outer * inner;
    let work = out_len * count * if mode == 0 { 2 } else { 1 };
    let kernel = AxKernel {
        name,
        text,
        sizes: vec![outer, count, inner, mode],
        work,
        reads: read_forms,
        writes: vec![node.form],
    };
    Some(vec![Draft::new(kernel, reads, out_len)])
}

tessera_lower::rule!("ax8860_reduce", propose, lacks = LACKS);
