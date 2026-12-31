//! AX8860P matmul lowering rule for BF16 weights.

use tessera_ax8860_axk::{AxKernel, Axk, LACKS, is_bf16};
use tessera_graph::Op;
use tessera_lower::{Draft, Load, Ops, T, Term, Tree};

static KERNEL: Axk = Axk::new(include_str!("matmul_bf16.axk"));
/// Inputs and outputs are multiples of this.
const STEP: usize = 16;
/// Outputs of one product on a core.
const JOB_OUTPUTS: usize = 128;
/// Inputs of one product.
const JOB_INPUTS: usize = 384;
/// Bytes of one OCM line.
const LINE_BYTES: usize = 128;
/// Largest row count in the CONV batch field.
const MAX_ROWS: usize = 1 << 10;

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    if node.term != Term::Op(Op::Matmul) {
        return None;
    }
    let (x, w) = (node.args[0], *node.args.get(1)?);
    let (x_form, w_form) = (tree.node(x).form, tree.node(w).form);
    if !tree.leaf(w) || is_bf16(w_form) != Some(true) {
        return None;
    }
    let [n, k] = tree.node(w).shape[..] else {
        return None;
    };
    let elements = tree.elements(x);
    if [n, k].iter().any(|&d| d == 0 || !d.is_multiple_of(STEP)) || !elements.is_multiple_of(k) {
        return None;
    }
    let m = elements / k;
    // Kernels use 1 or 4 cores. Each needs a product.
    let cores = if n.div_ceil(JOB_OUTPUTS) < 4 { 1 } else { 4 };
    let mut params = vec![
        ("n_cores", cores),
        ("inputs", k),
        ("outputs", n),
        ("fp32_inputs", usize::from(!is_bf16(x_form)?)),
        ("fp32_results", usize::from(!is_bf16(node.form)?)),
    ];
    // OCM limits both the loads and the microcode.
    let products = n.div_ceil(JOB_OUTPUTS).div_ceil(cores);
    let mut fit = |knob, most, small: &[_]| {
        let (_, value) = KERNEL.largest(tree, &[&params[..], small].concat(), knob, most)?;
        params.push((knob, value));
        Some(())
    };
    let one = [("batch", 1), ("rows", 1), ("each", 1)];
    fit("joined", k.div_ceil(JOB_INPUTS), &one)?;
    fit("each", products, &one[..2])?;
    params.push(("batch", m));
    // Each block of rows loads the weights again.
    let (text, rows) = KERNEL.largest(tree, &params, "rows", m.min(MAX_ROWS))?;
    let weight_loads = m.div_ceil(rows);
    let load = Load {
        group_bytes: 0.0,
        flight: (2 * LINE_BYTES) as f64,
        reads: vec![
            x_form.bytes(m * k) as f64,
            (w_form.bytes(n * k) * weight_loads) as f64,
        ],
        trip: Ops {
            bf16_flops: (2 * m * JOB_OUTPUTS * JOB_INPUTS) as f64,
            loads: (2 * JOB_OUTPUTS * JOB_INPUTS / LINE_BYTES * weight_loads) as f64,
            width: LINE_BYTES as f64,
            fresh: 1.0,
            ..Ops::default()
        },
        trips: (n.div_ceil(JOB_OUTPUTS) * k.div_ceil(JOB_INPUTS)).div_ceil(cores) as f64,
        group: 1,
        threads: cores,
        written: node.form.bytes(m * n) as f64,
    };
    let kernel = AxKernel {
        name: "ax8860_matmul_bf16",
        text,
        sizes: vec![m, n, k],
        work: m * n * k,
        reads: vec![x_form, w_form],
        writes: vec![node.form],
        load,
    };
    Some(vec![Draft::new(kernel, [x, w], m * n)])
}

tessera_lower::rule!("ax8860_matmul", propose, lacks = LACKS);
