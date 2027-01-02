//! Sinkhorn normalization of 4x4 matrices in one kernel.

use tessera_ax8860_axk::{AxKernel, Axk, Const, KeptKernel, KeptOut, LACKS, fp32_flag};
use tessera_composites::sinkhorn::sinkhorn_chain;
use tessera_graph::{Op, View};
use tessera_lower::{Draft, T, Term, Tree, plan_target};

static KERNEL: Axk = Axk::new(include_str!("sinkhorn.axk"));
static LINES: Axk = Axk::new(include_str!("sinkhorn_lines.axk"));
const CELLS: usize = 16;
const CTR_WORDS: usize = 8;
const CTR_BYTES: usize = CTR_WORDS * size_of::<i32>();

tessera_lower::knob_table! {
    kernel "ax8860_sinkhorn" as SinkhornTune;
    tile = 512, knob 1..=u32::MAX as u64;
    core_rows = 64, knob 1..=u32::MAX as u64;
    max_cores = 4, knob 1..=4;
    // Most matrices per core using line layout.
    lines = 8, knob 0..=u32::MAX as u64;
    // Minimum rows to split line layout across cores.
    lines_core_rows = 2, knob 1..=u32::MAX as u64;
    // Step pairs per loop pass in line layout.
    lines_loop = 6, knob 0..=64;
    // Step pairs per loop pass in matrix layout.
    matrix_loop = 6, knob 0..=64;
    // Minimum per-core rows for contiguous transpose I/O.
    fast_io_rows = 128, knob 1..=u32::MAX as u64;
}

/// The input and start of a last-axis slice.
fn last_slice(tree: &Tree, t: T) -> Option<(T, usize)> {
    let n = tree.node(t);
    let Term::Op(Op::View(View::Slice { axis, start, .. })) = &n.term else {
        return None;
    };
    (*axis as usize + 1 == n.shape.len()).then_some((n.args[0], tree.eval(start)? as usize))
}

/// Whether the sums include eps. `None` if mixed.
fn padded(tree: &Tree, at: T, steps: usize) -> Option<bool> {
    let (mut cur, mut pads) = (at, 0);
    for _ in 0..steps {
        let mut sum = cur;
        if let Some((whole, _)) = last_slice(tree, cur) {
            sum = tree.node(whole).args[0];
            pads += 1;
        }
        let swapped = tree.node(sum).args[0];
        cur = tree.node(swapped).args[0];
    }
    (pads == 0 || pads == steps).then_some(pads > 0)
}

/// Counter table for `passes` loop iterations.
fn ctr_table(passes: usize) -> Vec<i32> {
    let mut words = vec![0i32; (passes + 1) * CTR_WORDS];
    for p in 0..passes {
        words[p * CTR_WORDS] = ((p + 1) * CTR_BYTES) as i32;
    }
    words[passes * CTR_WORDS + 1] = 1;
    words
}

/// Packed 16x16 BF16 identity matrix.
fn eye16_words() -> Vec<i32> {
    let mut words = vec![0u32; CELLS * CELLS / 2];
    for i in 0..CELLS {
        let idx = i * CELLS + i;
        words[idx / 2] |= 0x3f80u32 << (16 * (idx % 2));
    }
    words.into_iter().map(u32::cast_signed).collect()
}

/// Four-float padding line: `[eps, 0, 0, 0]` or zeros.
fn pad_line_words(eps: f32, pad: bool) -> Vec<i32> {
    let first = if pad { eps.to_bits().cast_signed() } else { 0 };
    vec![first, 0, 0, 0]
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (input, iters, eps) = sinkhorn_chain(tree, at)?;
    let steps = 2 * iters - 1;
    let pad = padded(tree, at, steps)?;
    let len = tree.elements(at);
    let rows = len / CELLS;
    if rows == 0 {
        return None;
    }
    let flat = tree.strip_reshapes(input);
    let wide = (!tree.root(flat)).then(|| last_slice(tree, flat)).flatten();
    let (x, offset) = match wide {
        Some((x, start)) if tree.node(flat).shape.last() == Some(&CELLS) => (x, start),
        _ => (flat, 0),
    };
    let stride = tree.elements(x) / rows;
    let (x_form, out_form) = (tree.node(x).form, tree.node(at).form);
    let (fx, fo) = (fp32_flag(x_form)?, fp32_flag(out_form)?);
    let tune = SinkhornTune::at(&tree.knobs, plan_target(tree, rows));
    let cores = crate::pick_cores(rows, tune.core_rows(), tune.max_cores());
    let base = [
        ("rows", rows),
        ("stride", stride),
        ("offset", offset),
        ("steps", steps),
        ("padded", usize::from(pad)),
        ("fp32_x", fx),
        ("fp32_out", fo),
    ];
    let pairs = steps / 2;
    let mut built: Vec<(&'static str, usize)> = Vec::new();
    let own = rows.div_ceil(cores);
    let can_fast_io = own >= tune.fast_io_rows() && (fx == 0 || fo == 0);
    let m_lp = tune.matrix_loop();
    let m_passes = pairs.checked_div(m_lp).filter(|&p| p > 1);
    let mut m_base_consts = vec![("eps", Const::Value(eps))];
    if let Some(passes) = m_passes {
        m_base_consts.push(("ctr_tbl", Const::Words(ctr_table(passes))));
    }
    let most = tune.tile().min(own);
    let mut try_matrix = |fast_io: usize| {
        let mut consts = m_base_consts.clone();
        if fast_io == 1 {
            consts.push(("eye16", Const::Words(eye16_words())));
        }
        let split = [
            &base[..],
            &[
                ("n_cores", cores),
                ("loop_pairs", if m_passes.is_some() { m_lp } else { 0 }),
                ("fast_io", fast_io),
            ],
        ]
        .concat();
        if let Some((text, _)) = KERNEL.largest_with(tree, &split, &consts, "tile", most) {
            built.push((text, m_passes.unwrap_or(1)));
        }
    };
    try_matrix(0);
    if can_fast_io {
        try_matrix(1);
    }
    if built.is_empty() {
        return None;
    }

    let max_c = tune.max_cores().clamp(1, 4);
    let l_active = if max_c > 1 && rows >= tune.lines_core_rows().max(2) {
        max_c.min(rows)
    } else {
        1
    };
    let l_own = rows.div_ceil(l_active);
    if l_own <= tune.lines() && offset.is_multiple_of(4) && stride.is_multiple_of(4) {
        let l_ncores = if l_active > 1 { 4 } else { 1 };
        let l_lp = tune.lines_loop();
        let l_passes = pairs.checked_div(l_lp).filter(|&p| p > 1);
        let l_base = [
            ("eps", Const::Value(eps)),
            ("pad_line", Const::Words(pad_line_words(eps, pad))),
        ];
        let mut try_lines = |lp: usize, passes: usize| {
            let mut consts = l_base.to_vec();
            if lp > 0 {
                consts.push(("ctr_tbl", Const::Words(ctr_table(passes))));
            }
            let params = [
                &base[..],
                &[
                    ("n_cores", l_ncores),
                    ("active_cores", l_active),
                    ("loop_pairs", lp),
                ],
            ]
            .concat();
            if let Some(t) = LINES.exact_with(tree, &params, &consts) {
                built.push((t, passes));
            }
        };
        try_lines(0, 1);
        if let Some(passes) = l_passes {
            try_lines(l_lp, passes);
        }
    }
    let drafts = built.into_iter().enumerate().map(|(way, (text, passes))| {
        let kernel = AxKernel {
            name: "ax8860_sinkhorn",
            text,
            sizes: vec![rows, steps],
            work: len * steps,
            reads: vec![x_form],
            writes: vec![out_form],
        };
        let kept = KeptKernel {
            base: kernel,
            kept_out: KeptOut::None,
            skip_tail: 0,
            passes: passes.into(),
            commit_text: None,
        };
        Draft::new(kept, [x], len).choice(way)
    });
    Some(drafts.collect())
}

tessera_lower::rule!("ax8860_sinkhorn", propose, lacks = LACKS);
