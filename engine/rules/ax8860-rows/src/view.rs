//! View rules (`Slice`, `Concat`, `Expand`, `Permute`) for AX8860P.

use crate::pick_cores;
use tessera_ax8860_axk::{AxKernel, Axk, LACKS, is_bf16};
use tessera_graph::{Op, View};
use tessera_lower::form::Load as Stored;
use tessera_lower::{Draft, T, Term, Tree, plan_target};

static KERNEL: Axk = Axk::new(include_str!("view.axk"));
/// Copy tile alignment in elements.
const INNER_STEP: usize = 16;

tessera_lower::knob_table! {
    kernel "ax8860_view" as ViewTune;
    // Rows grouped into one 2D SDMA transfer.
    tile_r = 512, knob 1..=65536;
    // Contiguous elements copied per transfer.
    tile_w = 4096, knob 16..=65536;
    // Pipelined OCM buffers overlapping SDMA load and store.
    bufs = 4, knob 1..=16;
    // Outer units needed to split across 4 cores.
    core_outer = 4, knob 1..=1024;
    // Maximum Neutron cores for one launch.
    max_cores = 4, knob 1..=4;
}

/// Element kind code: 0 = bf16, 1 = fp32, 2 = u32.
fn elem_kind(form: &dyn Stored) -> Option<usize> {
    if form.name() == "u32" {
        return Some(2);
    }
    is_bf16(form).map(|narrow| usize::from(!narrow))
}

/// Collapses `Permute` into `(outer, d0, d1, inner)` blocks.
fn perm_blocks(shape: &[usize], order: &[u32]) -> Option<(usize, usize, usize, usize)> {
    let n = shape.len();
    if order.len() != n {
        return None;
    }
    let mut seen = vec![false; n];
    for &ax in order {
        let slot = seen.get_mut(ax as usize)?;
        if *slot {
            return None;
        }
        *slot = true;
    }
    let mut outer = 1usize;
    let mut inner = 1usize;
    let mut first = 0usize;
    while first < n && order[first] as usize == first {
        outer *= shape[first];
        first += 1;
    }
    let mut last = n;
    while last > first && order[last - 1] as usize == last - 1 {
        last -= 1;
        inner *= shape[last];
    }
    let active: Vec<usize> = order[first..last].iter().map(|&ax| ax as usize).collect();
    if active.is_empty() {
        return Some((outer, 1, 1, inner));
    }
    // Accept single block swaps `[mid..last, first..mid]`.
    let mut split = 0usize;
    while split + 1 < active.len() && active[split + 1] == active[split] + 1 {
        split += 1;
    }
    let mid_len = split + 1;
    let tail_len = active.len() - mid_len;
    if tail_len == 0 {
        return None;
    }
    let d1_start = active[0];
    if d1_start != first + tail_len {
        return None;
    }
    for k in 0..tail_len {
        if active[mid_len + k] != first + k {
            return None;
        }
    }
    let d0: usize = shape[first..d1_start].iter().product();
    let d1: usize = shape[d1_start..last].iter().product();
    Some((outer, d0, d1, inner))
}

struct Spec {
    mode: usize,
    name: &'static str,
    reads: Vec<T>,
    b_kind: usize,
    outer: usize,
    d0: usize,
    d1: usize,
    inner: usize,
    src_w: usize,
    dst_w: usize,
    start_off: usize,
    work_w: usize,
}

fn describe(tree: &Tree, at: T, view: &View, x: T, a_kind: usize, out_kind: usize) -> Option<Spec> {
    let (node, xn) = (tree.node(at), tree.node(x));
    match view {
        View::Slice { axis, start, .. } => {
            let ax = *axis as usize;
            if ax >= xn.shape.len() || ax >= node.shape.len() {
                return None;
            }
            let off = usize::try_from(tree.eval(start)?).ok()?;
            if off.checked_add(node.shape[ax])? > xn.shape[ax] {
                return None;
            }
            let outer: usize = xn.shape[..ax].iter().product();
            let inner: usize = xn.shape[ax + 1..].iter().product();
            let src_w = xn.shape[ax] * inner;
            let dst_w = node.shape[ax] * inner;
            Some(Spec {
                mode: 0,
                name: "ax8860_slice",
                reads: vec![x],
                b_kind: a_kind,
                outer,
                d0: 1,
                d1: 1,
                inner: 1,
                src_w,
                dst_w,
                start_off: off * inner,
                work_w: dst_w,
            })
        }
        View::Concat => {
            let y = *node.args.get(1)?;
            let yn = tree.node(y);
            if matches!(yn.term, Term::Op(Op::Append(_))) {
                return None;
            }
            let b_kind = elem_kind(yn.form)?;
            if (a_kind == 2 || b_kind == 2 || out_kind == 2)
                && !(a_kind == 2 && b_kind == 2 && out_kind == 2)
            {
                return None;
            }
            if xn.shape.is_empty()
                || xn.shape.len() != yn.shape.len()
                || xn.shape[..xn.shape.len() - 1] != yn.shape[..yn.shape.len() - 1]
            {
                return None;
            }
            let left = *xn.shape.last()?;
            let right = *yn.shape.last()?;
            let outer: usize = xn.shape[..xn.shape.len() - 1].iter().product();
            Some(Spec {
                mode: 1,
                name: "ax8860_concat",
                reads: vec![x, y],
                b_kind,
                outer,
                d0: right,
                d1: 1,
                inner: 1,
                src_w: left,
                dst_w: left + right,
                start_off: 0,
                work_w: left.max(right),
            })
        }
        View::Expand { axis, .. } => {
            let ax = *axis as usize;
            if ax >= xn.shape.len() || ax >= node.shape.len() || xn.shape[ax] != 1 {
                return None;
            }
            let outer: usize = xn.shape[..ax].iter().product();
            let inner: usize = xn.shape[ax + 1..].iter().product();
            Some(Spec {
                mode: 2,
                name: "ax8860_expand",
                reads: vec![x],
                b_kind: a_kind,
                outer,
                d0: node.shape[ax],
                d1: 1,
                inner,
                src_w: 1,
                dst_w: 1,
                start_off: 0,
                work_w: inner,
            })
        }
        View::Permute(order) => {
            let (outer, d0, d1, inner) = perm_blocks(&xn.shape, order)?;
            Some(Spec {
                mode: 3,
                name: "ax8860_permute",
                reads: vec![x],
                b_kind: a_kind,
                outer,
                d0,
                d1,
                inner,
                src_w: 1,
                dst_w: 1,
                start_off: 0,
                work_w: inner,
            })
        }
        View::Reshape(_) => None,
    }
}

fn compile(
    tree: &Tree,
    base: &[(&'static str, usize)],
    rows_cap: usize,
    planes: usize,
    work_w: usize,
    tune: &ViewTune,
) -> Option<&'static str> {
    let mut tile_w = tune.tile_w().min(work_w.next_multiple_of(INNER_STEP));
    let bufs_want = tune.bufs().max(1);
    loop {
        let w_blks = work_w.div_ceil(tile_w);
        let mut bufs = bufs_want;
        loop {
            let max_r = if planes * w_blks < bufs && rows_cap >= bufs {
                rows_cap.div_ceil(bufs)
            } else {
                rows_cap
            }
            .min(tune.tile_r())
            .max(1);
            let mut params = base.to_vec();
            params.extend([("tile_w", tile_w), ("bufs", bufs)]);
            if let Some((text, _)) = KERNEL.largest(tree, &params, "tile_r", max_r) {
                return Some(text);
            }
            if bufs == 1 {
                break;
            }
            bufs = (bufs / 2).max(1);
        }
        if tile_w <= INNER_STEP {
            return None;
        }
        tile_w = (tile_w / 2).next_multiple_of(INNER_STEP);
    }
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let Term::Op(Op::View(view)) = &node.term else {
        return None;
    };
    let out_kind = elem_kind(node.form)?;
    let x = node.args[0];
    let xn = tree.node(x);
    if matches!(xn.term, Term::Op(Op::Append(_))) {
        return None;
    }
    let a_kind = elem_kind(xn.form)?;
    let out_len = tree.elements(at);
    if out_len == 0 || ((a_kind == 2 || out_kind == 2) && a_kind != out_kind) {
        return None;
    }
    let s = describe(tree, at, view, x, a_kind, out_kind)?;
    if [s.outer, s.d0, s.d1, s.inner, s.src_w, s.dst_w, s.work_w].contains(&0) {
        return None;
    }
    // Fold pure 4-byte copies into one s32 path.
    let pure = a_kind == out_kind && (s.mode != 1 || s.b_kind == out_kind);
    let (ea, eb, eo) = if pure && out_kind == 1 {
        (2, 2, 2)
    } else {
        (a_kind, s.b_kind, out_kind)
    };

    let tune = ViewTune::at(&tree.knobs, plan_target(tree, s.outer));
    let par = if s.mode == 3 && s.outer < 4 {
        s.d1
    } else {
        s.outer
    };
    let cores = pick_cores(par, tune.core_outer(), tune.max_cores());
    let (rows_cap, planes) = if s.mode == 3 {
        let p = if s.outer >= cores {
            s.outer.div_ceil(cores) * s.d1
        } else {
            s.outer * s.d1.div_ceil(cores)
        };
        (s.d0, p)
    } else {
        (s.outer.div_ceil(cores), 1)
    };
    let base = [
        ("n_cores", cores),
        ("mode", s.mode),
        ("elem_a", ea),
        ("elem_b", eb),
        ("elem_out", eo),
        ("outer", s.outer),
        ("d0", s.d0),
        ("d1", s.d1),
        ("inner", s.inner),
        ("src_w", s.src_w),
        ("dst_w", s.dst_w),
        ("start_off", s.start_off),
    ];
    let text = compile(tree, &base, rows_cap, planes, s.work_w, &tune)?;

    let read_forms: Vec<_> = s.reads.iter().map(|&t| tree.node(t).form).collect();
    let kernel = AxKernel {
        name: s.name,
        text,
        sizes: vec![s.mode, s.outer, s.d0, s.d1, s.inner, s.dst_w],
        work: out_len,
        reads: read_forms,
        writes: vec![node.form],
    };
    Some(vec![Draft::new(kernel, s.reads, out_len)])
}

tessera_lower::rule!("ax8860_view", propose, lacks = LACKS);
