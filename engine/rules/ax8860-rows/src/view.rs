//! View rules (`Slice`, `Concat`, `Expand`, `Permute`) for AX8860P.

use crate::join::Join;
use crate::permute::{Swap, elem_bytes};
use crate::pick_cores;
use tessera_ax8860_axk::{
    AxKernel, Axk, LACKS, LANES, Passes, STEPS_AXK, Steps, core_part, is_bf16, largest_tiles,
};
use tessera_graph::{Op, View};
use tessera_lower::form::Load as Stored;
use tessera_lower::{Draft, T, Term, Tree, plan_target};

pub(crate) static KERNEL: Axk =
    Axk::including(include_str!("view.axk"), &[("steps.axk", STEPS_AXK)]);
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
    // Most elements of a tile that units join.
    join_cells = 65536, knob 16..=1048576;
    // Joined tiles in one segment.
    join_bufs = 16, knob 1..=64;
    // Start cycles of one unit job.
    job_cycles = 96, knob 1..=4096;
    // Cycles to copy the program of one unit job.
    code_cycles = 16, knob 0..=4096;
    // Cycles from one segment to the next.
    segment_cycles = 800, knob 0..=65536;
    // More cycles for each segment of a loop.
    pass_cycles = 1500, knob 0..=65536;
    // Least program bytes of one unit job.
    job_bytes = 32, knob 1..=4096;
    // Outer units needed to split across 4 cores.
    core_outer = 4, knob 1..=1024;
    // Maximum Neutron cores for one launch.
    max_cores = 4, knob 1..=4;
}

impl ViewTune<'_> {
    /// Rows of a tile for `own` rows of `steps` copies.
    pub fn rows(&self, own: usize, steps: usize, bufs: usize) -> usize {
        let rows = if steps < bufs && own >= bufs {
            own.div_ceil(bufs)
        } else {
            own
        };
        rows.min(self.tile_r())
    }
}

/// Element kind code: 0 = bf16, 1 = fp32, 2 = u32.
fn elem_kind(form: &dyn Stored) -> Option<usize> {
    if form.name() == "u32" {
        return Some(2);
    }
    is_bf16(form).map(|narrow| usize::from(!narrow))
}

struct Spec {
    mode: usize,
    name: &'static str,
    reads: Vec<T>,
    b_kind: usize,
    outer: usize,
    d0: usize,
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
                inner,
                src_w: 1,
                dst_w: 1,
                start_off: 0,
                work_w: inner,
            })
        }
        View::Permute(_) | View::Reshape(_) => None,
    }
}

impl Spec {
    /// Element codes of `x`, `b` and the output.
    fn copy_kinds(&self, [a, out]: [usize; 2]) -> [usize; 3] {
        // Copies of fp32 and u32 have the same bits.
        if a == 1 && out == 1 && (self.mode != 1 || self.b_kind == 1) {
            [2, 2, 2]
        } else {
            [a, self.b_kind, out]
        }
    }

    /// The kernel text and its passes.
    fn compile(&self, tree: &Tree, kinds: [usize; 2]) -> Option<(&'static str, Passes)> {
        let tune = ViewTune::at(&tree.knobs, plan_target(tree, self.outer));
        let cores = pick_cores(self.outer, tune.core_outer(), tune.max_cores());
        // Vector units change the bits of integers.
        if self.mode == 1 && kinds[1] != 2 {
            let join = Join {
                outer: self.outer,
                widths: [self.src_w, self.d0, self.dst_w],
                kinds: [kinds[0], self.b_kind, kinds[1]],
                cores,
                tune: &tune,
            };
            if join.saves()
                && let Some(built) = join.build(tree)
            {
                return Some(built);
            }
        }
        let kinds = self.copy_kinds(kinds);
        let base = [
            ("n_cores", cores),
            ("mode", self.mode),
            ("elem_a", kinds[0]),
            ("elem_b", kinds[1]),
            ("elem_out", kinds[2]),
            ("outer", self.outer),
            ("d0", self.d0),
            ("inner", self.inner),
            ("src_w", self.src_w),
            ("dst_w", self.dst_w),
            ("start_off", self.start_off),
        ];
        // Row elements of `x`, `b` and the output, and stores.
        let [x_w, b_w, out_w, stores] = match self.mode {
            0 => [self.dst_w, 0, self.dst_w, 1],
            1 => [self.src_w, self.d0, self.dst_w, 1],
            _ => [self.inner, 0, self.inner * self.d0, self.d0],
        };
        let steps_of = |width: usize| x_w.div_ceil(width) + b_w.div_ceil(width);
        let in_w = if self.mode == 2 {
            self.inner
        } else {
            self.src_w
        };
        let row = [in_w, out_w, b_w];
        let bytes = [kinds[0], kinds[2], kinds[1]].map(elem_bytes);
        let own = self.outer.div_ceil(cores);
        let width = tune.tile_w().min(self.work_w.next_multiple_of(INNER_STEP));
        let rows = |width, bufs| tune.rows(own, steps_of(width), bufs);
        largest_tiles(
            tree,
            [width, INNER_STEP],
            tune.bufs(),
            rows,
            |range, [width, bufs, rows]| {
                let sub = steps_of(width);
                let part = |core| core_part(self.outer, cores, core);
                let steps = Steps {
                    cores: (0..cores)
                        .map(|core| (part(core) / rows, part(core).div_ceil(rows) * sub))
                        .collect(),
                    sub,
                    bufs,
                    parts: 1,
                    strides: [0, 1, 2].map(|i| rows * row[i] * bytes[i]),
                    part_strides: [0; 3],
                    step_bytes: (1 + stores) * tune.job_bytes(),
                };
                let mut params = base.to_vec();
                params.extend([("tile_w", width), ("tile_r", rows)]);
                steps.build(tree, range, &KERNEL, &params, &[])
            },
        )
    }
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if tree.lanes != LANES {
        return None;
    }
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
    let read_forms = |reads: &[T]| reads.iter().map(|&t| tree.node(t).form).collect();
    let draft = |name, sizes, reads: Vec<T>, (text, passes)| {
        let kernel = AxKernel {
            name,
            text,
            sizes,
            work: out_len,
            reads: read_forms(&reads),
            writes: vec![node.form],
        };
        vec![Draft::new(kernel.repeats(passes), reads, out_len)]
    };
    if let View::Permute(order) = view {
        let swap = Swap::new(&xn.shape, order, [a_kind, out_kind])?;
        let sizes = vec![3, swap.outer, swap.d0, swap.d1, swap.inner, 1];
        let built = swap.compile(tree)?;
        return Some(draft("ax8860_permute", sizes, vec![x], built));
    }
    let s = describe(tree, at, view, x, a_kind, out_kind)?;
    if [s.outer, s.d0, s.inner, s.src_w, s.dst_w, s.work_w].contains(&0) {
        return None;
    }
    let built = s.compile(tree, [a_kind, out_kind])?;
    let sizes = vec![s.mode, s.outer, s.d0, 1, s.inner, s.dst_w];
    Some(draft(s.name, sizes, s.reads, built))
}

tessera_lower::rule!("ax8860_view", propose, lacks = LACKS);
