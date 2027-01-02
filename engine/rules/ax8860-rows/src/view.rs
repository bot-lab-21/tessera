//! View rules (`Slice`, `Concat`, `Expand`, `Permute`) for AX8860P.

use crate::cat::propose_chain;
use crate::cost::{Costs, Tile, fastest, load, store};
use crate::join::Join;
use crate::permute::{Swap, elem_bytes, even_part};
use crate::pick_cores;
use tessera_ax8860_axk::{
    AxKernel, Axk, LACKS, LANES, OCM_BYTES, Passes, STEPS_AXK, Steps, core_part, is_bf16,
    largest_tiles,
};
use tessera_graph::{Op, View};
use tessera_lower::form::Load as Stored;
use tessera_lower::{Draft, T, Term, Tree, plan_target};

pub(crate) static KERNEL: Axk =
    Axk::including(include_str!("view.axk"), &[("steps.axk", STEPS_AXK)]);
/// Copy tile alignment in elements.
pub(crate) const INNER_STEP: usize = 16;

tessera_lower::knob_table! {
    kernel "ax8860_view" as ViewTune;
    // Rows grouped into one 2D SDMA transfer.
    tile_r = 512, knob 1..=65536;
    // Contiguous elements copied per transfer.
    tile_w = 4096, knob 16..=65536;
    // Pipelined OCM buffers overlapping SDMA load and store.
    bufs = 4, knob 1..=16;
    // Maximum buffers for the cost-selected row-tile candidate.
    opt_bufs = 16, knob 1..=64;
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
    // Width elements needed to split a single row across cores.
    core_width = 4096, knob 64..=1048576;
    // Contiguous elements per transfer when width is split.
    split_tile_w = 16384, knob 16..=65536;
    // Most chained inputs folded into one concat.
    max_cat = 8, knob 2..=8;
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

    /// Computes initial tile width, rows per core, and buffer limit.
    pub fn tile_bounds(
        &self,
        work_w: usize,
        outer: usize,
        cores: usize,
        [split_w, pipelined]: [bool; 2],
        w_lim: usize,
    ) -> [usize; 3] {
        let cap = w_lim.max(INNER_STEP);
        let w_cap = cap - cap % INNER_STEP;
        let own_w = if split_w {
            work_w.div_ceil(INNER_STEP).div_ceil(cores) * INNER_STEP
        } else {
            work_w
        };
        let width = if pipelined {
            w_cap.min(own_w.next_multiple_of(INNER_STEP))
        } else {
            even_part(own_w, w_cap).next_multiple_of(INNER_STEP)
        };
        let own = if split_w { 1 } else { outer.div_ceil(cores) };
        let max_bufs = if pipelined {
            self.bufs()
        } else {
            self.opt_bufs()
        };
        [width, own, max_bufs]
    }

    /// Picks tile rows for a width and buffer budget.
    pub fn pick_tile_rows(
        &self,
        own: usize,
        bufs: usize,
        [split_w, pipelined]: [bool; 2],
        sub: impl FnOnce() -> usize,
        cycles: impl Fn(usize) -> Option<usize>,
    ) -> usize {
        if split_w {
            return 1;
        }
        if pipelined {
            return self.rows(own, sub(), bufs.min(self.bufs()));
        }
        let cap_r = own.min(self.tile_r());
        fastest(cap_r, |size| cycles(even_part(own, size)))
            .map_or(0, |[size, _]| even_part(own, size))
    }
}

/// Element kind code: 0 = bf16, 1 = fp32, 2 = u32.
pub(crate) fn elem_kind(form: &dyn Stored) -> Option<usize> {
    if form.name() == "u32" {
        return Some(2);
    }
    is_bf16(form).map(|narrow| usize::from(!narrow))
}

pub(crate) struct Spec {
    pub mode: usize,
    pub name: &'static str,
    pub reads: Vec<T>,
    pub b_kind: usize,
    pub outer: usize,
    pub d0: usize,
    pub inner: usize,
    pub src_w: usize,
    pub dst_w: usize,
    pub start_off: usize,
    pub work_w: usize,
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

    /// Estimated cycles of one copy tiling in OCM.
    fn copy_cycles(
        &self,
        tune: &ViewTune,
        kinds: [usize; 3],
        cores: usize,
        [width, bufs, rows]: [usize; 3],
    ) -> Option<usize> {
        let [x_w, b_w, stores] = match self.mode {
            0 => [self.dst_w, 0, 1],
            1 => [self.src_w, self.d0, 1],
            _ => [self.inner, 0, self.d0],
        };
        let pure = kinds[0] == kinds[2] && (self.mode != 1 || kinds[1] == kinds[2]);
        let raw_w = x_w.max(b_w).min(width);
        let pad = if pure && self.mode == 0 {
            raw_w
        } else {
            raw_w.next_multiple_of(INNER_STEP)
        };
        let slot = if pure {
            rows * pad * elem_bytes(kinds[2])
        } else {
            rows * pad * 6
        };
        if bufs * slot > OCM_BYTES {
            return None;
        }
        let own = self.outer.div_ceil(cores);
        let sub = x_w.div_ceil(width) + b_w.div_ceil(width);
        let [a_b, out_b] = [elem_bytes(kinds[0]), elem_bytes(kinds[2])];
        let line = x_w.min(width);
        let cells = rows * line;
        let convert = usize::from(!pure);
        let st_cyc = store(stores, stores * cells * out_b, line * out_b);
        let tile = Tile {
            loads: 1,
            load: load(cells * a_b, line * a_b),
            stores,
            store: if self.mode == 2 && self.d0 > 1 {
                st_cyc.div_ceil(2)
            } else {
                st_cyc
            },
            jobs: convert,
            beats: convert * cells / 8,
            bytes: cells * (a_b + stores * out_b),
        };
        let costs = Costs {
            job: tune.job_cycles(),
            code: tune.code_cycles(),
            segment: tune.segment_cycles(),
            pass: tune.pass_cycles(),
        };
        let step_count = own.div_ceil(rows) * sub;
        let part = |core| core_part(self.outer, cores, core);
        let in_w = if self.mode == 2 {
            self.inner
        } else {
            self.src_w
        };
        let out_w = if self.mode == 2 {
            self.inner * self.d0
        } else {
            self.dst_w
        };
        let row = [in_w, out_w, b_w];
        let bytes = [kinds[0], kinds[2], kinds[1]].map(elem_bytes);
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
        Some(tile.cycles(costs, cores, [step_count, bufs, steps.unrolled()]))
    }

    /// Compiles one copy variant with a row-tile selector.
    fn compile_copy(
        &self,
        tree: &Tree,
        tune: &ViewTune,
        kinds: [usize; 3],
        [cores, w_lim]: [usize; 2],
        [split_w, pipelined, dual_store]: [bool; 3],
    ) -> Option<(&'static str, Passes)> {
        let base = [
            ("n_cores", cores),
            ("mode", self.mode),
            ("split_w", usize::from(split_w)),
            ("dual_store", usize::from(dual_store)),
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
        let in_w = if self.mode == 2 {
            self.inner
        } else {
            self.src_w
        };
        let row = [in_w, out_w, b_w];
        let bytes = [kinds[0], kinds[2], kinds[1]].map(elem_bytes);
        let [width, own, max_bufs] =
            tune.tile_bounds(self.work_w, self.outer, cores, [split_w, pipelined], w_lim);
        let pick_rows = |width: usize, bufs: usize| {
            tune.pick_tile_rows(
                own,
                bufs,
                [split_w, pipelined],
                || x_w.div_ceil(width) + b_w.div_ceil(width),
                |r| self.copy_cycles(tune, kinds, cores, [width, bufs, r]),
            )
        };
        largest_tiles(
            tree,
            [width, INNER_STEP],
            max_bufs,
            pick_rows,
            |range, [width, bufs, rows]| {
                let steps = if split_w {
                    let span = |w: usize, c: usize| {
                        let u = w.div_ceil(INNER_STEP);
                        let s = (c * u / cores * INNER_STEP).min(w);
                        let e = ((c + 1) * u / cores * INNER_STEP).min(w);
                        (e - s).div_ceil(width)
                    };
                    Steps {
                        cores: (0..cores)
                            .map(|c| (0, span(x_w, c) + if b_w > 0 { span(b_w, c) } else { 0 }))
                            .collect(),
                        sub: 1,
                        bufs,
                        parts: 1,
                        strides: [0; 3],
                        part_strides: [0; 3],
                        step_bytes: (1 + stores) * tune.job_bytes(),
                    }
                } else {
                    let sub = x_w.div_ceil(width) + b_w.div_ceil(width);
                    let part = |core| core_part(self.outer, cores, core);
                    Steps {
                        cores: (0..cores)
                            .map(|core| (part(core) / rows, part(core).div_ceil(rows) * sub))
                            .collect(),
                        sub,
                        bufs,
                        parts: 1,
                        strides: [0, 1, 2].map(|i| rows * row[i] * bytes[i]),
                        part_strides: [0; 3],
                        step_bytes: (1 + stores) * tune.job_bytes(),
                    }
                };
                let mut params = base.to_vec();
                params.extend([("tile_w", width), ("tile_r", rows)]);
                steps.build(tree, range, &KERNEL, &params, &[])
            },
        )
    }

    /// Compiles candidate kernels and their passes.
    pub(crate) fn compile_all(
        &self,
        tree: &Tree,
        kinds: [usize; 2],
    ) -> Vec<(&'static str, Passes)> {
        let tune = ViewTune::at(&tree.knobs, plan_target(tree, self.outer));
        let cores = pick_cores(self.outer, tune.core_outer(), tune.max_cores());
        let mut out = Vec::new();
        let push = |out: &mut Vec<(&'static str, Passes)>, item: (&'static str, Passes)| {
            if !out.iter().any(|(t, _)| *t == item.0) {
                out.push(item);
            }
        };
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
                push(&mut out, built);
            }
        }
        let copy_k = self.copy_kinds(kinds);
        let tw = tune.tile_w();
        let can_dual = self.mode == 2 && self.d0 > 1;
        if let Some(built) =
            self.compile_copy(tree, &tune, copy_k, [cores, tw], [false, false, false])
        {
            push(&mut out, built);
        }
        if can_dual
            && let Some(built) =
                self.compile_copy(tree, &tune, copy_k, [cores, tw], [false, false, true])
        {
            push(&mut out, built);
        }
        if self.outer.div_ceil(cores) >= tune.bufs()
            && let Some(built) =
                self.compile_copy(tree, &tune, copy_k, [cores, tw], [false, true, false])
        {
            push(&mut out, built);
        }
        if self.outer == 1 && self.work_w >= tune.core_width() && tune.max_cores() > 1 {
            let mc = tune.max_cores();
            if let Some(built) =
                self.compile_copy(tree, &tune, copy_k, [mc, tw], [true, false, can_dual])
            {
                push(&mut out, built);
            }
            if tune.split_tile_w() != tw
                && let Some(built) = self.compile_copy(
                    tree,
                    &tune,
                    copy_k,
                    [mc, tune.split_tile_w()],
                    [true, false, can_dual],
                )
            {
                push(&mut out, built);
            }
        }
        out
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
        let mut drafts = propose_chain(tree, at, out_kind);
        if let Some(swap) = Swap::new(&xn.shape, order, [a_kind, out_kind])
            && let Some(built) = swap.compile(tree)
        {
            let sizes = vec![3, swap.outer, swap.d0, swap.d1, swap.inner, 1];
            drafts.extend(draft("ax8860_permute", sizes, vec![x], built));
        }
        return (!drafts.is_empty()).then_some(drafts);
    }
    let s = describe(tree, at, view, x, a_kind, out_kind)?;
    if [s.outer, s.d0, s.inner, s.src_w, s.dst_w, s.work_w].contains(&0) {
        return None;
    }
    let built = s.compile_all(tree, [a_kind, out_kind]);
    let sizes = vec![s.mode, s.outer, s.d0, 1, s.inner, s.dst_w];
    let mut drafts: Vec<Draft> = built
        .into_iter()
        .enumerate()
        .map(|(i, (text, passes))| {
            let kernel = AxKernel {
                name: s.name,
                text,
                sizes: sizes.clone(),
                work: out_len,
                reads: read_forms(&s.reads),
                writes: vec![node.form],
            };
            Draft::new(kernel.repeats(passes), s.reads.clone(), out_len).choice(i)
        })
        .collect();
    if matches!(view, View::Concat) {
        drafts.extend(propose_chain(tree, at, out_kind));
    }
    (!drafts.is_empty()).then_some(drafts)
}

tessera_lower::rule!("ax8860_view", propose, lacks = LACKS);
