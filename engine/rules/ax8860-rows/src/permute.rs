//! Programs that exchange two blocks of axes.

use crate::cost::{BEAT, Costs, Tile, fastest, load, store};
use tessera_ax8860_axk::{Axk, OCM_BYTES, Passes, Range, STEPS_AXK, Steps, largest_tiles};
use tessera_lower::{Tree, plan_target};

static KERNEL: Axk = Axk::including(include_str!("permute.axk"), &[("steps.axk", STEPS_AXK)]);
/// Elements of one turned tile.
const TURN: usize = 512;
/// Copy tile alignment in elements.
const LINE_STEP: usize = 16;

tessera_lower::knob_table! {
    kernel "ax8860_permute" as PermuteTune;
    // Rows grouped into one 2D transfer.
    tile_r = 512, knob 1..=65536;
    // Contiguous elements copied per transfer.
    tile_w = 4096, knob 16..=65536;
    // Row tiles in one segment.
    bufs = 16, knob 1..=64;
    // Most elements of a tile that units arrange.
    tile_cells = 65536, knob 512..=1048576;
    // Least beats of one pack or spread.
    least_beats = 256, knob 1..=65536;
    // Bytes of a packed column that has its own store.
    line_bytes = 8192, knob 1..=1048576;
    // Arranged tiles in one segment.
    cell_bufs = 16, knob 1..=64;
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
    // Units needed to split across 4 cores.
    core_units = 4, knob 1..=1024;
    // Maximum cores for one launch.
    max_cores = 4, knob 1..=4;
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

/// How a kernel moves the elements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Way {
    /// 2D copies of long lines.
    Rows,
    /// Packs of each output row.
    Pack,
    /// Transposes of small tiles.
    Turn,
    /// Vector copies of input rows to output columns.
    Spread,
}

/// `[outer, d0, d1, inner]` becomes `[outer, d1, d0, inner]`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Swap {
    pub outer: usize,
    pub d0: usize,
    pub d1: usize,
    pub inner: usize,
    /// Element codes of the input and the output.
    pub kinds: [usize; 2],
}

/// Tiles of one program.
struct Tiles {
    way: Way,
    cores: usize,
    rows_d1: bool,
    /// Axis that the cores divide, as in the kernel.
    split: usize,
    o: usize,
    p: usize,
    r: usize,
    w: usize,
    row_step: usize,
}

/// Bytes of an element code.
pub(crate) fn elem_bytes(kind: usize) -> usize {
    if kind == 0 { 2 } else { 4 }
}

/// Equal parts of `n` with at most `most` units.
pub(crate) fn even_part(n: usize, most: usize) -> usize {
    n.div_ceil(n.div_ceil(most.max(1)))
}

impl Swap {
    pub fn new(shape: &[usize], order: &[u32], kinds: [usize; 2]) -> Option<Self> {
        let (outer, d0, d1, inner) = perm_blocks(shape, order)?;
        Some(Self {
            outer,
            d0,
            d1,
            inner,
            kinds,
        })
    }

    /// The kernel text and its passes.
    pub fn compile(&self, tree: &Tree) -> Option<(&'static str, Passes)> {
        let tune = PermuteTune::at(&tree.knobs, plan_target(tree, self.outer));
        let mut plans = Vec::new();
        for way in [Way::Rows, Way::Pack, Way::Turn, Way::Spread] {
            if !self.can(way) {
                continue;
            }
            for by_outer in [true, false] {
                let plan = Plan {
                    swap: self,
                    way,
                    by_outer,
                    tune: &tune,
                };
                plans.push((plan.least_cycles(), plan));
            }
        }
        plans.sort_by_key(|&(cycles, _)| cycles);
        plans.into_iter().find_map(|(_, plan)| {
            let (width, bufs) = plan.most();
            largest_tiles(
                tree,
                [width, LINE_STEP],
                bufs,
                |width, bufs| plan.first_tile(width, bufs).map_or(0, |[size, _]| size),
                |range, [width, bufs, most]| {
                    plan.tiles(most, width).build(tree, range, &plan, bufs)
                },
            )
        })
    }

    /// Elements that a pack or spread moves in one beat.
    fn unit(&self, way: Way) -> usize {
        let bytes = self.kinds.map(elem_bytes);
        let most = BEAT / bytes[0].max(bytes[1]);
        let whole = self.inner.is_multiple_of(BEAT / bytes[0].min(bytes[1]));
        match way {
            Way::Spread if whole => self.inner,
            Way::Spread => most.min(1 << self.inner.trailing_zeros()),
            _ => (BEAT / bytes[1] / 2).min(1 << self.inner.trailing_zeros()),
        }
    }

    fn can(&self, way: Way) -> bool {
        match way {
            Way::Rows | Way::Pack => true,
            // The vector unit changes the bits of integers.
            Way::Turn => self.inner == 1 && self.kinds == [2, 2],
            Way::Spread => !self.kinds.contains(&2),
        }
    }

    /// Lanes of a turned tile along `d0`, and its turns.
    fn turn_shape(&self) -> (usize, usize) {
        let lanes = self.d0.next_power_of_two();
        if lanes <= 8 {
            (lanes.max(2), 3)
        } else {
            (32, 2)
        }
    }
}

/// A way and the axis that the cores divide.
struct Plan<'a> {
    swap: &'a Swap,
    way: Way,
    by_outer: bool,
    tune: &'a PermuteTune<'a>,
}

impl Plan<'_> {
    /// The largest width and number of buffers.
    fn most(&self) -> (usize, usize) {
        let inner = self.swap.inner.next_multiple_of(LINE_STEP);
        match self.way {
            Way::Rows => (self.tune.tile_w().min(inner), self.tune.bufs()),
            _ => (LINE_STEP, self.tune.cell_bufs()),
        }
    }

    fn tiles(&self, most: usize, tile_w: usize) -> Tiles {
        let Swap {
            outer,
            d0,
            d1,
            inner,
            ..
        } = *self.swap;
        let (way, by_outer) = (self.way, self.by_outer);
        let (lanes, _) = self.swap.turn_shape();
        let row_step = if way == Way::Turn { TURN / lanes } else { 1 };
        let units = match way {
            _ if by_outer => outer,
            Way::Rows | Way::Spread => d1,
            Way::Pack => d0,
            Way::Turn => d1.div_ceil(row_step),
        };
        let cores = crate::pick_cores(units, self.tune.core_units(), self.tune.max_cores());
        let planes = if by_outer { d1 } else { d1.div_ceil(cores) };
        let rows_d1 = match way {
            Way::Rows => d0 < planes,
            Way::Pack => false,
            Way::Turn | Way::Spread => true,
        };
        let split = match way {
            _ if by_outer => 0,
            Way::Rows if !rows_d1 => 1,
            _ => 2,
        };
        let (planes, rows) = if rows_d1 { (d0, d1) } else { (d1, d0) };
        let own = if split == 2 {
            rows.div_ceil(row_step).div_ceil(cores) * row_step
        } else {
            rows
        };
        let own_outer = if by_outer {
            outer.div_ceil(cores)
        } else {
            outer
        };
        let (o, p, r) = match way {
            Way::Rows => {
                let r = most.min(own);
                (if r == own { most / r } else { 1 }, 1, r)
            }
            Way::Turn => (1, lanes, even_part(own, most / TURN * row_step)),
            Way::Pack | Way::Spread => {
                let beats = inner / self.swap.unit(way);
                let least = self.tune.least_beats().div_ceil(beats);
                let r = even_part(own, (most / (planes * inner)).max(least));
                let p = even_part(planes, most / (r * inner));
                // More outer units need equal rows in all cores.
                let whole = r == own && p == planes && (split != 2 || own * cores == rows);
                (if whole { most / (r * p * inner) } else { 1 }, p, r)
            }
        };
        Tiles {
            way,
            cores,
            rows_d1,
            split,
            o: o.clamp(1, own_outer),
            p,
            r: if way == Way::Turn {
                r.next_multiple_of(row_step)
            } else {
                r
            },
            w: tile_w,
            row_step,
        }
    }

    /// Whether a pack stores each column alone.
    fn single(&self, t: &Tiles) -> bool {
        let line = t.r * self.swap.inner * elem_bytes(self.swap.kinds[1]);
        self.way == Way::Pack && (t.o > 1 || line >= self.tune.line_bytes())
    }

    /// The fastest tile size that fits, and its cycles.
    fn first_tile(&self, tile_w: usize, bufs: usize) -> Option<[usize; 2]> {
        let most = match self.way {
            Way::Rows => self.tune.tile_r(),
            _ => self.tune.tile_cells(),
        };
        fastest(most, |size| self.cycles([size, tile_w, bufs]))
    }

    /// Cycles with the most buffers that fit.
    fn least_cycles(&self) -> usize {
        let (width, mut bufs) = self.most();
        while bufs > 0 {
            if let Some([_, cycles]) = self.first_tile(width, bufs) {
                return cycles;
            }
            bufs /= 2;
        }
        usize::MAX
    }

    /// Estimated cycles of the slowest core, if the tiles fit.
    fn cycles(&self, [most, width, bufs]: [usize; 3]) -> Option<usize> {
        let (s, t) = (self.swap, self.tiles(most, width));
        let [from, to] = s.kinds.map(elem_bytes);
        let line = match self.way {
            Way::Rows => s.inner.min(width),
            _ => s.inner,
        };
        let planes = if t.rows_d1 { s.d0 } else { s.d1 };
        let cells = t.o * t.r * t.p.min(planes) * line;
        let convert = usize::from(from != to);
        // Output tiles in OCM for each step.
        let copies = match self.way {
            Way::Rows => convert,
            Way::Pack => 1 + convert,
            Way::Turn => 2,
            Way::Spread => 1,
        };
        if bufs * cells * (from + copies * to) > OCM_BYTES {
            return None;
        }
        let (run, lane) = (t.r * s.inner, t.p * s.inner);
        let plane = if t.p == planes { t.r * lane } else { lane };
        let unit = s.unit(self.way);
        let base = Tile {
            loads: 1,
            stores: 1,
            bytes: cells * (from + to),
            ..Tile::default()
        };
        let tile = match self.way {
            Way::Rows => Tile {
                load: load(cells * from, line * from),
                store: store(1, cells * to, line * to),
                ..base
            },
            Way::Pack => {
                let stores = if self.single(&t) { t.p } else { 1 };
                Tile {
                    load: load(cells * from, plane * from),
                    stores,
                    store: store(stores, cells * to, run * to),
                    jobs: t.p,
                    beats: cells / unit,
                    ..base
                }
            }
            Way::Spread => Tile {
                load: load(cells * from, run * from),
                store: store(1, cells * to, plane * to),
                jobs: lane / unit,
                beats: cells / unit * (unit * from.max(to)).div_ceil(BEAT),
                ..base
            },
            Way::Turn => {
                let (lanes, turns) = s.turn_shape();
                let run = if turns == 3 { 64 } else { 16 };
                let (skip, tiles) = ((t.row_step / run).max(1), t.r / t.row_step);
                let packs = if skip > 1 { skip } else { 0 };
                let wide = if lanes == s.d0 {
                    run * lanes
                } else {
                    s.d0.min(lanes)
                };
                Tile {
                    loads: lanes,
                    load: load(cells * from, run * from),
                    stores: skip,
                    store: store(skip, cells * to, wide * to),
                    jobs: tiles * turns + packs,
                    beats: tiles * (turns * TURN / 8 + packs.min(1) * t.row_step),
                    ..base
                }
            }
        };
        let costs = Costs {
            job: self.tune.job_cycles(),
            code: self.tune.code_cycles(),
            segment: self.tune.segment_cycles(),
            pass: self.tune.pass_cycles(),
        };
        let unrolled = t.steps(self, bufs).1.unrolled();
        Some(tile.cycles(costs, t.cores, [t.most_steps(s), bufs, unrolled]))
    }
}

impl Tiles {
    /// Outer units, planes and rows of each core.
    fn parts(&self, s: &Swap) -> Vec<[usize; 3]> {
        let (planes, rows) = if self.rows_d1 {
            (s.d0, s.d1)
        } else {
            (s.d1, s.d0)
        };
        let mut own = Vec::with_capacity(self.cores);
        for core in 0..self.cores {
            let mut part = [s.outer, planes, rows];
            let step = if self.split == 2 { self.row_step } else { 1 };
            let units = part[self.split].div_ceil(step);
            let end = ((core + 1) * units / self.cores * step).min(part[self.split]);
            part[self.split] = end - core * units / self.cores * step;
            own.push(part);
        }
        own
    }

    fn blocks(&self, [o, p, r]: [usize; 3]) -> [usize; 3] {
        [o.div_ceil(self.o), p.div_ceil(self.p), r.div_ceil(self.r)]
    }

    /// Steps of the core with the most steps.
    fn most_steps(&self, s: &Swap) -> usize {
        let lines = s.inner.div_ceil(self.w);
        let lines = if self.way == Way::Rows { lines } else { 1 };
        let steps = |part| self.blocks(part).iter().product::<usize>() * lines;
        self.parts(s).into_iter().map(steps).fold(1, usize::max)
    }

    /// The loop over the longer axis, and its steps.
    fn steps(&self, plan: &Plan, bufs: usize) -> (bool, Steps) {
        let s = plan.swap;
        let lines = if self.way == Way::Rows {
            s.inner.div_ceil(self.w)
        } else {
            1
        };
        let own = self.parts(s);
        let (mut most_o, mut most_r) = (0, 0);
        for &part in &own {
            let [o, _, r] = self.blocks(part);
            (most_o, most_r) = (most_o.max(o), most_r.max(r));
        }
        let by_outer = most_o >= most_r;
        let (mut cores, mut sub) = (Vec::with_capacity(self.cores), 1);
        for part in own {
            let [o, p, r] = self.blocks(part);
            let (full, each) = if by_outer {
                (part[0] / self.o, p * r * lines)
            } else {
                (part[2] / self.r, o * p * lines)
            };
            cores.push((full, o * p * r * lines));
            sub = sub.max(each);
        }
        let [from, to] = s.kinds.map(|kind| s.inner * elem_bytes(kind));
        let strides = match (by_outer, self.rows_d1) {
            (true, _) => [from, to].map(|cell| self.o * s.d0 * s.d1 * cell),
            (false, false) => [self.r * s.d1 * from, self.r * to],
            (false, true) => [self.r * from, self.r * s.d0 * to],
        };
        let jobs = match self.way {
            Way::Rows => 2,
            Way::Pack => 2 + self.p,
            Way::Spread => 2 + self.p * s.inner / s.unit(self.way),
            Way::Turn => 2 + s.turn_shape().1,
        };
        let steps = Steps {
            cores,
            sub,
            bufs,
            parts: 1,
            strides: [strides[0], strides[1], 0],
            part_strides: [0; 3],
            step_bytes: jobs * plan.tune.job_bytes(),
        };
        (by_outer, steps)
    }

    fn build(
        &self,
        tree: &Tree,
        range: Range,
        plan: &Plan,
        bufs: usize,
    ) -> Option<(&'static str, Passes)> {
        let s = plan.swap;
        let (by_outer, steps) = self.steps(plan, bufs);
        // Copies of fp32 and u32 have the same bits.
        let kinds = match (self.way, s.kinds) {
            (Way::Rows | Way::Pack, [1, 1]) => [2, 2],
            (_, kinds) => kinds,
        };
        let params = [
            ("n_cores", self.cores),
            ("way", self.way as usize),
            ("elem_a", kinds[0]),
            ("elem_out", kinds[1]),
            ("outer", s.outer),
            ("d0", s.d0),
            ("d1", s.d1),
            ("inner", s.inner),
            ("rows_d1", usize::from(self.rows_d1)),
            ("split", self.split),
            ("loop_outer", usize::from(by_outer)),
            ("tile_o", self.o),
            ("tile_p", self.p),
            ("tile_r", self.r),
            (
                "tile_w",
                if self.way == Way::Rows {
                    self.w
                } else {
                    s.inner
                },
            ),
            ("unit", s.unit(self.way)),
            ("single", usize::from(plan.single(self))),
            ("row_step", self.row_step),
            ("turns", s.turn_shape().1),
        ];
        steps.build(tree, range, &KERNEL, &params, &[])
    }
}
