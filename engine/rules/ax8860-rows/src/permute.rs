//! Programs that exchange two blocks of axes.

use tessera_ax8860_axk::{Axk, Range, STEPS_AXK, Steps, largest_tiles};
use tessera_lower::{Tree, plan_target};

static KERNEL: Axk = Axk::including(include_str!("permute.axk"), &[("steps.axk", STEPS_AXK)]);
/// Elements of one turned tile.
const TURN: usize = 512;
/// Bytes of one OCM beat.
const BEAT: usize = 32;
/// Copy tile alignment in elements.
const LINE_STEP: usize = 16;

tessera_lower::knob_table! {
    kernel "ax8860_permute" as PermuteTune;
    // Rows grouped into one 2D transfer.
    tile_r = 512, knob 1..=65536;
    // Contiguous elements copied per transfer.
    tile_w = 4096, knob 16..=65536;
    // Row tiles in one segment.
    bufs = 4, knob 1..=64;
    // Most elements of a packed or turned tile.
    tile_cells = 16384, knob 512..=1048576;
    // Elements of a tile too small to divide.
    least_cells = 2048, knob 1..=1048576;
    // Packed or turned tiles in one segment.
    cell_bufs = 16, knob 1..=64;
    // Start cycles of one unit job.
    job_cycles = 96, knob 1..=4096;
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
    /// Packs of each output column.
    Pack,
    /// Transposes of small tiles.
    Turn,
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
    turns: usize,
}

/// Bytes of an element code.
pub(crate) fn elem_bytes(kind: usize) -> usize {
    if kind == 0 { 2 } else { 4 }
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
    pub fn compile(&self, tree: &Tree) -> Option<(&'static str, usize)> {
        let tune = PermuteTune::at(&tree.knobs, plan_target(tree, self.outer));
        let mut ways = vec![Way::Rows, Way::Pack, Way::Turn];
        ways.retain(|&way| self.can(way));
        ways.sort_by_key(|&way| self.cycles(way, &tune));
        ways.into_iter().find_map(|way| {
            let (width, bufs) = match way {
                Way::Rows => (
                    tune.tile_w().min(self.inner.next_multiple_of(LINE_STEP)),
                    tune.bufs(),
                ),
                _ => (LINE_STEP, tune.cell_bufs()),
            };
            largest_tiles(
                tree,
                [width, LINE_STEP],
                bufs,
                |width, bufs| first_tile(self, way, width, bufs, &tune),
                |range, [width, bufs, most]| {
                    let tiles = self.tiles(way, most, width, &tune);
                    tiles.build(tree, range, self, bufs, &tune)
                },
            )
        })
    }

    fn cells(&self) -> usize {
        self.outer * self.d0 * self.d1 * self.inner
    }

    fn can(&self, way: Way) -> bool {
        let unit = self.inner * elem_bytes(self.kinds[1]);
        match way {
            Way::Rows => true,
            Way::Pack => unit < BEAT && BEAT.is_multiple_of(unit),
            Way::Turn => self.inner == 1,
        }
    }

    /// Lanes of a turned tile along `d0`, and its turns.
    fn turn_shape(&self) -> (usize, usize) {
        let lanes = self.d0.next_power_of_two();
        if lanes <= 8 {
            (lanes.max(2), 3)
        } else {
            (lanes.min(32), 2)
        }
    }

    /// Estimated cycles of `way` on one core.
    fn cycles(&self, way: Way, tune: &PermuteTune) -> usize {
        let (cells, start) = (self.cells(), tune.job_cycles());
        let (jobs, beats) = match way {
            Way::Rows => {
                let lines = self.inner.div_ceil(tune.tile_w());
                let planes = self.outer * self.d0.min(self.d1) * lines;
                let line = (self.inner * elem_bytes(self.kinds[1])).div_ceil(BEAT);
                (2 * planes, self.outer * self.d0 * self.d1 * line)
            }
            Way::Pack => {
                let tiles = cells.div_ceil(tune.tile_cells());
                (tiles * (1 + 2 * self.d1), cells / self.inner / 4)
            }
            Way::Turn => {
                let (lanes, turns) = self.turn_shape();
                let tiles = self.outer * self.d0.div_ceil(lanes) * self.d1.div_ceil(TURN / lanes);
                (
                    tiles * turns + 2 * lanes,
                    tiles * (TURN * turns / 8 + TURN / lanes) / 4,
                )
            }
        };
        jobs * start / 4 + beats
    }

    fn tiles(&self, way: Way, most: usize, tile_w: usize, tune: &PermuteTune) -> Tiles {
        let Self {
            outer,
            d0,
            d1,
            inner,
            ..
        } = *self;
        let (lanes, turns) = self.turn_shape();
        let row_step = if way == Way::Turn { TURN / lanes } else { 1 };
        let cores_of = |units| crate::pick_cores(units, tune.core_units(), tune.max_cores());
        let units = match way {
            _ if outer >= 4 => outer,
            Way::Rows => d1,
            Way::Pack => d0,
            Way::Turn => d1.div_ceil(row_step),
        };
        let cores = cores_of(units);
        let by_outer = outer >= 4;
        let planes = if by_outer { d1 } else { d1.div_ceil(cores) };
        let rows_d1 = way == Way::Turn || (way == Way::Rows && d0 < planes);
        let split = match way {
            _ if by_outer => 0,
            Way::Rows if !rows_d1 => 1,
            _ => 2,
        };
        let rows = if rows_d1 { d1 } else { d0 };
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
            Way::Rows => (1, 1, most.min(own)),
            Way::Pack => {
                let parts = own.div_ceil((most / (d1 * inner)).max(1));
                let r = own.div_ceil(parts);
                let o = if r == own { most / (r * d1 * inner) } else { 1 };
                (o.clamp(1, own_outer), d1, r)
            }
            Way::Turn => {
                let units = own.div_ceil(row_step);
                let parts = units.div_ceil((most / TURN).max(1));
                (1, lanes, units.div_ceil(parts) * row_step)
            }
        };
        Tiles {
            way,
            cores,
            rows_d1,
            split,
            o,
            p,
            r,
            w: tile_w,
            row_step,
            turns,
        }
    }
}

impl Tiles {
    /// The loop over the longer axis, and its steps.
    fn steps(&self, s: &Swap, bufs: usize, tune: &PermuteTune) -> (bool, Steps) {
        let (planes, rows) = if self.rows_d1 {
            (s.d0, s.d1)
        } else {
            (s.d1, s.d0)
        };
        let lines = s.inner.div_ceil(self.w);
        // Outer units, planes and rows of each core.
        let mut own = Vec::with_capacity(self.cores);
        for core in 0..self.cores {
            let mut part = [s.outer, planes, rows];
            let step = if self.split == 2 { self.row_step } else { 1 };
            let units = part[self.split].div_ceil(step);
            let end = ((core + 1) * units / self.cores * step).min(part[self.split]);
            part[self.split] = end - core * units / self.cores * step;
            own.push(part);
        }
        let blocks =
            |[o, p, r]: [usize; 3]| [o.div_ceil(self.o), p.div_ceil(self.p), r.div_ceil(self.r)];
        let most = own.iter().map(|&part| blocks(part));
        let (most_o, most_r) = most.fold((0, 0), |(o, r), [bo, _, br]| (o.max(bo), r.max(br)));
        let by_outer = most_o >= most_r;
        let (mut cores, mut sub) = (Vec::with_capacity(self.cores), 1);
        for part in own {
            let [o, p, r] = blocks(part);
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
            Way::Pack => 1 + 2 * s.d1,
            Way::Turn => 2 + self.turns,
        };
        let steps = Steps {
            cores,
            sub,
            bufs,
            parts: 1,
            strides: [strides[0], strides[1], 0],
            part_strides: [0; 3],
            step_bytes: jobs * tune.job_bytes(),
        };
        (by_outer, steps)
    }
}

impl Tiles {
    fn build(
        &self,
        tree: &Tree,
        range: Range,
        s: &Swap,
        bufs: usize,
        tune: &PermuteTune,
    ) -> Option<(&'static str, usize)> {
        let (by_outer, steps) = self.steps(s, bufs, tune);
        // Copies of fp32 and u32 have the same bits.
        let kinds = match (self.way, s.kinds) {
            (Way::Turn, [from, to]) => [from.min(1), to.min(1)],
            (_, [1, 1]) => [2, 2],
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
            ("tile_w", self.w),
            ("row_step", self.row_step),
            ("turns", self.turns),
        ];
        steps.build(tree, range, &KERNEL, &params, &[])
    }
}

/// The largest tile that still overlaps loads and stores.
fn first_tile(s: &Swap, way: Way, tile_w: usize, bufs: usize, tune: &PermuteTune) -> usize {
    let (most, least) = match way {
        Way::Rows => (tune.tile_r(), 1),
        _ => (tune.tile_cells(), tune.least_cells()),
    };
    let overlap = bufs.min(tune.bufs());
    let tiles = s.tiles(way, most, tile_w, tune);
    let steps = tiles.steps(s, bufs, tune).1.cores;
    let Some(few) = steps.iter().map(|&(_, steps)| steps).max() else {
        return most;
    };
    if few >= overlap {
        return most;
    }
    let size = match way {
        Way::Rows => return tiles.r.div_ceil(overlap),
        Way::Pack => tiles.o * tiles.r * s.d1 * s.inner,
        Way::Turn => tiles.r * tiles.p,
    };
    size.div_ceil(overlap.div_ceil(few)).max(least)
}
