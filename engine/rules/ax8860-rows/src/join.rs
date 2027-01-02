//! Joins of two inputs that store long lines.

use crate::cost::{BEAT, Costs, Tile, fastest, load, store};
use crate::permute::{elem_bytes, even_part};
use crate::view::{KERNEL, ViewTune};
use tessera_ax8860_axk::{OCM_BYTES, Passes, Steps, core_part, largest_tiles};
use tessera_lower::Tree;

/// Rows of two inputs that become one row each.
pub(crate) struct Join<'a> {
    pub outer: usize,
    /// Row elements of both inputs and the output.
    pub widths: [usize; 3],
    /// Element codes of both inputs and the output.
    pub kinds: [usize; 3],
    pub cores: usize,
    pub tune: &'a ViewTune<'a>,
}

impl Join<'_> {
    /// Bytes of a row of both inputs and the output.
    fn row_bytes(&self) -> [usize; 3] {
        [0, 1, 2].map(|i| self.widths[i] * elem_bytes(self.kinds[i]))
    }

    /// Rows from one aligned row to the next.
    fn period(&self) -> usize {
        let rows = self
            .row_bytes()
            .map(|row| BEAT >> row.trailing_zeros().min(5));
        rows.into_iter().fold(1, usize::max)
    }

    /// Elements that share a beat in all tiles.
    fn beat(&self) -> usize {
        BEAT / self.kinds.map(elem_bytes).into_iter().fold(1, usize::max)
    }

    /// Jobs and beats to copy the rows of one period.
    fn parts(&self) -> [usize; 2] {
        let (period, beat) = (self.period(), self.beat());
        let out_w = self.widths[2];
        let (mut jobs, mut beats) = (0, 0);
        for (w, off) in [(self.widths[0], 0), (self.widths[1], self.widths[0])] {
            for row in 0..period {
                let from = (row * w).next_multiple_of(beat) - row * w;
                let at = row * out_w + off;
                let to = at.next_multiple_of(beat) - at;
                let (first, second) = (from.min(to).min(w), from.max(to).min(w));
                let parts = if from == to {
                    let whole = (w - first) / beat;
                    beats += whole;
                    let rest = w - first - whole * beat;
                    [first, whole, rest].map(|n| n.min(1)).iter().sum()
                } else {
                    let (left, right) = (w - first, w - second);
                    first.min(1) + left.div_ceil(beat) + right.div_ceil(beat)
                };
                jobs += parts;
                beats += if from == to {
                    first.min(1) + ((w - first) % beat).min(1)
                } else {
                    parts
                };
            }
        }
        [jobs, beats]
    }

    fn own(&self) -> usize {
        self.outer.div_ceil(self.cores)
    }

    /// Rows of a tile with about `cells` elements.
    fn rows(&self, cells: usize) -> usize {
        let most = cells / self.widths[2];
        even_part(self.own(), most).next_multiple_of(self.period())
    }

    fn steps(&self, rows: usize, bufs: usize, jobs: usize) -> Steps {
        let part = |core| core_part(self.outer, self.cores, core);
        Steps {
            cores: (0..self.cores)
                .map(|core| (part(core) / rows, part(core).div_ceil(rows)))
                .collect(),
            sub: 1,
            bufs,
            parts: 1,
            strides: {
                let [a, b, out] = self.row_bytes();
                [a, out, b].map(|row| rows * row)
            },
            part_strides: [0; 3],
            step_bytes: (3 + jobs) * self.tune.job_bytes(),
        }
    }

    fn costs(&self) -> Costs {
        Costs {
            job: self.tune.job_cycles(),
            code: self.tune.code_cycles(),
            segment: self.tune.segment_cycles(),
            pass: self.tune.pass_cycles(),
        }
    }

    /// Estimated cycles of a join, if the tiles fit.
    fn cycles(&self, cells: usize, bufs: usize) -> Option<usize> {
        let (rows, [a, b, out]) = (self.rows(cells), self.row_bytes());
        if bufs * rows * (a + b + out) > OCM_BYTES {
            return None;
        }
        let [jobs, beats] = self.parts();
        let tile = Tile {
            loads: 2,
            load: load(rows * a, rows * a) + load(rows * b, rows * b),
            stores: 1,
            store: store(1, rows * out, rows * out),
            jobs,
            beats: beats * rows / self.period(),
            bytes: rows * (a + b + out),
        };
        let unrolled = self.steps(rows, bufs, jobs).unrolled();
        let steps = [self.own().div_ceil(rows), bufs, unrolled];
        let mut costs = self.costs();
        // Each segment loads the factor of the units.
        costs.segment += costs.job;
        Some(tile.cycles(costs, self.cores, steps))
    }

    /// Estimated cycles of copies that store short lines.
    fn short_cycles(&self) -> usize {
        let (bufs, width) = (self.tune.bufs(), self.tune.tile_w());
        let out = elem_bytes(self.kinds[2]);
        let sub = self.widths[0].div_ceil(width) + self.widths[1].div_ceil(width);
        let rows = self.tune.rows(self.own(), sub, bufs);
        let (mut costs, mut cycles) = (self.costs(), 0);
        // Both inputs share the segments.
        costs.segment /= 2;
        let bufs = bufs.div_ceil(2);
        for i in 0..2 {
            let (w, kind) = (self.widths[i], self.kinds[i]);
            let line = w.min(width);
            let cells = rows * line;
            let convert = usize::from(kind != self.kinds[2]);
            let tile = Tile {
                loads: 1,
                load: load(cells * elem_bytes(kind), line * elem_bytes(kind)),
                stores: 1,
                store: store(1, cells * out, line * out),
                jobs: convert,
                beats: convert * cells / self.beat(),
                bytes: cells * (elem_bytes(kind) + out),
            };
            let steps = self.own().div_ceil(rows) * w.div_ceil(line);
            cycles += tile.cycles(costs, self.cores, [steps, bufs, steps.min(4 * bufs)]);
        }
        cycles
    }

    fn first_tile(&self, bufs: usize) -> Option<[usize; 2]> {
        fastest(self.tune.join_cells(), |cells| self.cycles(cells, bufs))
    }

    /// Whether long lines are faster than short lines.
    pub fn saves(&self) -> bool {
        let mut bufs = self.tune.join_bufs();
        while bufs > 0 {
            if let Some([_, cycles]) = self.first_tile(bufs) {
                return cycles < self.short_cycles();
            }
            bufs /= 2;
        }
        false
    }

    /// The kernel text and its passes.
    pub fn build(&self, tree: &Tree) -> Option<(&'static str, Passes)> {
        let [jobs, _] = self.parts();
        largest_tiles(
            tree,
            [1, 1],
            self.tune.join_bufs(),
            |_, bufs| self.first_tile(bufs).map_or(0, |[cells, _]| cells),
            |range, [_, bufs, cells]| {
                let rows = self.rows(cells);
                let params = [
                    ("n_cores", self.cores),
                    ("mode", 1),
                    ("join", 1),
                    ("elem_a", self.kinds[0]),
                    ("elem_b", self.kinds[1]),
                    ("elem_out", self.kinds[2]),
                    ("outer", self.outer),
                    ("src_w", self.widths[0]),
                    ("d0", self.widths[1]),
                    ("dst_w", self.widths[2]),
                    ("period", self.period()),
                    ("beat", self.beat()),
                    ("tile_r", rows),
                ];
                self.steps(rows, bufs, jobs)
                    .build(tree, range, &KERNEL, &params, &[])
            },
        )
    }
}
