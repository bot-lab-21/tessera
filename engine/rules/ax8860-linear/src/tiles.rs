//! Matmul kernels that keep tiles of rows in OCM.

use crate::cost::{BEAT_BYTES, DRAM_PERIOD, OCM_MAIN, SIM_COST, channel_factor, line_bytes};
use crate::matmul::{JOB_OUTPUTS, Kind, MAX_ROWS, QUANT_PARTS, Site};
use tessera_ax8860_axk::{AxKernel, Axk, Const, KeptKernel};
use tessera_lower::form::Load as Stored;
use tessera_lower::{Kernel, Tree, plan_target};

const SRC_TILES: &str = include_str!("matmul_tiles.axk");
static KERNEL: Axk = Axk::including(SRC_TILES, &[QUANT_PARTS]);

/// Output elements of one SDMA beat.
const OUT_STEP: usize = 16;
/// Cores of a tile kernel.
const CORES: usize = 4;
/// CONV and TENG units of a core.
const UNITS: usize = 4;
/// Cycles of a segment that starts all cores together.
const EXCHANGE: f64 = 800.0;
/// Words of one line of the tile table.
const STEP_WORDS: usize = 8;
/// OCM bytes for the microcode of one segment.
pub(crate) const CODE_BYTES: usize = 0x65c00 - 0x800;

tessera_lower::knob_table! {
    kernel "maix2027_matmul_tiles" as TileTune;
    // Fewest rows that use tiles.
    least_rows = 16, knob 4..=1048576;
    // Plans that each round simulates.
    tries = 4, knob 1..=256;
    // Percent of the best time that an estimate can have.
    margin_pct = 120, knob 100..=1000;
    // Percent of the best time for the next center.
    close_pct = 101, knob 100..=1000;
    // Rows of one tile.
    rows, knob 1..=1024, unset;
    // Outputs of one tile.
    outputs, knob 1..=1048576, unset;
    // Inputs of one CONV pass.
    pass_in, knob 128..=1536, unset;
    // Passes of one weight load.
    joined, knob 1..=1024, unset;
    // Products that divide the rows of a tile.
    row_parts, knob 1..=4, unset;
    // SDMA units that load one pass of inputs.
    x_units, knob 1..=2, unset;
    // 1 if each core starts at other inputs.
    turned_cores, knob 0..=1, unset;
    // Products between the first products of two cores.
    product_shift, knob 0..=1048575, unset;
    // Fewest cycles of kernels whose cores start together.
    least_together = 40000, knob 0..=1048576;
    // Score of shorter kernels in percent of their time.
    short_pct = 110, knob 100..=1000;
    // Most weight loads in OCM.
    buffers = 8, knob 2..=1024;
    // Most weight loads that start before their products.
    ahead = 5, knob 1..=1023;
    // Most BF16 products in OCM before their sum.
    pieces = 8, knob 1..=1024;
    // Most input passes in OCM after those of one load.
    x_ahead = 3, knob 0..=1024;
    // Most output tiles in OCM.
    out_ring = 6, knob 1..=1024;
}

/// A matmul with weights in DRAM.
struct Tiled<'a> {
    site: &'a Site,
    kind: Kind,
    fp32_inputs: bool,
    fp32_results: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Plan {
    rows: usize,
    outputs: usize,
    pass_in: usize,
    joined: usize,
    buffers: usize,
    ahead: usize,
    x_buffers: usize,
    out_ring: usize,
    row_parts: usize,
    pieces: usize,
    x_units: usize,
    turned: bool,
    product_shift: usize,
    together: bool,
}

impl Plan {
    fn tile(&self) -> [usize; 4] {
        [self.rows, self.outputs, self.pass_in, self.joined]
    }

    fn same_tile(&self, other: &Self) -> bool {
        self.tile() == other.tile()
    }

    /// True if at most one choice differs, without `x_units`.
    fn is_near(&self, other: &Self) -> bool {
        let mut changes = usize::from(self.row_parts != other.row_parts);
        for (a, b) in self.tile().into_iter().zip(other.tile()) {
            changes += usize::from(a != b);
        }
        changes <= 1
    }
}

/// Part sizes that divide `whole`, from large to small.
fn part_sizes(whole: usize, most: usize, step: usize) -> Vec<usize> {
    let mut sizes = Vec::new();
    for parts in 1..=whole.div_ceil(step) {
        let size = if parts == 1 {
            whole
        } else {
            whole.div_ceil(parts).next_multiple_of(step)
        };
        if size <= most && sizes.last() != Some(&size) {
            sizes.push(size);
        }
    }
    sizes
}

impl Tiled<'_> {
    /// Code bytes and scale bytes of one output.
    fn weight_row(&self) -> (usize, usize) {
        match self.kind {
            Kind::Bf16 => (2 * self.site.k, 0),
            Kind::Mxfp8p => (self.site.k, self.site.k / 32),
            Kind::Nvfp4p => (self.site.k / 2, self.site.k / 16),
            _ => (self.site.k / 2, self.site.k / 32),
        }
    }

    fn in_bytes(&self) -> usize {
        if self.fp32_inputs { 4 } else { 2 }
    }

    fn out_bytes(&self) -> usize {
        if self.fp32_results { 4 } else { 2 }
    }

    fn tiles(&self, p: &Plan) -> usize {
        self.site.batches * self.site.m.div_ceil(p.rows) * self.site.n.div_ceil(p.outputs)
    }

    /// True if two cores store the same rows and outputs.
    fn shares_results(&self, rows: usize, outputs: usize) -> bool {
        let Site { batches, m, n, .. } = *self.site;
        let (down, across) = (m.div_ceil(rows), n.div_ceil(outputs));
        let tiles = batches * down * across;
        let core = |tile: usize| ((tile + 1) * CORES - 1) / tiles;
        for batch in 0..batches {
            let end = (batch + 1) * down * across;
            if !m.is_multiple_of(rows) && down > 1 {
                for tile in end - across..end {
                    if core(tile) != core(tile - across) {
                        return true;
                    }
                }
            }
            if !n.is_multiple_of(outputs) && across > 1 {
                for row in 0..down {
                    let tile = end - 1 - row * across;
                    if core(tile) != core(tile - 1) {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// CONV passes and weight loads of one product.
    fn loads(&self, p: &Plan) -> (usize, usize) {
        let parts = self.site.k.div_ceil(p.pass_in);
        (parts, parts.div_ceil(p.joined))
    }

    /// Approximate microcode bytes of `p`.
    fn code(&self, p: &Plan) -> usize {
        let (parts, loads) = self.loads(p);
        let (load, pass, job) = self.kind.code_bytes();
        p.outputs.div_ceil(JOB_OUTPUTS) * (loads * load + parts * (pass + job * p.row_parts))
    }

    /// OCM bytes that the tensors of `p` need.
    fn ocm(&self, p: &Plan) -> usize {
        let products = p.outputs.div_ceil(JOB_OUTPUTS);
        let parts = self.site.k.div_ceil(p.pass_in);
        let slots = products.min(p.out_ring);
        let held = if parts > p.joined { products } else { slots };
        let (code, scale) = self.weight_row();
        let load_in = (p.pass_in * p.joined).min(self.site.k);
        let x = p.x_buffers * p.rows * p.pass_in * 2;
        let wide = if self.fp32_inputs {
            2 * p.rows * p.pass_in * 4
        } else {
            0
        };
        let results = slots * p.rows * JOB_OUTPUTS * self.out_bytes();
        let part = p.rows.div_ceil(p.row_parts) * JOB_OUTPUTS * 4;
        let mut sums = 0;
        if parts > 1 {
            sums = held * p.row_parts * part;
            if self.kind == Kind::Bf16 {
                sums += p.pieces * part;
            }
        }
        if self.kind == Kind::Nvfp4p {
            sums += slots * p.rows * JOB_OUTPUTS * 4;
        }
        // Codes, scales, and the scales in three other layouts.
        let prep = match self.kind {
            Kind::Bf16 => 0,
            Kind::Mxfp8p => 16 * scale * p.pass_in / self.site.k,
            _ => 6 * scale * p.pass_in / self.site.k,
        };
        let weights = (code + scale) * load_in / self.site.k + prep;
        x + wide + results + sums + p.buffers * weights * JOB_OUTPUTS
    }

    /// Cycles of `p` on the slowest core.
    fn estimate(&self, p: &Plan) -> f64 {
        let sim = SIM_COST;
        let (parts, loads) = self.loads(p);
        let products = p.outputs.div_ceil(JOB_OUTPUTS);
        let slots = products.min(p.out_ring);
        let (code, scale) = self.weight_row();
        let pass_in = self.site.k as f64 / parts as f64;
        let part_rows = p.rows as f64 / p.row_parts as f64;
        let chains = if loads == 1 { slots } else { products } * p.row_parts;
        let lanes = UNITS.min(chains) as f64;
        let jobs = (products * parts * p.row_parts) as f64;
        // Weights load while the job before them runs.
        let columns = (JOB_OUTPUTS * (code + 4 * scale)) as f64 / parts as f64;
        let load = columns / BEAT_BYTES as f64 + 3.0 * sim.unit_latency;
        let job = (part_rows * pass_in * 2.0 / BEAT_BYTES as f64 + sim.conv_latency).max(load);
        let mut compute = jobs * job / lanes;
        let mut sum = 0.0;
        if self.kind == Kind::Bf16 && parts > 1 {
            sum = part_rows * (JOB_OUTPUTS * 4 / BEAT_BYTES) as f64 + sim.unit_latency;
            compute = compute
                .max(jobs * (job + sum) / p.pieces as f64)
                .max(jobs * sum / lanes);
        }
        let rate = sim.core_rate(CORES);
        let width = JOB_OUTPUTS.min(p.outputs);
        let x_stride = self.site.k * self.in_bytes();
        let busy = self.conflict(
            p,
            x_stride,
            p.pass_in * self.in_bytes(),
            p.joined,
            3 - p.x_units,
        );
        let x_bytes = line_bytes(&sim, p.rows, x_stride / parts) * busy;
        let x_pass = x_bytes / rate.min(sim.sdma_port_bytes * p.x_units as f64);
        let w_line = code * (p.pass_in * p.joined).min(self.site.k) / self.site.k;
        let mut w_load =
            line_bytes(&sim, width, code / loads) * self.conflict(p, code, w_line, 1, 1);
        if scale > 0 {
            w_load += line_bytes(&sim, width, scale / loads);
        }
        w_load /= rate;
        let store = line_bytes(&sim, p.rows, width * self.out_bytes()) / rate;
        let groups = (products * loads) as f64;
        let dram = x_bytes / rate * parts as f64 + w_load * groups + store * products as f64;
        // Each output slot waits for its job and its store.
        let store = store * self.store_conflict(p.rows, p.outputs, p.product_shift);
        let turns = products as f64 / slots as f64;
        let ring = turns * (job * p.row_parts.div_ceil(UNITS) as f64 + sum + store)
            - products as f64 * p.row_parts as f64 * job / lanes;
        // The loads ahead hide the time of one load.
        let hidden = p.ahead as f64 * (p.joined * p.row_parts) as f64 * job / lanes;
        let wait = (x_pass + w_load - hidden).max(0.0) * (loads - 1) as f64;
        let start = x_pass + w_load + sim.conv_latency;
        let tail = store * products.min(2) as f64 + ring.max(0.0);
        let passes = self.tiles(p).div_ceil(CORES) as f64;
        // Close rates of both units delay each other.
        let both = (compute.powi(4) + dram.powi(4)).powf(0.25);
        passes * (both + start + tail + wait) + self.code(p) as f64 / sim.idma_bytes
    }

    /// Least `estimate` of plans with such tiles.
    fn least(&self, rows: usize, outputs: usize) -> f64 {
        let Site {
            batches, m, n, k, ..
        } = *self.site;
        let passes = (batches * m.div_ceil(rows) * n.div_ceil(outputs)).div_ceil(CORES);
        let (code, scale) = self.weight_row();
        let bytes = rows * k * self.in_bytes()
            + outputs * (code + scale)
            + rows * outputs * self.out_bytes();
        let beats = outputs.div_ceil(JOB_OUTPUTS) * rows * k * 2 / BEAT_BYTES;
        let dram = bytes as f64 / SIM_COST.core_rate(CORES);
        passes as f64 * dram.max((beats / UNITS) as f64)
    }

    /// Time factor of the lines that all cores load.
    fn conflict(&self, p: &Plan, stride: usize, line: usize, step: usize, each: usize) -> f64 {
        let (_, loads) = self.loads(p);
        let lines_in = stride.div_ceil(line);
        let mut lines = Vec::with_capacity(CORES * each);
        for core in 0..CORES {
            let turn = if p.turned { core * loads / CORES } else { 0 };
            for next in 0..each {
                let first = (turn * step + next) % lines_in * line;
                lines.push((first, line.min(stride - first)));
            }
        }
        channel_factor(stride, &lines)
    }

    /// Time factor of the results that all cores store.
    fn store_conflict(&self, rows: usize, outputs: usize, shift: usize) -> f64 {
        let across = self.site.n.div_ceil(outputs);
        let tiles = self.site.batches * self.site.m.div_ceil(rows) * across;
        let products = outputs.div_ceil(JOB_OUTPUTS);
        let line = JOB_OUTPUTS.min(outputs) * self.out_bytes();
        let mut lines = Vec::with_capacity(2 * CORES);
        for core in 0..CORES {
            let tile = core * tiles / CORES % across;
            let first = (tile * outputs).min(self.site.n - outputs) * self.out_bytes();
            for next in 0..2 {
                lines.push((first + (core * shift + next) % products * line, line));
            }
        }
        channel_factor(self.site.n * self.out_bytes(), &lines)
    }

    /// The shift of products with the least store conflict.
    fn product_shift(&self, rows: usize, outputs: usize) -> usize {
        let line = JOB_OUTPUTS * self.out_bytes();
        // Further shifts use the same channels again.
        let period = (DRAM_PERIOD / line).min(outputs.div_ceil(JOB_OUTPUTS));
        let mut best = (f64::INFINITY, 0);
        for shift in 0..period {
            let factor = self.store_conflict(rows, outputs, shift);
            if factor < best.0 {
                best = (factor, shift);
            }
        }
        best.1
    }

    /// Plans that fit, in order of their estimated time.
    fn plans(&self, tune: &TileTune, pass_max: usize, margin: f64) -> Vec<(f64, Plan)> {
        let only = |v: Option<usize>, all: Vec<usize>| v.map_or(all, |v| vec![v]);
        let mut passes = part_sizes(self.site.k, pass_max, self.kind.input_step());
        // Short passes lose time in the CONV latency.
        passes.retain(|&p| 2 * p >= pass_max.min(self.site.k));
        let passes = only(tune.pass_in(), passes);
        let heights = only(tune.rows(), part_sizes(self.site.m, MAX_ROWS, 1));
        let widths = only(
            tune.outputs(),
            part_sizes(self.site.n, self.site.n, JOB_OUTPUTS),
        );
        let mut tiles = Vec::new();
        for &rows in heights.iter().filter(|&&r| r <= self.site.m) {
            for &outputs in &widths {
                let even = self.site.n == outputs
                    || (outputs < self.site.n && (self.site.n - outputs).is_multiple_of(OUT_STEP));
                let count =
                    self.site.batches * self.site.m.div_ceil(rows) * self.site.n.div_ceil(outputs);
                if even && count >= CORES {
                    tiles.push((self.least(rows, outputs), rows, outputs));
                }
            }
        }
        tiles.sort_by(|a, b| a.0.total_cmp(&b.0));
        // Tiles that are much slower than the best are absent.
        let mut most = f64::INFINITY;
        let mut out: Vec<(f64, Plan)> = Vec::new();
        for (least, rows, outputs) in tiles {
            if least > most {
                break;
            }
            let first = out.len();
            for &pass_in in &passes {
                self.push_plans(tune, [rows, outputs, pass_in.min(self.site.k)], &mut out);
            }
            for (time, _) in &out[first..] {
                most = most.min(time * margin);
            }
        }
        out.sort_by(|a, b| a.0.total_cmp(&b.0));
        out
    }

    fn push_plans(
        &self,
        tune: &TileTune,
        [rows, outputs, pass_in]: [usize; 3],
        out: &mut Vec<(f64, Plan)>,
    ) {
        let parts = self.site.k.div_ceil(pass_in);
        let products = outputs.div_ceil(JOB_OUTPUTS);
        // Different pass orders must not store the same results.
        let apart = !self.shares_results(rows, outputs);
        let shift = tune.product_shift();
        let product_shift = shift.unwrap_or_else(|| self.product_shift(rows, outputs));
        let mut joins = vec![1, 2, 3, parts];
        joins.retain(|&j| j <= parts);
        joins.dedup();
        if let Some(joined) = tune.joined() {
            joins = vec![joined.min(parts)];
        }
        for joined in joins {
            let loads = parts.div_ceil(joined);
            let groups = products * loads;
            for row_parts in 1..=UNITS.min(rows) {
                if tune.row_parts().is_some_and(|r| r != row_parts) {
                    continue;
                }
                for x_units in 1..=2 {
                    if tune.x_units().is_some_and(|x| x != x_units) {
                        continue;
                    }
                    let want = Plan {
                        rows,
                        outputs,
                        pass_in,
                        joined,
                        buffers: tune.buffers().min(groups + 1).max(2),
                        ahead: 1,
                        x_buffers: (joined + tune.x_ahead()).min(loads * joined),
                        out_ring: tune.out_ring().min(products),
                        row_parts,
                        pieces: tune.pieces(),
                        x_units,
                        turned: apart && loads > 1 && tune.turned_cores() != Some(0),
                        product_shift,
                        together: false,
                    };
                    if let Some(mut plan) = self.shrink(want) {
                        plan.ahead = tune.ahead().min(plan.buffers - 1);
                        let cycles = self.estimate(&plan);
                        // Cores use different channels only while in step.
                        let differ = plan.turned || plan.product_shift > 0;
                        plan.together = differ && cycles >= tune.least_together() as f64;
                        out.push((cycles, plan));
                    }
                }
            }
        }
    }

    /// `p` with fewer buffers, if its tensors fit.
    fn shrink(&self, mut p: Plan) -> Option<Plan> {
        let least_x = p.x_buffers.min(p.joined + p.joined.min(2));
        // The buffers that cost the least time go first.
        for [pieces, x_buffers, buffers, out_ring] in [
            [6, least_x, 6, UNITS],
            [UNITS, least_x, 4, 2],
            [2, p.joined, 2, 1],
        ] {
            while self.ocm(&p) > OCM_MAIN {
                if self.kind == Kind::Bf16 && p.pieces > pieces {
                    p.pieces -= 1;
                } else if p.x_buffers > x_buffers {
                    p.x_buffers -= 1;
                } else if p.buffers > buffers {
                    p.buffers -= 1;
                } else if p.out_ring > out_ring {
                    p.out_ring -= 1;
                } else {
                    break;
                }
            }
        }
        (self.ocm(&p) <= OCM_MAIN && self.code(&p) <= CODE_BYTES).then_some(p)
    }

    /// Byte offsets of the tiles of each core.
    fn steps(&self, p: &Plan, passes: usize) -> Option<Vec<i32>> {
        let (code, scale) = self.weight_row();
        let header = if matches!(self.kind, Kind::Mxfp8p | Kind::Nvfp4p) {
            128
        } else {
            0
        };
        let (down, across) = (
            self.site.m.div_ceil(p.rows),
            self.site.n.div_ceil(p.outputs),
        );
        let tiles = self.tiles(p);
        let mut words = vec![0i32; CORES * (passes + 1) * STEP_WORDS];
        for (at, line) in words.as_chunks_mut::<STEP_WORDS>().0.iter_mut().enumerate() {
            let (core, turn) = (at / (passes + 1), at % (passes + 1));
            let tile = core * tiles / CORES + turn;
            if tile >= (core + 1) * tiles / CORES {
                line[STEP_WORDS - 1] = 1;
                continue;
            }
            let batch = tile / (down * across);
            let row =
                batch * self.site.m + (tile / across % down * p.rows).min(self.site.m - p.rows);
            let output = (tile % across * p.outputs).min(self.site.n - p.outputs);
            let stored = batch * self.site.stored_n + output;
            let offsets = [
                row * self.site.k * self.in_bytes(),
                header + stored * code,
                header + self.site.batches * self.site.stored_n * code + stored * scale,
                (row * self.site.n + output) * self.out_bytes(),
                (at + 1) * STEP_WORDS * 4,
            ];
            for (word, offset) in line.iter_mut().zip(offsets) {
                *word = i32::try_from(offset).ok()?;
            }
        }
        Some(words)
    }

    /// The kernel of `p`, if it compiles.
    fn build(&self, tree: &Tree, p: &Plan) -> Option<(&'static str, usize)> {
        let passes = self.tiles(p).div_ceil(CORES);
        let steps = if passes > 1 {
            self.steps(p, passes)?
        } else {
            vec![0; STEP_WORDS]
        };
        let consts = [
            ("scale_table", Const::Words(self.kind.scale_table())),
            ("tile_steps", Const::Words(steps)),
        ];
        let params = [
            ("n_cores", CORES),
            ("batches", self.site.batches),
            ("batch", self.site.m),
            ("inputs", self.site.k),
            ("outputs", self.site.n),
            ("stored_outputs", self.site.stored_n),
            ("format", self.kind.quant_format().unwrap_or(0)),
            ("fp32_inputs", usize::from(self.fp32_inputs)),
            ("fp32_results", usize::from(self.fp32_results)),
            ("rows", p.rows),
            ("tile_outputs", p.outputs),
            ("pass_in", p.pass_in),
            ("joined", p.joined),
            ("buffers", p.buffers),
            ("ahead", p.ahead),
            ("x_buffers", p.x_buffers),
            ("out_ring", p.out_ring),
            ("row_parts", p.row_parts),
            ("pieces", p.pieces),
            ("x_units", p.x_units),
            ("turned_cores", usize::from(p.turned)),
            ("product_shift", p.product_shift),
            ("together", usize::from(p.together)),
            ("passes", passes),
        ];
        let text = KERNEL.exact_with(tree, &params, &consts)?;
        Some((text, passes))
    }

    /// Kernel of `p`, and its cycles from one simulated pass.
    fn run(&self, tree: &Tree, p: &Plan, (reads, write): Forms) -> Option<(f64, KeptKernel)> {
        let (text, passes) = self.build(tree, p)?;
        let Site {
            batches, m, n, k, ..
        } = *self.site;
        let base = AxKernel {
            name: self.kind.name(),
            text,
            sizes: vec![batches, m, n, k, p.rows, p.outputs],
            work: batches * m * n * k,
            reads: reads.to_vec(),
            writes: vec![write],
        };
        let mut kernel = base.repeats(1.into());
        let pass = kernel.load(batches * m)?.trip.float;
        // These occur only before the first pass.
        let mut code = self.code(p) as f64 / SIM_COST.idma_bytes;
        if p.together {
            code += EXCHANGE;
        }
        let tiles = self.tiles(p);
        let first = |core: usize| core * tiles / CORES;
        let cores: Vec<usize> = (0..CORES).map(|c| first(c + 1) - first(c)).collect();
        kernel.passes = cores.into();
        Some((passes as f64 * (pass - code) + code, kernel))
    }
}

/// Forms of the inputs, the weights and the results.
pub(crate) type Forms = ([&'static dyn Stored; 2], &'static dyn Stored);

/// The fastest simulated tile kernel and its score in cycles.
pub(crate) fn best(
    tree: &Tree,
    kind: Kind,
    site: &Site,
    (fp32_inputs, fp32_results): (bool, bool),
    pass_max: usize,
    forms: Forms,
) -> Option<(f64, KeptKernel)> {
    let tune = TileTune::at(&tree.knobs, plan_target(tree, site.batches * site.m));
    if site.m < tune.least_rows() || kind == Kind::W4a8p {
        return None;
    }
    let tiled = Tiled {
        site,
        kind,
        fp32_inputs,
        fp32_results,
    };
    let margin = tune.margin_pct() as f64 / 100.0;
    let close = tune.close_pct() as f64 / 100.0;
    let plans = tiled.plans(&tune, pass_max, margin);
    let mut best: Option<(f64, KeptKernel)> = None;
    let mut times: Vec<(f64, Plan)> = Vec::new();
    let mut centers: Vec<Plan> = Vec::new();
    let mut tried: Vec<Plan> = Vec::new();
    // The plans near the fastest ones come last.
    for near in [false, true, true] {
        let mut tries = 0;
        let mut from = None;
        if near {
            times.sort_by(|a, b| a.0.total_cmp(&b.0));
            let most = times.first()?.0 * close;
            let new = |t: &&(f64, Plan)| t.0 <= most && !centers.contains(&t.1);
            from = times.iter().find(new).or(times.first()).map(|t| t.1);
            centers.extend(from);
        }
        for &(estimate, plan) in &plans {
            let skip = if near {
                tried.contains(&plan) || !from.is_some_and(|c| c.is_near(&plan))
            } else {
                tried.iter().any(|t| t.same_tile(&plan))
            };
            if skip {
                continue;
            }
            if tries == tune.tries() || best.as_ref().is_some_and(|b| estimate > b.0 * margin) {
                break;
            }
            tries += 1;
            tried.push(plan);
            let Some(found) = tiled.run(tree, &plan, forms) else {
                continue;
            };
            times.push((found.0, plan));
            if best.as_ref().is_none_or(|b| found.0 < b.0) {
                best = Some(found);
            }
        }
    }
    let (_, kernel) = best?;
    let mut cycles = kernel.load(site.batches * site.m)?.trip.float;
    if cycles < tune.least_together() as f64 {
        cycles *= tune.short_pct() as f64 / 100.0;
    }
    Some((cycles, kernel))
}
