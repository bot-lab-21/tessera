//! Predicted time of a few-row plan, without its compilation.

use crate::cost::{DRAM_CHANNELS, SIM_COST, channel_bytes, line_bytes};
use crate::matmul::{CONV_UNITS, JOB_OUTPUTS, Kind};

const SDMA_UNITS: usize = 2;
/// Bytes before the codes.
const HEADER: usize = 128;
/// Dispatch cycles of one job.
const DISPATCH: f64 = 6.0;
/// Microcode bytes that do not depend on the passes.
const FIXED_CODE: usize = 4000;
/// SDMA microcode bytes: fixed, and for each pass.
const SDMA_CODE: (usize, usize) = (2300, 75);
/// Cycles of the small loads before the inputs.
const FIRST_LOADS: f64 = 400.0;
/// Use of a channel by the other cores.
const OTHER_CORES: f64 = 1.25;

/// The parts of a plan that change its time.
pub(crate) struct Outline {
    pub kind: Kind,
    pub cores: usize,
    pub rows: usize,
    pub inputs: usize,
    /// Outputs of a core.
    pub share: usize,
    pub products: usize,
    pub fp32: (bool, bool),
    pub fold: usize,
    pub pass_in: usize,
    pub tail: (usize, usize),
    pub whole: bool,
    pub buffers: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Data {
    Inputs,
    Codes,
    Scales,
}

/// One load of lines with equal distances.
struct Move {
    data: Data,
    pass: usize,
    lines: usize,
    line: usize,
    at: usize,
    stride: usize,
}

struct Pass {
    parts: usize,
    inputs: usize,
    /// First pass of the same product.
    first: usize,
    last: bool,
}

/// Cycles of a job with this number of beats.
fn job(beats: usize) -> f64 {
    SIM_COST.unit_latency + DISPATCH + beats as f64
}

/// Cycles before microcode of this size can run.
fn start(bytes: usize) -> f64 {
    SIM_COST.idma_latency + bytes as f64 / SIM_COST.idma_bytes
}

impl Outline {
    fn group(&self) -> usize {
        if self.kind == Kind::Nvfp4p { 16 } else { 32 }
    }

    fn code_bytes(&self, inputs: usize) -> usize {
        if self.kind == Kind::Mxfp8p {
            inputs
        } else {
            inputs / 2
        }
    }

    /// Loads of each SDMA unit, and all passes.
    fn work(&self) -> ([Vec<Move>; SDMA_UNITS], Vec<Pass>) {
        let x = self.inputs * if self.fp32.0 { 4 } else { 2 };
        let mut moves = [Vec::new(), Vec::new()];
        moves[0].push(Move {
            data: Data::Inputs,
            pass: 0,
            lines: self.rows,
            line: x,
            at: 0,
            stride: x,
        });
        let mut passes = Vec::new();
        for turn in 0..self.products {
            let product = (turn + self.products - 1) % self.products;
            let parts = if turn == 0 { self.fold } else { 1 };
            let lines = JOB_OUTPUTS.min(self.share - JOB_OUTPUTS * product);
            let depth = self.inputs / parts;
            let tails = self.tail.0 * usize::from(turn + 1 == self.products);
            let long_in = depth - tails * self.tail.1;
            let long = long_in.div_ceil(self.pass_in);
            let first = passes.len();
            // All parts of one load, on units that change.
            let mut load = |data, pass, unit: usize, halves, (of, line), row: usize| {
                for i in 0..parts * halves {
                    moves[(unit + i) % SDMA_UNITS].push(Move {
                        data,
                        pass,
                        lines,
                        line,
                        at: HEADER + i * row / (parts * halves) + of,
                        stride: row,
                    });
                }
            };
            let scales = (0, depth / self.group());
            let scale_row = self.inputs / self.group();
            let code_row = self.code_bytes(self.inputs);
            for p in 0..long + tails {
                let pass = first + p;
                let (of, inputs) = if p < long {
                    let of = self.pass_in * p;
                    (of, self.pass_in.min(long_in - of))
                } else {
                    (long_in + self.tail.1 * (p - long), self.tail.1)
                };
                let scales_first = self.kind == Kind::Mxfp4p;
                if p == 0 && scales_first {
                    load(Data::Scales, pass, product, 1, scales, scale_row);
                }
                if !self.whole {
                    let codes = (self.code_bytes(of), self.code_bytes(inputs));
                    load(Data::Codes, pass, pass, 1, codes, code_row);
                } else if p == 0 {
                    let halves = if parts == 1 { SDMA_UNITS } else { 1 };
                    let codes = (0, self.code_bytes(depth) / halves);
                    load(Data::Codes, pass, turn, halves, codes, code_row);
                }
                if p == 0 && !scales_first {
                    load(Data::Scales, pass, product, 1, scales, scale_row);
                }
                passes.push(Pass {
                    parts,
                    inputs,
                    first,
                    last: p + 1 == long + tails,
                });
            }
        }
        (moves, passes)
    }

    /// Cycles of one core.
    pub fn cycles(&self) -> f64 {
        let (moves, passes) = self.work();
        let (_, scales, job) = self.kind.code_bytes();
        let count = passes.len();
        let begin = start(FIXED_CODE + count * (scales + job));
        let loads = start(SDMA_CODE.0 + count * SDMA_CODE.1) + FIRST_LOADS;
        let mut left = vec![0; count];
        for load in moves.iter().flatten() {
            left[load.pass] += 1;
        }
        let mut core = Core {
            plan: self,
            passes,
            left,
            sdma: [loads; SDMA_UNITS],
            channels: [0.0; DRAM_CHANNELS],
            inputs: 0.0,
            codes: vec![0.0; count],
            scales: vec![0.0; count],
            freed: Vec::with_capacity(count),
            conv: [[begin; 2]; CONV_UNITS],
            prep: [[begin; 2]; CONV_UNITS],
            total: 0.0,
            done: 0.0,
        };
        let mut queues = moves.map(|unit| unit.into_iter().peekable());
        loop {
            let mut next: Option<(f64, usize)> = None;
            for (unit, queue) in queues.iter_mut().enumerate() {
                if let Some(at) = queue.peek().and_then(|load| core.can_start(unit, load))
                    && next.is_none_or(|(other, _)| at < other)
                {
                    next = Some((at, unit));
                }
            }
            let Some((at, unit)) = next else { break };
            if let Some(load) = queues[unit].next() {
                core.load(unit, &load, at);
            }
        }
        let results = self.share * self.rows * if self.fp32.1 { 4 } else { 2 };
        let end = core.sdma.into_iter().fold(core.done, f64::max);
        end + store_cycles(results, self.cores)
    }
}

/// Cycles to store the results of one core.
fn store_cycles(bytes: usize, cores: usize) -> f64 {
    2.0 * job(0) + bytes as f64 / SIM_COST.core_rate(cores)
}

/// Times when units and data are ready.
struct Core<'a> {
    plan: &'a Outline,
    passes: Vec<Pass>,
    /// Loads that each pass waits for.
    left: Vec<usize>,
    sdma: [f64; SDMA_UNITS],
    channels: [f64; DRAM_CHANNELS],
    inputs: f64,
    codes: Vec<f64>,
    scales: Vec<f64>,
    /// When each pass has its codes in CONV.
    freed: Vec<f64>,
    /// Weight bank and array of each CONV unit.
    conv: [[f64; 2]; CONV_UNITS],
    /// TENG and DAU units that prepare scales.
    prep: [[f64; 2]; CONV_UNITS],
    /// Last sum of the product.
    total: f64,
    done: f64,
}

impl Core<'_> {
    /// Start of `load`, if its buffer has a known time.
    fn can_start(&self, unit: usize, load: &Move) -> Option<f64> {
        let at = self.sdma[unit] + SIM_COST.dram_latency;
        let ring = load.data == Data::Codes && !self.plan.whole;
        match load.pass.checked_sub(self.plan.buffers) {
            Some(before) if ring => self.freed.get(before).map(|&free| at.max(free)),
            _ => Some(at),
        }
    }

    fn load(&mut self, unit: usize, load: &Move, at: f64) {
        let port = line_bytes(&SIM_COST, load.lines, load.line) / SIM_COST.sdma_port_bytes;
        let mut end = at + port;
        let rate = SIM_COST.dram_bytes / DRAM_CHANNELS as f64;
        let others = if self.plan.cores > 1 {
            OTHER_CORES
        } else {
            1.0
        };
        let hits = channel_bytes(load.stride, load.at, load.line);
        for (busy, bytes) in self.channels.iter_mut().zip(hits) {
            if bytes > 0.0 {
                *busy = busy.max(at) + bytes * load.lines as f64 * others / rate;
                end = end.max(*busy);
            }
        }
        end += SIM_COST.dram_line_gap;
        self.sdma[unit] = end;
        let data = match load.data {
            Data::Inputs => &mut self.inputs,
            Data::Codes => &mut self.codes[load.pass],
            Data::Scales => &mut self.scales[load.pass],
        };
        *data = data.max(end);
        self.left[load.pass] -= 1;
        // Runs the passes that have all their data.
        while let Some(pass) = self.passes.get(self.freed.len()) {
            if self.left[self.freed.len()] > 0 || self.left[pass.first] > 0 {
                break;
            }
            self.multiply(self.freed.len());
        }
    }

    /// End of the scale jobs of a pass, and beats.
    fn prepare(&mut self, pass: usize) -> (f64, usize) {
        let Pass { inputs, first, .. } = self.passes[pass];
        let scales = inputs / self.plan.group();
        let sums = usize::from(self.passes.len() > CONV_UNITS);
        let [teng, dau] = &mut self.prep[pass % (CONV_UNITS - sums) + sums];
        let ready = self.scales[first];
        let beats = match self.plan.kind {
            Kind::Nvfp4p => {
                *dau = dau.max(ready) + scales.div_ceil(32) as f64 * job(JOB_OUTPUTS);
                16 + 4 * scales
            }
            kind => {
                let blocks = scales.div_ceil(16);
                *teng = teng.max(ready) + job(16) + job(JOB_OUTPUTS * blocks);
                *dau = dau.max(*teng) + blocks as f64 * job(JOB_OUTPUTS);
                if kind == Kind::Mxfp4p {
                    *dau += job(JOB_OUTPUTS * scales);
                    16 + 4 * scales
                } else {
                    *teng = teng.max(*dau) + job(16 * scales);
                    *dau = *teng;
                    16 + 16 * scales
                }
            }
        };
        *dau += job(beats);
        (*dau, beats)
    }

    fn multiply(&mut self, pass: usize) {
        let (scaled, beats) = self.prepare(pass);
        let Pass {
            parts,
            inputs,
            first,
            last,
        } = self.passes[pass];
        let codes = self.codes[if self.plan.whole { first } else { pass }];
        let [bank, array] = &mut self.conv[pass % CONV_UNITS];
        let weights = bank.max(codes) + job(4 * self.plan.code_bytes(inputs));
        let params = weights.max(scaled) + job(beats);
        let run = params.max(*array).max(self.inputs);
        *array = run + (self.plan.rows * parts * inputs) as f64 / 16.0;
        // The second bank can load while the first one multiplies.
        *bank = run;
        let end = *array + SIM_COST.conv_latency + DISPATCH;
        let sum = job(self.plan.rows * parts * 4);
        self.freed.push(weights);
        if pass == first {
            self.total = end;
        } else {
            self.total = self.total.max(end) + sum;
        }
        if last {
            let ends = parts as f64 * job(self.plan.rows * 4);
            let one = if pass == first { sum } else { 0.0 };
            self.done = self.done.max(self.total + one + ends);
        }
    }
}
