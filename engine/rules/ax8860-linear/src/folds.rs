//! Matmul kernels that load all weights once for few rows.

use crate::cost::{DRAM_CHANNELS, DRAM_PERIOD, OCM_MAIN, channel_bytes};
use crate::fold_time::{HEADER, Outline};
use crate::matmul::{JOB_OUTPUTS, Kind, MAX_ROWS, QUANT_PARTS, STEP, Site};
use crate::tiles::CODE_BYTES;
use tessera_ax8860_axk::{Axk, Const};
use tessera_lower::{Tree, plan_target};

const SRC_FOLD: &str = include_str!("matmul_fold.axk");
static KERNEL: Axk = Axk::including(SRC_FOLD, &[QUANT_PARTS]);

/// Parts and passes have multiples of these inputs.
const INPUT_STEP: usize = 64;

/// Short passes at the end, and their inputs.
const TAILS: [(usize, usize); 8] = [
    (0, INPUT_STEP),
    (1, 128),
    (2, 128),
    (1, 256),
    (2, 256),
    (3, 256),
    (1, 384),
    (2, 384),
];

tessera_lower::knob_table! {
    kernel "maix2027_matmul_fold" as FoldTune;
    // Most passes in OCM.
    buffers = 16, knob 2..=1024;
    // Most passes above the least number of passes.
    more_passes = 4, knob 0..=1024;
    // Most plans to simulate.
    tries = 4, knob 1..=1024;
    // Most other pass shifts to simulate.
    shift_tries = 1, knob 0..=1024;
    // Percent of the best predicted time that they can have.
    near_pct = 105, knob 100..=1000;
    // Percent of the limit that a predicted time can have.
    margin_pct = 115, knob 100..=1000;
    // Input parts of the last product.
    fold, knob 1..=8, unset;
    // Short passes at the end. Needs `tail_in`.
    tails, knob 0..=1024, unset;
    // Inputs of one short pass.
    tail_in, knob 64..=1536, unset;
    // 1 if one load has all codes of a product.
    whole, knob 0..=1, unset;
    // Passes between the first passes of two cores.
    pass_shift, knob 0..=1048575, unset;
    // Fewest cycles of kernels whose cores start together.
    least_together = 80000, knob 0..=1048576;
}

#[derive(Clone, Copy)]
struct Plan {
    fold: usize,
    /// Passes above the least number of passes.
    more: usize,
    tail: (usize, usize),
    whole: bool,
}

/// Limits from the matmul rule.
pub(crate) struct Limits {
    pub pass_in: usize,
    pub rows: usize,
    /// Cycles of the best other kernel.
    pub cycles: f64,
}

struct Search<'a> {
    tree: &'a Tree<'a>,
    site: &'a Site,
    kind: Kind,
    format: usize,
    fp32: (bool, bool),
    tune: FoldTune<'a>,
    limits: &'a Limits,
    cores: usize,
    /// Outputs of a core.
    share: usize,
}

impl Search<'_> {
    fn products(&self) -> usize {
        self.share.div_ceil(JOB_OUTPUTS)
    }

    /// Inputs of the long passes, and their least number.
    fn long_passes(&self, plan: &Plan) -> Option<(usize, usize)> {
        let most = self.limits.pass_in / INPUT_STEP * INPUT_STEP;
        let part = self.site.k / plan.fold;
        let short = plan.tail.0 * plan.tail.1;
        let all = if self.products() > 1 {
            self.site.k
        } else {
            part
        };
        (short < part).then(|| (all - short, (all - short).div_ceil(most)))
    }

    /// Inputs of one long pass, if the plan is possible.
    fn pass_in(&self, plan: &Plan) -> Option<usize> {
        let (inputs, passes) = self.long_passes(plan)?;
        let pass_in = inputs
            .div_ceil(passes + plan.more)
            .next_multiple_of(INPUT_STEP);
        (pass_in >= plan.tail.1).then_some(pass_in)
    }

    /// Pass shifts, in order of their channel conflicts.
    fn pass_shifts(&self, plan: &Plan, pass_in: usize) -> Vec<usize> {
        if let Some(shift) = self.tune.pass_shift() {
            return vec![shift];
        }
        let row = self.kind.codes(self.site.k);
        let inputs = match self.long_passes(plan) {
            Some((inputs, _)) if !plan.whole && self.cores > 1 => inputs,
            _ => return vec![0],
        };
        // The short end of the last product stays last.
        let inputs = if self.products() == 1 {
            inputs / pass_in * pass_in
        } else {
            self.site.k
        };
        if inputs == 0 {
            return vec![0];
        }
        let mut passes = Vec::new();
        for of in (0..inputs).step_by(pass_in) {
            let line = self.kind.codes(pass_in.min(inputs - of));
            passes.push(channel_bytes(1, row, HEADER + self.kind.codes(of), line));
        }
        // Bytes of the fullest channel for each shift.
        let mut peaks = vec![0.0; passes.len()];
        for (shift, peak) in peaks.iter_mut().enumerate() {
            for first in 0..passes.len() {
                // Two units of each core load at the same time.
                let mut sums = [0.0; DRAM_CHANNELS];
                for load in 0..2 * self.cores {
                    let pass = first + load / self.cores + load % self.cores * shift;
                    for (sum, bytes) in sums.iter_mut().zip(passes[pass % passes.len()]) {
                        *sum += bytes;
                    }
                }
                *peak += sums.into_iter().fold(0.0, f64::max);
            }
        }
        let mut shifts: Vec<usize> = (0..peaks.len()).collect();
        shifts.sort_by(|&a, &b| peaks[a].total_cmp(&peaks[b]));
        shifts
    }

    /// Rows that fit in OCM, if the plan is possible.
    fn rows(&self, plan: &Plan, pass_in: usize) -> Option<usize> {
        let Site { m, k, .. } = *self.site;
        let products = self.products();
        let passes = products * k.div_ceil(pass_in) + plan.tail.0;
        let (load, scales, job) = self.kind.code_bytes();
        // Parts can only make the last product shorter.
        let least = passes - k.div_ceil(pass_in) * usize::from(plan.fold > 1);
        if least * (load + scales + job) > CODE_BYTES {
            return None;
        }
        let slots = self.tune.buffers().min(passes);
        let held = products.min(slots.div_ceil(k.div_ceil(pass_in)) + 1);
        // Codes, scales, and the scales in other layouts.
        let (code, prep) = match self.kind {
            Kind::Mxfp8p => (k, 20 * pass_in / 32),
            Kind::Nvfp4p => (k / 2, 3 * pass_in / 16),
            _ => (k / 2, 6 * pass_in / 32),
        };
        let codes = if plan.whole {
            held * code / plan.fold
        } else {
            slots * code * pass_in / k
        };
        let fixed = JOB_OUTPUTS * (codes + slots * prep + held * k / 16);
        let x = k * if self.fp32.0 { 6 } else { 2 };
        let sums = (slots + held) * plan.fold * JOB_OUTPUTS * 4;
        let results = products * JOB_OUTPUTS * if self.fp32.1 { 4 } else { 2 };
        let rows = OCM_MAIN.checked_sub(fixed)? / (x + sums + results);
        let most = m.min(self.limits.rows).min(MAX_ROWS / plan.fold);
        Some(rows.min(most)).filter(|&rows| rows > 0)
    }

    /// The kernel of `plan` and its rows.
    fn build(
        &self,
        &(cycles, ref plan): &(f64, Plan),
        pass_shift: usize,
    ) -> Option<(&'static str, usize)> {
        let pass_in = self.pass_in(plan)?;
        let mut rows = self.rows(plan, pass_in)?;
        // Cores use different channels only while in step.
        let differ = self.cores > 1 && pass_shift > 0;
        let together = differ && cycles >= self.tune.least_together() as f64;
        let consts = [("scale_table", Const::Words(self.kind.scale_table()))];
        while rows > 0 {
            let params = [
                ("n_cores", self.cores),
                ("batch", self.site.m),
                ("inputs", self.site.k),
                ("outputs", self.site.n),
                ("stored_outputs", self.site.stored_n),
                ("format", self.format),
                ("fp32_inputs", usize::from(self.fp32.0)),
                ("fp32_results", usize::from(self.fp32.1)),
                ("fold", plan.fold),
                ("pass_in", pass_in),
                ("products", self.products()),
                ("tails", plan.tail.0),
                ("tail_in", plan.tail.1),
                ("whole", usize::from(plan.whole)),
                ("pass_shift", pass_shift),
                ("together", usize::from(together)),
                ("buffers", self.tune.buffers()),
                ("rows", rows),
            ];
            if let Some(text) = KERNEL.exact_with(self.tree, &params, &consts) {
                return Some((text, rows));
            }
            rows /= 2;
        }
        None
    }

    /// Predicted cycles of all blocks, if the plan is possible.
    fn predict(&self, plan: &Plan) -> Option<f64> {
        let pass_in = self.pass_in(plan)?;
        let rows = self.rows(plan, pass_in)?;
        let outline = Outline {
            kind: self.kind,
            cores: self.cores,
            rows,
            inputs: self.site.k,
            share: self.share,
            products: self.products(),
            fp32: self.fp32,
            fold: plan.fold,
            pass_in,
            tail: plan.tail,
            whole: plan.whole,
            buffers: self.tune.buffers(),
            pass_shift: self.pass_shifts(plan, pass_in)[0],
        };
        Some(outline.cycles() * self.site.m.div_ceil(rows) as f64)
    }

    /// Possible plans of one kind, with their predicted cycles.
    fn plans(&self, fold: usize, whole: bool) -> Vec<(f64, Plan)> {
        let tails = match (self.tune.tails(), self.tune.tail_in()) {
            (Some(count), Some(inputs)) => vec![(count, inputs / INPUT_STEP * INPUT_STEP)],
            _ if whole => vec![TAILS[0]],
            _ => TAILS.to_vec(),
        };
        let mut plans = Vec::new();
        for tail in tails {
            let mut before = None;
            for more in 0..=self.tune.more_passes() {
                let plan = Plan {
                    fold,
                    more,
                    tail,
                    whole,
                };
                let pass_in = self.pass_in(&plan);
                if pass_in == before {
                    continue;
                }
                before = pass_in;
                if let Some(cycles) = self.predict(&plan) {
                    plans.push((cycles, plan));
                }
            }
        }
        plans
    }
}

/// Lines of two rows start at the same DRAM channel.
pub(crate) fn uneven_channels(kind: Kind, inputs: usize) -> bool {
    let bytes = if kind == Kind::Mxfp8p { 2 } else { 1 };
    (bytes * inputs).is_multiple_of(DRAM_PERIOD)
}

/// The fastest simulated kernel, its rows and its cycles.
pub(crate) fn best(
    tree: &Tree,
    kind: Kind,
    site: &Site,
    fp32: (bool, bool),
    limits: &Limits,
    time: &dyn Fn(&'static str, usize) -> f64,
) -> Option<(f64, &'static str, usize)> {
    let format = kind.quant_format()?;
    if site.batches != 1 {
        return None;
    }
    let share = |cores: usize| site.n.div_ceil(STEP * cores) * STEP;
    let cores = if site.n > share(4) * 3 { 4 } else { 1 };
    let search = Search {
        tree,
        site,
        kind,
        format,
        fp32,
        tune: FoldTune::at(&tree.knobs, plan_target(tree, site.m)),
        limits,
        cores,
        share: share(cores),
    };
    let rest = search.share - (search.products() - 1) * JOB_OUTPUTS;
    let mut plans = Vec::new();
    for fold in [1, 2, 4, 8] {
        let fits = rest * fold <= JOB_OUTPUTS && site.k.is_multiple_of(fold * INPUT_STEP);
        let wanted = search.tune.fold().is_none_or(|f| f == fold);
        if !fits || !wanted {
            continue;
        }
        for whole in [false, true] {
            // One load of all codes needs small weights.
            let possible = !whole || search.products() == 1;
            if possible && search.tune.whole().is_none_or(|w| (w == 1) == whole) {
                plans.extend(search.plans(fold, whole));
            }
        }
    }
    plans.sort_by(|a, b| a.0.total_cmp(&b.0));
    let near = plans.first()?.0 * search.tune.near_pct() as f64 / 100.0;
    let most = near.min(limits.cycles * search.tune.margin_pct() as f64 / 100.0);
    let mut best: Option<(f64, &'static str, usize)> = None;
    let mut others = (plans.first()?, Vec::new());
    let mut sizes = Vec::new();
    for found in &plans {
        let (predicted, plan) = found;
        if *predicted > most || sizes.len() == search.tune.tries() {
            break;
        }
        // Plans with equal long passes have almost equal times.
        let pass_in = search.pass_in(plan)?;
        let size = (plan.fold, plan.whole, pass_in);
        if sizes.contains(&size) {
            continue;
        }
        sizes.push(size);
        let shifts = search.pass_shifts(plan, pass_in);
        if let Some((text, rows)) = search.build(found, shifts[0]) {
            let cycles = time(text, rows);
            if best.is_none_or(|b| cycles < b.0) {
                best = Some((cycles, text, rows));
                others = (found, shifts);
            }
        }
    }
    // Other pass shifts of the fastest plan.
    let (plan, shifts) = others;
    for &shift in shifts.iter().skip(1).take(search.tune.shift_tries()) {
        if let Some((text, rows)) = search.build(plan, shift) {
            let cycles = time(text, rows);
            if best.is_none_or(|b| cycles < b.0) {
                best = Some((cycles, text, rows));
            }
        }
    }
    best
}
