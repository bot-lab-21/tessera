//! Kernel times from the device model.

use npu_sim::timing::{Costs, simulate};
use npu_tinyc::asm::{Module, write_axmodel};
use npu_tinyc::compile::Source;
use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use tessera_lower::{Load, Ops};

/// Cycles of each core for 1, 2, ... passes.
type Cycles = Arc<Vec<Vec<f64>>>;

/// Cycles by kernel text.
static CYCLES: Mutex<BTreeMap<&'static str, Cycles>> = Mutex::new(BTreeMap::new());

thread_local! {
    /// The last kernel that this thread compiled.
    static LAST: Cell<Option<(&'static str, Module)>> = const { Cell::new(None) };
}

/// Keeps `module` until the next kernel, to find its time.
pub(crate) fn keep(text: &'static str, module: Module) {
    LAST.set(Some((text, module)));
}

/// The module of `text`, from `LAST` if possible.
fn module(text: &'static str) -> Result<Module, String> {
    match LAST.take() {
        Some((last, module)) if last == text => Ok(module),
        _ => Source::parse(text)?.module(&[]),
    }
}

/// Passes to simulate before each pass adds the same time.
const PASSES: usize = 3;

/// Mean passes of each core, for equally frequent cases.
#[derive(Clone, Debug, PartialEq)]
pub struct Passes(pub Vec<Vec<f64>>);

impl From<usize> for Passes {
    fn from(passes: usize) -> Self {
        Self(vec![vec![passes as f64]])
    }
}

impl From<Vec<usize>> for Passes {
    fn from(cores: Vec<usize>) -> Self {
        Self(vec![cores.into_iter().map(|n| n as f64).collect()])
    }
}

/// A kernel text that gives a part of a time.
#[derive(Clone, Debug)]
pub struct Part {
    pub text: &'static str,
    /// Times that each core runs the text.
    pub runs: Vec<usize>,
    pub passes: Passes,
}

/// Cycles for 1 to `most` passes of each loop.
fn core_cycles(text: &'static str, most: usize) -> Cycles {
    let mut known = CYCLES.lock().unwrap_or_else(|e| e.into_inner());
    let mut cycles = Vec::new();
    if let Some(before) = known.get(text) {
        if before.len() >= most {
            return before.clone();
        }
        cycles.clone_from(before);
    }
    let program = module(text)
        .and_then(|module| write_axmodel(&module))
        .expect("a rule's kernel compiles");
    for passes in cycles.len() + 1..=most {
        // The cores of a joined launch start only one time.
        let costs = Costs {
            until_passes: passes as f64,
            launch_next_core: 0.0,
            ..Costs::MAIX2027
        };
        let report = simulate(&program, &costs).expect("a rule's kernel has a time");
        cycles.push(report.core_cycles);
    }
    let cycles = Arc::new(cycles);
    known.insert(text, cycles.clone());
    cycles
}

/// Cycles of `core`. The time is linear in the passes.
fn core_time(cycles: &Cycles, core: usize, passes: f64) -> f64 {
    let low = (passes.floor() as usize).clamp(1, PASSES - 1);
    let time = cycles[low - 1][core];
    let rest = passes - low as f64;
    if rest == 0.0 {
        return time;
    }
    f64::max(time + (cycles[low][core] - time) * rest, 0.0)
}

/// The last entry is for all further numbers.
fn at<V>(list: &[V], number: usize) -> &V {
    &list[number.min(list.len() - 1)]
}

impl Part {
    /// One run of one pass.
    pub fn once(text: &'static str) -> Self {
        Self {
            text,
            runs: vec![1],
            passes: 1.into(),
        }
    }

    /// Cycles for the numbers of passes that the time needs.
    fn cycles(&self) -> Cycles {
        let passes = self.passes.0.iter().flatten();
        let one = passes.clone().all(|&passes| passes == 1.0);
        let most = passes.fold(2.0, |most, &passes| f64::max(most, passes.ceil()));
        core_cycles(self.text, if one { 1 } else { PASSES.min(most as usize) })
    }
}

impl Passes {
    fn of(&self, case: usize, core: usize) -> f64 {
        *at(at(&self.0, case), core)
    }
}

/// Mean cycles of the slowest core for `parts` in sequence.
pub fn mean_cycles(parts: &[Part]) -> f64 {
    let cases = parts.iter().map(|part| part.passes.0.len());
    let cases = cases.fold(1, usize::max);
    let all: Vec<_> = parts.iter().map(Part::cycles).collect();
    let cores = all.first().map_or(0, |cycles| cycles[0].len());
    let mut sum = 0.0;
    for case in 0..cases {
        let mut slowest = 0.0;
        for core in 0..cores {
            let mut total = 0.0;
            for (part, cycles) in parts.iter().zip(&all) {
                let runs = *at(&part.runs, core);
                if runs > 0 {
                    let one = core_time(cycles, core, part.passes.of(case, core));
                    total += one * runs as f64;
                }
            }
            slowest = f64::max(slowest, total);
        }
        sum += slowest;
    }
    sum / cases as f64
}

/// One thread with a step for each cycle of `parts`.
pub(crate) fn load_parts(parts: &[Part]) -> Load {
    load_cycles(mean_cycles(parts))
}

/// The mean time of cases that are equally frequent.
pub fn load_cases(cases: &[Vec<Part>]) -> Load {
    load_cycles(case_cycles(cases))
}

/// Mean cycles of cases that are equally frequent.
pub fn case_cycles(cases: &[Vec<Part>]) -> f64 {
    let sum: f64 = cases.iter().map(|parts| mean_cycles(parts)).sum();
    sum / cases.len() as f64
}

fn load_cycles(cycles: f64) -> Load {
    Load {
        threads: 1,
        group: 1,
        trips: 1.0,
        trip: Ops {
            float: cycles,
            ..Ops::default()
        },
        ..Load::default()
    }
}
