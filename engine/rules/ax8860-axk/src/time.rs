//! Kernel times from the device model.

use npu_sim::timing::{Costs, simulate};
use npu_tinyc::{asm::write_axmodel, compile::Source};
use std::collections::BTreeMap;
use std::sync::Mutex;
use tessera_lower::{Load, Ops};

/// Cycles of each kernel text and number of passes.
static CYCLES: Mutex<BTreeMap<(&'static str, usize), f64>> = Mutex::new(BTreeMap::new());

/// Passes to simulate before each pass adds the same time.
const PASSES: usize = 3;

/// Cycles from the start of `text` to its completion.
fn cycles(text: &'static str, passes: usize) -> f64 {
    let mut known = CYCLES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&cycles) = known.get(&(text, passes)) {
        return cycles;
    }
    let program = Source::parse(text)
        .and_then(|source| source.module(&[]))
        .and_then(|module| write_axmodel(&module))
        .expect("a rule's kernel compiles");
    let run = |passes: usize| {
        let costs = Costs {
            until_passes: passes as f64,
            ..Costs::MAIX2027
        };
        let report = simulate(&program, &costs).expect("a rule's kernel has a time");
        report.core_cycles
    };
    let mut cores = run(passes.min(PASSES));
    // Extend each core, because the slowest core can change.
    if passes > PASSES {
        let rest = (passes - PASSES) as f64;
        for (core, before) in cores.iter_mut().zip(run(PASSES - 1)) {
            *core += (*core - before) * rest;
        }
    }
    let cycles = cores.into_iter().fold(0.0, f64::max);
    known.insert((text, passes), cycles);
    cycles
}

/// One thread with a step for each cycle of `text`.
pub(crate) fn load(text: &'static str, passes: usize) -> Load {
    Load {
        threads: 1,
        group: 1,
        trips: 1.0,
        trip: Ops {
            float: cycles(text, passes),
            ..Ops::default()
        },
        ..Load::default()
    }
}
