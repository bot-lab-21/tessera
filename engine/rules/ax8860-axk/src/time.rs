//! Kernel times from the device model.

use npu_sim::timing::{Costs, simulate};
use npu_tinyc::{asm::write_axmodel, compile::Source};
use std::collections::BTreeMap;
use std::sync::Mutex;
use tessera_lower::{Load, Ops};

/// Cycles of each kernel text and number of passes.
static CYCLES: Mutex<BTreeMap<(&'static str, usize), f64>> = Mutex::new(BTreeMap::new());

/// Cycles from the start of `text` to its completion.
fn cycles(text: &'static str, passes: usize) -> f64 {
    let mut known = CYCLES.lock().unwrap_or_else(|e| e.into_inner());
    *known.entry((text, passes)).or_insert_with(|| {
        let costs = Costs {
            until_passes: passes as f64,
            ..Costs::MAIX2027
        };
        let module = Source::parse(text).and_then(|source| source.module(&[]));
        let program = module.and_then(|module| write_axmodel(&module));
        let report = program.and_then(|program| simulate(&program, &costs));
        let report = report.expect("a rule's kernel has a time");
        report.total - report.launch
    })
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
