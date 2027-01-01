//! Launches that the driver keeps and runs again.

use crate::driver::{Driver, KernelHandle};
use crate::program::Program;
use std::cell::RefCell;
use std::sync::Arc;

/// A kernel with the addresses of its inputs and outputs.
pub type LaunchOf = (KernelHandle, Vec<u64>, Vec<u64>);

/// Kept launches, with one resident kernel for all.
#[derive(Clone, Default)]
pub struct Graph(Vec<LaunchOf>, pub(crate) Option<Arc<Program>>);

thread_local! {
    static LAUNCHES: RefCell<Option<Vec<LaunchOf>>> = const { RefCell::new(None) };
}

/// Keeps the launches of this thread until it drops.
pub struct Recording(());

impl Recording {
    pub fn start() -> Result<Self, String> {
        if Self::is_on() {
            return Err("this thread records a graph".into());
        }
        LAUNCHES.set(Some(Vec::new()));
        Ok(Self(()))
    }

    pub fn is_on() -> bool {
        LAUNCHES.with_borrow(Option::is_some)
    }

    /// Keeps a launch. `false` without a recording.
    pub fn add(kernel: &KernelHandle, ins: &[u64], outs: &[u64]) -> bool {
        LAUNCHES.with_borrow_mut(|launches| {
            let Some(launches) = launches else {
                return false;
            };
            launches.push((kernel.clone(), ins.to_vec(), outs.to_vec()));
            true
        })
    }

    pub fn end(self) -> Vec<LaunchOf> {
        LAUNCHES.take().expect("a recording has launches")
    }
}

impl Drop for Recording {
    fn drop(&mut self) {
        LAUNCHES.set(None);
    }
}

impl Driver {
    pub fn graph(&self, launches: Vec<LaunchOf>) -> Graph {
        let mut program = None;
        if launches.len() > 1 {
            match self.program(&launches) {
                Ok(made) => program = made.map(Arc::new),
                Err(e) => eprintln!("warning: the NPU plan needs separate launches: {e}"),
            }
        }
        Graph(launches, program)
    }

    pub fn replay(&self, Graph(launches, program): &Graph) -> Result<(), String> {
        if let Some(program) = program {
            return self.run_program(program);
        }
        if !self.is_host_mapped() {
            for (kernel, ins, outs) in launches {
                self.enqueue(kernel, ins, outs)?;
            }
            return Ok(());
        }
        let mut steps = Vec::with_capacity(launches.len());
        for (kernel, ins, outs) in launches {
            steps.push((kernel.clone(), self.resolve_io(kernel, ins, outs)?));
        }
        self.submit_batch(steps)
    }
}
