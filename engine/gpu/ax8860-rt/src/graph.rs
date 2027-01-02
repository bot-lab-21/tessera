//! Launches that the driver keeps and runs again.

use crate::driver::{Driver, KernelHandle};
use crate::line::Kept;
use crate::program::Program;
use std::cell::RefCell;
use std::sync::Arc;

/// A kernel with the addresses of its inputs and outputs.
pub type LaunchOf = (KernelHandle, Vec<u64>, Vec<u64>);

/// How a captured graph replays on the device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReplayMode {
    /// Replays through one or more resident kernels.
    Resident {
        chunks: usize,
        split_reason: Option<String>,
    },
    /// Replays as separate launches with the skip reason.
    Separate { reason: String },
}

impl Default for ReplayMode {
    fn default() -> Self {
        Self::Separate {
            reason: "empty graph".into(),
        }
    }
}

/// One executable chunk inside a captured graph.
#[derive(Clone)]
pub(crate) enum GraphStep {
    Program(Arc<Program>),
    Single(LaunchOf),
}

/// Kept launches, with one or more resident kernels covering them.
#[derive(Clone, Default)]
pub struct Graph(Arc<Kept>, pub(crate) Vec<GraphStep>, ReplayMode);

impl Graph {
    /// Reports how this graph replays on the device.
    pub fn mode(&self) -> &ReplayMode {
        &self.2
    }

    /// Whether this graph replays through resident kernels.
    pub fn is_resident(&self) -> bool {
        matches!(self.2, ReplayMode::Resident { .. })
    }

    /// Number of resident kernel chunks in this graph.
    pub fn resident_chunks(&self) -> usize {
        match self.2 {
            ReplayMode::Resident { chunks, .. } => chunks,
            ReplayMode::Separate { .. } => 0,
        }
    }

    /// Reason the graph was split into multiple chunks, if any.
    pub fn split_reason(&self) -> Option<&str> {
        match &self.2 {
            ReplayMode::Resident { split_reason, .. } => split_reason.as_deref(),
            ReplayMode::Separate { .. } => None,
        }
    }

    /// Reason resident build was skipped, when replaying separately.
    pub fn separate_reason(&self) -> Option<&str> {
        match &self.2 {
            ReplayMode::Separate { reason } => Some(reason),
            ReplayMode::Resident { .. } => None,
        }
    }

    #[cfg(test)]
    pub(crate) fn program(&self, index: usize) -> Option<&Arc<Program>> {
        self.1
            .iter()
            .filter_map(|s| match s {
                GraphStep::Program(p) => Some(p),
                GraphStep::Single(_) => None,
            })
            .nth(index)
    }
}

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
    pub fn graph(&self, launches: Vec<LaunchOf>) -> Result<Graph, String> {
        let (steps, mode) = if launches.len() > 1 {
            crate::program::build_steps(self, &launches)?
        } else {
            (
                Vec::new(),
                ReplayMode::Separate {
                    reason: "fewer than two launches".into(),
                },
            )
        };
        Ok(Graph(Arc::new(Kept::new(launches)), steps, mode))
    }

    pub fn replay(&self, Graph(kept, steps, _): &Graph) -> Result<(), String> {
        let launches = &kept.launches;
        if let Some(lines) = self.lines()
            && !launches.is_empty()
            && lines.replay(self, kept)?
        {
            return Ok(());
        }
        if !steps.is_empty() {
            for step in steps {
                match step {
                    GraphStep::Program(program) => self.run_program(program)?,
                    GraphStep::Single((kernel, ins, outs)) => {
                        self.enqueue_now(kernel, ins, outs)?
                    }
                }
            }
            return Ok(());
        }
        if !self.is_host_mapped() {
            for (kernel, ins, outs) in launches {
                self.enqueue_now(kernel, ins, outs)?;
            }
            return Ok(());
        }
        let mut batch = Vec::with_capacity(launches.len());
        for (kernel, ins, outs) in launches {
            batch.push((kernel.clone(), self.resolve_io(kernel, ins, outs)?));
        }
        self.submit_batch(batch)
    }
}
