//! Puts launches of different kernels in one resident kernel.

use crate::driver::Driver;
use crate::graph::LaunchOf;
use crate::session::{Chain, Entry, Session, Stay};
use npu_tinyc::compile::Source;
use std::sync::{Arc, Weak};

/// A chain of launches with its resident kernel.
pub struct Program {
    pub(crate) session: Arc<Session>,
    pub(crate) chain: Chain,
    pub(crate) driver: Driver,
}

impl Drop for Program {
    fn drop(&mut self) {
        // Other launches wait until this kernel stops.
        self.driver.forget(self);
    }
}

/// The device runs one resident kernel at a time.
#[derive(Default)]
pub(crate) struct Programs(Weak<Session>);

impl Programs {
    pub fn stop(&mut self) -> Result<(), String> {
        if let Some(session) = self.0.upgrade() {
            session.stop()?;
        }
        self.0 = Weak::new();
        Ok(())
    }

    pub fn is_current(&self, program: &Program) -> bool {
        std::ptr::eq(self.0.as_ptr(), Arc::as_ptr(&program.session))
    }

    pub fn run(&mut self, program: &Program) -> Result<(), String> {
        if !self.is_current(program) {
            self.stop()?;
            self.0 = Arc::downgrade(&program.session);
        }
        program.session.run(&program.chain)
    }
}

/// The kernels of a block, and the steps.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Layout {
    /// The kernel of each command, in the block order.
    pub block: Vec<usize>,
    /// For each step, its commands with their launches.
    pub steps: Vec<Vec<(usize, usize)>>,
}

/// The first position and the length of the longest repeat.
fn repeat(kernels: &[usize]) -> Option<(usize, usize)> {
    let (mut best, mut covered) = (None, 0);
    for length in 1..=kernels.len() / 2 {
        let mut start = 0;
        for at in 0..kernels.len() - length {
            let end = at + 1;
            if kernels[at] != kernels[at + length] {
                start = end;
            } else if end - start >= length && end - start > covered {
                covered = end - start;
                best = Some((start, length));
            }
        }
    }
    best
}

/// One pass of the block runs one repeat of `kernels`.
pub(crate) fn layout(kernels: &[usize]) -> Layout {
    let mut block = Vec::new();
    if let Some((start, length)) = repeat(kernels) {
        let repeated = &kernels[start..start + length];
        for kernel in &kernels[..start] {
            if !repeated.contains(kernel) && !block.contains(kernel) {
                block.push(*kernel);
            }
        }
        block.extend(repeated);
    }
    let mut steps: Vec<Vec<(usize, usize)>> = Vec::new();
    let mut from = 0;
    for (launch, kernel) in kernels.iter().enumerate() {
        let after = block[from..].iter().position(|k| k == kernel);
        let first = block.iter().position(|k| k == kernel);
        let command = match (after, first) {
            (Some(at), _) => from + at,
            (None, Some(at)) => at,
            (None, None) => {
                block.push(*kernel);
                block.len() - 1
            }
        };
        match steps.last_mut() {
            Some(step) if command >= from => step.push((command, launch)),
            _ => steps.push(vec![(command, launch)]),
        }
        from = command + 1;
    }
    Layout { block, steps }
}

/// Compiles `launches` into one resident program when possible.
pub(crate) fn build(driver: &Driver, launches: &[LaunchOf]) -> Result<Option<Program>, String> {
    if !driver.is_host_mapped() {
        return Ok(None);
    }
    let mut sources: Vec<&Source> = Vec::new();
    let mut kernels = Vec::with_capacity(launches.len());
    for (kernel, ..) in launches {
        let Some(source) = driver.kernel_source(kernel) else {
            return Ok(None);
        };
        let known = sources.iter().position(|s| std::ptr::eq(*s, source));
        kernels.push(known.unwrap_or(sources.len()));
        if known.is_none() {
            sources.push(source);
        }
    }
    let plan = layout(&kernels);
    let block: Vec<&Source> = plan.block.iter().map(|&k| sources[k]).collect();
    let source = Source::resident("plan", &block)?;
    let session = Arc::new(driver.resident(&source, &[], Stay::default())?);
    let names: Vec<String> = (0..block.len()).map(|i| format!("k{i}")).collect();
    let mut steps = Vec::with_capacity(plan.steps.len());
    for step in &plan.steps {
        let mut entries = Vec::with_capacity(step.len());
        for &(command, launch) in step {
            let (kernel, ins, outs) = &launches[launch];
            entries.push(Entry {
                name: &names[command],
                tensors: driver.resolve_tensors(kernel, ins, outs)?,
                flags: Vec::new(),
            });
        }
        steps.push(entries);
    }
    let chain = session.chain(&steps)?;
    Ok(Some(Program {
        session,
        chain,
        driver: driver.clone(),
    }))
}
