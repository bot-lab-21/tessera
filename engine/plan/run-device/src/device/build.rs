//! Kernel overrides, compiled attributes and grid opening for `Runner`.

use super::Runner;
use tessera_gpukit::device::Device;
use tessera_gpukit::launch::{KernelArgs, Launch, launch_1d, launch_grid};
use tessera_lower::{Dialect, Plan, Shape};
use tessera_run::{Error, Sum, kernels};

/// Launches `kernel` with a fixed or indirect shape.
pub(super) fn fire_shape<D: Device + Launch<Kernel = <D as Device>::Kernel>>(
    ctx: &D,
    kernel: &<D as Device>::Kernel,
    shape: Shape,
    shared: u32,
    args: &mut KernelArgs,
    dev_ptr: impl FnOnce(u32) -> u64,
) -> Result<(), Error> {
    match shape {
        Shape::Line(count) => launch_1d(ctx, kernel, count, args)?,
        Shape::Grid {
            across,
            down,
            threads,
        } => launch_grid(ctx, kernel, across, down, threads as u32, shared, args)?,
        Shape::Indirect {
            buffer,
            offset,
            threads,
        } => {
            let ptr = dev_ptr(buffer) + offset as u64;
            ctx.launch_indirect(kernel, ptr, (threads as u32, 1, 1), shared, args)?;
        }
        Shape::Runtime(_) => return Err(tessera_lower::Error::Unbound.into()),
    }
    Ok(())
}

impl<D: Device + Launch<Kernel = <D as Device>::Kernel>> Runner<D> {
    /// Rereads changed files before a launch, pausing `sum` if needed.
    pub(crate) fn reread_with(
        &mut self,
        sum: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<(), Error> {
        let found = self.reload_with(sum)?;
        for reload in &found {
            kernels::log_reload(reload, &self.entries, &self.attrs);
        }
        self.missed.extend(found);
        Ok(())
    }

    /// Gives each step its file's kernel, else the plan's.
    pub(super) fn apply(&mut self) {
        self.waits.clone_from(&self.planned_waits);
        self.step_marked.clone_from(&self.planned_marked);
        let Some(files) = &self.overrides else {
            return;
        };
        let can_mark = Dialect::of(D::BACKEND) == Dialect::Cuda;
        for (i, kernel) in self.kernels.iter_mut().enumerate() {
            if self.planned[i].is_none() {
                continue;
            }
            let entry = &self.entries[self.uses[i]].0;
            let overridden = files.kernel(entry);
            *kernel = overridden.cloned().or_else(|| self.planned[i].clone());
            if overridden.is_some() {
                self.waits[i] = false;
            }
            if can_mark
                && !self.resident[i]
                && let Some(text) = files.text(entry)
            {
                self.step_marked[i] = text.contains("TS_MARK");
            }
        }
    }

    /// Reads each step's compiled resource counts.
    pub(super) fn read_attrs(&mut self, plan: &Plan, ids: Option<&[usize]>) {
        self.attrs = kernels::step_attrs(
            self.ctx,
            plan,
            &self.kernels,
            &self.resident,
            self.overrides.as_ref(),
            ids,
        );
    }

    /// Opens the grid for each resident step of `plan`.
    pub(super) fn ready(&mut self, plan: &Plan) -> Result<(), Error> {
        let Some(grid) = self.grid.get_mut().as_mut() else {
            return Ok(());
        };
        if !self.resident.contains(&true) {
            return Ok(());
        }
        let key = (plan.id, self.swaps, self.base.profile.is_some());
        if plan.id != 0 && self.grid_plan == Some(key) {
            return Ok(());
        }
        // Invalidate before mutating grid state on multi-step opens.
        self.grid_plan = None;
        for (i, step) in plan.steps.iter().enumerate() {
            if self.resident[i] {
                grid.open(&step.kernel, tessera_run::grid::step_layout(plan, step))?;
            }
        }
        self.grid_plan = (plan.id != 0).then_some(key);
        Ok(())
    }
}
