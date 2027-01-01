//! Runtime replay chunking and CUDA L2 cache persistence policies.

use super::{Runner, device_buf};
use std::ops::Range;
use tessera_gpukit::backend::Backend;
use tessera_gpukit::device::Device;
use tessera_gpukit::launch::Launch;
use tessera_lower::module::Target;
use tessera_lower::{Knobs, L2Policy};

/// Address, window bytes and persisting bytes.
type Window = (u64, usize, usize);

const METAL_FIRST_CHUNK: usize = 64;
const METAL_NEXT_CHUNK: usize = 512;

tessera_lower::knob_table! {
    kernel "metal_replay" as ReplayKnobs;
    first_chunk = METAL_FIRST_CHUNK, knob 8..=256;
    next_chunk = METAL_NEXT_CHUNK, knob 32..=2048;
}

tessera_lower::knob_table! {
    kernel "cuda_l2_persist" as L2PersistKnobs;
    mib, knob 0..=usize::MAX as u64, unset;
    max_rows = 0, knob 0..=usize::MAX as u64;
}

/// Sets overlap and the L2 window of the next launch.
pub(super) fn hint<D: Device>(ctx: &D, overlap: bool, l2: (u64, usize, usize, bool)) {
    if let Some(hints) = ctx.hints() {
        hints.overlap(overlap);
        hints.launch_l2(l2);
    }
}

/// Runs `f` with a persisting L2 window, where supported.
pub(super) fn with_l2<D: Device, T, E: From<tessera_gpukit::Error>>(
    ctx: &D,
    l2: Window,
    f: impl FnOnce() -> Result<T, E>,
) -> Result<T, E> {
    let Some(hints) = ctx.hints() else {
        return f();
    };
    let (mut f, mut out) = (Some(f), None);
    hints.persist_l2(l2, &mut || out = f.take().map(|f| f()))?;
    out.expect("an L2 window runs its launches")
}

/// Resolves per-runner Metal replay chunk limits for `(rows, chip)`.
pub(crate) fn replay_chunks_for(knobs: &Knobs, chip: &str, rows: u64) -> (usize, usize) {
    let tune = ReplayKnobs::at(knobs, Target { rows, chip });
    (tune.first_chunk(), tune.next_chunk())
}

/// Resolves CUDA L2 persistence budget in bytes for `(rows, chip)`.
pub(crate) fn l2_persist_bytes_for(knobs: &Knobs, chip: &str, rows: u64) -> usize {
    let tune = L2PersistKnobs::at(knobs, Target { rows, chip });
    let cap = tune.max_rows();
    if rows == 0 || (cap > 0 && rows > cap as u64) {
        return 0;
    }
    tune.mib().unwrap_or(0).saturating_mul(1024 * 1024)
}

impl<D: Device + Launch<Kernel = <D as Device>::Kernel>> Runner<D> {
    /// Resolves `(ptr, window, persist)` bytes for `rows` and `steps`.
    pub(super) fn resolve_l2_persist(&self, rows: u64, steps: &Range<usize>) -> Window {
        if D::BACKEND != Backend::Cuda {
            return (0, 0, 0);
        }
        let step_persist = steps
            .clone()
            .map(|i| {
                let s = &self.base.plan.steps[i];
                s.kernel.l2_bytes(s)
            })
            .max()
            .unwrap_or(0);
        let persist = l2_persist_bytes_for(&self.knobs, &self.chip, rows);
        if persist > 0
            && let Some((buf, need)) = self.base.held.scratch_tail(&self.base.plan)
            && need > 0
        {
            return (
                device_buf::<D>(buf).device_ptr(),
                buf.bytes(),
                persist.max(step_persist),
            );
        }
        (0, 0, step_persist)
    }

    /// Resolves per-launch L2 access window `(ptr, window, persist, stream)`.
    pub(super) fn step_l2(&self, step: usize, launch: usize) -> (u64, usize, usize, bool) {
        if D::BACKEND != Backend::Cuda {
            return (0, 0, 0, false);
        }
        let s = &self.base.plan.steps[step];
        match s.kernel.l2_window(s, launch) {
            Some((slot, bytes, L2Policy::Persist)) if bytes > 0 => {
                (self.slot_ptr(slot), bytes, bytes, false)
            }
            Some((slot, bytes, L2Policy::Streaming)) if bytes > 0 => {
                (self.slot_ptr(slot), bytes, 0, true)
            }
            _ => (0, 0, 0, false),
        }
    }
}
