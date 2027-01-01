//! Per-slot state snapshots: their spans and metadata.

use crate::run::Base;
use tessera_lower::{KeptInfo, Plan, Slot};

/// Fixed per-slot recurrent state snapshot capacity (`0..STATE_SNAPS`).
pub const STATE_SNAPS: usize = 4;

/// A snapshot's `(kept slot, offset, bytes)` spans and total bytes.
pub type StateSlices = (Vec<(Slot, usize, usize)>, usize);

/// Elements per slot in a snapshot, if it holds `info`.
fn state_elems(info: &KeptInfo, rings: bool) -> Option<usize> {
    let held = info.context == 1 || (rings && info.ring);
    held.then_some(info.context as usize * info.width as usize)
}

/// Bytes of one slot's staged state. Rings skip the stage.
pub fn stage_bytes(plan: &Plan) -> usize {
    state_slices(plan, 0, false).1
}

/// Byte slices of `slot`'s snapshot, with rings when `rings`.
pub fn state_slices(plan: &Plan, slot: u32, rings: bool) -> StateSlices {
    let (mut slices, mut total) = (Vec::new(), 0usize);
    for (&(_, s), info) in plan.kept.iter().zip(&plan.kept_info) {
        if let Some(elems) = state_elems(info, rings)
            && slot < info.slots
        {
            let (off, len) = (s.form.offset(slot as usize * elems), s.form.bytes(elems));
            if len > 0 {
                slices.push((s, off, len));
                total += len;
            }
        }
    }
    (slices, total)
}

/// Metadata of `state_slices`. None if a kept slot fits nowhere.
pub fn state_meta(
    plan: &Plan,
    page: usize,
    rings: bool,
) -> Option<Vec<(u32, u32, usize, &'static str)>> {
    plan.table?;
    let mut out = Vec::new();
    for (&(id, s), i) in plan.kept.iter().zip(&plan.kept_info) {
        if i.paged(page) {
            continue;
        }
        let elems = state_elems(i, rings)?;
        let bytes = s.form.bytes(elems);
        // A ring must lie in one span per slot.
        if i.ring && (1..=i.slots as usize).any(|n| s.form.offset(n * elems) != n * bytes) {
            return None;
        }
        if bytes > 0 {
            out.push((id, i.width, bytes, s.form.name()));
        }
    }
    Some(out)
}

impl Base {
    /// Byte slices of `slot`'s snapshot under `ring_state`.
    pub fn state_slices(&self, slot: u32) -> StateSlices {
        state_slices(&self.plan, slot, self.ring_state)
    }
}
