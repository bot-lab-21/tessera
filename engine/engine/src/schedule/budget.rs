//! Host state snapshots: save, restore and the host memory floor.

use super::runtime::KvKnobs;
use crate::ranks::SAVE_STATE;
use crate::{Engine, Error};
use std::sync::atomic::{AtomicBool, Ordering};
use tessera_engine_hooks::{StateOp, snap_need};
use tessera_kv::PageKey;
use tessera_run::run::state_slices;
use tessera_run::sizer;

static WARNED_SNAP_SKIP: AtomicBool = AtomicBool::new(false);

impl Engine {
    pub(crate) fn state_copy(&mut self, s: u32, id: u32, sv: bool, q: bool) -> Result<bool, Error> {
        if !sv {
            return self.state_load(s, s, id, q);
        }
        self.pending_state_ops.as_ref().ok_or(Error::Wire)?;
        if id == u32::MAX || s as usize >= self.slots {
            return Ok(false);
        }
        self.ensure_kept_plan()?;
        let need = snap_need(id, self.slots);
        let ranked = self.control.as_ref().is_some_and(|c| c.ranks() > 1);
        // With a store, one rank may run out of memory.
        let vote = ranked && self.runner.base().ring_state;
        if q && vote {
            self.tell_save(s, id)?;
        }
        if ranked && (vote || !q) {
            // Local saves agree across ranks on host snaps.
            if need > 0 {
                let fit = self.host_snap_fits(need);
                if !fit {
                    self.warn_snap_skip(need);
                }
                if !self
                    .exchange(&[u8::from(fit)])?
                    .iter()
                    .all(|m| m.first() == Some(&1))
                {
                    return Ok(false);
                }
            }
            let saved = self.runner.copy_state(s, id, true);
            if need > 0 || vote {
                // A failed rank votes too, so peers never wait.
                let all = self.all_ok(matches!(saved, Ok(true)))?;
                return Ok(saved.map(|_| all)?);
            }
            return Ok(saved?);
        }
        if need > 0 && !self.host_snap_fits(need) {
            self.warn_snap_skip(need);
            return Ok(false);
        }
        let ok = self.runner.copy_state(s, id, true)?;
        self.queue_op(ok && q, StateOp::Save(s, id));
        Ok(ok)
    }

    /// Rank 0 tells each other rank to save now.
    fn tell_save(&mut self, slot: u32, snap: u32) -> Result<(), Error> {
        self.flush_state_ops()?;
        let words = [SAVE_STATE, slot, snap].map(u32::to_le_bytes);
        self.round(words.as_flattened()).map(drop)
    }

    /// Loads `slot`'s stored state once every rank has its own.
    pub(crate) fn load_stored_state(
        &mut self,
        key: Option<PageKey>,
        slot: u32,
    ) -> Result<bool, Error> {
        let mut buf = Vec::new();
        let read = self.read_state(key, &mut buf);
        // An upload before the vote would strand this rank ahead.
        let vote = read.as_ref().map_or(0, |&ok| 1 + usize::from(ok));
        match self.sync_min(vote)? {
            0 => Err(read.err().unwrap_or(Error::RowPlace)),
            1 => Ok(false),
            _ if self.runner.upload_state(slot, &buf)? => Ok(true),
            _ => Err(Error::RowPlace),
        }
    }

    /// Reads one stored state into `buf`. False on a miss.
    fn read_state(&mut self, key: Option<PageKey>, buf: &mut Vec<u8>) -> Result<bool, Error> {
        self.ensure_kept_plan()?;
        let (Some(store), Some(key)) = (self.kv_store.as_mut(), key) else {
            return Ok(false);
        };
        buf.resize(store.state_bytes(), 0);
        store.load_state(key, buf).map_err(Error::Store)
    }

    /// Runs the save that rank 0 told, with its votes.
    pub(crate) fn heed_save(&mut self, rest: &[u8]) -> Result<(), Error> {
        let (&[slot, snap], []) = rest.as_chunks::<4>() else {
            return Err(Error::Wire);
        };
        let [slot, snap] = [slot, snap].map(u32::from_le_bytes);
        self.state_copy(slot, snap, true, false).map(drop)
    }

    /// Saves (`save`) or restores `slot`'s `snap` recurrent kept state.
    pub fn copy_state(&mut self, slot: u32, snap: u32, save: bool) -> Result<bool, Error> {
        self.state_copy(slot, snap, save, true)
    }

    /// Bytes of one slot's state snapshot on this rank.
    pub(super) fn snap_bytes(&self) -> u64 {
        state_slices(self.kept_source(), 0, self.runner.base().ring_state).1 as u64
    }

    fn warn_snap_skip(&self, n: usize) {
        if WARNED_SNAP_SKIP.swap(true, Ordering::Relaxed) {
            return;
        }
        let snap = self.snap_bytes();
        let per_snap = snap.saturating_mul(self.device.ranks().max(1) as u64);
        let [total, free] = sizer::host();
        let quarter = || (8 << 30).min(total / 4) as usize >> 20;
        let floor = KvKnobs::at(&self.device.knobs, self.target(0)).snap_floor_mib(quarter);
        let need_mib = (n as u64).saturating_mul(per_snap) >> 20;
        eprintln!(
            "warning: skipped stateful host snapshot (free {} MiB, floor {floor} MiB, need {need_mib} MiB); set kv:snap_floor_mib to adjust",
            free >> 20
        );
    }

    pub(super) fn host_snap_fits(&self, n: usize) -> bool {
        let snap = self.snap_bytes();
        if snap == 0 {
            return true;
        }
        let per_snap = snap.saturating_mul(self.local_ranks.max(1) as u64);
        // Host-wide available memory, device buffers too on unified memory.
        let [total, free] = sizer::host();
        let quarter = || (8 << 30).min(total / 4) as usize >> 20;
        let floor = KvKnobs::at(&self.device.knobs, self.target(0)).snap_floor_mib(quarter);
        let need = (floor as u64).saturating_mul(1 << 20);
        total == 0 || free >= need.saturating_add((n as u64).saturating_mul(per_snap))
    }

    /// Whether `n` more host state snapshots fit above the floor.
    pub fn snap_room(&self, n: usize) -> bool {
        // Keep local release uniform across speculative ranks.
        if self.control.as_ref().is_some_and(|c| c.ranks() > 1) {
            return true;
        }
        self.host_snap_fits(n)
    }

    pub(crate) fn state_load(&mut self, d: u32, s: u32, id: u32, q: bool) -> Result<bool, Error> {
        self.pending_state_ops.as_ref().ok_or(Error::Wire)?;
        if id == u32::MAX || d as usize >= self.slots || s as usize >= self.slots {
            return Ok(false);
        }
        self.ensure_kept_plan()?;
        let ok = self.runner.restore_state(d, s, id)?;
        self.queue_op(ok && q, StateOp::Restore(d, s, id));
        Ok(ok)
    }

    /// Restores `src`'s `snap` recurrent kept state into `dst`.
    pub fn restore_state(&mut self, dst: u32, src: u32, snap: u32) -> Result<bool, Error> {
        self.state_load(dst, src, snap, true)
    }
}
