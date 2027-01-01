//! Plan switching: cached tables, binding, and kernel compilation.

use super::Runner;
use crate::tap_stage::is_alloc_oom;
use std::borrow::Cow;
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use tessera_gpukit::device::{Device, DeviceBuffer, cached_prefixed, cached_source};
use tessera_gpukit::launch::Launch;
use tessera_lower::Plan;
use tessera_mem::Buffer;
use tessera_run::cache::Prepared;
use tessera_run::held::{Holds, is_var_weight};
use tessera_run::kernels::{self, Pending};
use tessera_run::overrides;
use tessera_run::rank::Sum;
use tessera_run::run::unified_scratch_grow;
use tessera_run::{Error, marks};

impl<D: Device + Launch<Kernel = <D as Device>::Kernel>> Runner<D> {
    /// Uploads packed bytes into `slot`, reallocating variable-size buffers.
    pub(crate) fn upload_weight_impl(
        &mut self,
        weight: u32,
        slot: tessera_lower::Slot,
        bytes: &[u8],
        mut sum: crate::Grid<'_>,
    ) -> Result<(), Error> {
        self.check_ready()?;
        let desc_ptr = self.slot_ptr(slot);
        let span = self.base.held.span(slot).max(bytes.len());
        // Pause grid before pager upload or variable-weight reallocation.
        if self.pager.is_some() || (is_var_weight(slot.form.name()) && slot.start() == 0) {
            crate::pause_grid(&mut sum)?;
            sum = None;
        }
        self.invalidate_mx4_kn(Some((desc_ptr, span)), &mut sum)?;
        self.base.held.mark_weights_loaded();
        if let Some(pager) = &mut self.pager {
            let done = pager.upload(self.ctx, weight, slot, desc_ptr, bytes, &mut self.base.held);
            self.sync_beside();
            if done? {
                return Ok(());
            }
        }
        let shelf = self.shelf.as_ref();
        if shelf.is_some_and(|s| s.slot_bytes(weight, None).is_some()) {
            let form = "packed bytes for a paged expert file";
            return Err(Error::WeightSize { weight, form });
        }
        if is_var_weight(slot.form.name()) && slot.start() == 0 {
            let res = (|| -> Result<(), Error> {
                let need = bytes.len().max(4);
                let cur = self.base.held.get(slot).bytes();
                if cur == need {
                    self.clear_graphs()?;
                    self.drain_ctx()?;
                    self.base.held.upload_var_in_place(weight, slot, bytes)?;
                    self.base.set_plan_buf(slot.buffer, need);
                    return Ok(());
                }
                let delta = (need - if cur <= 4 { cur } else { 0 }) as u64;
                self.check_var_budget(delta)?;
                let zone = self.base.plan.zone(slot.buffer);
                let mut buf =
                    crate::kv::alloc_buf(self.ctx, zone, need, Holds::Weights, &self.fence)?;
                buf.backing_mut().upload(0, bytes)?;
                self.clear_graphs()?;
                let old = self.base.held.replace_var_weight(weight, slot, buf, &[])?;
                self.base.set_plan_buf(slot.buffer, need);
                self.finish_var_swap(vec![old])
            })();
            self.sync_ledger();
            return res;
        }
        let span = self.base.held.span(slot);
        assert!(bytes.len() <= span, "upload_weight past slot");
        self.base.held.upload(slot, bytes)
    }
    /// Uploads packed bytes into held places of `(weight, part)`.
    pub(crate) fn upload_held_weight_impl(
        &mut self,
        weight: u32,
        part: Option<u8>,
        slot: tessera_lower::Slot,
        slot_bytes: usize,
        bytes: &[u8],
        mut sum: crate::Grid<'_>,
    ) -> Result<(), Error> {
        // Pause grid before pager upload or variable-weight reallocation.
        if self.pager.is_some() || (part.is_none() && is_var_weight(slot.form.name())) {
            crate::pause_grid(&mut sum)?;
            sum = None;
        }
        if matches!(slot.form.name(), "mxfp4" | "mxfp4p") {
            self.invalidate_mx4_kn(None, &mut sum)?;
        } else if !self.mx4_kn.shadows.is_empty()
            && tessera_steps::fp4_shadow::source_form(slot.form.name())
        {
            self.remove_caches(|_| false, |_, _| true, &mut sum)?;
        }
        self.base.held.mark_weights_loaded();
        if part.is_none() && is_var_weight(slot.form.name()) {
            let res = (|| -> Result<(), Error> {
                let need = bytes.len().max(4);
                let delta = self.base.held.var_delta(weight, slot_bytes, need);
                self.check_var_budget(delta)?;
                self.clear_graphs()?;
                self.drain_ctx()?;
                let (ctx, fence) = (self.ctx, &self.fence);
                let old =
                    self.base
                        .held
                        .replace_var_places(weight, slot_bytes, bytes, |zone, len| {
                            crate::kv::alloc_buf(ctx, zone, len, Holds::Weights, fence)
                        })?;
                self.base.sync_var_plan(weight, slot_bytes, need);
                self.finish_var_swap(old)
            })();
            self.sync_ledger();
            return res;
        }
        self.base.held.upload_held(weight, part, slot_bytes, bytes)
    }
    pub(crate) fn pager_vram(&self) -> u64 {
        self.pager
            .as_ref()
            .map_or(self.base.beside, |p| p.vram_bytes())
    }
    pub(crate) fn check_var_budget(&mut self, delta: u64) -> Result<(), Error> {
        let sum_non_pager = |r: &Self| {
            r.base
                .held
                .total()
                .saturating_add(r.base.stage)
                .saturating_add(r.extra_bytes())
                .saturating_add(delta)
        };
        let pager_cur = self.pager_vram();
        let Some(budget) = self.base.avail_budget() else {
            return self
                .base
                .try_reserve(sum_non_pager(self).saturating_add(pager_cur));
        };
        let res = (|| -> Result<(), Error> {
            let mut non_pager = sum_non_pager(self);
            let over = non_pager.saturating_add(pager_cur);
            if over > budget {
                self.trim_extras(over, Some(budget), None)?;
                non_pager = sum_non_pager(self);
            }
            let pager_min = self
                .pager
                .as_ref()
                .map_or(self.base.beside, |p| p.fixed_vram_bytes());
            if let Some(err) = self.base.over_budget(non_pager.saturating_add(pager_min)) {
                return Err(err);
            }
            if non_pager.saturating_add(pager_cur) > budget && self.pager.is_some() {
                self.clear_graphs()?;
                if let Some(pager) = self.pager.as_mut() {
                    let res = pager.fit_need(self.ctx, non_pager, budget);
                    self.base.beside = pager.vram_bytes();
                    if let Err(e) = res {
                        self.dirty = true;
                        return Err(e);
                    }
                }
            }
            self.base
                .try_reserve(non_pager.saturating_add(self.pager_vram()))
        })();
        if res.is_err() {
            self.sync_ledger();
        }
        res
    }
    fn finish_var_swap(&mut self, old: Vec<Buffer>) -> Result<(), Error> {
        if old.is_empty() {
            return Ok(());
        }
        self.retired.extend(old);
        self.ptrs = self.bound_ptrs();
        self.finish_evicted_or_dirty()
    }
    /// Moves the active plan's tables into the plan cache.
    fn stash_plan(
        &mut self,
        bound: Vec<usize>,
        ptrs: Vec<u64>,
        bound_gen: Option<u64>,
        beside: u64,
        sum: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<(), Error> {
        let id = self.base.plan.id;
        if id == 0 {
            return Ok(());
        }
        let mut plan = Arc::new(Plan::default());
        self.base.swap(&mut plan);
        let weight = plan.steps.len().max(1);
        let saved = Prepared {
            plan,
            kernels: std::mem::take(&mut self.kernels),
            planned: std::mem::take(&mut self.planned),
            entries: std::mem::take(&mut self.entries),
            uses: std::mem::take(&mut self.uses),
            planned_waits: std::mem::take(&mut self.planned_waits),
            waits: std::mem::take(&mut self.waits),
            resident: std::mem::take(&mut self.resident),
            planned_marked: std::mem::take(&mut self.planned_marked),
            step_marked: std::mem::take(&mut self.step_marked),
            swaps: self.swaps,
            attrs: std::mem::take(&mut self.attrs),
            range_dims: std::mem::take(&mut self.range_dims),
            bound,
            ptrs,
            raw_buffers: std::mem::take(&mut self.raw_buffers),
            bound_gen,
            beside,
        };
        let mut gone = Vec::new();
        for old in self.plans.insert_weighted(id, saved, weight) {
            gone.push(old.plan.id);
            self.mx4_kn.forget_plan(old.plan.id);
            if let Some(pager) = &mut self.pager {
                pager.forget(old.plan.id);
            }
        }
        if !gone.is_empty() {
            for set in self.graphs.drain_if_key(|(pid, _)| gone.contains(pid)) {
                self.evicted.extend(set.ranges.into_values());
            }
        }
        if !self.evicted.is_empty() || !self.retired.is_empty() {
            if let Some(g) = sum
                && let Err(e) = g.pause()
            {
                self.dirty = true;
                return Err(e);
            }
            self.finish_evicted_or_dirty()?;
        }
        Ok(())
    }
    fn stash_for_cached(
        &mut self,
        id: u64,
        (b, p, g, beside): (Vec<usize>, Vec<u64>, Option<u64>, u64),
        sum: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<(), Error> {
        let Err(e) = self.stash_plan(b, p, g, beside, sum) else {
            return Ok(());
        };
        if let Some(pager) = &mut self.pager {
            pager.forget(id);
        }
        for set in self.graphs.drain_if_key(|(pid, _)| *pid == id) {
            self.evicted.extend(set.ranges.into_values());
        }
        self.dirty = true;
        Err(e)
    }
    /// Installs a cached plan. True if later reloads outdate it.
    fn restore_plan(
        &mut self,
        mut cached: Prepared<Option<<D as Device>::Kernel>>,
        reuse_bound: bool,
    ) -> bool {
        self.base.swap(&mut cached.plan);
        (self.kernels, self.planned, self.entries) =
            (cached.kernels, cached.planned, cached.entries);
        if let Some(files) = &mut self.overrides {
            files.want(self.entries.iter().map(|(e, _)| e.as_str()));
        }
        (self.uses, self.planned_waits, self.waits) =
            (cached.uses, cached.planned_waits, cached.waits);
        (self.resident, self.planned_marked, self.step_marked) =
            (cached.resident, cached.planned_marked, cached.step_marked);
        (self.attrs, self.range_dims, self.raw_buffers) =
            (cached.attrs, cached.range_dims, cached.raw_buffers);
        if reuse_bound {
            self.base.held.restore_bound(cached.bound);
            self.ptrs = cached.ptrs;
            self.base.beside = cached.beside;
        }
        cached.swaps != self.swaps
    }
    /// Finishes switching to a plan whose kernels are already built.
    fn rebind(&mut self, plan: &Plan, raw_bufs: &[usize], stale: bool) -> Result<(), Error> {
        if self.base.plan.id != plan.id || self.base.plan.buffers != plan.buffers {
            self.base.adopt(plan);
        }
        if stale {
            self.apply();
            if self.overrides.is_some() {
                self.read_attrs(plan, None);
            }
        }
        self.sync_grid();
        self.ready(plan)?;
        (self.raw_buffers, self.dirty) = (raw_bufs.to_vec(), false);
        Ok(())
    }
    fn fit_tap_stage(
        &mut self,
        used: u64,
        avail: Option<u64>,
        sum: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<(), Error> {
        let tap = self.tap_stage.alloc_bytes();
        if tap > 0 && avail.is_some_and(|l| used + tap > l) {
            self.tap_stage.drop_idle(self.ctx, sum)?;
            let tap = self.tap_stage.alloc_bytes();
            if tap > 0
                && let Some(err) = self.base.over_budget(used + tap)
            {
                return Err(err);
            }
        }
        Ok(())
    }
    /// Replans, pausing `sum` before any allocation or compilation.
    pub(crate) fn replan_with(
        &mut self,
        plan: &Plan,
        sum: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<(), Error> {
        let res = self.replan_inner(plan, None, sum);
        self.sync_pager_ledger();
        res
    }
    /// Replans from a shared `Arc<Plan>`, avoiding deep plan clones.
    pub(crate) fn replan_shared_with(
        &mut self,
        plan: Arc<Plan>,
        sum: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<(), Error> {
        let ptr = Arc::clone(&plan);
        let res = self.replan_inner(&ptr, Some(plan), sum);
        self.sync_pager_ledger();
        res
    }
    fn replan_inner(
        &mut self,
        plan: &Plan,
        shared: Option<Arc<Plan>>,
        mut sum: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<(), Error> {
        if self.poisoned {
            // Require a full context drain before clearing late-failure poison.
            self.ctx.finish()?;
            (self.poisoned, _) = (false, self.fence.clear());
            self.note_pager_sync(true);
        }
        self.fence.check_access(self.ctx)?;
        let raw_bufs = &plan.buffers;
        let pending = self.dirty || !self.retired.is_empty() || !self.evicted.is_empty();
        let same_active =
            plan.id != 0 && plan.id == self.base.plan.id && self.raw_buffers == *raw_bufs;
        if !pending && same_active {
            return Ok(());
        }
        if !self.dirty {
            self.flush_stamps()?;
        }
        self.base.shared_bus |= sum.as_deref().is_some_and(|s| s.shares_bus());
        if !pending
            && self.pager.is_none()
            && self.shelf.is_none()
            && plan.id != 0
            && self.plans.get(&plan.id).is_some_and(|c| {
                c.bound_gen == Some(self.base.held.generation())
                    && c.beside == self.base.beside
                    && c.raw_buffers == *raw_bufs
            })
        {
            // Stay dirty until cached grid setup succeeds.
            self.dirty = true;
            let cached = self.plans.remove(&plan.id).expect("cached plan present");
            let prev = (
                self.base.held.bound_indices().to_vec(),
                std::mem::take(&mut self.ptrs),
                Some(self.base.held.generation()),
                self.base.beside,
            );
            self.stash_for_cached(cached.plan.id, prev, sum.as_deref_mut())?;
            let stale = self.restore_plan(cached, true);
            if !self.base.plan.kept.is_empty() {
                self.kv.bind(&self.base.plan);
            }
            self.mx4_kn.bind_cached_plan(&self.base.plan);
            if stale {
                self.apply();
                if self.overrides.is_some() {
                    let active = Arc::clone(&self.base.plan);
                    self.read_attrs(&active, None);
                }
            }
            if self.grid.get_mut().is_some() && self.resident.contains(&true) {
                let active = Arc::clone(&self.base.plan);
                let key = (active.id, self.swaps, self.base.profile.is_some());
                if stale || active.id == 0 || self.grid_plan != Some(key) {
                    self.sync_grid();
                    self.ready(&active)?;
                }
            }
            self.dirty = false;
            return Ok(());
        }
        if plan.zoned() {
            return Err(Error::Zones);
        }
        self.io_stage.borrow_mut().drain()?;
        let min_plan = self.base.held.split_var_weights(plan, false);
        let stage_alloc = if self.ctx.unified() {
            0
        } else {
            (tessera_run::run::stage_bytes(min_plan.as_ref()) as u64).max(self.base.stage)
        };
        let stage = |r: &Self| stage_alloc + r.mx4_kn.bytes();
        let reserve =
            |r: &Self| stage(r) + r.tap_stage.alloc_bytes() + r.stash.alloc_bytes() + r.snap_vram();
        let trigger_bytes = crate::paged::planned(if self.base.streams {
            plan
        } else {
            min_plan.as_ref()
        });
        let avail = self.base.avail_budget();
        if avail.is_some_and(|l| trigger_bytes + reserve(self) > l) {
            self.invalidate_mx4_kn(None, &mut sum)?;
            self.trim_extras(trigger_bytes + reserve(self), avail, sum.as_deref_mut())?;
        }
        let fixed = stage(self) + self.tap_stage.alloc_bytes();
        let over_fixed = avail.is_some_and(|l| trigger_bytes + fixed > l);
        let page_reserve = if over_fixed { reserve(self) } else { fixed };
        if self.pager.is_none() && over_fixed {
            crate::pause_grid(&mut sum)?;
        }
        let prev_bound = self.base.held.bound_indices().to_vec();
        let (prev_ptrs, prev_beside) = (self.ptrs.clone(), self.base.beside);
        let mut prev_gen = (!self.dirty).then_some(self.base.held.generation());
        let (had_pager, had_shelf) = (self.pager.is_some(), self.shelf.is_some());
        let staged =
            super::pager::prepare(&mut self.pager, self.ctx, plan, &self.base, page_reserve)?;
        let staged = tessera_run::shelf::prepare(
            &mut self.shelf,
            self.ctx,
            staged,
            &self.base,
            page_reserve,
        )?;
        self.base.beside = self.pager_vram();
        let drop_new_pager = |this: &mut Self| {
            if !had_pager {
                (this.pager, this.base.beside) = (None, prev_beside);
            }
            if !had_shelf {
                this.shelf = None;
            }
        };
        let undo = |this: &mut Self, e: Error| {
            drop_new_pager(this);
            e
        };
        let split = self.base.held.split_var_weights(staged.as_ref(), false);
        let sized = |w, p| self.paged_bytes(w, p);
        let reused = self.base.held.reuse_weights(split.as_ref(), sized);
        let unmodified = matches!(staged, Cow::Borrowed(_))
            && matches!(split, Cow::Borrowed(_))
            && matches!(reused, Cow::Borrowed(_));
        let plan = reused.as_ref();
        let mut expanded = self.base.held.plan_bytes(plan, sized);
        let mut pending = pending;
        let pager_bytes = self.pager_vram();
        // Slots shrink to fit.
        let pager_min = match (&self.pager, &self.shelf) {
            (Some(p), _) => p.fixed_vram_bytes(),
            (None, Some(_)) => 0,
            (None, None) => self.base.beside,
        };
        let pre_of = |this: &Self, exp: u64| match this.tap_stage.alloc_bytes() > 0 {
            true => this.base.held.total().max(exp),
            false => exp,
        };
        let mut pre = pre_of(self, expanded);
        if avail.is_some_and(|l| pre + pager_min + reserve(self) > l) {
            self.invalidate_mx4_kn(None, &mut sum)
                .map_err(|e| undo(self, e))?;
        }
        if avail.is_some_and(|l| pre + pager_bytes + reserve(self) > l) {
            self.trim_extras(pre + pager_bytes + reserve(self), avail, sum.as_deref_mut())
                .map_err(|e| undo(self, e))?;
            pre = pre_of(self, expanded);
        }
        let (drop_saves, scratch_held) = (
            self.base.held.scratch_reclaimable(plan),
            self.base.held.scratch_bytes(),
        );
        let pre_after = if self.tap_stage.alloc_bytes() > 0 {
            self.base
                .held
                .total()
                .saturating_sub(scratch_held)
                .max(expanded - drop_saves)
        } else {
            expanded - drop_saves
        };
        let fixed_now = stage(self) + self.tap_stage.alloc_bytes();
        if self.stash.alloc_bytes() > 0
            && !plan.zoned()
            && avail.is_some_and(|l| {
                pre_after + pager_min + reserve(self) > l && pre_after + pager_min + fixed_now <= l
            })
        {
            self.stash.clear();
        }
        let kept_ov: u64 = self
            .base
            .held
            .replaced_kept(plan)
            .iter()
            .map(|(_, _, b)| b.bytes() as u64)
            .sum();
        let resizing_kept = kept_ov > 0
            && ((self.ctx.unified() && avail.is_none())
                || (self.ctx.platform().integrated
                    && avail.is_some_and(|l| pre + kept_ov + pager_bytes + reserve(self) > l)));
        let need_drop_scratch = (resizing_kept && scratch_held > 0)
            || avail.is_some_and(|l| {
                pre + pager_bytes + reserve(self) > l && pre_after + pager_min + reserve(self) <= l
            });
        if (drop_saves > 0 || pre_after < pre || (resizing_kept && scratch_held > 0))
            && !plan.zoned()
            && (pending || plan.id == 0 || plan.id != self.base.plan.id)
            && need_drop_scratch
        {
            if self.pager.is_some() {
                crate::pause_grid(&mut sum).map_err(|e| undo(self, e))?;
                self.clear_graphs().map_err(|e| undo(self, e))?;
                if let Some(pager) = &mut self.pager
                    && let Err(e) = pager.unlend(self.ctx, None)
                {
                    drop_new_pager(self);
                    self.dirty = true;
                    return Err(e);
                }
            }
            self.base.held.drop_scratch(&mut self.retired);
            (self.dirty, pending, prev_gen) = (true, true, None);
            self.retire(sum.as_deref_mut(), false)
                .map_err(|e| undo(self, e))?;
            expanded -= drop_saves;
            pre = pre_of(self, expanded);
        }
        if pending || plan.id == 0 || plan.id != self.base.plan.id {
            self.base
                .try_reserve(pre + pager_min + reserve(self))
                .map_err(|e| undo(self, e))?;
        }
        let budget = avail.map(|l| l.saturating_sub(reserve(self)));
        if self.pager.is_some() {
            crate::pause_grid(&mut sum).map_err(|e| undo(self, e))?;
        }
        let paged = super::pager::fit(&mut self.pager, self.ctx, pre, budget)
            .and_then(|bytes| Ok(bytes + self.fit_shelf(pre, budget)?));
        let extra = match paged {
            Ok(v) => v,
            Err(e) => {
                drop_new_pager(self);
                (self.base.beside, self.dirty) = (self.pager_vram(), true);
                return Err(e);
            }
        };
        self.base.beside = extra;
        let used_pre = self.base.held.total().max(expanded) + extra + stage(self);
        self.fit_tap_stage(used_pre, avail, sum.as_deref_mut())
            .map_err(|e| undo(self, e))?;
        if !pending
            && plan.id != 0
            && plan.id == self.base.plan.id
            && self.base.plan.buffers == plan.buffers
        {
            self.raw_buffers = raw_bufs.to_vec();
            return Ok(());
        }
        let base_need = expanded + extra + reserve(self);
        self.trim_snaps(base_need, avail, sum.as_deref_mut())
            .map_err(|e| undo(self, e))?;
        self.base
            .try_reserve(base_need)
            .map_err(|e| undo(self, e))?;
        if stage_alloc > self.base.stage {
            let prep = (|| -> Result<DeviceBuffer<D>, Error> {
                crate::pause_grid(&mut sum)?;
                // Pending scatters may read the old stage.
                if self.snaps.stage.is_some() {
                    self.finish_ctx()?;
                }
                Ok(DeviceBuffer::alloc(self.ctx, stage_alloc as usize)?)
            })();
            match prep {
                Ok(buf) => (self.snaps.stage, self.base.stage) = (Some(buf), stage_alloc),
                Err(e) => return Err(undo(self, e)),
            }
        }
        let (mut evict_kept, mut movable, mut moved_kept) = (HashSet::new(), vec![], vec![]);
        for (idx, grows, b) in self.base.held.replaced_kept(plan) {
            let db = super::device_buf::<D>(b);
            let (p, end) = (db.device_ptr(), db.device_ptr() + db.size() as u64);
            if grows {
                movable.push((p, end));
                moved_kept.push((idx, p, end));
            } else {
                evict_kept.insert(p);
            }
        }
        self.retire_kept(sum.as_deref_mut(), &evict_kept, &movable)
            .map_err(|e| undo(self, e))?;
        let (ctx, integrated) = (self.ctx, self.ctx.platform().integrated);
        let table = plan.table.map(|s| plan.buffers[s.buffer as usize].max(4));
        let mut grow_slack = avail
            .filter(|&l| {
                integrated
                    && ctx.platform().memory >= (32u64 << 30)
                    && self.base.held.scratch_bytes() > 0
                    && l.saturating_sub(base_need) >= (4u64 << 30)
            })
            .map_or(0, |l| {
                let cap = (l.saturating_sub(base_need) / 8).min(512u64 << 20);
                u64::from(self.base.try_reserve(base_need + cap).is_ok()) * cap
            });
        let alloc_start = self.base.profile.is_some().then(Instant::now);
        let mut allocated = false;
        self.dirty = true;
        let before = self.retired.len();
        let mut bind_once =
            |this: &mut Self, sum: &mut Option<&mut (dyn Sum + 'static)>, slack: &mut u64| {
                let (pager, shelf) = (this.pager.as_ref(), this.shelf.as_ref());
                let sized = |w, p| {
                    pager
                        .and_then(|g| g.slot_bytes(w, p))
                        .or_else(|| shelf.and_then(|s| s.slot_bytes(w, p)))
                };
                let fence = &this.fence;
                this.base
                    .held
                    .bind_sized(plan, sized, &mut this.retired, |zone, bytes, holds| {
                        allocated = true;
                        crate::pause_grid(sum)?;
                        let want = unified_scratch_grow(bytes, holds, table, slack);
                        crate::kv::alloc_buf(ctx, zone, want, holds, fence)
                    })
            };
        let bound = match bind_once(self, &mut sum, &mut grow_slack) {
            Ok(r) => Ok(r),
            Err(e)
                if self.stash.alloc_bytes() > 0
                    || self.tap_stage.alloc_bytes() > 0
                    || self.snap_vram() > 0
                    || self.base.held.grows_large_scratch(plan)
                    || (is_alloc_oom(&e)
                        && !(self.graphs.is_empty()
                            && self.evicted.is_empty()
                            && self.retired.is_empty()
                            && self.mx4_kn.is_empty()
                            && self.base.held.scratch_bytes() == 0)) =>
            {
                // Free scratch or stash before retrying bind.
                eprintln!("warning: buffer bind failed, freeing graphs and scratch: {e}");
                crate::pause_grid(&mut sum).map_err(|e| undo(self, e))?;
                if let Some(pager) = &mut self.pager {
                    pager.unlend(self.ctx, None)?;
                }
                if self.base.held.grows_large_scratch(plan)
                    || (is_alloc_oom(&e) && self.base.held.scratch_bytes() > 0)
                {
                    self.base.held.drop_scratch(&mut self.retired);
                }
                self.stash.clear();
                self.tap_stage.drop_idle(self.ctx, sum.as_deref_mut())?;
                self.retire(sum.as_deref_mut(), true)?;
                self.demote_snaps(u64::MAX, sum.as_deref_mut())?;
                self.invalidate_mx4_kn(None, &mut sum)?;
                grow_slack = 0;
                bind_once(self, &mut sum, &mut grow_slack)
            }
            Err(e) => Err(e),
        };
        let _replaced = match bound {
            Ok(r) => r,
            Err(e) => {
                // Keep retired buffers alive until graphs evict and stream syncs.
                let _ = self.retire(sum.as_deref_mut(), true);
                return Err(e);
            }
        };
        let retired_count = self.retired.len().saturating_sub(before);
        if !self.retired.is_empty() || !self.evicted.is_empty() {
            self.retire(sum.as_deref_mut(), false)?;
        }
        if !moved_kept.is_empty() {
            let (mut remaps, mut missing) = (Vec::with_capacity(moved_kept.len()), HashSet::new());
            for (idx, lo, hi) in moved_kept {
                match self.base.held.kept_buf(idx).map(super::device_buf::<D>) {
                    Some(db) => remaps.push((lo, hi, db.device_ptr(), db.size())),
                    None => _ = missing.insert(lo),
                }
            }
            if !missing.is_empty() {
                self.retire_kept(sum.as_deref_mut(), &missing, &[])?;
            }
            self.rebind_kept(sum.as_deref_mut(), &remaps)?;
        }
        if let Some(limit) = avail {
            let over = |r: &Self| r.base.held.total() + extra + reserve(r) > limit;
            if !self.mx4_kn.is_empty() && over(self) {
                self.invalidate_mx4_kn(None, &mut sum)?;
            }
            if (self.stash.alloc_bytes() + self.tap_stage.alloc_bytes() + self.snap_vram() > 0)
                && over(self)
            {
                self.stash.clear();
                self.tap_stage.drop_idle(self.ctx, sum.as_deref_mut())?;
                self.trim_snaps(
                    self.base.held.total() + extra + reserve(self),
                    Some(limit),
                    sum.as_deref_mut(),
                )?;
            }
        }
        self.fit_tap_stage(
            self.base.held.total() + extra + stage(self),
            avail,
            sum.as_deref_mut(),
        )?;
        if allocated || retired_count > 0 {
            tessera_run::Run::note_cold_event(self);
            if let Some(t0) = alloc_start {
                let d = format_args!("plan={} retired={retired_count}", plan.id);
                self.note_cold("plan: alloc", t0, d);
            }
        }
        self.ptrs = self.bound_ptrs();
        self.kv.bind(plan);
        self.mx4_kn.bind_plan(plan);
        if self.pager.is_some() {
            crate::pause_grid(&mut sum).map_err(|e| undo(self, e))?;
            if let Some(pager) = &mut self.pager {
                // Loans above this plan's scratch stay. The rest go cold.
                let tail = self.base.held.scratch_tail(plan).map(|(buf, need)| {
                    let h = super::device_buf::<D>(buf);
                    (h.device_ptr(), h.size(), need)
                });
                pager.unlend(self.ctx, tail)?;
            }
        }
        let same_kept =
            self.pager.is_none() && tessera_run::cache::same_kept_layout(&self.base.plan, plan);
        if plan.id != 0
            && self.kernels.len() == plan.steps.len()
            && (plan.id == self.base.plan.id || same_kept)
        {
            self.rekey_graphs(self.base.plan.id, plan.id, sum.as_deref_mut())?;
            return self.rebind(plan, raw_bufs, false);
        }
        let cached = (plan.id != 0)
            .then(|| {
                self.plans
                    .remove(&plan.id)
                    .map(|c| (plan.id, c))
                    .or_else(|| {
                        self.pager
                            .is_none()
                            .then(|| tessera_run::cache::take_matching_plan(&mut self.plans, plan))
                            .flatten()
                    })
            })
            .flatten();
        if let Some((old_id, cached)) = cached {
            self.rekey_graphs(old_id, plan.id, sum.as_deref_mut())?;
            let prev = (prev_bound, prev_ptrs, prev_gen, prev_beside);
            self.stash_for_cached(plan.id, prev, sum.as_deref_mut())?;
            let stale = self.restore_plan(cached, false);
            return self.rebind(plan, raw_bufs, stale);
        }
        let compile_start = self.base.profile.is_some().then(Instant::now);
        crate::pause_grid(&mut sum)?;
        let resident: Vec<bool> = plan
            .steps
            .iter()
            .map(|s| s.kernel.resident().is_some())
            .collect();
        let can_mark = tessera_lower::Dialect::of(D::BACKEND) == tessera_lower::Dialect::Cuda;
        let n = plan.steps.len();
        let (mut kernels, mut waits) = (Vec::with_capacity(n), Vec::with_capacity(n));
        let (mut ids, mut planned_marked) = (Vec::with_capacity(n), Vec::with_capacity(n));
        let jobs = self
            .compiled
            .pending(&plan.steps, D::BACKEND, |j| kernels::ready(ctx, j));
        let needed = plan
            .steps
            .iter()
            .filter(|s| kernels::needs_kernel(s))
            .count();
        self.build_jobs(&jobs, needed.saturating_sub(jobs.len()))?;
        for (i, step) in plan.steps.iter().enumerate() {
            if !kernels::needs_kernel(step) {
                kernels.push(None);
                waits.push(false);
                ids.push(0);
                planned_marked.push(false);
                continue;
            }
            let fixed = |t, e, m| -> Result<_, Error> {
                Ok(if m {
                    cached_prefixed::<D>(marks::OFF, t, e)?
                } else {
                    cached_source::<D>(t, e)?
                })
            };
            // Generated and `pdl` kernels wait on `griddepcontrol`.
            let got = self
                .compiled
                .get(step, D::BACKEND, fixed, |s, e| Ok(ctx.compile(s, e)?))?;
            kernels.push(Some(got.kernel));
            waits.push(got.waits);
            ids.push(got.id);
            planned_marked.push(can_mark && !resident[i] && got.marked);
        }
        if self.base.plan.id != plan.id {
            self.stash_plan(prev_bound, prev_ptrs, prev_gen, prev_beside, sum)?;
        }
        self.range_dims.clear();
        self.planned = if self.overrides.is_some() {
            kernels.clone()
        } else {
            Vec::new()
        };
        (
            self.kernels,
            self.planned_waits,
            self.resident,
            self.planned_marked,
        ) = (kernels, waits, resident, planned_marked);
        self.index(plan);
        self.apply();
        self.read_attrs(plan, Some(&ids));
        if self.log_attrs || self.base.profile.is_some() {
            kernels::log_spills(plan, &self.attrs, &mut self.spills);
        }
        self.sync_grid();
        self.ready(plan)?;
        match shared.filter(|_| unmodified) {
            Some(arc) => self.base.adopt_shared(arc),
            None => self.base.adopt(plan),
        }
        (self.raw_buffers, self.dirty) = (raw_bufs.to_vec(), false);
        if self.base.held.weights_loaded()
            && self.pager.is_none()
            && !self.mx4_kn.shadow_reqs.is_empty()
        {
            self.ensure_mx4_kn(None)?;
        }
        tessera_run::Run::note_cold_event(self);
        if let Some(t0) = compile_start {
            let d = format_args!("plan={} steps={}", plan.id, plan.steps.len());
            self.note_cold("plan: compile", t0, d);
        }
        Ok(())
    }
    /// Builds `jobs` and keeps each generated kernel by its keys.
    pub(super) fn build_jobs(&mut self, jobs: &[Pending], ready: usize) -> Result<(), Error> {
        let built = kernels::build(self.ctx, jobs, &self.base.building, ready)?;
        for (job, kernel) in jobs.iter().zip(built) {
            if let Pending::Made { at, .. } = job {
                for key in at {
                    self.compiled.adopt(key, kernel.clone());
                }
            }
        }
        Ok(())
    }
    /// Notes each step's entry, once per distinct entry.
    fn index(&mut self, plan: &Plan) {
        (self.entries, self.uses) = (Vec::new(), Vec::new());
        let Some(files) = &mut self.overrides else {
            return;
        };
        let mut variants = HashSet::new();
        for (i, step) in plan.steps.iter().enumerate() {
            let source = step.kernel.source();
            let entry = overrides::entry(&source);
            let at = self.entries.iter().position(|(e, _)| e == entry);
            self.uses.push(at.unwrap_or(self.entries.len()));
            if at.is_none() {
                self.entries.push((entry.to_string(), i));
            }
            if variants.insert((source.hash(), kernels::group(step))) {
                files.know(entry, &overrides::text(step, D::BACKEND));
            }
        }
        files.want(self.entries.iter().map(|(e, _)| e.as_str()));
        // A served model's kernels need files to edit too.
        match self.write_files(plan) {
            Ok(w) if !w.is_empty() => eprintln!("tessera: wrote {} kernel files", w.len()),
            Ok(_) => {}
            Err(e) => eprintln!("tessera: kernel files: {e}"),
        }
    }
    /// Writes `plan`'s kernel text as files, keeping existing ones.
    pub(super) fn write_files(&self, plan: &Plan) -> Result<Vec<PathBuf>, Error> {
        let Some(files) = &self.overrides else {
            return Ok(Vec::new());
        };
        let mut written = Vec::new();
        for (entry, step) in &self.entries {
            written.extend(files.write(entry, &overrides::text(&plan.steps[*step], D::BACKEND))?);
        }
        Ok(written)
    }
    /// Stages alternate weight arenas, rolling back on alloc failure.
    pub(super) fn stage_weights_impl(&mut self, plan: &Plan) -> Result<(), Error> {
        let fatal = |e| Error::fatal("stage weights", e);
        if self.snap_vram() > 0 && self.base.reserve_stage(plan, self.extra_bytes()).is_err() {
            self.demote_snaps(u64::MAX, None)?;
        }
        self.base.reserve_stage(plan, self.extra_bytes())?;
        if !self.base.held.weights_loaded() {
            self.dirty = true;
            self.base
                .held
                .release_subset_weights(plan, &mut self.retired);
            self.retire(None, false)
                .inspect_err(|_| self.sync_ledger())
                .map_err(fatal)?;
        }
        let (ctx, fence) = (self.ctx, &self.fence);
        let staged = self
            .base
            .held
            .stage_weights(plan, |z, n, h| crate::kv::alloc_buf(ctx, z, n, h, fence));
        let mut base = (*self.base.plan).clone();
        base.id = Plan::fresh();
        if let Err(err) = staged {
            self.base.held.compact(&mut self.retired);
            self.retire(None, false)
                .and_then(|_| tessera_run::Run::replan_shared(self, Arc::new(base)))
                .map_err(fatal)?;
            return Err(err);
        }
        tessera_run::Run::replan_shared(self, Arc::new(base)).map_err(fatal)?;
        self.base.record_extra_weights(plan);
        Ok(())
    }
    /// Drops unused staged extra weights and rebinds base arenas.
    pub(super) fn drop_extra_weights_impl(&mut self, base: &Plan) -> Result<(), Error> {
        let fatal = |e| Error::fatal("drop extra weights", e);
        tessera_run::Run::check_ready(self)?;
        if self.base.extra_weights.is_empty() {
            return Ok(());
        }
        let (extra, mut base) = (self.base.extra_weights.clone(), base.clone());
        base.id = Plan::fresh();
        let (ctx, uni, fence) = (self.ctx, self.ctx.unified(), &self.fence);
        let (budget, mut used) = (
            self.base.budget(),
            self.base.held.total()
                + self.base.beside
                + self.base.stage
                + self.mx4_kn.bytes()
                + self.base.peer_charge(),
        );
        self.base
            .held
            .drop_extra_weights(&base, &extra, &mut self.retired, |z, n, h| {
                let next = tessera_run::held::check_repack_alloc(used, n, budget, uni)?;
                let buf = crate::kv::alloc_buf(ctx, z, n, h, fence)?;
                used = next;
                Ok(buf)
            })?;
        self.dirty = true;
        self.retire(None, false).map_err(fatal)?;
        tessera_run::Run::replan_shared(self, Arc::new(base)).map_err(fatal)?;
        self.base.extra_weights.clear();
        Ok(())
    }
}
