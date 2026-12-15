//! Paged KV pool resize and solo-growth helpers for drafters.

use crate::speculate::{DraftCore, VARY};
use crate::{DflyDrafter, Drafter, MtpDrafter};
use std::sync::Arc;
use tessera_engine_comm::Transport;
use tessera_engine_hooks::{Error, Lanes};

impl DraftCore {
    /// Agrees open status, layout, mode, and context across ranks.
    pub(crate) fn sync_open<T>(
        comm: &mut dyn Transport,
        mut res: Result<T, Error>,
        mut parts: impl FnMut(&mut T) -> (&mut Self, u64),
    ) -> Result<T, Error> {
        if comm.ranks() <= 1 {
            return res;
        }
        let mut msg = [0u8; 24];
        if let Ok(item) = &mut res {
            let (c, sig) = parts(item);
            let page = c.lanes.as_ref().map_or(0, |l| l.page);
            let words = [
                1u32,
                page.min(u32::MAX as usize) as u32,
                c.slots.min(u32::MAX as usize) as u32,
                c.context.min(u32::MAX as usize) as u32,
                sig as u32,
                (sig >> 32) as u32,
            ];
            for (i, w) in words.into_iter().enumerate() {
                msg[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
        }
        let msgs = comm.exchange(&msg).map_err(tessera_run::Error::from)?;
        let (mut first, mut min_ctx, mut all_ok, mut same) = (None, u32::MAX, true, true);
        for m in msgs {
            if m.len() != 24 {
                return Err(tessera_run::Error::RankOrder.into());
            }
            let u = |k: usize| u32::from_le_bytes(m[k..k + 4].try_into().unwrap());
            let (ok, page, slots, ctx) = (u(0), u(4), u(8), u(12));
            let sig = u(16) as u64 | ((u(20) as u64) << 32);
            all_ok &= ok == 1;
            if ok == 1 {
                same &= first.get_or_insert((page, slots, sig)) == &(page, slots, sig);
                min_ctx = min_ctx.min(ctx);
            }
        }
        if !all_ok {
            return match res {
                Err(e) => Err(e),
                Ok(_) => Err(tessera_run::Error::RankOrder.into()),
            };
        }
        if !same {
            return Err(Error::Rows);
        }
        let mut item = res?;
        let (c, _) = parts(&mut item);
        c.context = c.context.min(min_ctx as usize);
        c.runner.require_replan_vote();
        Ok(item)
    }

    /// Whether every rank supplies the same count.
    pub(crate) fn sync_same(runner: &mut dyn tessera_run::Run, n: usize) -> Result<bool, Error> {
        let v = n.min(u32::MAX as usize);
        let lo = runner.sync_min(v)?;
        let hi = u32::MAX as usize - runner.sync_min(u32::MAX as usize - v)?;
        Ok(lo == hi)
    }

    /// Whether every rank succeeded with the same count.
    pub(crate) fn sync_same_ok(&mut self, n: Option<usize>) -> Result<bool, Error> {
        let v = n.map_or(0, |k| k.min(u32::MAX as usize - 1) + 1);
        let lo = self.runner.sync_min(v)?;
        let hi = u32::MAX as usize - self.runner.sync_min(u32::MAX as usize - v)?;
        Ok(lo > 0 && lo == hi)
    }

    /// Active context limit, clamped by any rank-agreed solo cap.
    pub(crate) fn effective_ctx(&self) -> usize {
        self.solo_ctx.map_or(self.context, |c| self.context.min(c))
    }

    /// Beam fork limit bounded by agreed context and mapped rows.
    pub(crate) fn beam_ctx(&self) -> usize {
        let ctx = self.effective_ctx();
        self.solo_rows.map_or(ctx, |r| ctx.min(r))
    }

    /// Records rank-agreed solo context and mapped row limits.
    pub(crate) fn set_solo_bounds(&mut self, max_ctx: Option<usize>, cur_rows: Option<usize>) {
        self.solo_ctx = max_ctx;
        self.solo_rows = cur_rows;
    }

    fn lower_first(
        &mut self,
        first: &[(tessera_graph::DimName, u64)],
    ) -> Result<Arc<tessera_lower::Plan>, Error> {
        self.plans
            .wanting_shared(&self.graph, 0, self.init_wants, first, &VARY, &self.device)
            .map(|(p, _)| p)
            .map_err(Error::from)
    }

    fn apply_plan(
        &mut self,
        plan: Result<Arc<tessera_lower::Plan>, Error>,
    ) -> Result<(), (Error, bool)> {
        match plan {
            Ok(p) => self.runner.replan_shared(p).map_err(|e| {
                let comm = matches!(e, tessera_run::Error::Comm(_));
                (Error::from(e), comm)
            }),
            Err(e) => {
                let comm = matches!(self.runner.abort_replan(), Err(tessera_run::Error::Comm(_)));
                Err((e, comm))
            }
        }
    }

    /// Resizes drafter physical paged KV pool, preserving live pages.
    pub(crate) fn resize_kv_pool(&mut self, target_pages: usize) -> Result<usize, Error> {
        self.resize_kv_pool_with(target_pages, Ok(()))
    }

    pub(crate) fn resize_kv_pool_with(
        &mut self,
        target_pages: usize,
        preflight: Result<(), Error>,
    ) -> Result<usize, Error> {
        let Some(lanes) = &self.lanes else {
            preflight?;
            return Ok(0);
        };
        let (cur, page) = (lanes.pages(), lanes.page);
        let new_pages = target_pages.clamp(self.min_pool_pages, self.max_pool_pages);
        if new_pages == cur && self.runner.plan().ranks <= 1 {
            preflight?;
            return Ok(cur);
        }
        let old = self.device.clone();
        self.device = old.clone().with_kept_alloc(Some(new_pages * page));
        self.plans.clear();
        let first = Self::init_sizes(&self.graph, self.slots, self.first_rows);
        let plan = preflight.and_then(|()| self.lower_first(&first));
        if let Err((e, comm)) = self.apply_plan(plan) {
            (self.device, _) = (old, self.plans.clear());
            if !comm {
                let old_plan = self.lower_first(&first);
                if self.apply_plan(old_plan).is_err() {
                    return Err(Error::Run(tessera_run::Error::Inconsistent));
                }
            }
            return Err(e);
        }
        if new_pages != cur
            && let Some(lanes) = &mut self.lanes
        {
            lanes.set_pool(new_pages);
        }
        tessera_run::trim_heap();
        Ok(new_pages)
    }

    /// Grows single-rank solo pools or rejects overflow on 1-slot pools.
    pub(crate) fn ensure_solo_pool(&mut self, ctx: usize, actual_rows: usize) -> Result<(), Error> {
        if self.slots != 1 {
            return Ok(());
        }
        let Some(lanes) = &self.lanes else {
            return Ok(());
        };
        let ranked = self.runner.plan().ranks > 1;
        if !self.managed_pool && !ranked && lanes.pages() < self.max_pool_pages {
            let need = ctx.div_ceil(lanes.page);
            if need > lanes.pages() {
                self.resize_kv_pool((lanes.pages() * 2).max(need).min(self.max_pool_pages))?;
            }
        }
        let Some(lanes) = &self.lanes else {
            return Ok(());
        };
        let cap = lanes.pages().saturating_mul(lanes.page);
        let cap = if ranked && !self.managed_pool {
            self.runner.sync_min(cap)?
        } else {
            cap
        };
        if actual_rows > cap {
            if ranked
                && self.managed_pool
                && let Err(e @ tessera_run::Error::Comm(_)) = self.runner.abort_replan()
            {
                return Err(e.into());
            }
            return Err(Error::RowPlace);
        }
        Ok(())
    }
}

impl Drafter {
    /// Resizes the drafter's physical paged KV pool after draining overlap.
    pub fn resize_kv_pool(&mut self, target_pages: usize) -> Result<usize, Error> {
        let drain = self.drain_overlap();
        self.core.resize_kv_pool_with(target_pages, drain)
    }
}

macro_rules! draft_pool_common {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl $ty {
                /// Read-only access to the drafter's paged KV map.
                pub fn lanes(&self) -> Option<&Lanes> {
                    self.core.lanes.as_ref()
                }

                /// Mutable access to the drafter's paged KV map.
                pub fn lanes_mut(&mut self) -> Option<&mut Lanes> {
                    self.core.lanes.as_mut()
                }

                /// Maximum physical KV pages allowed for this drafter.
                pub fn max_pool_pages(&self) -> usize {
                    self.core.max_pool_pages
                }

                /// Toggles external solo pool growth management on this drafter.
                pub fn set_managed_pool(&mut self, managed: bool) {
                    self.core.managed_pool = managed;
                    if !managed {
                        self.core.set_solo_bounds(None, None);
                    }
                }

                /// Sets rank-agreed solo context and mapped row limits.
                pub fn set_solo_bounds(&mut self, max_ctx: Option<usize>, cur_rows: Option<usize>) {
                    self.core.set_solo_bounds(max_ctx, cur_rows);
                }
            }
        )+
    };
}

macro_rules! draft_pool_resize {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl $ty {
                /// Resizes the drafter's physical paged KV pool.
                pub fn resize_kv_pool(&mut self, target_pages: usize) -> Result<usize, Error> {
                    self.core.resize_kv_pool(target_pages)
                }
            }
        )+
    };
}

draft_pool_common!(Drafter, MtpDrafter, DflyDrafter);
draft_pool_resize!(MtpDrafter, DflyDrafter);
