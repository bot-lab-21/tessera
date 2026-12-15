//! Dynamic paged KV pool agreement and growth for solo speculation.

use crate::{DflyDrafter, Drafter, MtpDrafter};
use tessera_engine_comm::{Reader, Writer};
use tessera_engine_hooks::lanes::Lanes;
use tessera_engine_hooks::{Error, Hooks};

/// Context limit for slot zero on paged targets including growth.
pub fn solo_max_ctx(target: &dyn Hooks) -> usize {
    let ctx = target.context();
    match target.lanes() {
        None => ctx,
        Some(l) if l.split() || l.tiered() => ctx.min(l.kv_pages().saturating_mul(l.page)),
        Some(l) => ctx.min(
            target
                .max_pool_pages()
                .max(l.pages())
                .saturating_mul(l.page),
        ),
    }
}

/// Maps or resets slot zero on a paged pool.
fn map_lanes(lanes: &mut Lanes, slots: usize) {
    if (slots > 1 && lanes.shared()) || lanes.split() || lanes.tiered() {
        let _ = lanes.map_solo();
    } else {
        lanes.reset();
    }
}

/// Maps or resets slot zero on `target` for solo execution.
pub fn map_solo_lanes(target: &mut dyn Hooks) {
    let slots = target.slots();
    if let Some(lanes) = target.lanes_mut() {
        map_lanes(lanes, slots);
    }
}

fn capacity_err(e: &Error) -> bool {
    matches!(e, Error::Kept(tessera_kv::Error::NoRoom(_)))
        || matches!(e, Error::Run(r) if r.is_oom())
}

/// Paged KV pool exposed by a solo drafter.
pub trait PagedPool {
    fn pool_context(&self) -> usize;
    fn pool_slots(&self) -> usize;
    fn pool_lanes(&self) -> Option<&Lanes>;
    fn pool_lanes_mut(&mut self) -> Option<&mut Lanes>;
    fn pool_max_pages(&self) -> usize;
    fn pool_resize(&mut self, target_pages: usize) -> Result<usize, Error>;
    fn pool_set_bounds(&mut self, max_ctx: Option<usize>, cur_rows: Option<usize>);
}

macro_rules! impl_paged_pool {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl PagedPool for $ty {
                fn pool_context(&self) -> usize {
                    self.context()
                }
                fn pool_slots(&self) -> usize {
                    self.slots()
                }
                fn pool_lanes(&self) -> Option<&Lanes> {
                    self.lanes()
                }
                fn pool_lanes_mut(&mut self) -> Option<&mut Lanes> {
                    self.lanes_mut()
                }
                fn pool_max_pages(&self) -> usize {
                    self.max_pool_pages()
                }
                fn pool_resize(&mut self, target_pages: usize) -> Result<usize, Error> {
                    self.resize_kv_pool(target_pages)
                }
                fn pool_set_bounds(&mut self, max_ctx: Option<usize>, cur_rows: Option<usize>) {
                    self.set_solo_bounds(max_ctx, cur_rows);
                }
            }
        )+
    };
}

impl_paged_pool!(Drafter, MtpDrafter, DflyDrafter);

pub trait PoolOps {
    fn ranked(&self) -> bool;
    fn sync_min(&mut self, value: usize) -> Result<usize, Error>;
    fn slots(&self) -> usize;
    fn lanes(&self) -> Option<&Lanes>;
    fn lanes_mut(&mut self) -> Option<&mut Lanes>;
    fn max_pool_pages(&self) -> usize;
    fn resize_kv_pool(&mut self, target_pages: usize) -> Result<usize, Error>;
}

impl PoolOps for dyn Hooks + '_ {
    fn ranked(&self) -> bool {
        self.rank().is_some()
    }
    fn sync_min(&mut self, value: usize) -> Result<usize, Error> {
        Hooks::sync_min(self, value)
    }
    fn slots(&self) -> usize {
        Hooks::slots(self)
    }
    fn lanes(&self) -> Option<&Lanes> {
        Hooks::lanes(self)
    }
    fn lanes_mut(&mut self) -> Option<&mut Lanes> {
        Hooks::lanes_mut(self)
    }
    fn max_pool_pages(&self) -> usize {
        Hooks::max_pool_pages(self)
    }
    fn resize_kv_pool(&mut self, target_pages: usize) -> Result<usize, Error> {
        Hooks::resize_kv_pool(self, target_pages)
    }
}

struct PeerOps<'a, P: PagedPool> {
    sync: &'a mut dyn Hooks,
    peer: &'a mut P,
}

impl<P: PagedPool> PoolOps for PeerOps<'_, P> {
    fn lanes(&self) -> Option<&Lanes> {
        self.peer.pool_lanes()
    }
    fn lanes_mut(&mut self) -> Option<&mut Lanes> {
        self.peer.pool_lanes_mut()
    }
    fn max_pool_pages(&self) -> usize {
        self.peer.pool_max_pages()
    }
    fn resize_kv_pool(&mut self, target_pages: usize) -> Result<usize, Error> {
        self.peer.pool_resize(target_pages)
    }
    fn slots(&self) -> usize {
        self.peer.pool_slots()
    }
    fn ranked(&self) -> bool {
        self.sync.rank().is_some()
    }
    fn sync_min(&mut self, value: usize) -> Result<usize, Error> {
        self.sync.sync_min(value)
    }
}

/// Local KV pool capabilities exchanged once at solo request start.
#[derive(Clone, Copy)]
pub struct PoolCap {
    has_lanes: bool,
    max_ctx: usize,
    cur_rows: usize,
    cur_pages: usize,
    page: usize,
    resizable: bool,
}

impl PoolCap {
    pub fn from_parts(ctx: usize, lanes: Option<&Lanes>, max_pool_pages: usize) -> Self {
        match lanes {
            None => Self {
                has_lanes: false,
                max_ctx: ctx,
                cur_rows: ctx,
                cur_pages: 0,
                page: 0,
                resizable: false,
            },
            Some(l) if l.split() || l.tiered() => {
                let rows = ctx.min(l.kv_pages().saturating_mul(l.page));
                Self {
                    has_lanes: true,
                    max_ctx: rows,
                    cur_rows: rows,
                    cur_pages: l.kv_pages(),
                    page: l.page,
                    resizable: false,
                }
            }
            Some(l) => {
                let cur = l.pages();
                let max_p = max_pool_pages.max(cur);
                let max_r = ctx.min(max_p.saturating_mul(l.page));
                let rows = ctx.min(cur.saturating_mul(l.page));
                Self {
                    has_lanes: true,
                    max_ctx: max_r,
                    cur_rows: rows,
                    cur_pages: cur,
                    page: l.page,
                    resizable: l.page > 0,
                }
            }
        }
    }

    pub fn from_target(target: &dyn Hooks) -> Self {
        Self::from_parts(target.context(), target.lanes(), target.max_pool_pages())
    }

    pub fn from_pool<P: PagedPool>(pool: &P) -> Self {
        Self::from_parts(
            pool.pool_context(),
            pool.pool_lanes(),
            pool.pool_max_pages(),
        )
    }

    fn encode(&self, w: &mut Writer) {
        let flags = u32::from(self.has_lanes) | (u32::from(self.resizable) << 1);
        w.u32(flags)
            .u32(self.max_ctx as u32)
            .u32(self.cur_rows as u32)
            .u32(self.cur_pages as u32)
            .u32(self.page as u32);
    }

    fn decode(r: &mut Reader) -> Option<Self> {
        let flags = r.u32()?;
        Some(Self {
            has_lanes: (flags & 1) != 0,
            resizable: (flags & 2) != 0,
            max_ctx: r.u32()? as usize,
            cur_rows: r.u32()? as usize,
            cur_pages: r.u32()? as usize,
            page: r.u32()? as usize,
        })
    }
}

/// Follower wire payload, overlap flag, and agreed solo pools.
pub type FollowExchange = (Vec<u8>, bool, Vec<SoloPool>);

/// Per-rank solo metadata carried on the request start exchange.
#[derive(Clone)]
pub struct SoloMeta {
    pub overlap: bool,
    pub pools: Vec<PoolCap>,
}

impl SoloMeta {
    pub fn one<P: PagedPool>(target: &dyn Hooks, drafter: &P, overlap: bool) -> Self {
        Self {
            overlap,
            pools: vec![PoolCap::from_target(target), PoolCap::from_pool(drafter)],
        }
    }

    pub fn two<A: PagedPool, B: PagedPool>(target: &dyn Hooks, a: &A, b: &B) -> Self {
        Self {
            overlap: false,
            pools: vec![
                PoolCap::from_target(target),
                PoolCap::from_pool(a),
                PoolCap::from_pool(b),
            ],
        }
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut w = Writer(Vec::with_capacity(8 + self.pools.len() * 20));
        w.u32(u32::from(self.overlap)).u32(self.pools.len() as u32);
        for cap in &self.pools {
            cap.encode(&mut w);
        }
        w.0
    }

    fn decode(bytes: &[u8]) -> Option<Self> {
        let mut r = Reader(bytes);
        let overlap = r.u32()? != 0;
        let count = r.u32()? as usize;
        let mut pools = Vec::with_capacity(count);
        for _ in 0..count {
            pools.push(PoolCap::decode(&mut r)?);
        }
        r.is_empty().then_some(Self { overlap, pools })
    }

    /// Exchanges solo request payload and metadata from rank 0.
    pub fn exchange_lead(
        &self,
        target: &mut dyn Hooks,
        wire: Option<&[u8]>,
    ) -> Result<(bool, Vec<SoloPool>), Error> {
        let metas = match wire {
            Some(w) => target
                .told_meta(w, &self.encode())?
                .map_or_else(Vec::new, |(_, m)| m),
            None => Vec::new(),
        };
        SoloPool::agree_meta(&metas, self)
    }

    /// Receives payload and agrees solo metadata on a follower.
    pub fn exchange_follow(&self, target: &mut dyn Hooks) -> Result<Option<FollowExchange>, Error> {
        let mine = target.take_held().map_or_else(Vec::new, |p| p.to_bytes());
        let Some((told, metas)) = target.told_meta(&mine, &self.encode())? else {
            return Ok(None);
        };
        if told.is_empty() {
            return Ok(None);
        }
        map_solo_lanes(target);
        let (overlap, pools) = SoloPool::agree_meta(&metas, self)?;
        Ok(Some((told, overlap, pools)))
    }
}

/// Rank-agreed solo KV pool capacity and dynamic growth tracker.
#[derive(Clone, Copy)]
pub struct SoloPool {
    pub max_ctx: usize,
    pub cur_rows: usize,
    cur_pages: usize,
    page: usize,
    resizable: bool,
}

impl SoloPool {
    fn from_rank_caps(caps: &[PoolCap]) -> Result<Self, Error> {
        let first = caps.first().ok_or(Error::Wire)?;
        let all_paged = caps.iter().all(|c| c.has_lanes);
        let max_ctx = caps
            .iter()
            .map(|c| c.max_ctx)
            .min()
            .unwrap_or(first.max_ctx);
        let cur_rows = caps
            .iter()
            .map(|c| c.cur_rows)
            .min()
            .unwrap_or(first.cur_rows);
        let cur_pages = caps
            .iter()
            .map(|c| c.cur_pages)
            .min()
            .unwrap_or(first.cur_pages);
        let min_page = caps.iter().map(|c| c.page).min().unwrap_or(first.page);
        let same_page = caps.iter().all(|c| c.page == min_page);
        if all_paged && !same_page {
            return Err(Error::RowPlace);
        }
        let page = if all_paged { min_page } else { 0 };
        let resizable = all_paged && same_page && caps.iter().all(|c| c.resizable);
        let max_ctx = if resizable {
            max_ctx
        } else {
            max_ctx.min(cur_rows)
        };
        Ok(Self {
            max_ctx,
            cur_rows,
            cur_pages,
            page,
            resizable,
        })
    }

    /// Agrees overlap flag and all pool bounds from per-rank metadata.
    pub fn agree_meta(metas: &[Vec<u8>], local: &SoloMeta) -> Result<(bool, Vec<Self>), Error> {
        let decoded: Vec<SoloMeta> = if metas.is_empty() {
            Vec::new()
        } else {
            metas
                .iter()
                .map(|m| SoloMeta::decode(m).ok_or(Error::Wire))
                .collect::<Result<_, _>>()?
        };
        let all: Vec<&SoloMeta> = if decoded.is_empty() {
            vec![local]
        } else {
            decoded.iter().collect()
        };
        let n = local.pools.len();
        if all.iter().any(|m| m.pools.len() != n) {
            return Err(Error::Wire);
        }
        let overlap = all.iter().all(|m| m.overlap);
        let mut pools = Vec::with_capacity(n);
        for i in 0..n {
            let caps: Vec<PoolCap> = all.iter().map(|m| m.pools[i]).collect();
            pools.push(Self::from_rank_caps(&caps)?);
        }
        Ok((overlap, pools))
    }

    /// Maps slot zero and applies agreed drafter pool bounds.
    pub fn bind_drafter<P: PagedPool>(drafter: &mut P, pool: Self) -> Self {
        let slots = drafter.pool_slots();
        if let Some(lanes) = drafter.pool_lanes_mut() {
            map_lanes(lanes, slots);
        }
        drafter.pool_set_bounds(Some(pool.max_ctx), Some(pool.cur_rows));
        pool
    }

    /// Clamps `max_ctx` to the current agreed physical capacity.
    pub fn clamp_oom(&mut self) -> usize {
        self.max_ctx = self.max_ctx.min(self.cur_rows);
        self.max_ctx
    }

    /// Clamps `max_ctx` strictly below a row count that failed growth.
    pub fn cap_below(&mut self, need_rows: usize) -> usize {
        let limit = if self.page > 0 {
            need_rows
                .div_ceil(self.page)
                .saturating_sub(1)
                .saturating_mul(self.page)
        } else {
            self.cur_rows
        };
        self.max_ctx = self.max_ctx.min(limit.max(self.cur_rows));
        self.max_ctx
    }

    /// Grows target pool for tree proposal, capping on OOM.
    pub fn fit_tree(
        &mut self,
        target: &mut dyn Hooks,
        need: usize,
        set_cap: impl FnOnce(usize),
    ) -> Result<bool, Error> {
        if need > self.max_ctx {
            return Ok(false);
        }
        let ok = self.ensure(target, need)?;
        if !ok {
            set_cap(self.cap_below(need));
        }
        Ok(ok)
    }

    /// Grows target pool for verify, returning limit on OOM.
    pub fn shrink_on_oom(
        &mut self,
        target: &mut dyn Hooks,
        (start, fixed, want): (usize, usize, usize),
        set_cap: impl FnOnce(usize),
    ) -> Result<Option<usize>, Error> {
        if self.ensure(target, want)? {
            return Ok(Some(usize::MAX));
        }
        let must = start + 1 + fixed;
        let cap = if want > must && self.ensure(target, must)? {
            self.cap_below(want)
        } else {
            self.clamp_oom()
        };
        set_cap(cap);
        let avail = self.cur_rows.min(cap);
        Ok((must <= avail).then_some(avail))
    }

    /// Grows a dynamic paged target pool across ranks.
    pub fn ensure(&mut self, target: &mut dyn Hooks, need_rows: usize) -> Result<bool, Error> {
        self.ensure_ops(target, need_rows)
    }

    /// Grows a dynamic paged drafter pool across ranks.
    pub fn ensure_drafter<P: PagedPool>(
        &mut self,
        target: &mut dyn Hooks,
        drafter: &mut P,
        need_rows: usize,
    ) -> Result<bool, Error> {
        let mut ops = PeerOps {
            sync: target,
            peer: drafter,
        };
        self.ensure_ops(&mut ops, need_rows)
    }

    /// Grows an optional drafter pool, capping `limit` on OOM.
    pub fn ensure_capped<P: PagedPool>(
        pool: &mut Option<Self>,
        target: &mut dyn Hooks,
        drafter: &mut P,
        limit: &mut usize,
        need: usize,
    ) -> Result<bool, Error> {
        if let Some(p) = pool {
            if !p.ensure_drafter(target, drafter, need)? {
                *limit = (*limit).min(p.cap_below(need));
                drafter.pool_set_bounds(Some(*limit), Some(p.cur_rows));
                return Ok(false);
            }
            drafter.pool_set_bounds(Some((*limit).min(p.max_ctx)), Some(p.cur_rows));
        }
        Ok(true)
    }

    pub fn ensure_ops<O: PoolOps + ?Sized>(
        &mut self,
        ops: &mut O,
        need_rows: usize,
    ) -> Result<bool, Error> {
        if need_rows <= self.cur_rows {
            return Ok(true);
        }
        if !self.resizable || self.page == 0 {
            return Ok(false);
        }
        let need = need_rows.div_ceil(self.page);
        let ranked = ops.ranked();
        let local_cur = ops.lanes().map_or(0, Lanes::pages);
        let local_max = ops.max_pool_pages().max(local_cur);
        let cap = if ranked {
            ops.sync_min(local_max)?
        } else {
            local_max
        };
        let max_pages = self.max_ctx.div_ceil(self.page).min(cap);
        if max_pages < need {
            return Ok(false);
        }
        let goal = self.cur_pages.saturating_mul(2).max(need).min(max_pages);
        if self.try_grow_ops(ops, goal, ranked)? {
            return Ok(true);
        }
        if goal > need && self.try_grow_ops(ops, need, ranked)? {
            return Ok(true);
        }
        Ok(false)
    }

    fn try_grow_ops<O: PoolOps + ?Sized>(
        &mut self,
        ops: &mut O,
        goal: usize,
        ranked: bool,
    ) -> Result<bool, Error> {
        let all = |ops: &mut O, b: bool| -> Result<bool, Error> {
            match ranked {
                true => Ok(ops.sync_min(usize::from(b))? > 0),
                false => Ok(b),
            }
        };
        let local_cur = ops.lanes().map_or(0, Lanes::pages);
        let any_grow = !all(ops, local_cur >= goal)?;
        let target = local_cur.max(goal);
        let res = match any_grow {
            true => ops.resize_kv_pool(target),
            false => Ok(local_cur),
        };
        let after = ops.lanes().map_or(local_cur, Lanes::pages);
        let ok = match any_grow {
            true => res.as_ref().is_ok_and(|&g| g == target) && after == target,
            false => after >= goal,
        };
        let fatal = res.as_ref().is_err_and(|e| !capacity_err(e));
        let agreed = all(ops, ok)?;
        let no_fatal = all(ops, !fatal)?;
        if !agreed {
            let bad = matches!(&res, Err(Error::Run(tessera_run::Error::Inconsistent)));
            let any_restore = !all(ops, after == local_cur)?;
            let restored = (!any_restore
                || (local_cur > 0
                    && ops.resize_kv_pool(local_cur).is_ok_and(|g| g == local_cur)
                    && ops.lanes().is_some_and(|l| l.pages() == local_cur)))
                && !bad;
            if !all(ops, restored)? {
                return Err(Error::Run(tessera_run::Error::Inconsistent));
            }
            if !no_fatal {
                return Err(match res {
                    Err(e) if !capacity_err(&e) => e,
                    _ => Error::RowPlace,
                });
            }
            return Ok(false);
        }
        self.cur_pages = goal;
        self.cur_rows = self.max_ctx.min(goal.saturating_mul(self.page));
        if ops.slots() > 1
            && let Some(lanes) = ops.lanes_mut()
        {
            let _ = lanes.map_solo();
        }
        Ok(true)
    }
}
