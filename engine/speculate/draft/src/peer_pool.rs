//! Paged drafter peer pool checks and synchronized growth helpers.

use crate::{DflyDrafter, MtpDrafter};
use tessera_engine_hooks::{Error, Hooks, Lanes};

/// Paged drafter peer synchronized with target kept KV growth.
pub trait KeptPeer {
    fn peer_lanes(&self) -> Option<&Lanes> {
        None
    }
    fn peer_lanes_mut(&mut self) -> Option<&mut Lanes> {
        None
    }
    fn peer_max_pages(&self) -> usize {
        usize::MAX
    }
    fn peer_resize(&mut self, target: usize) -> Result<usize, Error> {
        Ok(target)
    }
    fn peer_copy_pages(
        &mut self,
        _page: usize,
        _copies: &[tessera_kv::PageCopy],
    ) -> Result<(), Error> {
        Ok(())
    }
}

macro_rules! impl_kept_peer {
    ($ty:ty) => {
        impl KeptPeer for $ty {
            fn peer_lanes(&self) -> Option<&Lanes> {
                self.lanes()
            }
            fn peer_lanes_mut(&mut self) -> Option<&mut Lanes> {
                self.lanes_mut()
            }
            fn peer_max_pages(&self) -> usize {
                self.max_pool_pages()
            }
            fn peer_resize(&mut self, target: usize) -> Result<usize, Error> {
                self.resize_kv_pool(target)
            }
            fn peer_copy_pages(
                &mut self,
                page: usize,
                copies: &[tessera_kv::PageCopy],
            ) -> Result<(), Error> {
                self.copy_kept_pages(page, copies).map(|_| ())
            }
        }
    };
}

impl_kept_peer!(MtpDrafter);
impl_kept_peer!(DflyDrafter);
impl KeptPeer for () {}

/// Rejects incompatible target and drafter paged layouts across ranks.
pub fn check_peer_paged_layout(
    target: &mut dyn Hooks,
    drafter: Option<&Lanes>,
    same_kind: bool,
) -> Result<(), Error> {
    let ok = match (target.lanes(), drafter) {
        (Some(tl), Some(dl)) => tl.page == dl.page && dl.pages() >= tl.pages(),
        (Some(_), None) | (None, Some(_)) => !same_kind,
        (None, None) => true,
    };
    if target.rank().is_none() {
        return if ok { Ok(()) } else { Err(Error::Rows) };
    }
    let mut all_ok = target.sync_min(usize::from(ok))? > 0;
    let cap = u32::MAX as usize;
    let (tp, tc) = target.lanes().map_or((0, 0), |l| (l.page, l.pages()));
    let (dp, dc) = drafter.map_or((0, 0), |l| (l.page, l.pages()));
    let any_paged = target.sync_min(usize::from(tp == 0 && dp == 0))? == 0;
    if any_paged {
        for v in [tp, tc, dp, dc] {
            let lo = target.sync_min(v)?;
            let hi = cap - target.sync_min(cap.saturating_sub(v))?;
            all_ok &= lo == hi;
        }
    }
    if !all_ok {
        return Err(Error::Rows);
    }
    Ok(())
}

/// Rejects unmanaged drafters with shared or underfilled paged pools.
pub fn check_unmanaged_pool(
    target: &mut dyn Hooks,
    unmanaged: bool,
    slots: usize,
    lanes: Option<&Lanes>,
    max_pages: usize,
) -> Result<(), Error> {
    let ranked = target.rank().is_some();
    let bad = unmanaged
        && lanes.is_some_and(|l| {
            (slots > 1 && l.shared())
                || (ranked && slots == 1 && (l.shared() || l.pages() < max_pages))
        });
    let agreed = if ranked {
        target.sync_min(usize::from(!bad))? > 0
    } else {
        !bad
    };
    agreed.then_some(()).ok_or(Error::Stateful)
}

pub fn is_capacity_err(e: &Error) -> bool {
    matches!(e, Error::Kept(tessera_kv::Error::NoRoom(_)))
        || matches!(e, Error::Run(r) if r.is_oom())
}

pub fn is_fatal_res(r: &Result<usize, Error>) -> bool {
    r.as_ref().is_err_and(|e| !is_capacity_err(e))
}

pub fn fatal_resize_err(
    t_res: Option<Result<usize, Error>>,
    p_res: Option<Result<usize, Error>>,
) -> Error {
    for r in [t_res, p_res].into_iter().flatten() {
        if let Err(e) = r
            && !is_capacity_err(&e)
        {
            return e;
        }
    }
    Error::RowPlace
}

fn restore_target(target: &mut dyn Hooks, cur: usize) -> bool {
    cur > 0
        && target.resize_kv_pool(cur).is_ok_and(|g| g == cur)
        && target.lanes().is_some_and(|l| l.pages() == cur)
}

fn restore_peer(peer: &mut impl KeptPeer, cur: usize) -> bool {
    cur > 0
        && peer.peer_resize(cur).is_ok_and(|g| g == cur)
        && peer.peer_lanes().is_some_and(|l| l.pages() == cur)
}

/// Resizes target and peer pools with rollback on failure.
pub fn grow_dual(
    target: &mut dyn Hooks,
    peer: &mut impl KeptPeer,
    cur: usize,
    goal: usize,
    ranked: bool,
) -> Result<bool, Error> {
    let agree = |t: &mut dyn Hooks, b: bool| -> Result<bool, Error> {
        if ranked {
            Ok(t.sync_min(usize::from(b))? > 0)
        } else {
            Ok(b)
        }
    };
    let peer_cur = peer.peer_lanes().map_or(0, Lanes::pages);
    let t_res = target.resize_kv_pool(goal);
    let t_ok = agree(target, t_res.as_ref().is_ok_and(|&g| g == goal))?;
    let t_no_fatal = agree(target, !is_fatal_res(&t_res))?;
    let need_peer = !agree(target, !(peer_cur > 0 && peer_cur < goal))?;
    let p_res = (t_ok && need_peer).then(|| peer.peer_resize(goal));
    let p_ok = match &p_res {
        None => t_ok,
        Some(r) => agree(target, r.as_ref().is_ok_and(|&g| g >= goal))?,
    };
    let p_no_fatal = match &p_res {
        None => true,
        Some(r) => agree(target, !is_fatal_res(r))?,
    };
    if t_ok && p_ok {
        return Ok(true);
    }
    let t_bad = matches!(&t_res, Err(Error::Run(tessera_run::Error::Inconsistent)));
    let t_need = target.lanes().is_some_and(|l| l.pages() != cur);
    let t_any = !agree(target, !t_need)?;
    let t_rest = (!t_any || restore_target(target, cur)) && !t_bad;
    let t_all = agree(target, t_rest)?;
    let p_all = if let Some(pr) = &p_res {
        let p_bad = matches!(pr, Err(Error::Run(tessera_run::Error::Inconsistent)));
        let p_need = peer.peer_lanes().is_some_and(|l| l.pages() != peer_cur);
        let p_any = !agree(target, !p_need)?;
        let p_rest = (!p_any || restore_peer(peer, peer_cur)) && !p_bad;
        agree(target, p_rest)?
    } else {
        true
    };
    if !t_all || !p_all {
        return Err(Error::Run(tessera_run::Error::Inconsistent));
    }
    if !t_no_fatal || !p_no_fatal {
        return Err(fatal_resize_err(Some(t_res), p_res));
    }
    Ok(false)
}
