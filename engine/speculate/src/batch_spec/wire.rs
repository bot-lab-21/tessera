//! Wire codec and rank loop for batched speculative rounds.

use super::tuned::Policy;
use super::{Admitted, retire_from};
use crate::batch_dual::round::{Round, SlotDraft};
use crate::peer_pool::{fatal_resize_err, is_fatal_res};
use crate::solo::decode_told;
use crate::spec_len::SpecLen;
use tessera_engine_comm::{Reader, Writer};
use tessera_engine_hooks::{Error, ExactAdopt, Kept, Request, Sink, queue_request};
use tessera_models::dflash_ttt::TttState;
use tessera_run::Error as RunError;

impl<'a, D: SlotDraft<'a>> Round<'a, D> {
    /// Retains finished slots for reuse. Gives whether reuse is on.
    pub fn reuse(&mut self) -> bool {
        if !self.draft.reuses() {
            return false;
        }
        let slots = self.core.target.slots().min(self.draft.slots());
        self.reuse = self.core.reuse(slots);
        self.reuse
    }

    /// Sets the maximum prompt rows per prefill step.
    pub fn with_prefill_chunk(mut self, rows: usize) -> Self {
        self.core.prefill_chunk = rows.max(1);
        self
    }

    /// Queues an answer. Unfit requests finish at once.
    pub fn submit(&mut self, request: Request, sink: Sink) {
        queue_request(&mut self.core.waiting, self.core.max_ctx, request, sink);
        let counts = self.counts();
        self.core.load.set(counts, 0);
    }

    /// Whether any answer is waiting, prefilling, decoding, or paused.
    pub fn busy(&self) -> bool {
        self.counts() != (0, 0)
    }

    fn counts(&self) -> (usize, usize) {
        let running = self.active.len() + self.prefilling.len();
        (running, self.core.waiting.len() + self.draft.parked())
    }

    /// Applies the timing, TTT deltas and cancels of one round.
    fn apply_round(&mut self, timing: Option<(u32, f64)>, ttt: &[u8], cancelled: &[u32]) {
        D::timing(self, timing);
        if let Some(t) = self.draft.ttt() {
            t.apply_wire(ttt);
        }
        for s in retire_from(&mut self.active, cancelled, |s| s.seq.slot) {
            D::retire(self, s);
        }
    }

    fn run_round(&mut self, admitted: Vec<Admitted>, follower: bool) -> Result<(), Error> {
        let res = self.exec_round(admitted, follower);
        if res.is_err() {
            D::abort(self);
        }
        res
    }

    /// Starts or flushes dynamic profiling on the target engine.
    pub fn settle(&mut self) -> Result<(), Error> {
        self.core.target.settle()
    }

    fn sync_resize(&mut self, want: usize, cur: usize) -> Result<bool, Error> {
        let agree = |t: &mut dyn tessera_engine_hooks::Hooks, b: bool| -> Result<bool, Error> {
            Ok(t.sync_min(usize::from(b))? > 0)
        };
        let peer_cur = self.draft.peer_pages().unwrap_or(0);
        let t_res = self.core.target.resize_kv_pool(want);
        let t_ok = agree(self.core.target, t_res.as_ref().is_ok_and(|&g| g == want))?;
        let t_no_fatal = agree(self.core.target, !is_fatal_res(&t_res))?;
        let peer_want = peer_cur > 0 && (want < cur || peer_cur < want);
        let need_peer = !agree(self.core.target, !peer_want)?;
        let p_res = (t_ok && need_peer).then(|| self.draft.resize_peer(want));
        let p_ok = match &p_res {
            None => t_ok,
            Some(r) => agree(self.core.target, r.as_ref().is_ok_and(|&g| g >= want))?,
        };
        let p_no_fatal = match &p_res {
            None => true,
            Some(r) => agree(self.core.target, !is_fatal_res(r))?,
        };
        if t_ok && p_ok {
            return Ok(true);
        }
        let t_bad = matches!(&t_res, Err(Error::Run(RunError::Inconsistent)));
        let t_need = self.core.target.lanes().is_some_and(|l| l.pages() != cur);
        let t_any = !agree(self.core.target, !t_need)?;
        let t_rest = (!t_any
            || (cur > 0
                && self.core.target.resize_kv_pool(cur).is_ok_and(|g| g == cur)
                && self.core.target.lanes().is_some_and(|l| l.pages() == cur)))
            && !t_bad;
        let t_all = agree(self.core.target, t_rest)?;
        let p_all = match &p_res {
            None => true,
            Some(pr) => {
                let p_bad = matches!(pr, Err(Error::Run(RunError::Inconsistent)));
                let p_need = self.draft.peer_pages().is_some_and(|p| p != peer_cur);
                let p_any = !agree(self.core.target, !p_need)?;
                let p_rest = (!p_any
                    || (peer_cur > 0
                        && self
                            .draft
                            .resize_peer(peer_cur)
                            .is_ok_and(|g| g == peer_cur)
                        && self.draft.peer_pages() == Some(peer_cur)))
                    && !p_bad;
                agree(self.core.target, p_rest)?
            }
        };
        if !t_all || !p_all {
            return Err(Error::Run(RunError::Inconsistent));
        }
        if !t_no_fatal || !p_no_fatal {
            return Err(fatal_resize_err(Some(t_res), p_res));
        }
        Ok(false)
    }

    fn sync_pool(&mut self, want: usize) -> Result<(), Error> {
        if want == 0 || self.core.target.rank().is_none() {
            return Ok(());
        }
        let cur = self.core.kept.as_ref().map_or(0, Kept::pool_pages);
        if self.sync_resize(want, cur)? {
            if want > cur
                && let Some(kept) = &mut self.core.kept
                && kept.pool_pages() < want
            {
                kept.expand(want);
            }
            return Ok(());
        }
        Err(Error::Kept(tessera_kv::Error::NoRoom(want)))
    }

    fn shrink_idle(&mut self) -> Result<(), Error> {
        if self.core.target.lanes().is_none()
            || !self.active.is_empty()
            || !self.prefilling.is_empty()
            || self.draft.parked() > 0
        {
            return Ok(());
        }
        let (min, cap) = (self.core.target.min_pool_pages(), u32::MAX as usize);
        let floor = cap - self.core.target.sync_min(cap.saturating_sub(min))?;
        let keep = self.core.pool[1];
        let want = self.core.waiting.is_empty()
            && self
                .core
                .kept
                .as_ref()
                .is_some_and(|k| k.oversized(floor, keep));
        if self.core.target.sync_min(usize::from(want))? == 0 {
            return Ok(());
        }
        let cur = self.core.kept.as_ref().map_or(0, Kept::pool_pages);
        if self.sync_resize(floor, cur)?
            && let Some(kept) = &mut self.core.kept
        {
            kept.shrink(floor);
        }
        Ok(())
    }

    /// Runs one round: admit, prefill, verify, and draft.
    pub fn step(&mut self) -> Result<bool, Error> {
        self.core.target.settle()?;
        if self.counts() == (0, 0) {
            self.core.load.set((0, 0), 0);
            return Ok(false);
        }
        let cancelled = self.active.iter().filter(|s| s.seq.cancelled);
        let cancelled: Vec<u32> = cancelled.map(|s| s.seq.slot).collect();
        let busy = !self.active.is_empty() || !self.prefilling.is_empty();
        let ranked = self.core.target.rank().is_some();
        let cap = self
            .core
            .pool_cap
            .unwrap_or(self.core.target.max_pool_pages());
        let idle_base = !busy && cancelled.is_empty() && self.draft.parked() == 0;
        let admitted = loop {
            let before = self.core.kept.as_ref().map_or(0, Kept::pool_pages);
            let want_wait = |k: &Kept| {
                self.core
                    .waiting
                    .iter()
                    .any(|(r, _)| k.grow_needed_for_admit(r.tokens.len()).is_some())
            };
            let may_grow = ranked
                && cancelled.is_empty()
                && !self.core.waiting.is_empty()
                && self.core.kept.as_ref().is_some_and(|k| {
                    k.page_size() > 0 && (k.pool_pages() < cap || (idle_base && want_wait(k)))
                });
            let saved = may_grow.then(|| self.core.kept.clone()).flatten();
            let admitted = match cancelled.is_empty() {
                true => D::admit_local(self, busy)?,
                false => Vec::new(),
            };
            let after = self.core.kept.as_ref().map_or(0, Kept::pool_pages);
            let stuck = match (
                idle_base && admitted.is_empty(),
                self.core.waiting.front(),
                &self.core.kept,
            ) {
                (true, Some((r, _)), Some(k)) => k
                    .grow_needed_for_admit(r.tokens.len())
                    .filter(|&n| n > before)
                    .unwrap_or(0),
                _ => 0,
            };
            let want = if ranked && after > before {
                after
            } else {
                stuck
            };
            if want == 0 {
                break admitted;
            }
            if !ranked {
                return Err(Error::Kept(tessera_kv::Error::NoRoom(want)));
            }
            // Restore pre-admit kept state before collective resize agreement.
            self.core.kept = saved.or(self.core.kept.take());
            let _ = self.core.target.told(&encode_grow(self.core.hash, want))?;
            self.sync_pool(want)?;
            for a in admitted.into_iter().rev() {
                if let Some(sink) = a.sink {
                    self.core.waiting.push_front((a.request, sink));
                }
            }
        };
        let timing = D::take_timing(self);
        let ttt = self.draft.ttt().map_or_else(Vec::new, TttState::take_wire);
        let spec = std::mem::take(&mut self.cfg.spec_sync).then(|| self.cfg.spec_len.clone());
        let (hash, policy) = (self.core.hash, Policy::of(self));
        let target = &mut self.core.target;
        for a in &admitted {
            tessera_engine_settings::metrics::PROMPT.add(a.request.tokens.len() as u64);
            target.set_slot_visual(a.slot, a.request.visual.clone());
        }
        if ranked {
            let msg = encode_round(
                (hash, 0),
                &cancelled,
                &admitted,
                timing,
                policy,
                &ttt,
                spec.as_ref(),
            );
            let _ = target.told(&msg)?;
        }
        self.apply_round(timing, &ttt, &cancelled);
        let counts = self.counts();
        self.core.load.set(counts, admitted.len());
        let res = self.run_round(admitted, false);
        let counts = self.counts();
        self.core.load.set(counts, 0);
        res?;
        self.shrink_idle()?;
        self.core.target.settle()?;
        Ok(true)
    }

    /// Follower rank loop executing rank 0's batched rounds.
    pub fn follow(&mut self) -> Result<(), Error> {
        loop {
            let target = &mut self.core.target;
            let mine = target.take_held().map_or_else(Vec::new, |p| p.to_bytes());
            let Some(told) = target.told(&mine)? else {
                return Ok(());
            };
            let Some(msg) = decode_told(&told, decode_batch_msg)? else {
                return Ok(());
            };
            let (want_hash, step) = match msg {
                BatchMsg::Grow(h, want) => (h, Err(want)),
                BatchMsg::Step(s) => (s.0.0, Ok(s)),
            };
            if want_hash != self.core.hash {
                return Err(RunError::OutputsDisagree.into());
            }
            let ((_, sync_pool), cancelled, admitted, timing, policy, ttt, spec) = match step {
                Ok(s) => *s,
                Err(want) => {
                    self.sync_pool(want)?;
                    continue;
                }
            };
            policy.set(self);
            if let Some(sl) = spec {
                D::sync_spec(self, sl);
            }
            self.sync_pool(sync_pool)?;
            self.apply_round(timing, &ttt, &cancelled);
            self.run_round(admitted, true)?;
            self.shrink_idle()?;
        }
    }
}

/// Wire tag identifying a batched speculative round header.
const BATCH_STEP_TAG: u32 = 2;
/// Wire tag identifying a collective paged KV resize before admit.
const BATCH_GROW_TAG: u32 = 3;

pub(crate) enum BatchMsg {
    Grow(u32, usize),
    Step(Box<DecodedRound>),
}

pub(crate) fn encode_grow(hash: u32, want: usize) -> Vec<u8> {
    let mut w = Writer(Vec::new());
    w.u32(BATCH_GROW_TAG).u32(hash).u32(want as u32);
    w.0
}

pub(crate) fn decode_batch_msg(bytes: &[u8]) -> Option<BatchMsg> {
    let mut r = Reader(bytes);
    match r.u32()? {
        BATCH_GROW_TAG => {
            let (hash, want) = (r.u32()?, r.u32()? as usize);
            (want > 0 && r.0.is_empty()).then_some(BatchMsg::Grow(hash, want))
        }
        BATCH_STEP_TAG => decode_round(bytes).map(|r| BatchMsg::Step(Box::new(r))),
        _ => None,
    }
}

pub(crate) fn encode_round(
    (hash, sync_pool): (u32, usize),
    cancelled: &[u32],
    admitted: &[Admitted],
    timing: Option<(u32, f64)>,
    policy: Policy,
    ttt: &[u8],
    spec: Option<&SpecLen>,
) -> Vec<u8> {
    let mut w = Writer(Vec::new());
    w.u32(BATCH_STEP_TAG)
        .u32(hash)
        .u32(sync_pool as u32)
        .u32s(cancelled)
        .u32(admitted.len() as u32);
    for a in admitted {
        w.u32(a.slot)
            .u32(a.adopt.skip as u32)
            .u32(u32::from(a.guided));
        a.request.encode(&mut w);
    }
    match timing {
        Some((rows, ms)) => w.u32(1).u32(rows).f64(ms),
        None => w.u32(0),
    };
    policy.encode(&mut w);
    if !ttt.is_empty() || spec.is_some() {
        w.bytes(ttt);
    }
    if let Some(s) = spec {
        s.encode(&mut w);
    }
    w.0
}

pub(crate) type DecodedRound = (
    (u32, usize),
    Vec<u32>,
    Vec<Admitted>,
    Option<(u32, f64)>,
    Policy,
    Vec<u8>,
    Option<SpecLen>,
);

pub(crate) fn decode_round(bytes: &[u8]) -> Option<DecodedRound> {
    let mut r = Reader(bytes);
    if r.u32()? != BATCH_STEP_TAG {
        return None;
    }
    let (hash, sync_pool, cancelled, n) =
        (r.u32()?, r.u32()? as usize, r.u32s()?, r.u32()? as usize);
    let mut admitted = Vec::with_capacity(n);
    for _ in 0..n {
        let (slot, skip, guided, request) = (
            r.u32()?,
            r.u32()? as usize,
            r.u32()? != 0,
            Request::decode(&mut r)?,
        );
        admitted.push(Admitted {
            slot,
            adopt: ExactAdopt::plain(slot, skip),
            request,
            sink: None,
            guided,
        });
    }
    let timing = match r.u32()? {
        0 => None,
        1 => Some((r.u32()?, r.f64()?)),
        _ => return None,
    };
    let policy = Policy::decode(&mut r)?;
    let ttt = if r.0.is_empty() {
        Vec::new()
    } else {
        r.bytes()?.to_vec()
    };
    let spec = if r.0.is_empty() {
        None
    } else {
        Some(SpecLen::decode(&mut r)?)
    };
    r.0.is_empty().then_some((
        (hash, sync_pool),
        cancelled,
        admitted,
        timing,
        policy,
        ttt,
        spec,
    ))
}
