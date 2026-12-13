//! Wire codec and rank loop for batched speculative rounds.

use super::tuned::Policy;
use super::{Admitted, retire_from};
use crate::batch_dual::round::{Round, SlotDraft};
use crate::solo::decode_told;
use crate::spec_len::SpecLen;
use tessera_engine_comm::{Reader, Writer};
use tessera_engine_hooks::{Error, Event, ExactAdopt, Reason, Request, Sink, queue_request};
use tessera_models::dflash_ttt::TttState;
use tessera_speculate_core::adaptive::ModeTokens;
pub(crate) use tessera_speculate_core::follow::{
    BATCH_GROW_TAG, check_grow_agree, check_step_agree, decode_grow, encode_grow, visual_delta,
};
pub(super) use tessera_speculate_core::follow::{bad_markers, clamp_ranked_req};
use tessera_speculate_core::follow::{decode_mode_tokens, encode_mode_tokens};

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
    pub fn submit(&mut self, mut request: Request, mut sink: Sink) {
        if bad_markers(&request) {
            let _ = sink(Event::Done(Reason::Guide));
            return;
        }
        if self.core.target.rank().is_some() {
            clamp_ranked_req(&mut request);
        }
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

    fn step_admit_valid(&self, admitted: &[Admitted], cancelled: &[u32]) -> bool {
        let slots = self.core.target.slots().min(self.draft.slots());
        if cancelled.iter().any(|&s| (s as usize) >= slots) {
            return false;
        }
        let mut seen = vec![false; slots];
        for s in &self.active {
            if !cancelled.contains(&s.seq.slot) && (s.seq.slot as usize) < slots {
                seen[s.seq.slot as usize] = true;
            }
        }
        for p in &self.prefilling {
            if (p.slot as usize) < slots {
                seen[p.slot as usize] = true;
            }
        }
        for a in admitted {
            let idx = a.slot as usize;
            if idx >= slots
                || seen[idx]
                || a.request.tokens.is_empty()
                || a.request.tokens.len() > self.core.max_ctx
                || a.adopt.skip >= a.request.tokens.len()
            {
                return false;
            }
            seen[idx] = true;
        }
        true
    }

    fn shrink_idle(&mut self) -> Result<(), Error> {
        if !self.active.is_empty() || !self.prefilling.is_empty() || self.draft.parked() > 0 {
            return Ok(());
        }
        D::shrink_pool(self)
    }

    /// Runs one round: admit, prefill, verify, and draft.
    pub fn step(&mut self) -> Result<bool, Error> {
        self.core.target.settle()?;
        if self.counts() == (0, 0) {
            self.core.load.set((0, 0), 0);
            return Ok(false);
        }
        let ranked = self.core.target.rank().is_some();
        let canon = if ranked && self.cfg.spec_sync {
            let mut w = Writer(Vec::new());
            self.cfg.spec_len.encode(&mut w);
            Some(SpecLen::decode(&mut Reader(&w.0)).ok_or(Error::Wire)?)
        } else {
            None
        };
        let cancelled = self.active.iter().filter(|s| s.seq.cancelled);
        let cancelled: Vec<u32> = cancelled.map(|s| s.seq.slot).collect();
        let busy = !self.active.is_empty() || !self.prefilling.is_empty();
        let admitted = match cancelled.is_empty() {
            true => D::admit_local(self, busy)?,
            false => Vec::new(),
        };
        let timing = D::take_timing(self);
        let ttt = self.draft.ttt().map_or_else(Vec::new, TttState::take_wire);
        self.cfg.spec_sync = false;
        let spec = canon.map(|c| (c, self.cfg.adaptive.tokens().clone()));
        let (hash, policy) = (self.core.hash, Policy::of(self));
        for a in &admitted {
            self.core
                .target
                .set_slot_visual(a.slot, a.request.visual.clone());
        }
        if ranked {
            let msg = encode_round(
                hash,
                &cancelled,
                &admitted,
                timing,
                policy,
                &ttt,
                spec.as_ref().map(|(s, t)| (s, t)),
            );
            let sent = self
                .core
                .target
                .told(&msg)
                .and_then(|_| check_step_agree(&mut *self.core.target, true, self.reuse));
            if let Err(err) = sent {
                for a in admitted {
                    self.core.retire(a.slot, Vec::new(), None);
                }
                return Err(err);
            }
        }
        if let Some((canon, tokens)) = spec {
            self.cfg.adaptive.set_tokens(tokens);
            D::sync_spec(self, canon);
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
            let msg = match decode_told(&told, decode_msg) {
                Ok(Some(msg)) => msg,
                Ok(None) => return Ok(()),
                Err(err) => {
                    let _ = target.sync_min(0)?;
                    return Err(err);
                }
            };
            match msg {
                WireMsg::Grow {
                    need,
                    pct,
                    required,
                } => {
                    check_grow_agree(&mut *self.core.target, required)?;
                    self.core.pool[0] = pct;
                    D::grow_pool(self, need, required)?;
                }
                WireMsg::Step(step) => {
                    let (want_hash, cancelled, admitted, timing, policy, ttt, spec) = *step;
                    if !self.step_admit_valid(&admitted, &cancelled) {
                        let _ = self.core.target.sync_min(0)?;
                        return Err(Error::Wire);
                    }
                    check_step_agree(
                        &mut *self.core.target,
                        want_hash == self.core.hash,
                        self.reuse,
                    )?;
                    policy.set(self);
                    if let Some((sl, tokens)) = spec {
                        self.cfg.adaptive.set_tokens(tokens);
                        D::sync_spec(self, sl);
                    }
                    self.apply_round(timing, &ttt, &cancelled);
                    self.run_round(admitted, true)?;
                    self.shrink_idle()?;
                }
            }
        }
    }
}

/// Wire tag identifying a batched speculative round header.
const BATCH_STEP_TAG: u32 = 2;

pub(crate) enum WireMsg {
    Grow {
        need: usize,
        pct: usize,
        required: bool,
    },
    Step(Box<DecodedRound>),
}

pub(crate) fn encode_round(
    hash: u32,
    cancelled: &[u32],
    admitted: &[Admitted],
    timing: Option<(u32, f64)>,
    policy: Policy,
    ttt: &[u8],
    spec: Option<(&SpecLen, &ModeTokens)>,
) -> Vec<u8> {
    let mut w = Writer(Vec::new());
    w.u32(BATCH_STEP_TAG)
        .u32(hash)
        .u32s(cancelled)
        .u32(admitted.len() as u32);
    for a in admitted {
        w.u32(a.slot)
            .u32(a.adopt.skip as u32)
            .u32(u32::from(a.guided))
            .u32(a.mrope_delta as u32);
        a.request.encode(&mut w);
    }
    match timing {
        Some((rows, ms)) => w.u32(1).u32(rows).f64(ms),
        None => w.u32(0),
    };
    policy.encode(&mut w);
    w.bytes(ttt);
    match spec {
        Some((s, tokens)) => {
            w.u32(1);
            s.encode(&mut w);
            encode_mode_tokens(tokens, &mut w);
        }
        None => {
            w.u32(0);
        }
    }
    w.0
}

pub(crate) type DecodedRound = (
    u32,
    Vec<u32>,
    Vec<Admitted>,
    Option<(u32, f64)>,
    Policy,
    Vec<u8>,
    Option<(SpecLen, ModeTokens)>,
);

pub(crate) fn decode_msg(bytes: &[u8]) -> Option<WireMsg> {
    let mut r = Reader(bytes);
    match r.u32()? {
        BATCH_GROW_TAG => decode_grow(&mut r).map(|(need, pct, required)| WireMsg::Grow {
            need,
            pct,
            required,
        }),
        BATCH_STEP_TAG => decode_round_body(&mut r).map(|d| WireMsg::Step(Box::new(d))),
        _ => None,
    }
}

fn decode_round_body(r: &mut Reader<'_>) -> Option<DecodedRound> {
    let (hash, cancelled, n) = (r.u32()?, r.u32s()?, r.u32()? as usize);
    let mut admitted = Vec::with_capacity(n.min(r.0.len() / 12));
    for _ in 0..n {
        let (slot, skip, guided, mrope_delta, request) = (
            r.u32()?,
            r.u32()? as usize,
            match r.u32()? {
                0 => false,
                1 => true,
                _ => return None,
            },
            r.u32()? as i32,
            Request::decode(r)?,
        );
        if request.tokens.is_empty() || skip >= request.tokens.len() || bad_markers(&request) {
            return None;
        }
        admitted.push(Admitted {
            slot,
            adopt: ExactAdopt::plain(slot, skip),
            request,
            sink: None,
            guided,
            mrope_delta,
        });
    }
    let timing = match r.u32()? {
        0 => None,
        1 => Some((r.u32()?, r.f64()?)),
        _ => return None,
    };
    let policy = Policy::decode(r)?;
    let ttt = r.bytes()?.to_vec();
    let spec = match r.u32()? {
        0 => None,
        1 => Some((SpecLen::decode(r)?, decode_mode_tokens(r)?)),
        _ => return None,
    };
    r.0.is_empty()
        .then_some((hash, cancelled, admitted, timing, policy, ttt, spec))
}
