use super::interleave::{Cooldown, Interleave};
use crate::batch_spec::{ActiveSeq, Admitted, BatchCore};
use crate::dual::DualSelector;
use crate::spec_len::{CostModel, SpecLen};
use tessera_engine_hooks::{Error, Hooks, Kept, Lanes, Row, TapsBuf, store_yoco_tail};
use tessera_lower::Writer;
use tessera_speculate_core::adaptive::{BatchAdaptive, SlotRates};
pub(crate) use tessera_speculate_core::adaptive::{alloc_batch_drafts, init_adaptive, taps_slice};
use tessera_speculate_core::admit::Ask;
use tessera_speculate_core::follow::{pool_shape, sync_bytes_eq};
pub use tessera_speculate_core::pool::{KeptPeer, check_ranked_pool};
use tessera_speculate_core::pool::{
    dual_grow_pool, dual_max_pages, dual_shrink_pool_raw, peer_pages_if_resizable, resizable_pages,
    sync_flag,
};
use tessera_speculate_draft::{MtpDrafter, check_dflash_d2t, dflash_sig};

tessera_lower::knob_table! {
    kernel "batch" as CooldownKnobs;
    // Prefill rows that earn one decode round.
    cooldown_rows = Cooldown::DEFAULT_ROWS, knob 1..=usize::MAX as u64;
    // Most decode rounds after one prefill chunk.
    cooldown_most = Cooldown::DEFAULT_MOST, knob 0..=usize::MAX as u64;
    // Remaining prompt rows that skip cooldown wait.
    cooldown_quick = Cooldown::DEFAULT_QUICK, knob 0..=usize::MAX as u64;
}

pub(crate) fn dual_max_pool_pages(core: &BatchCore<'_>, peer: &impl KeptPeer) -> usize {
    dual_max_pages(&*core.target, peer)
}

fn check_dual_selector(target: &mut dyn Hooks, selector: &DualSelector) -> Result<(), Error> {
    if target.rank().is_none() {
        return Ok(());
    }
    let mut w = Writer(Vec::new());
    selector.encode(&mut w);
    sync_bytes_eq(target, &w.0)?
        .then_some(())
        .ok_or(Error::Rows)
}

pub(crate) fn check_mtp_pool(
    target: &mut dyn Hooks,
    drafter: &MtpDrafter,
    depth: usize,
    dual: Option<&super::DualPeer<'_>>,
    local: Result<(), Error>,
) -> Result<(), Error> {
    let bad = dual.is_some_and(|p| !p.dflash.d2t_ready());
    let local = local.and_then(|()| (!bad).then_some(()).ok_or(Error::Rows));
    let d = dual.map_or([0; 11], |p| dflash_sig(p.dflash));
    let flags = usize::from(drafter.has_head())
        | (usize::from(drafter.has_ple()) << 1)
        | (usize::from(drafter.conf_k().is_some()) << 2);
    let peer = [
        drafter.slots(),
        drafter.context(),
        depth,
        flags,
        drafter.hidden(),
        drafter.unembed_width(),
        drafter.conf_k().unwrap_or(0),
    ];
    let shape = pool_shape(peer, d);
    check_ranked_pool(target, drafter, shape, local)?;
    if let Some(p) = dual {
        check_dflash_d2t(target, p.dflash)?;
        check_dual_selector(target, &p.selector)?;
    }
    Ok(())
}

pub fn dual_grow_kv_pool(
    core: &mut BatchCore<'_>,
    peer: &mut impl KeptPeer,
    min_pages: usize,
    sync: bool,
) -> Result<bool, Error> {
    let cfg = (min_pages, core.pool[0]);
    dual_grow_pool(&mut *core.target, &mut core.kept, peer, cfg, sync)
}

/// Pre-grows best-effort before enforcing hard admission capacity.
pub(crate) fn grow_admit(
    core: &mut BatchCore<'_>,
    peer: &mut impl KeptPeer,
    (soft, hard): (usize, usize),
    required: bool,
) -> Result<bool, Error> {
    let mut grew = false;
    if soft > hard {
        grew |= grow_admit_pool(core, peer, soft, false)?;
    }
    if hard > core.kept.as_ref().map_or(0, Kept::pool_pages) {
        grew |= grow_admit_pool(core, peer, hard, required)?;
    }
    Ok(grew)
}

/// Broadcasts admission KV growth before entering collective resize.
pub fn grow_admit_pool(
    core: &mut BatchCore<'_>,
    peer: &mut impl KeptPeer,
    need: usize,
    required: bool,
) -> Result<bool, Error> {
    if core.target.rank().is_none() {
        return finish_admit_grow(core, peer, need, required);
    }
    let cur = core.kept.as_ref().map_or(0, Kept::pool_pages);
    let need = need.min(u32::MAX as usize);
    if cur == 0 || need <= cur {
        return Ok(false);
    }
    let pct = core.pool[0].min(u32::MAX as usize);
    if !required {
        let can = resizable_pages(core.target.lanes()).is_some()
            && peer_pages_if_resizable(peer).is_some();
        let max = dual_max_pool_pages(core, peer);
        if !can
            || core
                .kept
                .as_ref()
                .and_then(|k| k.grow_target(need, max, pct))
                .is_none()
        {
            return Ok(false);
        }
    }
    core.pool[0] = pct;
    let msg = crate::batch_spec::wire::encode_grow(need, pct, required);
    let _ = core.target.told(&msg)?;
    crate::batch_spec::wire::check_grow_agree(&mut *core.target, required)?;
    finish_admit_grow(core, peer, need, required)
}

/// Runs collective admission growth and errors if required capacity failed.
pub fn finish_admit_grow(
    core: &mut BatchCore<'_>,
    peer: &mut impl KeptPeer,
    need: usize,
    required: bool,
) -> Result<bool, Error> {
    let grew = dual_grow_kv_pool(core, peer, need, true)?;
    if required {
        let ranked = core.target.rank().is_some();
        let short = core.kept.as_ref().is_some_and(|k| k.pool_pages() < need);
        if !sync_flag(&mut *core.target, ranked, !short)? {
            let gap = need
                .saturating_sub(core.kept.as_ref().map_or(0, Kept::pool_pages))
                .max(1);
            return Err(Error::Kept(tessera_kv::Error::NoRoom(gap)));
        }
    }
    Ok(grew)
}

/// Shrinks an idle target and paged peer pool in lockstep.
pub fn dual_shrink_pool(core: &mut BatchCore<'_>, peer: &mut impl KeptPeer) -> Result<(), Error> {
    let (pct, idle) = (core.pool[1], core.waiting.is_empty());
    dual_shrink_pool_raw(&mut *core.target, &mut core.kept, peer, pct, idle)
}

pub fn dual_with_growth<P: KeptPeer>(
    core: &mut BatchCore<'_>,
    peer: &mut P,
    grow: impl FnMut(&mut BatchCore<'_>, &mut P) -> Result<(), Error>,
) -> Result<(), Error> {
    dual_with_growth_taps(core, peer, None, grow)
}

fn dual_with_growth_taps<P: KeptPeer>(
    core: &mut BatchCore<'_>,
    peer: &mut P,
    mut live_taps: Option<(&mut TapsBuf, usize)>,
    mut grow: impl FnMut(&mut BatchCore<'_>, &mut P) -> Result<(), Error>,
) -> Result<(), Error> {
    let ranked = core.target.rank().is_some();
    loop {
        let res = grow(core, peer);
        if !ranked {
            match res {
                Ok(()) => return Ok(()),
                Err(Error::Kept(tessera_kv::Error::NoRoom(extra))) => {
                    let cur = core.kept.as_ref().map_or(0, Kept::pool_pages);
                    let target = core.grown(cur).max(cur + extra);
                    tessera_speculate_core::follow::preserve_taps(core.target, &mut live_taps)?;
                    if !dual_grow_kv_pool(core, peer, target, true)? {
                        return Err(Error::Kept(tessera_kv::Error::NoRoom(extra)));
                    }
                }
                Err(e) => return Err(e),
            }
            continue;
        }
        let (status, need, err) = match res {
            Ok(()) => (4usize, 0u32, None),
            Err(Error::Kept(tessera_kv::Error::NoRoom(extra))) => {
                let cur = core.kept.as_ref().map_or(0, Kept::pool_pages);
                match cur
                    .checked_add(extra.max(1))
                    .and_then(|n| u32::try_from(n).ok())
                {
                    Some(n) => (3, n, None),
                    None => (2, 0, None),
                }
            }
            Err(Error::Kept(tessera_kv::Error::TierFull)) => (1, 0, None),
            Err(e) => (0, 0, Some(e)),
        };
        match core.target.sync_min(status)? {
            4 => return Ok(()),
            0 => return Err(err.unwrap_or(Error::RowPlace)),
            1 => return Err(Error::Kept(tessera_kv::Error::TierFull)),
            2 => return Err(Error::Kept(tessera_kv::Error::NoRoom(1))),
            _ => {
                let inv = core.target.sync_min((u32::MAX - need) as usize)? as u32;
                let min_pages = (u32::MAX - inv) as usize;
                tessera_speculate_core::follow::preserve_taps(core.target, &mut live_taps)?;
                if !dual_grow_kv_pool(core, peer, min_pages, true)? {
                    return Err(Error::Kept(tessera_kv::Error::NoRoom(1)));
                }
            }
        }
    }
}

type KeptCopySnapshot = (
    Option<tessera_engine_hooks::KeptGrowSnapshot>,
    Option<tessera_engine_hooks::LanesSnapshot>,
    Option<tessera_engine_hooks::LanesSnapshot>,
);

fn restore_kept_snapshot(
    core: &mut BatchCore<'_>,
    peer: &mut impl KeptPeer,
    (kept, target, peer_lanes): KeptCopySnapshot,
) {
    if let (Some(snapshot), Some(kept)) = (kept, core.kept.as_mut()) {
        kept.restore_grow(snapshot);
    }
    if let (Some(snapshot), Some(lanes)) = (target, core.target.lanes_mut()) {
        lanes.restore(snapshot);
    }
    if let (Some(snapshot), Some(lanes)) = (peer_lanes, peer.peer_lanes_mut()) {
        lanes.restore(snapshot);
    }
}

fn sync_kept_copies(
    core: &mut BatchCore<'_>,
    peer: &mut impl KeptPeer,
    live_taps: Option<(&mut TapsBuf, usize)>,
    mut grow: impl FnMut(
        &mut Kept,
        &mut Lanes,
        Option<&mut Lanes>,
    ) -> Result<Vec<tessera_kv::PageCopy>, Error>,
) -> Result<(), Error> {
    let mut rollback = None;
    let res = dual_with_growth_taps(core, peer, live_taps, |core, peer| {
        rollback = Some((
            core.kept.as_ref().map(Kept::grow_snapshot),
            core.target.lanes().map(Lanes::snapshot),
            peer.peer_lanes().map(Lanes::snapshot),
        ));
        let res: Result<(), Error> = (|| {
            let (Some(kept), Some(page)) = (&mut core.kept, core.target.lanes().map(|l| l.page))
            else {
                return Ok(());
            };
            let copies = grow(
                kept,
                core.target.lanes_mut().expect("target lanes"),
                peer.peer_lanes_mut(),
            )?;
            if !copies.is_empty() {
                core.target.copy_kept_pages(page, &copies, None)?;
                if peer.peer_lanes().is_some() {
                    peer.peer_copy_pages(page, &copies)?;
                }
            }
            Ok(())
        })();
        if res.is_err()
            && let Some(snapshot) = rollback.take()
        {
            restore_kept_snapshot(core, peer, snapshot);
        }
        res
    });
    if res.is_err()
        && let Some(snapshot) = rollback
    {
        restore_kept_snapshot(core, peer, snapshot);
    }
    res
}

pub fn dual_ensure_pages(
    core: &mut BatchCore<'_>,
    peer: &mut impl KeptPeer,
    rows: &[Row],
) -> Result<(), Error> {
    sync_kept_copies(core, peer, None, |kept, tl, mut dl| {
        kept.grow_rows_with(rows, |s, p| {
            tl.set(s, p);
            if let Some(d) = dl.as_deref_mut() {
                d.set(s, p);
            }
        })
    })
}

pub fn dual_ensure_slot_pages(
    core: &mut BatchCore<'_>,
    peer: &mut impl KeptPeer,
    slot: u32,
    need: usize,
    live_taps: Option<(&mut TapsBuf, usize)>,
) -> Result<(), Error> {
    sync_kept_copies(core, peer, live_taps, |kept, tl, dl| {
        let (changed, copies) = kept.grow(slot, need)?;
        if let Some(p) = changed {
            tl.set(slot, p);
            if let Some(d) = dl {
                d.set(slot, p);
            }
        }
        Ok(copies)
    })
}

/// Admits waiting requests with their kept adopts.
pub fn admit_kept_queue(
    core: &mut BatchCore<'_>,
    peer: &mut impl KeptPeer,
    already_busy: bool,
    reuse: bool,
) -> Result<Vec<Admitted>, Error> {
    let exact = reuse && core.target.exact_tail_reusable();
    let mut out = Vec::new();
    let c_max = core.target.bounded_c_max();
    let gated = core.target.lanes().is_some() && c_max.is_none();
    let max_pages = dual_max_pool_pages(core, peer);
    let mut grow_capped = core
        .kept
        .as_ref()
        .is_none_or(|k| k.pool_pages() >= max_pages);
    if !core.waiting.is_empty()
        && let Some((batch_soft, first_soft, first_hard)) = core.kept.as_mut().and_then(|k| {
            let items = core.waiting.iter().map(|(r, _)| {
                let raw_len = r.tokens.len();
                let front_len = c_max.map_or(raw_len, |c| raw_len.min(c));
                let ok = reuse && r.visual.is_none() && r.prompt_logprobs.is_none();
                let limit = (usize::from(ok) * raw_len.saturating_sub(1)).min(front_len);
                (&r.tokens[..front_len], limit, r.steering.namespace)
            });
            k.admit_batch_grow(items, (exact, already_busy, max_pages), |pool, busy, ex| {
                !gated || core.admit.admit(Ask::of(pool, busy, ex))
            })
        })
    {
        if batch_soft > first_soft.max(first_hard) {
            grow_admit_pool(core, peer, batch_soft, false)?;
            if core
                .kept
                .as_ref()
                .is_some_and(|k| k.pool_pages() < batch_soft)
            {
                grow_capped = true;
            }
        }
        let cur = core.kept.as_ref().map_or(0, Kept::pool_pages);
        if first_soft > cur || first_hard > cur {
            grow_admit(core, peer, (first_soft, first_hard), !already_busy)?;
            if core
                .kept
                .as_ref()
                .is_some_and(|k| k.pool_pages() < first_soft)
            {
                grow_capped = true;
            }
        }
    }
    while let Some(raw_len) = core.waiting.front().map(|(r, _)| r.tokens.len()) {
        let front_len = c_max.map_or(raw_len, |c| raw_len.min(c));
        let (ok, ns) = core
            .waiting
            .front()
            .map(|(r, _)| {
                (
                    reuse && r.visual.is_none() && r.prompt_logprobs.is_none(),
                    r.steering.namespace,
                )
            })
            .expect("waiting request");
        let limit = usize::from(ok) * raw_len.saturating_sub(1);
        if !out.is_empty()
            && !grow_capped
            && core.kept.as_mut().is_some_and(|k| {
                let (req, _) = core.waiting.front().expect("waiting request");
                k.admit_grow(
                    &req.tokens[..front_len],
                    limit.min(front_len),
                    (exact, 0),
                    ns,
                )
                .is_some_and(|(soft, _)| soft > k.pool_pages())
            })
        {
            break;
        }
        let busy = already_busy || !out.is_empty();
        let (req, _) = core.waiting.front().expect("waiting request");
        let extra = core.kept.as_mut().map_or(front_len, |k| {
            k.admit_need(&req.tokens[..front_len], limit.min(front_len), 0, ns)
        });
        if out.is_empty() {
            let headroom = usize::from(gated && busy) * core.headroom;
            if let Some(need) = core
                .kept
                .as_ref()
                .and_then(|k| k.admit_grow_pages(front_len, extra, headroom))
            {
                grow_admit_pool(core, peer, need, !already_busy)?;
            }
        }
        let Some((slot, adopt)) = core.admit_front((gated, busy, extra), |kept, req| {
            kept.admit_scoped(&req.tokens, limit, (exact, 0), ns)
                .map(|a| (a.slot, a))
        }) else {
            break;
        };
        out.push(core.pop_admitted(0, slot, adopt));
    }
    Ok(out)
}

/// Feeds one verified round to the draft trackers.
pub fn observe_verified(
    adaptive: &mut BatchAdaptive,
    (seq, rates, spec): (&mut ActiveSeq, &mut SlotRates, &mut SpecLen),
    (n, acc): (usize, usize),
    (observe_spec, last_lp): (bool, Option<&[f32]>),
    committed: &[u32],
) -> (usize, usize) {
    let (dk, da) = if n > 0 {
        seq.suffix.observe(n, acc)
    } else {
        seq.suffix.reset_round();
        (0, 0)
    };
    if dk > 0 {
        adaptive.observe(rates, dk, da);
        if observe_spec {
            spec.observe(dk, da, last_lp);
        }
    }
    rates.scan(adaptive.tokens(), committed);
    (dk, da)
}

pub struct DualCfg {
    pub spec_len: SpecLen,
    pub(crate) boot_spec: SpecLen,
    pub(crate) spec_sync: bool,
    pub adaptive: BatchAdaptive,
    pub(crate) moe: Option<(usize, usize)>,
    pub(crate) ranked: bool,
    pub pending_timing: Option<(u32, f64)>,
    pub tap_width: usize,
    pub prefill_order: usize,
    pub interleave: Box<dyn Interleave>,
}

impl DualCfg {
    pub fn open(
        target: &mut dyn Hooks,
        drafter_taps: usize,
        drafter_slots: usize,
        drafter_ctx: Option<usize>,
        max_k: usize,
        cost: CostModel,
    ) -> Result<(BatchCore<'_>, Self), Error> {
        let tap_width = target.tap_width().ok_or(Error::Taps)?;
        if tap_width != drafter_taps {
            return Err(Error::Rows);
        }
        let slots = target.slots().min(drafter_slots);
        let max_ctx = drafter_ctx.map_or(target.context(), |c| target.context().min(c));
        let spec_len = SpecLen::fixed(max_k).with_cost(cost);
        let mut cfg = Self::of_target(spec_len, target);
        cfg.tap_width = tap_width;
        cfg.interleave = Box::new(Cooldown::from_knobs(&|k, n| target.knob(k, n)));
        Ok((BatchCore::new(target, slots, max_ctx, true), cfg))
    }

    pub(crate) fn of_target(spec_len: SpecLen, target: &dyn Hooks) -> Self {
        let mut cfg = Self::of(spec_len, target.moe_shape());
        cfg.ranked = target.rank().is_some();
        if cfg.ranked {
            cfg.adaptive
                .set_regime_cut(target.knob("ranks", "own_rows").unwrap_or(64));
        }
        cfg.prefill_order = target.knob("batch", "prefill_order").unwrap_or(0).min(2);
        cfg
    }

    pub(crate) fn of(spec_len: SpecLen, moe: Option<(usize, usize)>) -> Self {
        let adaptive = init_adaptive(&spec_len, moe);
        Self {
            boot_spec: spec_len.clone(),
            spec_len,
            spec_sync: true,
            adaptive,
            moe,
            ranked: false,
            pending_timing: None,
            tap_width: 0,
            prefill_order: 0,
            interleave: Box::new(Cooldown::default()),
        }
    }

    pub fn set_spec_len(&mut self, spec_len: SpecLen) {
        self.boot_spec = spec_len.clone();
        self.apply_spec_len(spec_len);
        self.spec_sync = true;
    }

    /// Re-derives `spec_len` from the boot policy, keeping learned timing.
    pub fn tune_spec_len(&mut self, knob: &dyn Fn(&str, &str) -> Option<usize>) {
        let timing = *self.spec_len.timing();
        let mut next = self.boot_spec.tuned(knob);
        next.sync_timing(&timing);
        self.apply_spec_len(next);
        if let Some(o) = knob("batch", "prefill_order") {
            self.prefill_order = o.min(2);
        }
        if self.ranked {
            self.adaptive
                .set_regime_cut(knob("ranks", "own_rows").unwrap_or(64));
        }
        self.interleave = Box::new(Cooldown::from_knobs(knob));
        self.spec_sync = true;
    }

    pub(crate) fn apply_spec_len(&mut self, spec_len: SpecLen) {
        let (tokens, sunk, cut) = (
            self.adaptive.tokens().clone(),
            self.adaptive.sunk_draft(),
            self.adaptive.regime_cut(),
        );
        self.adaptive = init_adaptive(&spec_len, self.moe);
        self.adaptive.set_tokens(tokens);
        self.adaptive.set_sunk_draft(sunk);
        self.adaptive.set_regime_cut(cut);
        self.spec_len = spec_len;
    }
}

/// Syncs learned step timing across `cfg` and active slots.
pub fn sync_round_spec<S>(
    cfg: &mut DualCfg,
    active: &mut [super::round::Slot<S>],
    timing: &mut crate::spec_len::StepTiming,
    spec: SpecLen,
) {
    *timing = *spec.timing();
    active.iter_mut().for_each(|i| i.spec.sync_timing(timing));
    cfg.apply_spec_len(spec);
}

/// Applies one tagged single- or multi-slot timing sample.
pub fn apply_round_timing<S>(
    cfg: &mut DualCfg,
    active: &mut [super::round::Slot<S>],
    timing: &mut crate::spec_len::StepTiming,
    sample: Option<(u32, f64)>,
) {
    let Some((tag, ms)) = sample else { return };
    if let Some((rows, step_ms, dm, any_draft)) = crate::spec_len::StepTiming::unpack_batch(tag, ms)
    {
        if let Some(dm) = dm {
            cfg.adaptive.observe_draft_at(rows, dm);
        }
        cfg.adaptive.observe_step_for(rows, step_ms, any_draft);
        return;
    }
    let (changed, step) = timing.apply_tagged(tag, ms);
    if changed {
        cfg.spec_len.sync_timing(timing);
        active.iter_mut().for_each(|i| i.spec.sync_timing(timing));
    }
    if let Some(dm) = timing.draft_ms() {
        cfg.adaptive.observe_draft_jump(dm);
    }
    if let Some((rows, step_ms)) = step {
        cfg.adaptive.observe_step_for(rows, step_ms, true);
    } else if let Some(rows) = crate::spec_len::StepTiming::unpack_verify_only(tag) {
        cfg.adaptive.observe_step_for(rows, ms, false);
    }
}

/// Counts fixed rows, slots, and expected tokens outside `in_jobs`.
pub fn fixed_batch_stats<S>(
    cfg: &DualCfg,
    active: &[super::round::Slot<S>],
    max_ctx: usize,
    in_jobs: &[bool],
    finished: Option<&[bool]>,
) -> (usize, usize, f64) {
    let (mut rows, mut slots, mut exp) = (0usize, 0usize, 0.0f64);
    for (idx, item) in active.iter().enumerate() {
        if in_jobs[idx] || finished.is_some_and(|f| f[idx]) {
            continue;
        }
        let k = item.seq.drafts.len().min(item.seq.room(max_ctx));
        (rows, slots) = (rows + 1 + k, slots + 1);
        exp += cfg.adaptive.expected_slot(&item.rates, k).max(1.0);
    }
    (rows, slots, exp)
}

/// Packs one single-slot or batched verify/draft timing sample.
pub fn pack_round_timing(
    (s_count, rows, max_f, block): (usize, usize, usize, usize),
    (adaptive, any_draft, steady_all, verify_cold, draft_cold): (bool, bool, bool, bool, bool),
    (verify_ms, draft_ms): (f64, f64),
) -> Option<(u32, f64)> {
    use crate::spec_len::StepTiming;
    if s_count == 1 {
        if !verify_cold {
            Some(StepTiming::pack_single(
                any_draft && !draft_cold,
                rows,
                max_f,
                block,
                verify_ms,
                draft_ms,
            ))
        } else if any_draft && !draft_cold && max_f <= block {
            StepTiming::pack_draft(draft_ms)
        } else {
            None
        }
    } else if adaptive && (!any_draft || steady_all) && !verify_cold && !draft_cold {
        Some(StepTiming::pack_batch(any_draft, rows, verify_ms, draft_ms))
    } else {
        None
    }
}

impl<'a, D: super::round::SlotDraft<'a>> super::round::Round<'a, D> {
    /// Records monotonic admission order for `slot`.
    pub(crate) fn note_arrival(&mut self, slot: u32) {
        let s = slot as usize;
        if s >= self.slot_arrival.len() {
            self.slot_arrival.resize(s + 1, 0);
        }
        self.slot_arrival[s] = self.next_arrival;
        self.next_arrival = self.next_arrival.wrapping_add(1);
    }

    /// Warms PLE entries for live anchor (and draft) rows.
    pub fn warm_ple_rows(&mut self, finished: Option<&[bool]>, with_drafts: bool) {
        if !self.core.target.has_ple() {
            return;
        }
        let mut rows = Vec::with_capacity(self.active.len() * if with_drafts { 4 } else { 1 });
        for (i, it) in self.active.iter().enumerate() {
            if finished.is_some_and(|f| f[i]) || it.seq.start >= self.core.max_ctx {
                continue;
            }
            let (slot, start) = (it.seq.slot, it.seq.start);
            let row = |p, token| Row {
                slot,
                position: p as u32,
                token,
            };
            rows.push(row(start, it.seq.anchor));
            if with_drafts {
                let ds = it.seq.drafts.iter().take(it.seq.room(self.core.max_ctx));
                rows.extend(ds.enumerate().map(|(k, &t)| row(start + 1 + k, t)));
            }
        }
        if !rows.is_empty() {
            self.core.target.warm_ple(rows);
        }
    }

    pub fn warm_ple(&mut self, finished: Option<&[bool]>) {
        self.warm_ple_rows(finished, true);
    }
}

impl<'a, D: super::round::RoundDraft<'a>> super::round::Round<'a, D> {
    /// Rows before `s`'s prompt end that run at full depth.
    pub(super) fn full_tail(&self, s: &super::round::Prefill<D::Pre>) -> usize {
        let need = D::yoco_tail(self, s);
        store_yoco_tail(self.core.target, s.request.tokens.len(), need)
    }

    /// Runs tap-free prefill if every slice skips taps.
    pub fn fill_if_no_taps(
        &mut self,
        rows: &[Row],
        packed: &[super::round::Packed<D::Pre>],
        floors: impl FnOnce(&mut D) -> &mut [usize],
    ) -> Result<bool, Error> {
        if packed
            .iter()
            .any(|s| D::taps_at(self, &s.seq, s.pos0 + s.len))
        {
            return Ok(false);
        }
        let early = self.core.target.yoco_tail() > 0
            && packed.iter().all(|s| {
                let need = self.full_tail(&s.seq);
                need > 0 && s.seq.request.tokens.len().saturating_sub(s.pos0 + s.len) >= need
            });
        let plain = D::plain_fill(self);
        fill_yoco_prefill(
            self.core.target,
            rows,
            packed,
            Some(floors(&mut self.draft)),
            (early, plain),
        )?;
        Ok(true)
    }
}

/// Fills a tap-free prefill batch, using `Wants::EARLY` when `early`.
pub(crate) fn fill_yoco_prefill<P>(
    target: &mut dyn Hooks,
    rows: &[Row],
    packed: &[super::round::Packed<P>],
    slot_floor: Option<&mut [usize]>,
    (early, plain): (bool, bool),
) -> Result<(), Error> {
    if early {
        let tail = target.yoco_tail();
        if tail > 1
            && let Some(floors) = slot_floor
        {
            for s in packed {
                let f = &mut floors[s.seq.slot as usize];
                *f = (*f).max(s.pos0 + s.len + tail - 1);
            }
        }
        target.fill_early_local(rows)
    } else if plain {
        target.fill_no_taps_local(rows)
    } else {
        target.fill_local(rows)
    }
}
