//! Draft model runners for speculative decoders.

mod beam;
mod dfly_draft;
pub mod dual_state;
mod gumbel;
#[cfg(test)]
mod gumbel_test;
mod launch;
mod mtp_draft;
#[cfg(test)]
mod mtp_draft_test;
mod mtp_headless;
#[cfg(test)]
mod mtp_headless_test;
mod overlap;
#[cfg(test)]
mod overlap_test;
mod peak;
#[cfg(test)]
mod peak_test;
pub mod solo;
mod solo_pool;
#[cfg(test)]
mod solo_pool_test;
mod speculate;
#[cfg(test)]
mod speculate_test;
mod warm;
#[cfg(test)]
mod warm_test;

pub use dfly_draft::DflyDrafter;
pub(crate) use mtp_draft::draft_mtp;
pub use mtp_draft::{MtpDrafter, MtpJob, MtpSpan, draft_mtp_batch};
pub(crate) use mtp_headless::split_tail_prefill;
pub use mtp_headless::{
    BatchDrafts, draft_batch_headless, flush_mtp, run_first_batch, split_tail_dual, warm_batch_ple,
    warm_solo_ple,
};
pub use overlap::OverlapChannel;
pub use peak::draft_peak_total;
pub use solo_pool::{PagedPool, SoloPool};
pub use speculate::{Drafter, TapJob};
pub use tessera_engine_hooks::DraftProbe;
use tessera_speculate_core::spec_len;

pub fn initial_dflash_base(
    rem: usize,
    block: usize,
    draft_ctx: usize,
    chunk: usize,
    sliding_window: Option<usize>,
) -> usize {
    if let Some(w) = sliding_window {
        let keep = w.min(draft_ctx.saturating_sub(block));
        return rem.saturating_sub(keep);
    }
    if rem + block <= draft_ctx {
        return 0;
    }
    let keep = draft_ctx.saturating_sub(block + chunk).min(draft_ctx / 2);
    (rem.saturating_sub(keep) / chunk) * chunk
}

pub type DraftBatch = Vec<(Vec<u32>, Option<Vec<f32>>)>;

/// Tap rows of drafter chunk jobs, and hooks between chunks.
pub trait ChunkTaps<T> {
    fn tap_job<'b>(&'b self, job: &T) -> TapJob<'b>;
    /// Runs after each launch, before its read.
    fn launched(&mut self, _chunk: &[T]) -> Result<(), tessera_engine_hooks::Error> {
        Ok(())
    }
    /// Frees room after `OverBudget`. `true` retries.
    fn retry(
        &mut self,
        _drafter: &mut Drafter,
        _rest: &[T],
    ) -> Result<bool, tessera_engine_hooks::Error> {
        Ok(false)
    }
    /// Min-reduces `code` across ranks when ranked.
    fn sync_min(&mut self, code: usize) -> Result<usize, tessera_engine_hooks::Error> {
        Ok(code)
    }
    /// Agrees on a rank-local chunk result across ranks.
    fn sync<U>(
        &mut self,
        res: Result<U, tessera_engine_hooks::Error>,
    ) -> Result<U, tessera_engine_hooks::Error> {
        res
    }
}

/// Runs `jobs` in chunks that fit the drafter rows.
pub fn run_dflash_chunks<T>(
    drafter: &mut Drafter,
    (draft_ctx, block): (usize, usize),
    jobs: &[T],
    taps: &mut impl ChunkTaps<T>,
) -> Result<DraftBatch, tessera_engine_hooks::Error> {
    run_dflash_chunks_wide(drafter, (draft_ctx, block), jobs, taps, false)
}

pub(crate) fn slice_taps_in<'a>(
    taps: tessera_engine_hooks::TapsIn<'a>,
    off: usize,
    take: usize,
    width: usize,
) -> tessera_engine_hooks::TapsIn<'a> {
    match taps {
        tessera_engine_hooks::TapsIn::Host(h) => {
            tessera_engine_hooks::TapsIn::Host(&h[off * width..(off + take) * width])
        }
        tessera_engine_hooks::TapsIn::Device { addr, stride, .. } => {
            let row_stride = stride.max(width);
            tessera_engine_hooks::TapsIn::Device {
                addr: addr + (off * row_stride * 4) as u64,
                rows: take,
                stride,
            }
        }
    }
}

/// Runs `jobs` in chunks on narrow or wide entry.
pub fn run_dflash_chunks_wide<T>(
    drafter: &mut Drafter,
    (draft_ctx, block): (usize, usize),
    jobs: &[T],
    taps: &mut impl ChunkTaps<T>,
    wide: bool,
) -> Result<DraftBatch, tessera_engine_hooks::Error> {
    let entry = if wide && drafter.wide_block().is_some() {
        3
    } else {
        0
    };
    let max_rows = draft_ctx.max(drafter.slots() * block.max(drafter.max_block()));
    let batch_cap = drafter.batch_row_cap(max_rows);
    let sw_cap = drafter.sliding_solo_cap(max_rows);
    let mut raw = Vec::with_capacity(jobs.len());
    let mut i = 0;
    while i < jobs.len() {
        let mut end = i;
        let mut rows = 0usize;
        while end < jobs.len() {
            let j = taps.tap_job(&jobs[end]);
            let n = j.start - j.ctx_pos;
            if end > i && rows + n > batch_cap {
                break;
            }
            rows += n;
            end += 1;
            if rows > batch_cap {
                break;
            }
        }
        let mut pre_off = 0usize;
        if let Some(cap) = sw_cap
            && end == i + 1
            && rows > cap
        {
            let width = drafter.tap_width();
            while rows - pre_off > cap {
                let take = cap;
                let packed = {
                    let j = taps.tap_job(&jobs[i]);
                    let sub = TapJob {
                        slot: j.slot,
                        anchor: j.anchor,
                        start: j.ctx_pos + pre_off + take,
                        ctx_pos: j.ctx_pos + pre_off,
                        taps: slice_taps_in(j.taps, pre_off, take, width),
                        gumbel: None,
                    };
                    drafter.pack_ingest_taps(&sub)
                };
                let res = {
                    let mut sync = |code| taps.sync_min(code);
                    drafter.exec_ingest_taps(packed, Some(&mut sync))
                };
                let code = match &res {
                    Ok(()) => 2usize,
                    Err(tessera_engine_hooks::Error::Run(r)) if r.is_oom() => 1,
                    Err(_) => 0,
                };
                match taps.sync_min(code)? {
                    2 => pre_off += take,
                    1 => {
                        let sp = taps.retry(drafter, &jobs[i..]);
                        let ok = taps.sync(sp)?;
                        if taps.sync_min(usize::from(!ok))? != 0 {
                            return Err(res.err().unwrap_or(tessera_engine_hooks::Error::RowPlace));
                        }
                    }
                    _ => return Err(res.err().unwrap_or(tessera_engine_hooks::Error::RowPlace)),
                }
            }
        }
        let (outs, keys) = loop {
            let (packed, keys) = {
                let width = drafter.tap_width();
                let tap_jobs: Vec<TapJob<'_>> = jobs[i..end]
                    .iter()
                    .map(|j| {
                        let mut tj = taps.tap_job(j);
                        if pre_off > 0 {
                            let rem = tj.start - tj.ctx_pos - pre_off;
                            tj.taps = slice_taps_in(tj.taps, pre_off, rem, width);
                            tj.ctx_pos += pre_off;
                        }
                        tj
                    })
                    .collect();
                let keys: Vec<_> = tap_jobs.iter().map(|j| j.gumbel).collect();
                let wants = drafter.draft_wants_keys_at(entry, &keys);
                (
                    drafter.pack_taps_batch_wide(&tap_jobs, wants, entry == 3),
                    keys,
                )
            };
            let packed = {
                let mut sync = |code| taps.sync_min(code);
                crate::launch::sync_prep_with(packed, Some(&mut sync))
            };
            let res = match packed {
                Ok(p) => {
                    let mut sync = |code| taps.sync_min(code);
                    drafter.exec_taps_batch(p, Some(&mut sync))
                }
                Err(e) => Err(e),
            };
            let code = match &res {
                Ok(_) => 2usize,
                Err(tessera_engine_hooks::Error::Run(r)) if r.is_oom() => 1,
                Err(_) => 0,
            };
            match taps.sync_min(code)? {
                2 => break (res.expect("synced ok"), keys),
                1 => {
                    let sp = taps.retry(drafter, &jobs[i..]);
                    let ok = taps.sync(sp)?;
                    if taps.sync_min(usize::from(!ok))? != 0 {
                        return Err(res.err().unwrap_or(tessera_engine_hooks::Error::RowPlace));
                    }
                }
                _ => return Err(res.err().unwrap_or(tessera_engine_hooks::Error::RowPlace)),
            }
        };
        let launched = taps.launched(&jobs[i..end]);
        taps.sync(launched)?;
        let chunk = drafter.read_draft_coupled(&outs, &keys);
        raw.extend(taps.sync(chunk)?);
        i = end;
    }
    Ok(raw)
}

/// Compact DFlash drafter shape signature for ranked preflight.
pub fn dflash_sig(d: &Drafter) -> [usize; 11] {
    let (has_markov, has_logits) = d.extra_outputs();
    let flags = usize::from(d.has_ple())
        | (usize::from(d.has_conf()) << 1)
        | (usize::from(d.has_lattice()) << 2)
        | (usize::from(d.ttt_enabled()) << 3)
        | (usize::from(d.causal()) << 4)
        | (usize::from(d.d2t_ready()) << 5)
        | (usize::from(d.sliding_window().is_some()) << 6)
        | (usize::from(d.d2t().is_some()) << 7)
        | (usize::from(has_markov) << 8)
        | (usize::from(has_logits) << 9)
        | (usize::from(d.has_ctx_pre()) << 10)
        | (usize::from(d.wide_cached()) << 11);
    [
        d.slots(),
        d.context(),
        d.block() | (d.wide_block().unwrap_or(0) << 16),
        d.draft_k() | (d.wide_draft_k().unwrap_or(0) << 16),
        d.sliding_window().unwrap_or(0),
        d.stage_cap(),
        d.tap_width(),
        d.mask_token() as usize,
        d.d2t().map_or(0, <[u32]>::len),
        d.selector_k().unwrap_or(0),
        flags,
    ]
}

/// Rejects DFlash pool or D2T table mismatches across ranks.
pub fn check_dflash_d2t(
    target: &mut dyn tessera_engine_hooks::Hooks,
    drafter: &Drafter,
) -> Result<(), tessera_engine_hooks::Error> {
    use tessera_speculate_core::follow::{lanes_sig, sync_bytes_eq, sync_eq};
    if target.rank().is_none() {
        return Ok(());
    }
    let mut same = sync_eq(target, drafter.max_pool_pages())?;
    for v in lanes_sig(drafter.lanes()) {
        same &= sync_eq(target, v)?;
    }
    let mut w = tessera_engine_comm::Writer(Vec::new());
    if let Some(table) = drafter.d2t() {
        w.raw(&[1]).u32s(table);
    } else {
        w.raw(&[0]);
    }
    same &= sync_bytes_eq(target, &w.0)?;
    if same {
        Ok(())
    } else {
        Err(tessera_engine_hooks::Error::Rows)
    }
}

macro_rules! impl_kept_peer {
    ($ty:ty) => {
        impl tessera_speculate_core::pool::KeptPeer for $ty {
            fn peer_lanes(&self) -> Option<&tessera_engine_hooks::Lanes> {
                self.lanes()
            }
            fn peer_lanes_mut(&mut self) -> Option<&mut tessera_engine_hooks::Lanes> {
                self.lanes_mut()
            }
            fn peer_min_pages(&self) -> usize {
                self.min_pool_pages()
            }
            fn peer_max_pages(&self) -> usize {
                self.max_pool_pages()
            }
            fn peer_resize(&mut self, target: usize) -> Result<usize, tessera_engine_hooks::Error> {
                self.resize_kv_pool(target)
            }
            fn peer_copy_pages(
                &mut self,
                page: usize,
                copies: &[tessera_kv::PageCopy],
            ) -> Result<(), tessera_engine_hooks::Error> {
                self.copy_kept_pages(page, copies)
            }
        }
    };
}

impl_kept_peer!(MtpDrafter);
impl_kept_peer!(DflyDrafter);

#[doc(hidden)]
pub mod entry_deps {
    pub use tessera_engine_hooks as hooks;
    pub use tessera_engine_settings as settings;
    pub use tessera_lower as lower;
    pub use tessera_speculate_core as core;
}

#[doc(hidden)]
#[macro_export]
macro_rules! spec_entry {
    (
        $ty:ty,
        $policy:ty,
        $field:ident $(, boot = $boot:ident)? $(, gumbel = $gumbel:ident $(, draft_temp_cap = $cap:ident $(, tree = $tree:ident)?)?)?,
        |$this:ident, $target:ident, $req:ident, $p:ident, $emit:ident| $body:expr
    ) => {
        impl<'a> $ty {
            $(
                /// Configures adaptive or truncated draft length selection.
                pub fn with_spec_len(
                    mut self,
                    spec_len: $crate::entry_deps::core::spec_len::SpecLen,
                ) -> Self {
                    self.$boot = spec_len.clone();
                    self.$field.spec = spec_len;
                    self
                }

                /// Takes runtime speculation knobs.
                pub fn with_knobs(
                    mut self,
                    knob: impl Fn(&str, &str) -> Option<usize>,
                ) -> Self {
                    self.$field.apply_knobs(&self.$boot, &knob);
                    self
                }

                /// Swaps live knobs without dropping timing state.
                pub fn apply_knobs(&mut self, knobs: &$crate::entry_deps::lower::Knobs) {
                    self.target.set_knobs(knobs);
                    self.$field
                        .apply_knobs(&self.$boot, &|k, n| self.target.knob(k, n));
                }
            )?

            /// Sets the maximum prompt rows per prefill step.
            pub fn with_prefill_chunk(mut self, rows: usize) -> Self {
                self.prefill_chunk = Some(rows.max(1));
                self
            }

            /// Starts or flushes dynamic profiling on the target engine.
            pub fn settle(&mut self) -> Result<(), $crate::entry_deps::hooks::Error> {
                self.target.settle()
            }

            /// Follows rank 0's speculative requests until dismissed.
            pub fn follow(&mut self) -> Result<(), $crate::entry_deps::hooks::Error> {
                let $this = self;
                $crate::solo::follow_loop(
                    $this.target,
                    <$policy>::decode,
                    |$target, $req, $p| {
                        let $emit: &mut dyn FnMut($crate::entry_deps::hooks::Event) -> bool =
                            &mut |_| true;
                        $crate::entry_deps::core::follow::agree_solo_target($target)?;
                        $body?;
                        Ok(())
                    },
                )
            }

            /// Greedy speculative decoding matching target output token-for-token.
            pub fn generate(
                &mut self,
                request: $crate::entry_deps::hooks::Request,
                emit: &mut dyn FnMut($crate::entry_deps::hooks::Event) -> bool,
            ) -> Result<$crate::entry_deps::core::spec_len::SpecStats, $crate::entry_deps::hooks::Error> {
                let $this = self;
                let $p = $this.$field.fresh();
                #[allow(unused_mut, unused_assignments)]
                let mut gumbel = false;
                #[allow(unused_mut, unused_assignments)]
                let mut draft_temp_cap = None;
                #[allow(unused_mut, unused_assignments)]
                let mut tree = None;
                $(
                    gumbel = $this.$gumbel;
                    $(
                        draft_temp_cap = $this.$cap;
                        $(tree = $this.$tree;)?
                    )?
                )?
                let mut $req = $crate::solo::SpecReq {
                    guided: request.is_guided(),
                    request,
                    chunk: $this.prefill_chunk,
                    gumbel,
                    draft_temp_cap,
                    tree,
                    residual: true,
                };
                $this.target.settle()?;
                if !$crate::solo::start_req($this.target, &mut $req, emit, |w| $p.encode(w))? {
                    $this.target.settle()?;
                    return Ok($crate::entry_deps::core::spec_len::SpecStats::default());
                }
                let _guard = $crate::entry_deps::settings::metrics::enter_request(
                    $req.request.tokens.len(),
                    $crate::entry_deps::core::is_lead($this.target),
                );
                let ($target, $emit) = (&mut *$this.target, emit);
                let stats = $crate::entry_deps::core::follow::agree_solo_target($target)
                    .and_then(|()| $body);
                $target.clear_slot_visual_local(0);
                if stats.is_ok() || $target.rank().is_none() {
                    $target.settle()?;
                }
                stats
            }
        }
    };
}
