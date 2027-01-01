//! Knobs the scheduler reads, and state ops for the ranks.

use crate::ranks::{Buckets, bucket_ranks, graph_row_cap};
use crate::{Engine, Error, Row};
use tessera_engine_hooks::{StateOp, state_ops_fit};
use tessera_lower::module::Target;
use tessera_lower::{Device, Knobs};

tessera_lower::knob_table! {
    kernel "batch" as BatchKnobs;
    // Each step's row budget. Decodes always run, as with `Fair`.
    rows = tessera_engine_settings::FAST_MAX_ROWS, knob 1..=usize::MAX as u64;
    // Prompt rows beside decodes. Reads keep `batch:rows` chunks.
    prefill_rows, knob 1..=65_536, unset;
    // Steps feeding answers alone after each prompt chunk.
    decode_steps = 0, knob 0..=usize::MAX as u64;
    // Extra percent of `rows` folded to absorb a tail.
    tail_fold = 25, knob 0..=100;
    // Bucket padding rows allowed per folded row.
    tail_fold_pad = 4, knob 0..=usize::MAX as u64;
    // One rank pads 257-2048 prompt rows to 128-row steps.
    fine_rows = 0, knob 0..=1;
    // Cut prompt chunks just above a bucket step.
    pad_cut = 0, knob 0..=1;
    // Maximum speculative verification rows across active slots.
    verify_rows = 0, knob 0..=usize::MAX as u64;
    // Minimum prefill row count probed for weight staging.
    probe_rows = 0, knob 0..=usize::MAX as u64;
    // Device memory MiB reserved for co-resident drafters at peak.
    reserve_mib = 0, knob 0..=usize::MAX as u64;
    // Portion of `reserve_mib` already resident in host RAM.
    held_mib = 0, knob 0..=usize::MAX as u64;
    // 1 orders prompts by virtual finish, 0 by `active`.
    order = 1, knob 0..=1;
    // Idle ms multi-slot intake waits to coalesce arrivals.
    admit_wait_ms = 2, knob 0..=50;
    // Host MiB cap for F32 logits in one prompt-logprobs chunk.
    prompt_lp_mib = tessera_engine_hooks::sample::DEFAULT_PROMPT_LP_MIB, knob 1..=usize::MAX as u64;
    fine_rows = 1, chip "sm_120";
    fine_rows = 1, chip "sm_121";
    pad_cut = 1, chip "applegpu_g17d";
}

tessera_lower::knob_table! {
    kernel "kv" as KvKnobs;
    // Pool growth, then idle pool size, as percents.
    grow_percent = 200, knob 101..=1_000;
    keep_percent = 200, knob 100..=1_000;
    // Initial physical paged KV rows on Metal before growing.
    initial_rows = tessera_engine_hooks::lanes::INITIAL_DYNAMIC_KV_ROWS, knob 1_024..=usize::MAX as u64;
    // Host MiB snapshots keep free. Unset: min(8 GiB, total/4).
    snap_floor_mib, knob 0..=usize::MAX as u64, dynamic;
    // Max rows per launch a sliding KV ring reserves.
    ring_chunk = tessera_lower::RING_CHUNK, knob 64..=65_536;
}

impl Engine {
    pub(super) fn target(&self, decoding: usize) -> Target<'_> {
        Target {
            rows: decoding as u64,
            chip: &self.device.platform.arch,
        }
    }

    /// As `chunk`, while `decoding` answers decode.
    pub(crate) fn chunk_at(&self, asked: Option<usize>, decoding: usize) -> usize {
        let target = self.target(decoding);
        let mut rows = asked.unwrap_or_else(|| {
            let knob = BatchKnobs::at(&self.device.knobs, target).rows();
            if self.device.knobs.at("batch", "rows", &target).is_none() {
                self.row_bucket_ctx().prompt(knob)
            } else {
                knob
            }
        });
        if self.ring_chunk > 0 {
            rows = rows.min(self.ring_chunk);
        }
        rows.min(self.context).max(1)
    }

    /// The runtime `kernel:name` while `decoding` answers decode.
    pub fn knob(&self, kernel: &str, name: &str, decoding: usize) -> Option<usize> {
        let (target, ranks) = (self.target(decoding), self.device.ranks());
        served_knob(&self.device.knobs, kernel, name, &target, ranks)
    }

    /// Whether `spec:exact_sampled` is on: only kept picks draw.
    pub(crate) fn exact_sampled(&self) -> bool {
        self.knob("spec", "exact_sampled", 0).is_some_and(|v| v > 0)
    }

    /// A `batch` knob read by the count of decoding answers.
    pub(super) fn batch_by<T: 'static>(
        &self,
        read: fn(BatchKnobs<'_>) -> T,
    ) -> Box<dyn Fn(usize) -> T> {
        let (knobs, chip) = (self.device.knobs.clone(), self.device.platform.arch.clone());
        Box::new(move |decoding| {
            let rows = decoding as u64;
            read(BatchKnobs::at(&knobs, Target { rows, chip: &chip }))
        })
    }

    /// Idle coalescing window in ms from `batch:admit_wait_ms`.
    #[cfg(test)]
    pub(crate) fn admit_wait_ms(&self) -> usize {
        BatchKnobs::at(&self.device.knobs, self.target(0)).admit_wait_ms()
    }

    /// Pool growth percent from `kv:grow_percent` at `rows`.
    pub(crate) fn grow_percent(&self, rows: usize) -> usize {
        KvKnobs::at(&self.device.knobs, self.target(rows)).grow_percent()
    }

    /// Idle pool size threshold as a percent of minimum pages.
    pub(super) fn keep_percent(&self) -> usize {
        KvKnobs::at(&self.device.knobs, self.target(0)).keep_percent()
    }

    /// Launch row buckets for this engine's graph.
    pub(crate) fn row_bucket_ctx(&self) -> Buckets {
        let cap = graph_row_cap(&self.graph, self.slots, self.context, self.ring_chunk);
        buckets(&self.device, cap)
    }

    /// Padded row count this engine launches for `rows`.
    pub fn launch_bucket(&self, rows: usize) -> usize {
        self.row_bucket_ctx().rows(rows)
    }

    /// Upper bound on rows a folded prefill step launches.
    pub(super) fn fold_cap(&self) -> usize {
        let b = self.row_bucket_ctx();
        let fast = b.prompt(tessera_engine_settings::FAST_MAX_ROWS);
        self.context.min(fast).min(b.cap)
    }

    /// As `knob` without decoding answers, checking `spec` chip entries.
    pub fn knob_reader(&self) -> impl Fn(&str, &str) -> Option<usize> + Send + use<> {
        let (knobs, chip) = (self.device.knobs.clone(), self.device.platform.arch.clone());
        let ranks = self.device.ranks();
        move |kernel, name| {
            let target = Target {
                rows: 0,
                chip: &chip,
            };
            served_knob(&knobs, kernel, name, &target, ranks)
        }
    }
}

/// Reads a served knob, gating `batch:pad_cut` to one rank.
fn served_knob(k: &Knobs, kernel: &str, name: &str, t: &Target, ranks: usize) -> Option<usize> {
    if kernel == "batch" && name == "pad_cut" {
        let on = ranks <= 1 && BatchKnobs::at(k, *t).pad_cut() > 0;
        return Some(usize::from(on));
    }
    tessera_speculate::served_knob(k, kernel, name, t)
}

impl Engine {
    pub(crate) fn is_lead(&self) -> bool {
        self.control.as_ref().is_some_and(|c| c.rank() == 0)
    }

    pub(super) fn queue_op(&mut self, q: bool, op: StateOp) {
        if let (true, true, Some(ops)) = (q, self.is_lead(), &mut self.pending_state_ops) {
            ops.push(op);
        }
    }

    pub(crate) fn clear_state_at(&mut self, slot: u32, keep: &[u32], queue: bool) {
        if self.pending_state_ops.is_some() && (slot as usize) < self.slots {
            self.runner.clear_state_snaps(slot, keep);
            self.queue_op(queue, StateOp::Clear(slot, keep.to_vec()));
        }
    }

    /// Drops `slot`'s host-backed landmark snapshots but `keep`.
    pub fn clear_state_snaps(&mut self, slot: u32, keep: &[u32]) {
        self.clear_state_at(slot, keep, true);
    }

    pub(crate) fn seed_ple_at(&mut self, slot: u32, prefix: &[u32], queue: bool) {
        if self.pending_state_ops.is_some()
            && (slot as usize) < self.slots
            && let Some(p) = &mut self.ple
        {
            p.seed(slot, prefix);
            self.queue_op(queue, StateOp::SeedPle(slot, prefix.to_vec()));
        }
    }

    /// Seeds `slot`'s PLE token history with an adopted `prefix`.
    pub fn seed_ple(&mut self, slot: u32, prefix: &[u32]) {
        self.seed_ple_at(slot, prefix, true);
    }

    pub(crate) fn require_synced(&self) -> Result<(), Error> {
        let ok = self.pending_state_ops.as_ref().is_some_and(Vec::is_empty);
        ok.then_some(()).ok_or(Error::Wire)
    }
    pub(crate) fn check_state_ops(&mut self, ops: &[StateOp]) -> Result<(), Error> {
        use tessera_run::run::STATE_SNAPS as N;
        let snap = ops
            .iter()
            .any(|o| matches!(o, StateOp::Save(..) | StateOp::Restore(..)));
        if snap && state_ops_fit::<N>(ops, self.slots, None) {
            self.ensure_kept_plan()?;
        }
        let check = |d, s, id| self.runner.has_state_snap(d, s, id);
        let has =
            (snap && self.snap_bytes() > 0).then_some(&check as &dyn Fn(u32, u32, u32) -> bool);
        let in_ctx = ops.iter().all(|o| match o {
            StateOp::HintPle(_, p, t) => (*p as usize)
                .checked_add(t.len())
                .is_some_and(|e| e <= self.context),
            _ => true,
        });
        (in_ctx && state_ops_fit::<N>(ops, self.slots, has))
            .then_some(())
            .ok_or(Error::RowPlace)
    }
    pub(crate) fn replay_state_ops(&mut self, ops: &[StateOp]) -> Result<(), Error> {
        self.check_state_ops(ops)?;
        for op in ops {
            let ok = match op {
                StateOp::Save(s, id) => self.runner.copy_state(*s, *id, true)?,
                StateOp::Restore(d, s, id) => self.runner.restore_state(*d, *s, *id)?,
                StateOp::Clear(s, k) => (self.runner.clear_state_snaps(*s, k), true).1,
                StateOp::SeedPle(s, p) => (self.seed_ple_at(*s, p, false), true).1,
                StateOp::HintPle(s, p0, toks) => {
                    let rows = toks
                        .iter()
                        .enumerate()
                        .map(|(i, &token)| Row {
                            slot: *s,
                            token,
                            position: *p0 + i as u32,
                        })
                        .collect();
                    self.hint_next_ple_at(rows, false);
                    true
                }
            };
            ok.then_some(()).ok_or(Error::RowPlace)?;
        }
        Ok(())
    }

    /// Checks unified host memory periodically and evicts caches across ranks.
    pub(crate) fn trim_pressure(&mut self) -> Result<(), Error> {
        use tessera_run::{
            CacheTrim, LARGE_UNIFIED_RAM, PRESSURE_KEEP_PLANS, PRESSURE_KEEP_STEPS,
            lowered_trim_caps, lowered_unified_floor,
        };
        self.pressure_steps = self.pressure_steps.wrapping_add(1);
        let (n, steps) = (self.plans.len(), self.plans.total_steps());
        let trim = self.runner.check_memory_pressure(n, steps)?;
        if trim == CacheTrim::None {
            return Ok(());
        }
        let full = trim == CacheTrim::Full;
        let platform = self.runner.platform();
        let unified = platform.integrated;
        let cap_ram = if self.runner.base().device_memory {
            platform.memory
        } else {
            self.runner.base().budget.unwrap_or(platform.memory)
        };
        let large_unified = unified && cap_ram >= LARGE_UNIFIED_RAM;
        let trimmed = if large_unified {
            let (max_p, max_s) = lowered_trim_caps(full);
            if max_p == 0 {
                self.plans.clear();
                true
            } else {
                self.plans.trim_to(max_p, max_s) > 0
            }
        } else {
            self.pressure_full = full && !self.pressure_full;
            match trim {
                CacheTrim::None => false,
                CacheTrim::Partial => {
                    self.plans.trim_to(PRESSURE_KEEP_PLANS, PRESSURE_KEEP_STEPS) > 0
                }
                CacheTrim::Full => {
                    match self.pressure_full {
                        true => _ = self.plans.trim_to(2, PRESSURE_KEEP_STEPS),
                        false => self.plans.clear(),
                    }
                    true
                }
            }
        };
        if full {
            self.plans.set_unified(unified);
            if large_unified {
                self.plans.set_max_steps(lowered_unified_floor());
            }
        }
        _ = trimmed.then(crate::trim_heap);
        Ok(())
    }
}

/// Launch row buckets for `device` up to `cap` rows.
pub(crate) fn buckets(device: &Device, cap: usize) -> Buckets {
    let chip = &device.platform.arch;
    let k = BatchKnobs::at(&device.knobs, Target { rows: 0, chip });
    let fine = device.ranks() <= 1 && k.fine_rows() == 1;
    Buckets {
        ranks: bucket_ranks(device),
        cap,
        fine,
    }
}
