//! Hy4-flash built-in DFly2 / DFly v2.1 speculative drafter.

use crate::launch::sync_prep;
use crate::speculate::{DraftCore, VARY, draft_methods};
use std::sync::Arc;
use tessera_engine_comm::Transport;
use tessera_engine_hooks::gumbel::conf_lps;
use tessera_engine_hooks::{Error, Hooks, Lanes, Place, context_bucket, open_rank, row_bucket};
use tessera_graph::DimName::{self, Context, Picks, Rows, Seqs};
use tessera_graph::{Graph, Role};
use tessera_lower::{Plan, Recipe, Settings, Wants, Weight};
use tessera_models::hy4::dfly;
use tessera_run::{PlanSpec, Run, open};
use tessera_speculate_core::dfly::{DflyBatchArgs, DflySeq, pack_step_batch};

const BLOCK_DIM: DimName = DimName::named("Block");
const CTX_KV_DIM: DimName = DimName::named("CtxKv");

/// Validated DFly2 / DFly v2.1 graph dimensions extracted at open time.
struct DflyDims {
    block: usize,
    draft_k: usize,
    has_conf: bool,
    kv_width: usize,
    hidden: usize,
}

/// Shards (when placed) and validates DFly stepper dimensions.
fn prepare_graph(
    graph: Graph,
    context: usize,
    recipe: &Recipe,
    place: Option<&Place>,
) -> Result<(Graph, DflyDims), Error> {
    if context < 2 {
        return Err(Error::Rows);
    }
    let graph = match place {
        Some(place) => {
            let shares = recipe.pins.shares(&graph);
            let sharded = dfly::shard(&graph, &place.parts, &shares, place.moe)?;
            place.log_whole(&graph, "dfly ", &sharded.whole);
            place.resolve(sharded.graph, &recipe.sums)
        }
        None => graph,
    };
    let dim = |name| {
        graph
            .dims
            .iter()
            .find(|d| d.name == name)
            .map_or(0, |d| d.size.max() as usize)
    };
    let block = dim(BLOCK_DIM);
    let kv_width = dim(CTX_KV_DIM);
    let hidden = dim(DimName::Hidden);
    let outputs = graph
        .entries
        .first()
        .map(|e| e.outputs.as_slice())
        .unwrap_or(&[]);
    let draft_k = outputs.iter().filter(|o| o.role == Role::Tokens).count();
    let has_conf = outputs.iter().any(|o| o.role == Role::Taps);
    if block == 0 || draft_k == 0 || draft_k > block || kv_width == 0 || hidden == 0 {
        return Err(Error::Rows);
    }
    let dims = DflyDims {
        block,
        draft_k,
        has_conf,
        kv_width,
        hidden,
    };
    Ok((graph, dims))
}

/// Runs Hy4-flash's 5-layer DFly2 / DFly v2.1 drafter with kept KV.
pub struct DflyDrafter {
    pub core: DraftCore,
    block: usize,
    draft_k: usize,
    has_conf: bool,
    pub mask_token: u32,
    kv_width: usize,
    hidden: usize,
}

draft_methods!(DflyDrafter, solo);

impl DflyDrafter {
    /// Opens a single-rank Hy4 DFly stepper graph.
    pub fn open(
        graph: Graph,
        context: usize,
        mask_token: u32,
        recipe: &Recipe,
        settings: &Settings,
    ) -> Result<Self, Error> {
        Self::build(graph, context, mask_token, (recipe, settings), None, |p| {
            Ok(open(p, settings)?)
        })
    }

    /// Opens one rank of a TP-sharded Hy4 DFly stepper graph.
    pub fn open_ranked<T: Transport + 'static>(
        graph: Graph,
        context: usize,
        mask_token: u32,
        opts: (&Recipe, &Settings),
        mut place: Place,
        sums: T,
    ) -> Result<Self, Error> {
        place.rank = sums.rank();
        let grid = place.grid.take();
        place.settle(grid.as_deref(), &opts.0.pins);
        let [run_sums, mut gate] = crate::Drafter::share_transport(Box::new(sums));
        let res = Self::build(graph, context, mask_token, opts, Some(&place), |p| {
            open_rank(p, opts.1, run_sums, grid)
        });
        crate::launch::agree_open_rank(Some(&mut gate), res, Self::open_sig)
    }

    pub(crate) fn open_sig(&self) -> (&DraftCore, [u64; 4]) {
        let shape =
            ((self.block as u64) << 32) | ((self.draft_k as u64) << 1) | u64::from(self.has_conf);
        (
            &self.core,
            [
                shape,
                self.kv_width as u64,
                self.hidden as u64,
                self.mask_token as u64,
            ],
        )
    }

    /// Maps slot zero linearly and agrees solo context and config.
    pub fn map_solo_cap(
        &mut self,
        target: &mut dyn Hooks,
        limit: usize,
        bad: bool,
    ) -> Result<usize, Error> {
        let sig = self.open_sig().1;
        self.core.map_solo_cap(target, limit, bad, &sig)
    }

    fn build(
        graph: Graph,
        context: usize,
        mask_token: u32,
        (recipe, settings): (&Recipe, &Settings),
        place: Option<&Place>,
        make: impl FnOnce(tessera_lower::Plan) -> Result<Box<dyn Run>, Error>,
    ) -> Result<Self, Error> {
        tessera_run::configure(settings);
        let (graph, dims) = prepare_graph(graph, context, recipe, place)?;
        let wants = if dims.has_conf {
            Wants::roles(&graph, 0, &[Role::Tokens, Role::Taps])
        } else {
            Wants::roles(&graph, 0, &[Role::Tokens])
        };
        let core = DraftCore::open(
            graph, context, 1, wants, recipe, settings, place, "dfly", make,
        )?;
        Ok(Self {
            core,
            block: dims.block,
            draft_k: dims.draft_k,
            has_conf: dims.has_conf,
            mask_token,
            kv_width: dims.kv_width,
            hidden: dims.hidden,
        })
    }

    pub fn lanes(&self) -> Option<&Lanes> {
        self.core.lanes.as_ref()
    }

    pub fn lanes_mut(&mut self) -> Option<&mut Lanes> {
        self.core.lanes.as_mut()
    }

    pub fn min_pool_pages(&self) -> usize {
        self.core.min_pool_pages
    }

    pub fn max_pool_pages(&self) -> usize {
        self.core.max_pool_pages
    }

    pub fn resize_kv_pool(&mut self, target: usize) -> Result<usize, Error> {
        self.core.resize_kv_pool(target)
    }

    pub fn copy_kept_pages(
        &mut self,
        page: usize,
        copies: &[tessera_kv::PageCopy],
    ) -> Result<(), Error> {
        self.core
            .runner
            .copy_kept_pages(page, copies, None)?
            .then_some(())
            .ok_or(Error::RowPlace)
    }

    pub fn draft_wants(&self) -> Wants {
        if self.has_conf {
            Wants::roles(&self.core.graph, 0, &[Role::Tokens, Role::Taps])
        } else {
            Wants::roles(&self.core.graph, 0, &[Role::Tokens])
        }
    }

    /// Peak bytes this DFly drafter needs across launches.
    pub fn peak_bytes(&self, max_prefill: Option<usize>) -> u64 {
        let batch_per = self.block.saturating_add(1);
        self.core.peak_bytes(
            self.draft_wants(),
            self.block,
            max_prefill,
            (batch_per, None, (true, false)),
        )
    }

    /// Monotonic count of cold plan, compile, alloc, and capture events.
    pub fn cold_events(&self) -> u64 {
        self.core.runner.cold_events()
    }

    /// Warms DFly plans across prefill and decode `(picks, rows)` buckets.
    pub fn warm_buckets(&mut self, max_prefill: usize, only: &[usize]) -> Result<(), Error> {
        if let Some(steps) = self.core.runner.sync_cache_budget()? {
            self.core.plans.set_max_steps(steps);
        }
        let _trim = tessera_run::TrimGuard;
        let (block, slots, max_ctx) = (self.block, self.core.slots, self.core.effective_ctx());
        let wants = self.draft_wants();
        let prefill_cap = row_bucket(max_prefill.clamp(1, max_ctx)).min(max_ctx);
        let push_uniq = |out: &mut Vec<usize>, v: usize| {
            if !out.contains(&v) {
                out.push(v);
            }
        };
        let mut pf_rows = Vec::new();
        let mut r = prefill_cap;
        while r > block + 1 {
            push_uniq(&mut pf_rows, row_bucket(r).min(max_ctx));
            r /= 2;
        }
        for small in (1..=(block + 1).min(max_ctx)).rev() {
            push_uniq(&mut pf_rows, row_bucket(small).min(max_ctx));
        }
        let mut picks_list: Vec<usize> = (1..=slots.min(8)).collect();
        let mut p = 16usize;
        while p < slots {
            picks_list.push(p);
            p = p.saturating_mul(2);
        }
        if slots > 8 {
            push_uniq(&mut picks_list, slots);
        }
        let mut items: Vec<(Wants, Vec<(DimName, u64)>)> = Vec::new();
        let mut add = |w: Wants, picks: usize, filled: usize| {
            if !only.is_empty() && !only.contains(&filled) {
                return;
            }
            let ctx = context_bucket(filled.saturating_add(block).min(max_ctx), max_ctx);
            let sz = vec![
                (Seqs, slots as u64),
                (Rows, filled as u64),
                (Context, ctx),
                (Picks, picks as u64),
            ];
            if !items.iter().any(|(ew, es)| *ew == w && *es == sz) {
                items.push((w, sz));
            }
        };
        for &f in &pf_rows {
            add(Wants::NONE, 1, f);
            add(wants, 1, f);
        }
        for &picks in picks_list.iter().skip(1) {
            let hi = row_bucket(picks.saturating_mul(block + 1).min(max_ctx)).min(max_ctx);
            let mut rows = Vec::new();
            for raw in picks..=hi {
                push_uniq(&mut rows, row_bucket(raw).min(max_ctx));
            }
            for &f in rows.iter().rev() {
                add(wants, picks, f);
            }
        }
        let graph = &self.core.graph;
        let specs: Vec<PlanSpec<'_>> = items
            .into_iter()
            .map(|(w, sz)| PlanSpec::new(graph, 0, w, sz, &VARY))
            .collect();
        let mut built: Vec<Arc<Plan>> = Vec::with_capacity(specs.len());
        let mut jobs = Vec::new();
        for chunk in specs.chunks(16) {
            for plan in tessera_run::wanting_batch(&mut self.core.plans, chunk, &self.core.device) {
                let plan = plan?;
                self.core.runner.gather(&plan, &mut jobs);
                built.push(plan);
            }
        }
        self.core.runner.build(jobs)?;
        for plan in built {
            self.core.runner.replan_shared(plan)?;
        }
        Ok(())
    }

    /// Mask token id used to pad DFly draft blocks.
    pub fn mask_token(&self) -> u32 {
        self.mask_token
    }

    /// Query tokens per sequence (`draft_k` or `draft_k + 1`).
    pub fn block(&self) -> usize {
        self.block
    }

    /// Draft tokens produced per DFly launch.
    pub fn draft_k(&self) -> usize {
        self.draft_k
    }

    /// Whether the drafter emits per-slot acceptance confidence scores.
    pub fn has_conf(&self) -> bool {
        self.has_conf
    }

    /// KV tap width sliced out of target taps.
    pub fn kv_width(&self) -> usize {
        self.kv_width
    }

    /// Expected target tap width (`kv_width + hidden`).
    pub fn tap_width(&self) -> usize {
        self.kv_width + self.hidden
    }

    /// Ring capacity when every DFly cache uses a ring.
    pub fn ring_cap(&self) -> Option<usize> {
        let (g, knobs) = (&self.core.graph, &self.core.device.knobs);
        if g.kept.is_empty() {
            return None;
        }
        (0..g.kept.len()).try_fold(0usize, |cap, i| {
            tessera_lower::sliding_ring_with(g, i as u32, knobs).map(|r| cap.max(r))
        })
    }

    /// Attention window when every DFly cache uses a ring.
    pub fn ring_window(&self) -> Option<usize> {
        let cap = self.ring_cap()?;
        let core = &self.core;
        let slack = tessera_lower::sliding_ring_slack_with(&core.graph, &core.device.knobs);
        Some(cap.saturating_sub(slack))
    }

    /// Runs one DFly batch step, voting on prep when ranked.
    pub fn step_batch_synced(
        &mut self,
        target: &mut dyn Hooks,
        seqs: &[DflySeq<'_>],
        wants: Wants,
        wait: bool,
    ) -> Result<crate::DraftBatch, Error> {
        let packed = pack_step_batch(DflyBatchArgs {
            slots: self.core.slots,
            context: self.core.effective_ctx(),
            block: self.block,
            mask_token: self.mask_token,
            kv_width: self.kv_width,
            hidden: self.hidden,
            seqs,
        });
        let packed = sync_prep(&mut Some(&mut *target), packed)?;
        let outs = self.core.exec_tap_synced(
            Some(&mut *target),
            &packed.feeds,
            &packed.copies,
            &packed.sizes,
            wants,
            wait,
        )?;
        let n = seqs.len();
        let want_roles: Vec<Role> = self
            .core
            .graph
            .entries
            .first()
            .map(|e| {
                e.outputs
                    .iter()
                    .enumerate()
                    .filter(|&(i, _)| wants.has(i))
                    .map(|(_, o)| o.role)
                    .collect()
            })
            .unwrap_or_default();
        let read = (|| -> Result<crate::DraftBatch, Error> {
            let mut per_seq = vec![Vec::with_capacity(self.draft_k); n];
            let mut probs: Option<Vec<f32>> = None;
            if !outs.is_empty() {
                let tensors = self.core.runner.read_many(&outs)?;
                for (raw, role) in tensors.into_iter().zip(want_roles) {
                    match role {
                        Role::Tokens => {
                            let ids = raw.indices().map_err(tessera_run::Error::from)?;
                            if ids.len() < n {
                                return Err(Error::Rows);
                            }
                            for (b, row) in per_seq.iter_mut().enumerate() {
                                row.push(u32::try_from(ids[b]).map_err(|_| Error::Rows)?);
                            }
                        }
                        Role::Taps => {
                            let f = raw.floats().map_err(tessera_run::Error::from)?;
                            if f.len() < n * self.draft_k {
                                return Err(Error::Rows);
                            }
                            probs = Some(f[..n * self.draft_k].to_vec());
                        }
                        _ => {}
                    }
                }
            }
            Ok(per_seq
                .into_iter()
                .enumerate()
                .map(|(i, ids)| (ids, conf_lps(probs.as_deref(), i, self.draft_k)))
                .collect())
        })();
        sync_prep(&mut Some(&mut *target), read)
    }
}
