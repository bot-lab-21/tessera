//! Hy4-flash built-in 0.85B DFly2 speculative drafter.

use crate::speculate::{DraftCore, draft_methods};
use tessera_engine_comm::Transport;
use tessera_engine_hooks::{Error, Place, open_rank};
use tessera_graph::{Graph, Role};
use tessera_lower::{Recipe, Settings, Wants, Weight};
use tessera_run::{Run, open};
use tessera_speculate_core::dfly::{DflyBatchArgs, DflySeq, pack_step_batch, prepare_graph};

/// Runs Hy4-flash's 5-layer DFly2 drafter with kept KV.
pub struct DflyDrafter {
    pub core: DraftCore,
    draft_k: usize,
    pub mask_token: u32,
    kv_width: usize,
    hidden: usize,
}

draft_methods!(DflyDrafter);

impl DflyDrafter {
    /// Opens a single-rank Hy4 DFly2 stepper graph.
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

    /// Opens one rank of a TP-sharded Hy4 DFly2 drafter.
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
        let [run_sums, mut sync_sums] = crate::Drafter::share_transport(Box::new(sums));
        let res = Self::build(graph, context, mask_token, opts, Some(&place), |p| {
            open_rank(p, opts.1, run_sums, grid)
        });
        DraftCore::sync_open(&mut sync_sums, res, |d| (&mut d.core, d.draft_k as u64))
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
        let wants = Wants::roles(&graph, 0, &[Role::Tokens]);
        let core = DraftCore::open(
            graph, context, 1, wants, recipe, settings, place, "dfly", make,
        )?;
        let (draft_k, kv_width, hidden) = (dims.draft_k, dims.kv_width, dims.hidden);
        Ok(Self {
            core,
            draft_k,
            mask_token,
            kv_width,
            hidden,
        })
    }

    pub fn copy_kept_pages(
        &mut self,
        page: usize,
        copies: &[tessera_kv::PageCopy],
    ) -> Result<bool, Error> {
        Ok(self.core.runner.copy_kept_pages(page, copies, None)?)
    }

    pub fn draft_wants(&self) -> Wants {
        Wants::roles(&self.core.graph, 0, &[Role::Tokens])
    }

    /// Peak bytes this DFly2 drafter needs across launches.
    pub fn peak_bytes(&self, max_prefill: Option<usize>) -> u64 {
        self.core
            .peak_bytes(self.draft_wants(), self.draft_k + 1, max_prefill)
    }

    /// Draft tokens produced per DFly2 launch (`Block - 1`).
    pub fn mask_token(&self) -> u32 {
        self.mask_token
    }

    pub fn draft_k(&self) -> usize {
        self.draft_k
    }

    /// Expected target tap width (`kv_width + hidden`).
    pub fn tap_width(&self) -> usize {
        self.kv_width + self.hidden
    }

    pub fn step_batch(
        &mut self,
        seqs: &[DflySeq<'_>],
        wants: Wants,
        wait: bool,
    ) -> Result<Vec<Vec<u32>>, Error> {
        let ctx = self.core.effective_ctx();
        let packed = pack_step_batch(DflyBatchArgs {
            slots: self.core.slots,
            context: ctx,
            draft_k: self.draft_k,
            mask_token: self.mask_token,
            kv_width: self.kv_width,
            hidden: self.hidden,
            seqs,
        })?;
        let actual_rows = seqs
            .iter()
            .map(|s| {
                (s.ctx_start as usize + s.ctx_len)
                    .max((s.anchor_pos as usize + self.draft_k + 1).min(ctx))
            })
            .max()
            .unwrap_or(0);
        let outs = self.core.exec_tap(
            &packed.feeds,
            &packed.copies,
            &packed.sizes,
            actual_rows,
            wants,
            wait,
        )?;
        let n = seqs.len();
        let mut per_seq = vec![Vec::with_capacity(outs.len()); n];
        if !outs.is_empty() {
            for &s in &outs {
                let ids = self.core.runner.ids(s)?;
                for (b, row) in per_seq.iter_mut().enumerate() {
                    row.push(ids[b]);
                }
            }
        }
        Ok(per_seq)
    }
}
