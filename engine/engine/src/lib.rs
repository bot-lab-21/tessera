//! Graphs on runners: decode loops and single launches.

// Linking the crates registers their rules and codecs.
use tessera_codec_ds41 as _;
use tessera_codec_glm53 as _;
use tessera_codec_hy4 as _;
use tessera_codec_inkling2 as _;
use tessera_codec_mistral5 as _;
use tessera_codec_nemotron_parse as _;
use tessera_codec_nemotron_transcribe as _;
use tessera_codec_qwen3_asr as _;
use tessera_codec_qwen35 as _;
use tessera_rules as _;

use std::collections::{BTreeMap, HashMap};
use std::time::Instant;
pub(crate) use tessera_engine_batch::ends;
use tessera_engine_forward::owned::{Ranked, stage_ranked};
use tessera_engine_forward::probe::FIRST;
pub(crate) use tessera_engine_forward::probe::launch_of;
use tessera_engine_forward::retune::Loaded;
use tessera_engine_hooks::{Head, resolve_engine, stored_device};
use tessera_engine_hooks::{guide, kept, lanes, sample, visual};
use tessera_graph::DimName::{Context, EditWords, Segments, Seqs, VocabWords};
use tessera_lower::Cache;
use tessera_run::{Run, lowered_unified_floor, open};
use tessera_run_device as _;

mod bounded;
mod kv_pool;
mod owned;
mod pick;
#[cfg(test)]
mod pick_test;
mod ple;
mod ranks;
#[cfg(test)]
mod ranks_test;
#[cfg(test)]
mod recipe_test;
mod reserve;
mod retune;
mod schedule;
#[cfg(test)]
mod schedule_test;
mod target;
#[cfg(test)]
mod target_test;
pub mod testing;
mod tree;
#[cfg(test)]
mod tree_test;

pub use guide::{
    Allowed, Edit, FEW, Fault, Guide, Move, Penalties, Prefix, Program, Scoped, Stacked, Term,
};
pub use owned::{lowers_matmul_form, parse_spec_defaults};
pub use ranks::ParkedProfile;
pub use reserve::{DraftAllowance, check_draft_peak, open_target_with_reserve};
pub use sample::Sampling;
pub use schedule::{Batch, Fair, Parked};
pub use tessera_engine_forward::probe::{Launch, Probe};
pub use tessera_engine_forward::recipe::{
    draft_knobs, draft_recipe, graph_stateful, host_tier_split, layer_knobs, lower_recipe,
};
pub use tessera_engine_forward::{
    BoundedKvConfig, BoundedKvMode, DenseScorer, Lower, Model, ModelInput, StepInput, StepRunner,
    diffusers_offload, split_batch,
};
pub(crate) use tessera_engine_hooks::Hooks;
pub use tessera_engine_hooks::{
    Cancel, Error, Event, LiveBatch, LiveId, LiveMark, PhaseState, Place, Read, Reason, Request,
    Row, Sink, ThinkLimit, ThinkPhase, TokenLogprob, TokenSeq, VisualPrompt, VisualSpan,
    over_budget_msg, row_bucket,
};
pub use tessera_engine_hooks::{
    PleConfig, PleRowFormat, PleShard, PleStore, PleTable, TrellisScales,
};
pub use tessera_speculate::{
    BatchMtp, CostModel, DflyDrafter, DflySpeculate, DraftProbe, Drafter, DualSelector,
    DualSpeculate, ModeTokens, MtpDrafter, MtpSpeculate, ProgVocab, SpecLen, SpecStats, Speculate,
    is_live_spec,
};
pub use tessera_speculate_flash::{BatchDFlash, BatchDfly};

// The front end reaches the engine crates only through these.
pub use tessera_codec as codec;
pub use tessera_device_grid::{arx, p2p, whole};
pub use tessera_engine_comm as comm;
#[doc(hidden)]
pub use tessera_engine_settings as settings;
pub use tessera_engine_settings::{
    Ask, Asks, Attic, Backend, Memory, ModelLoader, Reads, metrics, note, progress,
};
pub use tessera_p2p_ce::sums;

/// Declares a registry: `metric_registry!(NAME = "name")`.
#[macro_export]
macro_rules! metric_registry {
    ($($tt:tt)*) => {
        $crate::settings::declare_registry!($($tt)*);
    };
}

/// Adds a metric: `metric!(NAME in REGISTRY = Gauge "name", "Help.")`.
#[macro_export]
macro_rules! metric {
    ($($tt:tt)*) => {
        $crate::settings::declare_metric!($($tt)*);
    };
}
pub use tessera_engine_forward::steer;
pub use tessera_graph as graph;
pub use tessera_graph::{
    Bf16, DType, DimExpr, DimName, E4M3, EpPart, F16, Graph, Op, Outer, Parts, PathSeg, Placement,
    Role, Shape, layers, same_text,
};
pub use tessera_graph_passes as graph_passes;
pub use tessera_graph_passes::{MoeShard, shard_mode};
pub use tessera_interp::{Tensor, bind, fold};
pub use tessera_kv as kv;
pub use tessera_kv::steering::{SteerSelection, SteeringPlan};
pub use tessera_lower::kept::LAYOUTS;
pub use tessera_lower::module::{BASES, Entry as KnobEntry, MODULES, Target};
pub use tessera_lower::{
    Compute, Device, Dtype, Filed, KNOB_TABLES, KnobRead, KnobTable, Knobs, Limits, LowerPlatform,
    Pick, Pins, Plan, Recipe, Report, SITES, Settings, Site, Slot, Tag, Wants, Weight, WeightShare,
    ZoneKind, form, kept_row_widths, knobs, labels, rules, select as lower_select,
};
pub use tessera_mem::{
    block, ec_mxfp8, fitq, form as storage, mxfp8, mxint8_soa, nvfp4p, rocmfpx, screen, trellis,
};
pub use tessera_registry as registries;
// The front end's name for `mtp`.
pub use tessera_models::mtp as mtp_model;
pub use tessera_models::*;
pub use tessera_run::{
    CompactOptions, Grid, HostStats, Profile, Ranks, SampleRow, SavedKv, built, close_gpu,
    compact_memory, configure, configure_heap, device_budget, gpu, missing, pinning, pressure,
    select, sizer, trim_heap, unbuilt,
};

/// Offline CUDA kernel checks.
pub mod check {
    pub use tessera_run::check::{
        CheckConfig, CheckReport, KernelResult, Scope, active, check_file, configure,
        current_scope, start,
    };
}
pub use tessera_trace::{Linear, Norm, Vector};
pub use tessera_turns as turns;
pub use tessera_wasm as wasm;

/// Row width of `entry`'s `role` output, if any.
pub(crate) fn width(g: &Graph, entry: usize, role: Role) -> Option<usize> {
    let out = g.entries[entry].outputs.iter().find(|o| o.role == role)?;
    let last = g.node(out.node).ty.shape.0.last()?;
    last.value(&g.dims, &|_| None).map(|n| n as usize)
}

/// Rows in, picked rows' likeliest ids out, on one runner.
pub struct Engine {
    graph: Graph,
    pub(crate) owned: ranks::Variant,
    pub(crate) split: ranks::Variant,
    pub(crate) split_owned: ranks::Variant,
    owned_sync: Option<(ranks::Variant, ranks::Variant, Option<Plan>, u64)>,
    used_attn: bool,
    runner: Box<dyn Run>,
    device: Device,
    /// Cross-rank sum wire overrides applied when sharded.
    sums: tessera_lower::Wires,
    plans: Cache,
    context: usize,
    /// Kept-row lanes the graph declares.
    slots: usize,
    /// The page table, when kept rows are paged.
    lanes: Option<lanes::Lanes>,
    /// Minimum physical pages for dynamic paged KV resize.
    min_pool_pages: usize,
    /// Maximum physical pages for dynamic paged KV resize.
    max_pool_pages: usize,
    /// COW tail-page copies awaiting rank-0 broadcast.
    pending_copies: Vec<(usize, tessera_kv::PageCopy, Option<bool>)>,
    pending_state_ops: Option<Vec<tessera_engine_hooks::StateOp>>,
    /// Mask words per pick, if the graph takes masks.
    words: Option<usize>,
    /// The most edits per pick, if the graph takes edits.
    edit_cap: Option<usize>,
    /// The step entry that reads every vocabulary row.
    full: usize,
    /// The step entry that picks among candidate ids, if any.
    sparse: Option<usize>,
    /// Tree-mask speculative verify step entry, if any.
    tree: Option<usize>,
    /// Snapshot KV compaction step entry, if any.
    compact: Option<usize>,
    /// Standalone unembed entry for headless MTP sharing.
    pub(crate) unembed: Option<usize>,
    /// Maximum vocab prefix width for shared unembed.
    pub(crate) draft_vocab_cap: Option<usize>,
    /// Floats per tapped row, if the full entry emits taps.
    taps: Option<usize>,
    /// Vocabulary width of the full entry's logits output.
    vocab: Option<usize>,
    /// Carries rank 0's launches to the other ranks.
    control: Option<Box<dyn comm::Transport>>,
    control_broken: bool,
    /// Ranks sharing this host's memory domain.
    local_ranks: usize,
    /// Active profiling mode, dynamic or periodic.
    profile: Option<ranks::ProfileMode>,
    /// Requests that ask for a profile, under dynamic profiling.
    asks: Option<Asks>,
    /// A ranked profile until the next control round carries it.
    held: Option<(u64, tessera_run::Profile)>,
    carry: ranks::ProfileCarry,
    /// The last profiles rank 0 gathered from all ranks.
    ranks: Option<tessera_run::Ranks>,
    /// Host n-gram embedding table for models with a PLE port.
    ple: Option<PleStore>,
    ple_guard: Option<tessera_run::sizer::PleGuard>,
    /// Per-slot pre-encoded visual prompt state for multimodal models.
    slot_visual: Vec<Option<VisualPrompt>>,
    controls: Vec<[u32; 2]>,
    kv_store: Option<tessera_kv::KvStore>,
    /// Whether slots carry state that a kept prefix cannot restore.
    stateful: bool,
    recurrent: bool,
    /// Required row alignment for zigzag ordering (`0` disables zigzag).
    zigzag_ratio: usize,
    /// Max rows per launch when sliding KV rings are active.
    ring_chunk: usize,
    /// Caller-requested prefill chunk override, if any.
    prefill_chunk: Option<usize>,
    /// Max tokens past a boundary before sliding rings wrap.
    ring_slack: usize,
    /// Full-depth tail tokens required before `Wants::EARLY` is exact.
    yoco_tail: usize,
    /// Full-depth lead rows before `Role::Taps` after `Wants::EARLY`.
    yoco_tap_back: usize,
    /// Pending verify awaiting commit, if any.
    verified: Option<target::Verified>,
    /// Cached headless-vs-head preference keyed without Context.
    head_pref: HashMap<(usize, usize, usize, Wants, Wants, u64), bool>,
    /// Last plan carrying kept buffers before headless unembed.
    pub(crate) kept_plan: Option<Plan>,
    /// Takes each finished profile in place of printing it.
    profiled: Option<Box<dyn FnMut(Ranks) + Send>>,
    loaded: Loaded,
    pool_gen: u64,
    pub(crate) bounded: Option<bounded::BoundedState>,
    /// Verified rows awaiting bounded commit after speculative peek.
    pub(crate) bounded_verify: Option<Vec<Row>>,
    /// Bounded-KV `(slot, word)` resets and rewinds awaiting the next launch.
    pending_bounded: Vec<[u32; 2]>,
    /// Unified-memory launch counter gating periodic pressure checks.
    pressure_steps: u32,
    /// Whether the prior pressure check already MRU-trimmed under `Full`.
    pressure_full: bool,
}

/// Launches between unified-memory pressure checks.
const PRESSURE_CHECK_STEPS: u32 = 64;

/// Flattens raw recipe kernel overrides with `<tessera/...>` imports.
fn flatten_override(
    backend: tessera_device::Backend,
    name: &str,
    text: &str,
    load: &dyn Fn(&str) -> Option<String>,
) -> Result<String, String> {
    let opts = tessera_device::Options::plain(backend);
    tessera_device::flatten(name, text, load, &opts)
        .map(|flat| flat.text)
        .map_err(|e| e.to_string())
}

/// Registers the `<tessera/...>` flattener for kernel override files.
pub fn flatten_overrides() {
    tessera_run::set_flattener(flatten_override);
}

tessera_lower::knob_table! {
    kernel "audio" as AudioKnobs;
    zero_crossings = 16, knob 1..=(u32::MAX as u64);
    search_ms = 5000, knob 0..=(u32::MAX as u64);
}

/// Zero crossings each side of the audio resampler's sinc.
pub fn audio_crossings(knobs: &Knobs) -> usize {
    AudioKnobs::of(knobs).zero_crossings()
}

/// Milliseconds before a chunk end searched for a quiet cut.
pub fn audio_search_ms(knobs: &Knobs) -> usize {
    AudioKnobs::of(knobs).search_ms()
}

tessera_lower::knob_table! {
    kernel "yolo26" as Yolo26Knobs;
    gpu_max_batch = 4, knob 1..=(u32::MAX as u64);
}

/// Images one YOLO26 GPU launch takes, from `yolo26:gpu_max_batch`.
pub fn yolo_batch(knobs: &Knobs) -> usize {
    Yolo26Knobs::of(knobs).gpu_max_batch()
}

impl Engine {
    /// Opens a runner for `graph` with room for `context` rows.
    pub fn open(
        graph: Graph,
        context: usize,
        recipe: &Recipe,
        settings: &Settings,
    ) -> Result<Self, Error> {
        let run = |plan| Ok(open(plan, settings)?);
        Self::placed_with(graph, context, recipe, settings, None, None, run)
    }

    /// As `open`, with an optional `place` and bounded-KV plan.
    pub(crate) fn placed_with(
        graph: Graph,
        context: usize,
        recipe: &Recipe,
        settings: &Settings,
        place: Option<&Place>,
        bounded_plan: Option<tessera_engine_forward::BoundedKvPlan>,
        run: impl FnOnce(tessera_lower::Plan) -> Result<Box<dyn Run>, Error>,
    ) -> Result<Self, Error> {
        tessera_run::configure(settings);
        flatten_overrides();
        tessera_wasm::configure(settings.dump_sites.clone());
        if let Some(path) = &settings.lower_report {
            tessera_lower::report_to(path);
        }
        if bounded_plan.is_some() {
            bounded::check_recipe(recipe)?;
        }
        let found = tessera_engine_hooks::entries::step_entries(&graph)?;
        let (full, sparse, tree, compact) = (found.full, found.sparse, found.tree, found.compact);
        let Some(full) = full else {
            tessera_graph::trim(&graph, 0)?;
            return Err(Error::Full);
        };
        let mut graph = tessera_graph::trim(&graph, full)?;
        for at in [sparse, tree].into_iter().flatten() {
            graph = tessera_graph::trim(&graph, at)?;
        }
        let mut device = Device::guess(settings).with(recipe);
        let sums = place.map(|_| recipe.sums.clone()).unwrap_or_default();
        let uncoalesced = if let Some(place) = place {
            let split_g =
                place.split_for(&graph, &device, (&recipe.pins, &recipe.sums, &device.knobs))?;
            device = place.device(device);
            graph = tessera_graph_passes::coalesce_moe_sums(&split_g, place.parts.ranks());
            Some(split_g)
        } else {
            None
        };
        let bounded_plan = bounded_plan.map(|mut p| {
            bounded::localize(&mut p, &graph, place);
            p
        });
        let mut plans = Cache::default();
        let most = |name| graph.dims.iter().find(|d| d.name == name);
        let slots = most(Seqs).map_or(1, |d| d.size.max() as usize);
        // Kept rows end at the graph's context.
        let context = most(Context).map_or(context, |d| context.min(d.size.max() as usize));
        let pool_ctx = bounded_plan
            .as_ref()
            .map_or(context, |p| context.min(p.config.c_max()));
        let (alloc_rows, min_pool_pages, max_pool_pages) =
            lanes::dynamic_kv_bounds(recipe, slots, pool_ctx, &device, settings);
        let device = match alloc_rows {
            Some(rows) => device.with_kept_alloc(Some(rows)),
            None => device,
        };
        let (mut sizes, _) = launch_of(&FIRST, &[0], slots, context, ranks::Buckets::PLAIN);
        bounded::add_frame_dim(&graph, &mut sizes);
        let device = resolve_engine(&device, &graph, full, &sizes)?;
        let plan = plans.lower(&graph, full, &sizes, &device)?;
        let loaded = Loaded::from_plan(&plan);
        let lanes = lanes::plan_lanes(&plan, recipe.kept.page(), slots);
        let mut runner = run(plan)?;
        let unified = runner.platform().integrated;
        plans.set_unified(unified);
        if unified {
            plans.set_max_steps(lowered_unified_floor());
        }
        let mut device = stored_device(runner.as_mut(), recipe, settings, place, true)?
            .with_kept_alloc(alloc_rows);
        reserve::admit_shadow(&mut device, runner.as_ref(), settings);
        let device = resolve_engine(&device, &graph, full, &sizes)?;
        let words = most(VocabWords).map(|d| d.size.max() as usize);
        let edit_cap = most(EditWords).map(|d| d.size.max() as usize / 3);
        let taps = width(&graph, full, Role::Taps);
        let vocab = width(&graph, full, Role::Logits);
        let (unembed, draft_vocab_cap) = target::unembed_meta(&graph);
        let ring_chunk = schedule::ring_chunk(&graph, &device.knobs);
        let ring_slack = tessera_lower::sliding_ring_slack_with(&graph, &device.knobs);
        let yoco_tail = tessera_lower::yoco_tail(&graph, full);
        let yoco_tap_back = tessera_lower::yoco_tap_back(&graph, full);
        let recurrent = graph.nodes.iter().any(|n| n.op.recurrent());
        let zigzag_ratio = ranks::zigzag_pool_ratio(&graph);
        let stateful = recurrent || ring_chunk > 0;
        let own_src = uncoalesced.as_ref().unwrap_or(&graph);
        let Ranked {
            split,
            owned,
            split_owned,
            owned_sync,
            used_attn,
        } = match place {
            Some(_) => stage_ranked(
                (&graph, own_src),
                full,
                (slots, context),
                &device,
                runner.as_mut(),
                schedule::buckets,
            )?,
            None => Ranked::default(),
        };
        let local_ranks = device.ranks().max(1);
        let engine = Self {
            graph,
            owned,
            split,
            split_owned,
            owned_sync,
            used_attn,
            runner,
            device,
            sums,
            plans,
            context,
            slots,
            lanes,
            min_pool_pages,
            max_pool_pages,
            words,
            edit_cap,
            full,
            sparse,
            tree,
            compact,
            unembed,
            draft_vocab_cap,
            taps,
            vocab,
            control: None,
            control_broken: false,
            local_ranks,
            profile: settings.profile.map(|every| ranks::ProfileMode::Periodic {
                every,
                done: 0,
                since: 0,
            }),
            asks: settings.asks.clone(),
            held: None,
            carry: ranks::ProfileCarry::default(),
            ranks: None,
            ple: None,
            ple_guard: None,
            controls: Vec::new(),
            slot_visual: vec![None; slots],
            kv_store: None,
            pending_copies: Vec::new(),
            pending_state_ops: Some(Vec::new()),
            stateful,
            recurrent,
            zigzag_ratio,
            ring_chunk,
            prefill_chunk: None,
            ring_slack,
            yoco_tail,
            yoco_tap_back,
            verified: None,
            head_pref: HashMap::new(),
            kept_plan: None,
            profiled: None,
            loaded,
            pool_gen: 0,
            bounded: bounded_plan.map(|p| bounded::BoundedState::new(p, slots)),
            bounded_verify: None,
            pending_bounded: Vec::new(),
            pressure_steps: 0,
            pressure_full: false,
        };
        engine.check_bounded_layout()?;
        Ok(engine)
    }

    /// Records the caller's prefill chunk override for context warming.
    pub fn set_prefill_chunk(&mut self, chunk: Option<usize>) {
        self.prefill_chunk = chunk;
    }

    /// Whether slots carry state that a kept prefix cannot restore.
    pub fn stateful(&self) -> bool {
        self.stateful
    }

    /// Full-depth tail tokens required before `Wants::EARLY` is exact.
    pub fn yoco_tail(&self) -> usize {
        self.yoco_tail
    }

    /// Full-depth lead rows before `Role::Taps` after `Wants::EARLY`.
    pub fn yoco_tap_back(&self) -> usize {
        self.yoco_tap_back
    }

    /// Whether causal block-zigzag row reordering is allowed.
    pub(crate) fn can_zigzag(&self) -> bool {
        let attn = self.used_attn || ranks::has_owned_causal(&self.owned);
        (!self.stateful && self.used_attn) || (self.zigzag_ratio > 1 && attn)
    }

    /// Runs resident steps through `grid` from now on.
    pub fn persist(&mut self, grid: Box<dyn Grid>) -> Result<(), Error> {
        Ok(self.runner.persist(grid)?)
    }

    /// Uploads the graph's weights, in its order.
    pub fn load(&mut self, weights: &[Weight]) -> Result<(), Error> {
        for (at, w) in weights.iter().enumerate() {
            self.load_weight(at as u32, w)?;
        }
        trim_heap();
        Ok(())
    }

    /// Uploads weight `at` of the graph.
    pub fn load_weight(&mut self, at: u32, w: &Weight) -> Result<(), Error> {
        self.cancel_pending_stage();
        Ok(self.runner.load_weight(at, w)?)
    }

    /// Marks weights loaded so sizing clears the load copy.
    pub fn mark_weights_loaded(&mut self) {
        self.runner.mark_weights_loaded();
    }

    /// The backend and hardware under the runner.
    pub fn device(&self) -> String {
        self.runner.device()
    }

    /// Bytes reserved from the runner budget for a co-resident drafter.
    #[cfg(test)]
    pub(crate) fn memory_reserve(&self) -> u64 {
        self.runner.base().reserve
    }

    /// Remaining memory budget in bytes, if bounded.
    #[cfg(test)]
    pub(crate) fn memory_budget(&self) -> Option<u64> {
        self.runner.base().avail_budget()
    }

    /// The resolved activation storage form name.
    pub fn activations(&self) -> &'static str {
        self.device.pins.activations.name()
    }

    /// The resolved KV cache storage form name.
    pub fn kept(&self) -> &'static str {
        self.device.pins.kept.name()
    }

    /// Whether `full` logits are exact F32.
    pub(crate) fn f32_logits(&self) -> bool {
        let p = &self.device.pins;
        let f32 = |f: &'static dyn form::Load| f.name() == form::F32_FORM.name();
        f32(p.site_form(Site::Logits).unwrap_or(p.outputs))
            && p.spots
                .iter()
                .all(|s| s.sites.get(&Site::Logits).is_none_or(|&f| f32(f)))
            && self.graph.entries[self.full]
                .outputs
                .iter()
                .filter(|o| o.role == Role::Logits)
                .all(|o| self.graph.node(o.node).ty.dtype == DType::F32)
    }

    /// Whether `full` emits non-F32 logits.
    pub(crate) fn narrow_logits(&self) -> bool {
        self.vocab.is_some() && !self.f32_logits()
    }

    /// How often the plan in place launches each kernel.
    pub fn kernels(&self) -> BTreeMap<&'static str, usize> {
        let mut by = BTreeMap::new();
        for step in &self.runner.plan().steps {
            *by.entry(step.kernel.name()).or_default() += step.launches().len();
        }
        by
    }

    /// Mask words per pick, if the graph takes masks.
    pub fn words(&self) -> Option<usize> {
        self.words
    }

    /// Every slot's recurrent state, one kept buffer after another.
    pub fn recurrent_state(&self) -> Result<Vec<f32>, Error> {
        let plan = self.runner.plan();
        let mut all = Vec::new();
        for ((_, slot), info) in plan.kept.iter().zip(&plan.kept_info) {
            if info.context == 1 {
                let raw = self.runner.read(*slot)?;
                all.extend_from_slice(raw.floats().map_err(tessera_run::Error::from)?);
            }
        }
        Ok(all)
    }

    /// Maximum sequence length in tokens.
    pub fn context(&self) -> usize {
        self.context
    }

    /// Reads `len` floats from `slot` on the active runner.
    pub(crate) fn read_floats(&mut self, slot: Slot, len: usize) -> Result<Vec<f32>, Error> {
        let raw = self.runner.read(slot)?;
        let floats = raw.floats().map_err(tessera_run::Error::from)?;
        floats.get(..len).map(<[f32]>::to_vec).ok_or(Error::Scores)
    }

    /// One launch of `rows`: likeliest tokens and tapped states.
    pub fn step_taps(&mut self, rows: &[Row]) -> Result<(Vec<u32>, Vec<f32>), Error> {
        let width = self.taps.ok_or(Error::Taps)?;
        let all: Vec<u32> = (0..rows.len() as u32).collect();
        let wants = Wants::roles(&self.graph, self.full, &[Role::Tokens, Role::Taps]);
        let mut taps = Vec::new();
        let ids = self.bounded_picks(rows, &all, 0, |e, c, l, idx| {
            let outputs = e.run(c, l, Head::Full(None), wants)?;
            let mut ids = e.runner.ids(outputs[0])?;
            ids.truncate(c.len());
            let chunk = e.read_floats(outputs[1], c.len() * width)?;
            e.report();
            match idx {
                None => taps = chunk,
                Some(_) => taps.extend_from_slice(&chunk),
            }
            Ok(ids)
        })?;
        Ok((ids, taps))
    }

    /// A tapped launch that leaves recurrent state for `commit`.
    pub fn verify(&mut self, rows: &[Row]) -> Result<(Vec<u32>, Vec<f32>), Error> {
        let width = self.taps.ok_or(Error::Taps)?;
        let all: Vec<u32> = (0..rows.len() as u32).collect();
        let (ids, taps) = self.launch_local(rows, &all, Head::Full(None), true, true)?;
        let taps = taps.expect("taps were asked for");
        Ok((ids, taps.into_host(self.runner.as_ref(), width)?))
    }

    /// Steps in the plan for `rows`, `picks` and `wants`.
    pub(crate) fn steps(
        &mut self,
        rows: &[Row],
        picks: &[u32],
        wants: Wants,
    ) -> Result<usize, Error> {
        Ok(self.planned(rows, picks, wants)?.1.steps.len())
    }

    /// Launch sizes for `rows` and `picks`, with any frame dim.
    pub(crate) fn sized(&self, rows: &[Row], picks: &[u32]) -> (Vec<(DimName, u64)>, [usize; 2]) {
        let (mut sizes, counts) =
            launch_of(rows, picks, self.slots, self.context, self.row_bucket_ctx());
        bounded::add_frame_dim(&self.graph, &mut sizes);
        (sizes, counts)
    }

    /// Fast-path diagnostic report for a `rows`-row decode launch.
    pub fn lowering_report(&mut self, rows: usize) -> Result<tessera_lower::Report, Error> {
        self.explained(Launch::Decode(rows))
    }

    /// The report for one prompt's prefill step of `rows`.
    pub fn prefill_report(&mut self, rows: usize) -> Result<tessera_lower::Report, Error> {
        self.explained(Launch::Prefill(rows))
    }

    fn explained(&mut self, launch: Launch) -> Result<tessera_lower::Report, Error> {
        let view = tessera_engine_forward::probe::Lowering {
            graphs: (&self.graph, &self.owned, &self.split, &self.split_owned),
            full: self.full,
            taps: self.taps.is_some(),
            slots: self.slots,
            context: self.context,
            device: &self.device,
        };
        Ok(view.explain(&mut self.plans, launch)?.report)
    }

    /// Validates a single-rank prompt launch against the runner budget.
    pub(crate) fn check_prompt_budget(
        &mut self,
        prompt_len: usize,
        rows: usize,
        full: bool,
    ) -> Result<(), Error> {
        if self.runner.base().budget().is_none()
            || self.rank().is_some()
            || self.bounded_plan().is_some()
            || prompt_len == 0
            || rows == 0
        {
            return Ok(());
        }
        let rows = rows.min(prompt_len);
        let start = prompt_len - rows;
        let sample: Vec<Row> = (0..rows)
            .map(|i| Row {
                slot: 0,
                token: 0,
                position: (start + i) as u32,
            })
            .collect();
        let picks = if full {
            vec![(rows - 1) as u32]
        } else {
            vec![]
        };
        let wants = if full {
            self.wants_full()
        } else {
            self.fill_wants()
        };
        let (_, plan, runner) = self.planned(&sample, &picks, wants)?;
        runner.validate_plan(plan).map_err(Error::Run)
    }

    /// The graph, plan and runner for `rows`, `picks` and `wants`.
    pub(crate) fn planned(
        &mut self,
        rows: &[Row],
        picks: &[u32],
        wants: Wants,
    ) -> Result<(&Graph, &Plan, &mut dyn Run), Error> {
        let (mut sizes, [filled, _]) = self.sized(rows, picks);
        let upto = &[Context, Segments];
        let graph = ranks::pick_graph(
            (&self.graph, &self.owned, &self.split, &self.split_owned),
            &self.device,
            true,
            filled,
            &mut sizes,
        );
        let (plan, _) = self
            .plans
            .wanting(graph, self.full, wants, &sizes, upto, &self.device)?;
        Ok((graph, plan, self.runner.as_mut()))
    }

    /// Whether the device head takes `n` edits in one pick.
    pub fn edits_fit(&self, n: usize) -> bool {
        self.words.is_some() && self.edit_cap.is_some_and(|cap| n <= cap)
    }

    /// A full head with each pick's mask and edits.
    pub(crate) fn edited(&self, allowed: &[&Allowed], edits: &[&[Edit]]) -> Result<Head, Error> {
        let most = edits.iter().map(|e| e.len()).max().unwrap_or(0);
        if allowed.len() != edits.len() || !self.edits_fit(most) {
            return Err(Error::Mask);
        }
        let words = self.words.ok_or(Error::Mask)?;
        let bits = allowed.iter().flat_map(|a| a.bits(words)).collect();
        let k = most
            .max(1)
            .next_power_of_two()
            .min(self.edit_cap.unwrap_or(1));
        let mut packed = Vec::with_capacity(edits.len() * 3 * k);
        for e in edits {
            guide::pack(e, k, &mut packed);
        }
        Ok(Head::Edited(bits, packed, k))
    }

    /// The entry `head` launches.
    pub(crate) fn entry(&self, head: &Head) -> Result<usize, Error> {
        match head {
            Head::Full(_) | Head::Edited(..) => Ok(self.full),
            Head::Sparse(..) => self.sparse.ok_or(Error::Scores),
        }
    }

    /// One launch of `rows`, the likeliest ids after `picks`.
    pub(crate) fn launch(
        &mut self,
        rows: &[Row],
        picks: &[u32],
        head: Head,
    ) -> Result<Vec<u32>, Error> {
        let wants = Wants::role(&self.graph, self.entry(&head)?, Role::Tokens);
        let outputs = self.run(rows, picks, head, wants)?;
        let ran = Instant::now();
        let mut ids = self.runner.ids(outputs[0])?;
        ids.truncate(picks.len());
        self.runner.note("engine: ids", ran.elapsed().as_secs_f64());
        self.report();
        Ok(ids)
    }

    pub(crate) fn check_rows(&self, rows: &[Row]) -> Result<(), Error> {
        if rows.is_empty() {
            return Err(Error::Rows);
        }
        if rows
            .iter()
            .any(|r| r.slot as usize >= self.slots || r.position as usize >= self.context)
        {
            return Err(Error::RowPlace);
        }
        Ok(())
    }

    /// One launch of `rows`. Returns the `wants` output slots.
    pub(crate) fn run(
        &mut self,
        rows: &[Row],
        picks: &[u32],
        head: Head,
        wants: Wants,
    ) -> Result<Vec<Slot>, Error> {
        self.check_launch(rows, picks, &head)?;
        self.announce(rows, picks, &head, wants)?;
        self.run_local(rows, picks, head, wants, false)
    }

    fn agree_or_clear<T>(&mut self, res: Result<T, Error>) -> Result<T, Error> {
        self.agree_prep(res)
            .inspect_err(|_| self.invalidate_bias_upload())
    }

    fn feed_sliced(
        &mut self,
        s: &mut pick::SlicedFeeds,
        (rows, filled, prev, own): (&[Row], usize, u64, Option<(usize, usize)>),
    ) -> Result<(std::time::Duration, Instant), Error> {
        let inv = s.order.as_ref().map(|(_, i)| i.as_slice());
        let a = (
            &s.ple_feeds[..],
            &s.bias_feeds[..],
            &s.vis_zero_feeds[..],
            prev,
        );
        let dt = self.feed_with_ple(a, (rows, filled, own, inv), &mut s.feeds)?;
        Ok((dt, Instant::now()))
    }

    /// Runs `rows` locally, slicing forward steps when `slices > 1`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_sliced(
        &mut self,
        rows: &[Row],
        picks: &[u32],
        head: Head,
        wants: Wants,
        (peek, discard_outputs): (bool, bool),
        slices: usize,
        on_taps: Option<(usize, tessera_engine_hooks::TapCb<'_>)>,
    ) -> Result<tessera_run::SliceOut, Error> {
        debug_assert!(!discard_outputs || on_taps.is_none());
        let discard = discard_outputs && on_taps.is_none();
        self.require_synced()?;
        let (solo, due) = self.pre_sync_flags();
        if solo || due {
            let checked = self.check_launch(rows, picks, &head);
            self.agree_prep(checked)?;
            self.pending_copies.clear();
            if solo {
                self.grow_solo_pool(rows)?;
            }
            if due {
                self.trim_pressure()?;
            }
        }
        // A stateful verify leaves its state for `commit`.
        let (peek, start, prev) = (self.stateful && peek, Instant::now(), self.runner.plan().id);
        let (v, mut replanned) = (&[Context, Segments], false);
        let prep = (|| -> Result<_, Error> {
            if !(solo || due) {
                self.check_launch(rows, picks, &head)?;
            }
            let (mut s, filled) =
                self.build_sliced_feeds(rows, picks, head, wants, (peek, discard))?;
            let variants = (&self.graph, &self.owned, &self.split, &self.split_owned);
            let g = ranks::resolve_variant(variants, s.graph, s.rep_router);
            let own = ple::owned_slice(&self.device, g, s.entry, &s.ple_feeds, filled);
            if !s.ple_feeds.is_empty()
                && let Some(ple) = self.ple.as_mut().filter(|p| !p.is_busy())
            {
                let k = self
                    .plans
                    .plan_key(g, s.entry, wants, &s.sizes, v, &self.device);
                if self.plans.peek_plan(&k).is_none() {
                    ple.warm_rows_inv(rows, own, s.order.as_ref().map(|(_, i)| i.as_slice()));
                }
            }
            let hits0 = self.plans.hits;
            let (plan, bound) =
                self.plans
                    .wanting_shared(g, s.entry, wants, &s.sizes, v, &self.device)?;
            if self.plans.hits == hits0 {
                self.runner.note_cold_event();
            }
            let (lowered, tables) = (Instant::now(), (plan.table, plan.index_table));
            let outputs: Vec<_> = plan.outputs.iter().map(|o| o.slot).collect();
            replanned = true;
            self.runner.replan_shared(plan)?;
            let planned = Instant::now();
            if let Some((idx, _)) = &on_taps {
                let slot = *outputs.get(*idx).ok_or(Error::Rows)?;
                let w = self.taps.ok_or(Error::Taps)?;
                if !target::tap_fits(slot, rows.len(), w)?.1 && slot.form.name() == "f32" {
                    return Err(Error::Rows);
                }
            }
            self.upload_tables(tables)?;
            self.runner.bind_all(&bound);
            let fed = self
                .ple
                .is_none()
                .then(|| self.feed_sliced(&mut s, (rows, filled, prev, None)))
                .transpose()?;
            Ok((s, filled, own, bound, (lowered, planned), outputs, fed))
        })();
        if prep.is_err() && !replanned {
            let _ = self.runner.abort_replan();
        }
        let (mut s, filled, own, bound, (lowered, planned), outputs, fed) =
            self.agree_or_clear(prep)?;
        self.pending_copies.clear();
        if !due {
            self.pressure_steps = self.pressure_steps.wrapping_add(1);
        }
        let (ple_dt, fed) = match fed {
            Some(v) => v,
            None => {
                let r = self.feed_sliced(&mut s, (rows, filled, prev, own));
                self.agree_or_clear(r)?
            }
        };
        self.verified = s.verified.take();
        self.start_ple_hint(s.entry, &s.ple_feeds, wants, (peek, discard));
        use tessera_run::{SliceOut, slice};
        let ran = match on_taps {
            Some((idx, cb)) => slice::run_with_taps(&mut *self.runner, Some(outputs[idx]), cb)
                .map(|()| SliceOut::Done(outputs)),
            None => {
                slice::start_slice(&mut *self.runner, bound, outputs, slices).map_err(Error::from)
            }
        };
        let out = self.agree_or_clear(ran)?;
        let ran = Instant::now();
        for (name, dt) in [
            ("engine: plan", planned - start),
            ("plan: lower", lowered - start),
            ("engine: feed", (fed - planned).saturating_sub(ple_dt)),
            ("engine: steps", ran - fed),
            ("engine: launch", ran - start),
        ] {
            self.runner.note(name, dt.as_secs_f64());
        }
        Ok(out)
    }

    /// Rejects control exchanges after an earlier failed visual round.
    pub(crate) fn check_control(&self) -> Result<(), Error> {
        (!self.control_broken).then_some(()).ok_or(Error::Wire)
    }
}
