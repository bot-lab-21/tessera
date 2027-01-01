//! Helpers for tests that open engines on small graphs.

use crate::comm::{Sockets, Transport};
use crate::{
    Batch, Engine, Event, Fair, Place, PleConfig, Recipe, Request, Row, Steps, VisualPrompt,
    VisualSpan,
};
use std::time::Duration;
use tessera_graph::{Graph, Parts};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::{Cluster, Knobs, Pick, Settings, Weight};
use tessera_models::decoder::{Config, stepper};
use tessera_models::shared::Swiglu;
use tessera_testkit::{Noise, tcp_pair, tcp_timeouts, weights};
use tessera_trace::Norm;

pub fn row(slot: u32, token: u32, position: u32) -> Row {
    Row {
        slot,
        token,
        position,
    }
}

pub fn push_rows(out: &mut Vec<Row>, slot: u32, seq: &[u32], range: std::ops::Range<usize>) {
    for (t, &token) in seq[range.clone()].iter().enumerate() {
        out.push(row(slot, token, (range.start + t) as u32));
    }
}

pub fn check_chunked(engine: &mut Engine, [seq0, seq1]: [&[u32]; 2], logits: &[f32], vocab: usize) {
    let ctx = seq0.len();
    let want = argmax_rows(logits, vocab);
    let mut chunk1 = Vec::new();
    push_rows(&mut chunk1, 0, seq0, 0..5);
    push_rows(&mut chunk1, 1, seq1, 0..3);
    let want1 = [&want[..5], &want[ctx..ctx + 3]].concat();
    assert_eq!(engine.step(&chunk1).unwrap(), want1, "chunk1");
    let mut chunk2 = Vec::new();
    push_rows(&mut chunk2, 0, seq0, 5..9);
    push_rows(&mut chunk2, 1, seq1, 3..ctx);
    let want2 = [&want[5..9], &want[ctx + 3..]].concat();
    assert_eq!(engine.step(&chunk2).unwrap(), want2, "chunk2");
    for (t, &token) in seq0.iter().enumerate().skip(9) {
        let got = engine.step(&[row(0, token, t as u32)]).unwrap();
        assert_eq!(got[0], want[t], "slot 0 decode pos {t}");
    }
    let mut reset_rows = Vec::new();
    push_rows(&mut reset_rows, 0, seq0, 0..ctx);
    let got_reset = engine.last(&reset_rows).unwrap();
    assert_eq!(got_reset[0], want[ctx - 1], "slot 0 reset parity");
}

pub fn step_feeds(rows: &[Row]) -> Vec<Tensor> {
    let col = |of: fn(&Row) -> u32| Tensor::u32(vec![rows.len()], rows.iter().map(of).collect());
    vec![col(|r| r.token), col(|r| r.position), col(|r| r.slot)]
}

pub fn host_settings() -> Settings {
    Settings {
        backend: Pick::Host,
        ..Settings::default()
    }
}

pub fn cpu_settings() -> Settings {
    Settings {
        backend: Pick::Cpu,
        ..Settings::default()
    }
}

pub fn req(tokens: &[u32], max_tokens: usize) -> Request {
    Request {
        tokens: tokens.to_vec(),
        max_tokens,
        ..Request::default()
    }
}

pub fn collect_ids(events: &[Event]) -> Vec<u32> {
    let mut out = Vec::new();
    for e in events {
        if let Event::Token(id) = e {
            out.push(*id);
        }
    }
    out
}

pub fn gen_events(engine: &mut Engine, request: Request) -> Vec<Event> {
    let mut out = Vec::new();
    engine.generate(request, &mut |e| out.push(e)).unwrap();
    out
}

pub fn gen_ids(engine: &mut Engine, request: Request) -> Vec<u32> {
    collect_ids(&gen_events(engine, request))
}

pub fn float_weights(g: &Graph, seed: u64) -> Vec<Weight> {
    weights(g, &mut Noise(seed))
        .into_iter()
        .map(Weight::Floats)
        .collect()
}

pub fn zero_last(w: &mut [Tensor]) {
    let last = w.last_mut().unwrap();
    *last = Tensor::f32(last.shape.clone(), vec![0.0; last.len()]);
}

pub fn open_engine(g: &Graph, w: &[Tensor], ctx: usize, recipe: &Recipe, s: &Settings) -> Engine {
    let mut engine = Engine::open(g.clone(), ctx, recipe, s).unwrap();
    let stored: Vec<Weight> = w.iter().cloned().map(Weight::Floats).collect();
    engine.load(&stored).unwrap();
    engine
}

pub fn open_target(g: &Graph, w: &[Tensor], ctx: usize, s: &Settings) -> Engine {
    open_engine(g, w, ctx, &Recipe::default(), s)
}

pub fn two_place(moe_tp: bool) -> Place {
    Place::new(Cluster::two("a", "b"), Parts::even(2)).with_moe_tp(moe_tp)
}

pub fn loopback_links() -> [[Sockets; 2]; 2] {
    let wait = Duration::from_secs(20);
    std::array::from_fn(|_| {
        let (a, b) = tcp_pair().unwrap();
        tcp_timeouts(&a, wait).unwrap();
        tcp_timeouts(&b, wait).unwrap();
        [
            Sockets::over(0, vec![None, Some(a)]).unwrap(),
            Sockets::over(1, vec![Some(b), None]).unwrap(),
        ]
    })
}

/// A lead rank and the thread of its follower.
pub struct Ranked {
    pub lead: Engine,
    peer: std::thread::JoinHandle<()>,
}

impl Ranked {
    /// Dismisses the follower and returns the lead.
    pub fn dismiss(mut self) -> Engine {
        self.lead.dismiss().unwrap();
        self.peer.join().unwrap();
        self.lead
    }
}

/// Two ranks that `open` makes from `arg` over loopback links.
pub fn lead_follow<A: Clone + Send + 'static>(
    arg: A,
    open: fn(A, Option<[Sockets; 2]>) -> Engine,
) -> Ranked {
    let ([[s0, s1], [c0, c1]], theirs) = (loopback_links(), arg.clone());
    let peer = std::thread::spawn(move || open(theirs, Some([s1, c1])).follow().unwrap());
    let lead = open(arg, Some([s0, c0]));
    Ranked { lead, peer }
}

/// The relative L2 error of `got` against `want`.
pub fn rel_err(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    let sq = |f: &dyn Fn(usize) -> f32| (0..want.len()).map(|i| f(i).powi(2)).sum::<f32>();
    (sq(&|i| got[i] - want[i]) / sq(&|i| want[i])).sqrt()
}

/// A float-weight engine, a rank over `links` if any.
pub fn open_on(
    g: Graph,
    links: Option<[Sockets; 2]>,
    (ctx, recipe, settings): (usize, &Recipe, &Settings),
    (seed, moe_tp): (u64, bool),
) -> Engine {
    let stored = float_weights(&g, seed);
    let mut eng = match links {
        Some([sums, ctrl]) => Engine::open_ranked(
            g,
            ctx,
            (recipe, settings),
            two_place(moe_tp),
            sums,
            Box::new(ctrl) as Box<dyn Transport>,
        ),
        None => Engine::open(g, ctx, recipe, settings),
    }
    .unwrap();
    eng.load(&stored).unwrap();
    eng
}

pub fn open_ready(
    g: Graph,
    [sums, ctrl]: [Sockets; 2],
    (ctx, recipe, settings): (usize, &Recipe, &Settings),
    (seed, moe_tp): (u64, bool),
) -> Engine {
    let stored = float_weights(&g, seed);
    let mut eng = Engine::open_ranked(
        g,
        ctx,
        (recipe, settings),
        two_place(moe_tp),
        sums,
        Box::new(ctrl),
    )
    .unwrap();
    eng.ready().unwrap();
    eng.load(&stored).unwrap();
    eng
}

pub fn open_ranked_target<C: Transport + 'static>(
    g: Graph,
    ctx: usize,
    settings: &Settings,
    place: Place,
    (sums, control): (Box<dyn Transport>, C),
    w: &[Weight],
) -> Engine {
    let mut engine = Engine::open_ranked(
        g,
        ctx,
        (&Recipe::default(), settings),
        place,
        sums,
        Box::new(control),
    )
    .unwrap();
    engine.load(w).unwrap();
    engine
}

/// Builds a toy decoder stepper graph and deterministic float weights.
pub fn toy_decoder(seqs: u64, ctx: u64, seed: u64) -> (Graph, Vec<Tensor>) {
    let graph = tessera_models::decoder::stepper::<
        tessera_trace::Norm,
        tessera_models::shared::Swiglu,
    >(&tessera_models::decoder::Config::toy(seqs, ctx));
    let w = weights(&graph, &mut Noise(seed));
    (graph, w)
}

/// A toy decoder engine. `scored` gives logits for every row.
pub fn open_toy(slots: u64, ctx: usize, scored: bool, recipe: &Recipe) -> Engine {
    let mut cfg = Config::toy(slots, ctx as u64);
    if scored {
        cfg.stack.steps = Steps::Scored;
    }
    let g = stepper::<Norm, Swiglu>(&cfg);
    let w = weights(&g, &mut Noise(19));
    open_engine(&g, &w, ctx, recipe, &Settings::default())
}

/// Knobs parsed from `flags`.
pub fn knobbed(flags: &[&str]) -> Knobs {
    let mut k = Knobs::default();
    flags.iter().for_each(|f| k.parse(f).unwrap());
    k
}

/// A default recipe with `flags` as its shape knobs.
pub(crate) fn knob_recipe(flags: &[&str]) -> Recipe {
    Recipe {
        shape: knobbed(flags),
        ..Recipe::default()
    }
}

/// A scored toy engine of 64 rows with `flags`.
pub fn toy_knobs(slots: u64, flags: &[&str]) -> Engine {
    open_toy(slots, 64, true, &knob_recipe(flags))
}

/// The graph stays plain. The engine's takes `steps`.
pub fn open_sized(
    seed: u64,
    [slots, ctx]: [u64; 2],
    steps: Steps,
    recipe: Recipe,
    settings: &Settings,
) -> (Graph, Vec<Tensor>, Engine) {
    let mut c = Config::toy(slots, ctx);
    let g = stepper::<Norm, Swiglu>(&c);
    let weights = weights(&g, &mut Noise(seed));
    c.stack.steps = steps;
    let e = open_engine(
        &stepper::<Norm, Swiglu>(&c),
        &weights,
        ctx as usize,
        &recipe,
        settings,
    );
    (g, weights, e)
}

/// A toy engine with `slots` lanes, its graph and weights.
pub fn open_seeded(seed: u64, slots: u64, settings: &Settings) -> (Graph, Vec<Tensor>, Engine) {
    open_sized(seed, [slots, 16], Steps::Plain, Recipe::default(), settings)
}

/// The interpreter's likeliest id per row of one launch.
pub fn interp_step(g: &Graph, weights: &[Tensor], store: &mut Store, rows: &[Row]) -> Vec<u32> {
    let got = run_kept(g, weights, store, 0, &step_feeds(rows)).unwrap();
    got[0]
        .indices()
        .unwrap()
        .iter()
        .map(|&i| i as u32)
        .collect()
}

/// Greedy decoding through the interpreter in slot 0.
pub fn interp_greedy(g: &Graph, weights: &[Tensor], prompt: &[u32], n: usize) -> Vec<u32> {
    let (mut store, mut out, mut next) = (Store::default(), Vec::new(), prompt.to_vec());
    for _ in 0..n {
        let past = out.len() + prompt.len() - next.len();
        let rows: Vec<Row> = next
            .iter()
            .enumerate()
            .map(|(i, &t)| row(0, t, (past + i) as u32))
            .collect();
        next = vec![*interp_step(g, weights, &mut store, &rows).last().unwrap()];
        out.push(next[0]);
    }
    out
}

/// Sets the pool to `min..=max` pages and resizes to `min`.
pub fn set_pool_pages(engine: &mut Engine, min: usize, max: usize) -> usize {
    (engine.min_pool_pages, engine.max_pool_pages) = (min, max);
    engine.resize_kv_pool(min).unwrap()
}

/// Returns `(cached plans, cache hits)` for `engine`.
pub fn plan_cache_stats(engine: &Engine) -> (usize, usize) {
    (engine.plans.len(), engine.plans.hits)
}

/// Marks `engine`'s slots as holding state a prefix cannot restore.
pub fn set_stateful(engine: &mut Engine, on: bool) {
    engine.stateful = on;
}

/// Sets the most rows one launch feeds a KV ring.
pub fn set_ring_chunk(engine: &mut Engine, rows: usize) {
    engine.ring_chunk = rows;
}

/// Replaces the device knobs only, as a recipe shape would.
pub fn set_device_knobs(engine: &mut Engine, knobs: Knobs) {
    engine.device.knobs = knobs;
}

/// Runs one request with prefix reuse.
pub fn run_reuse(
    engine: &mut Engine,
    prompt: &[u32],
    max_tokens: usize,
) -> (Vec<u32>, Option<usize>) {
    let mut batch = Batch::new(engine, Box::new(Fair));
    batch.reuse();
    let events = batch_events(&mut batch, prompt, max_tokens);
    (collect_ids(&events), kept_k(&events))
}

/// Submits `request` to `batch` and collects all events.
pub fn answer(batch: &mut Batch, request: Request) -> Vec<Event> {
    let (tx, rx) = std::sync::mpsc::channel();
    batch.submit(request, Box::new(move |e| tx.send(e).is_ok()));
    while batch.step().unwrap() {}
    rx.try_iter().collect()
}

/// Submits `tokens` to `batch` and collects all events.
pub fn batch_events(batch: &mut Batch, tokens: &[u32], max_tokens: usize) -> Vec<Event> {
    answer(batch, req(tokens, max_tokens))
}

/// Kept rows, ids and logprobs of one answer.
pub fn ask_scored(b: &mut Batch, toks: &[u32], n: usize) -> (Option<usize>, Vec<u32>, Vec<f32>) {
    let logprobs = Some(0);
    let ev = answer(
        b,
        Request {
            logprobs,
            ..req(toks, n)
        },
    );
    let lp = ev.iter().filter_map(|e| match e {
        Event::Logprob(l) => Some(l.logprob),
        _ => None,
    });
    (kept_k(&ev), collect_ids(&ev), lp.collect())
}

/// A one-span image at `pos` over a `[h, w]` grid.
pub fn image(pos: u32, [grid_h, grid_w]: [u32; 2], embeddings: Vec<f32>) -> VisualPrompt {
    let len = grid_h * grid_w;
    VisualPrompt {
        hidden: embeddings.len() / len as usize,
        embeddings,
        spans: vec![VisualSpan {
            pos,
            len,
            embed_off: 0,
            grid_h,
            grid_w,
            row_stride: grid_w,
        }],
    }
}

/// First kept prefix count reported in `events`.
pub fn kept_k(events: &[Event]) -> Option<usize> {
    events.iter().find_map(|e| match *e {
        Event::Kept(k) => Some(k),
        _ => None,
    })
}

/// Greedy argmax id per row of `[rows, vocab]` logits.
pub fn argmax_rows(logits: &[f32], vocab: usize) -> Vec<u32> {
    logits
        .chunks_exact(vocab)
        .map(|row| tessera_testkit::argmax(row) as u32)
        .collect()
}

pub use tessera_engine_hooks::ple::engram_tables;

/// A small single-table PLE file and its config.
pub fn ple_table() -> (std::path::PathBuf, PleConfig) {
    let dir = tessera_testkit::scratch(&format!("{}-ple-test", std::process::id()));
    tessera_engine_hooks::ple::ple_table_in(&dir)
}

/// Control tag for host-tier KV page moves.
pub const KV_MOVES_TAG: u32 = crate::ranks::KV_MOVES;

/// Replaces `engine`'s runner using `wrap`.
pub fn wrap_runner(
    engine: &mut Engine,
    wrap: impl FnOnce(Box<dyn tessera_run::Run>) -> Box<dyn tessera_run::Run>,
) {
    let stub = tessera_run::open(engine.runner.plan().clone(), &host_settings()).unwrap();
    let inner = std::mem::replace(&mut engine.runner, stub);
    engine.runner = wrap(inner);
}

/// Grows paged slots on `engine` using the batch broadcast path.
pub fn grow_kept(
    engine: &mut Engine,
    kept: &mut crate::kept::Kept,
    rows: &[Row],
) -> Result<(), crate::Error> {
    engine.grow_kept(kept, rows)
}

pub use tessera_engine_hooks::rank_wire::{decode_kv_moves, encode_kv_moves};

/// Whether `engine` has no queued COW page copies.
pub fn copies_empty(engine: &Engine) -> bool {
    engine.pending_copies.is_empty()
}

/// Merge-mode bounded KV with 64-row bands.
pub fn small_band() -> crate::BoundedKvConfig {
    crate::BoundedKvConfig {
        merged: 64,
        window: 64,
        slack: 64,
        ..crate::BoundedKvConfig::default()
    }
}

/// Lowers `engine`'s memory budget after open for OOM tests.
pub fn set_budget(engine: &mut Engine, bytes: u64) {
    engine.runner.base_mut().budget = Some(bytes);
}

/// Opens a bounded-KV engine with a custom runner factory.
pub fn open_bounded_with(
    mut graph: Graph,
    context: usize,
    recipe: &Recipe,
    settings: &Settings,
    bounded: crate::BoundedKvConfig,
    run: impl FnOnce(tessera_lower::Plan) -> Result<Box<dyn tessera_run::Run>, crate::Error>,
) -> Result<Engine, crate::Error> {
    let plan = crate::bounded::rewrite(&mut graph, Some(&bounded))?;
    Engine::placed_with(graph, context, recipe, settings, None, plan, run)
}

/// Forwards `Hooks::copy_from` for parity tests.
pub fn copy_from_hook(
    engine: &mut Engine,
    dst: tessera_lower::Slot,
    offset: usize,
    src: u64,
    bytes: usize,
) -> Result<(), crate::Error> {
    crate::Hooks::copy_from(engine, dst, offset, src, bytes)
}

pub use tessera_mem::{Backing, Buffer, Error as MemError, View};

pub fn with_ready_ranks(
    graph: fn() -> Graph,
    recipe: &Recipe,
    settings: &Settings,
    (ctx, seed, moe_tp): (usize, u64, bool),
    body: impl FnOnce(&mut Engine, &mut Engine),
) -> Engine {
    let ([[s0, s1], [c0, c1]], r1, cfg1) = (loopback_links(), recipe.clone(), settings.clone());
    let peer = std::thread::spawn(move || {
        open_ready(graph(), [s1, c1], (ctx, &r1, &cfg1), (seed, moe_tp))
            .follow()
            .unwrap();
    });
    let mut lead = open_ready(graph(), [s0, c0], (ctx, recipe, settings), (seed, moe_tp));
    let mut alone = open_on(graph(), None, (ctx, recipe, settings), (seed, false));
    body(&mut lead, &mut alone);
    lead.dismiss().unwrap();
    peer.join().unwrap();
    lead
}

/// Three-layer Ling drafter sharing a tapped target.
pub fn ling_draft(
    c: &crate::bailing::Config,
    mask: u32,
    rank: u64,
    window: u64,
) -> crate::ds41::dspark::ling::Config {
    let mut base = c.base.clone();
    base.stack.layers = 3;
    base.dense_layers = 0;
    (base.experts, base.top_k, base.groups, base.keep_groups) = (128, 4, 1, 1);
    crate::ds41::dspark::ling::Config {
        mask,
        taps: base.stack.taps.clone(),
        base,
        block: 5,
        wide: None,
        window,
        rank,
        shortlist: None,
        shift: false,
    }
}
