//! Loads each model on a thread and serves HTTP.

pub(crate) use crate::auth::check_auth;
use crate::task::SamplingSource;
use crate::task::{self, Load};
use std::any::Any;
use std::collections::{BTreeMap, HashSet};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Arc, OnceLock};
use std::time::Duration;
use tessera_bundle::{OverlayConfig, Overrides};
use tessera_engine::hf::LAYERS;
use tessera_engine::note;
use tessera_engine::progress::{Open, Progress, Unit};
use tessera_engine::turns::{Rules, Turns};
use tessera_engine::wasm::Module;
use tessera_engine::{Memory, Recipe};
use tessera_loopguard::Spec as LoopGuard;
use tessera_routes::{Fault, Models, Slot};
use tessera_tasks::api::Info;

pub(crate) const SERVER_FLAGS: &[&str] = &[
    "[--host <addr>]",
    "[--port <n>]",
    "[--port-file <path>]",
    "[--max-connections <n>]",
    "[--max-body <size>]",
    "[--api-key <key>]",
    "[--api-key-file <path>]",
    "[--cors-origin <origin>]",
    "[--reject-unknown-fields]",
    "[--served-model-name <name>]",
    "[--priority <n>]",
    "[--swap-quantum <x>]",
    "[--also <model and its flags>]...",
];

/// Flags for the whole server, read before the first `--also`.
pub const SERVER_WIDE: [&str; 9] = [
    "--host",
    "--port",
    "--port-file",
    "--max-connections",
    "--max-body",
    "--api-key",
    "--api-key-file",
    "--cors-origin",
    "--swap-quantum",
];

pub(crate) const ENGINE_FLAGS: &[&str] = &[
    "[--max-model-len <tokens>]",
    "[--slots <n>]",
    "[--max-batch-rows <n>]",
    "[--no-warm | --warm-buckets <rows,...>]",
    "[--layers <n>]",
    "[--dtype <spot>=<dtype>]...",
    "[--shape <kernel>:<knob>=<n>[,rows=<first>..<last>][,chip=<arch>]]...",
    "[--overlay <spec>]...",
    "[--dense-overlay <dir>]",
    "[--lora <spec>]...",
    "[--require-favored]",
    "[--explain-lowering]",
    "[--require-fast-path]",
    "[--allow-weight-streaming]",
    "[--stage-weights]",
    "[--reads <cached|direct|mmap>]",
    "[--read-threads <n>]",
    "[--no-host-embed]",
    "[--attic]",
    "[--kernel-cache <dir|off>]",
];

pub(crate) const GENERATE_FLAGS: &[&str] = &[
    "[--kv-dtype <f32|bf16|fp8|int4|nvfp4>]",
    "[--act-dtype <auto|fp16|fp8|int8|fp4|moe=...,dense=...>]",
    "[--prefill-shadow <off|moe|all>]",
    "[--kv-cache-tokens <tokens>]",
    "[--clamp-kv]",
    "[--kv-store <spec>]...",
    "[--kv-keep <system|sessions|all>]",
    "[--kv-system-after <n>]",
    "[--head-dtype <form>]",
    "[--draft-head-dtype <form>]",
    "[--draft-shape <kernel>:<knob>=<n>[,rows=<first>..<last>][,chip=<arch>]]...",
    "[--loop-guard <spec>]...",
    "[--default-reasoning-effort <effort>]",
    "[--default-thinking-budget <tokens>]",
    "[--sampling-defaults <model|greedy>]",
    "[--return-tokens-as-token-ids]",
    "[--trust-chat-template]",
];

/// The flags for `Options::flag` and `Options::switch`.
pub fn flags() -> String {
    format!(
        "{} {} {} {}",
        SERVER_FLAGS.join(" "),
        ENGINE_FLAGS.join(" "),
        GENERATE_FLAGS.join(" "),
        task::usage(),
    )
}

/// Grouped help text for `serve`, organized by endpoint.
pub fn help() -> String {
    task::help()
}

pub struct Options {
    /// Wait for additional profiles before binding.
    pub defer_bind: bool,
    pub steering: OnceLock<tessera_engine::SteeringPlan>,
    pub model: PathBuf,
    pub host: String,
    pub port: u16,
    /// Gets the bound port once the server listens.
    pub port_file: Option<PathBuf>,
    /// Tokens one answer holds, prompt included.
    pub max_model_len: usize,
    /// Whether `--max-model-len` was set explicitly.
    pub max_model_len_explicit: bool,
    /// Answers in flight at once.
    pub slots: usize,
    /// Optional row cap per batched step.
    pub max_batch_rows: Option<usize>,
    /// Optional KV cache form: f32, bf16, fp8, int4 or nvfp4.
    pub kv_dtype: Option<String>,
    /// Optional quantized matmul activation dtype (global or moe=/dense=).
    pub act_dtype: Option<tessera_engine::form::ActDtypes>,
    /// Optional boot-time FP4 prefill shadow mode (`off`, `moe`, `all`).
    pub prefill_shadow: Option<tessera_engine::form::PrefillShadow>,
    /// Optional lm_head weight form override (for example int4_g32, mxfp8, q8_0).
    pub head_dtype: Option<String>,
    /// Dtype overrides by spot, after the recipe's.
    pub dtypes: Vec<tessera_engine::Dtype>,
    /// Kernel shape values, after the recipe's.
    pub shapes: tessera_engine::Knobs,
    /// Drafter kernel shape values, after `[draft.lower]`.
    pub draft_shapes: tessera_engine::Knobs,
    /// Repeatable `--overlay` / `--lora` specs, or `off`/`none`.
    pub overlays: Vec<String>,
    /// Optional shared paged KV row pool across all slots.
    pub kv_cache_tokens: Option<usize>,
    /// Lower KV pool at launch to fit available memory.
    pub clamp_kv: bool,
    /// Repeatable `--kv-store` tier specs, or `off`/`none`.
    pub kv_stores: Vec<String>,
    /// Default retention policy for tiers omitting `keep=`.
    pub kv_keep: Option<tessera_engine::kv::Keep>,
    /// Conversations before `keep=system` stores a prefix.
    pub kv_system_after: Option<u32>,
    /// Repeatable `--loop-guard` specs, or `off`/`none`.
    pub loop_guards: Vec<String>,
    /// The `--default-reasoning-effort` value.
    pub default_effort: Option<String>,
    /// The `--default-thinking-budget` value.
    pub default_thinking_budget: Option<u32>,
    /// Auto reads model defaults when available.
    pub sampling_source: SamplingSource,
    /// Whether logprob tokens default to `token_id:<N>` labels.
    pub return_tokens_as_token_ids: bool,
    pub name: Option<String>,
    /// The `--task` value, one the registry lists.
    pub(crate) task: &'static str,
    /// Values of the flags task entries own. Switches hold "".
    pub(crate) given: BTreeMap<&'static str, Vec<String>>,
    /// Unknown request fields refuse the request.
    pub strict: bool,
    /// Fail lowering unless the favored rule covers a step.
    pub require_favored: bool,
    /// Print top slow or unfused lowering sites on boot.
    pub explain_lowering: bool,
    /// Refuse to boot when lowering falls off the fast path.
    pub require_fast_path: bool,
    /// Warm plans and report lowering at load.
    pub warm: bool,
    /// Row counts to warm. Empty selects all buckets.
    pub warm_buckets: Vec<usize>,
    /// Weights may page from the host or load by stage.
    pub allow_weight_streaming: bool,
    /// Copy paged weights to VRAM ahead of their reader.
    pub stage_weights: bool,
    /// Weight file read mode: cached, direct or mmap.
    pub reads: Option<tessera_engine::Reads>,
    /// Reader threads per weight file, overriding mount defaults.
    pub read_threads: Option<usize>,
    /// Borrow GB10 display carveout from `atticd` or `dispramd`.
    pub attic: bool,
    /// Compiled kernel image cache directory, or `off`.
    pub kernel_cache: Option<String>,
    pub max_connections: usize,
    pub(crate) max_connections_explicit: bool,
    /// Optional HTTP request body byte cap for all routes.
    pub max_body: Option<usize>,
    /// Optional API key required on non-health routes.
    pub api_key: Option<String>,
    /// `api_key` came from `--api-key-file`.
    pub key_from_file: bool,
    /// Optional `Access-Control-Allow-Origin` response header value.
    pub cors_origin: Option<String>,
    /// A recipe module that may build the model's graph.
    pub module: Option<Arc<Module>>,
    /// Lowering choices. Empty pins take the model's own.
    pub lower: Option<Recipe>,
    /// Drafter lowering choices from `[draft.lower]`. `None` inherits target defaults.
    pub draft_lower: Option<Recipe>,
    /// The kept form `lower` names. `None` takes the model's own.
    pub lower_kept: Option<&'static dyn tessera_engine::form::Load>,
    /// Weight-name rules, ahead of `TESSERA_NAMES`.
    pub names: Option<PathBuf>,
    /// This rank and its peers. Empty serves alone.
    pub ranks: crate::ranks::Ranks,
    /// Config values the recipe sets, by file.
    pub config: Overrides,
    /// Where the load reports its steps.
    pub progress: Progress,
    /// A higher number steps first and takes memory first.
    pub priority: u32,
    /// Resident seconds a busy model keeps per load second.
    pub quantum: f64,
    /// More models to serve beside this one.
    pub also: Vec<Options>,
    /// Optional pluggable store for `/v1/responses`.
    pub response_store: Option<Arc<dyn tessera_routes::responses::ResponseStore>>,
    /// The version and commit `/tune/schema` reports.
    pub build: String,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            model: PathBuf::new(),
            host: "127.0.0.1".into(),
            port: 8080,
            port_file: None,
            max_model_len: 4096,
            max_model_len_explicit: false,
            slots: 4,
            max_batch_rows: None,
            kv_dtype: None,
            act_dtype: None,
            prefill_shadow: None,
            head_dtype: None,
            dtypes: Vec::new(),
            shapes: Default::default(),
            draft_shapes: Default::default(),
            overlays: Vec::new(),
            kv_cache_tokens: None,
            clamp_kv: false,
            kv_stores: Vec::new(),
            kv_keep: None,
            kv_system_after: None,
            loop_guards: Vec::new(),
            default_effort: None,
            default_thinking_budget: None,
            sampling_source: SamplingSource::Auto,
            return_tokens_as_token_ids: false,
            name: None,
            task: "generate",
            defer_bind: false,
            steering: OnceLock::new(),
            given: BTreeMap::new(),
            strict: false,
            require_favored: false,
            explain_lowering: false,
            require_fast_path: false,
            warm: true,
            warm_buckets: Vec::new(),
            allow_weight_streaming: false,
            stage_weights: false,
            reads: None,
            read_threads: None,
            attic: false,
            kernel_cache: None,
            max_connections: 64,
            max_connections_explicit: false,
            max_body: None,
            api_key: None,
            key_from_file: false,
            cors_origin: None,
            module: None,
            lower: None,
            draft_lower: None,
            lower_kept: None,
            names: None,
            ranks: Default::default(),
            config: Overrides::default(),
            progress: Progress::default(),
            priority: 0,
            quantum: 4.0,
            also: Vec::new(),
            response_store: None,
            build: env!("CARGO_PKG_VERSION").into(),
        }
    }
}

impl Options {
    /// The recipe's kernel shape values, then the flags'.
    pub fn knobs(&self) -> tessera_engine::Knobs {
        let filed = self.lower.as_ref().map(|r| r.shape.clone());
        let mut knobs = filed.unwrap_or_default().then(&self.shapes);
        if let Some(rows) = self.max_batch_rows {
            let _ = knobs.set("batch:rows", rows as u64);
        }
        knobs
    }

    /// Drafter shape values: `[draft.lower.shape]` when set, else target's, then `--draft-shape`.
    pub fn draft_knobs(&self) -> tessera_engine::Knobs {
        let base = match &self.draft_lower {
            Some(dl) => dl.shape.clone(),
            None => crate::lower::without_spec(&self.knobs()),
        };
        base.then(&self.draft_shapes)
    }

    /// Drafter dtype rules: `[draft.lower.dtype]` when set, else target's and `--dtype`.
    pub fn draft_dtypes(&self) -> Vec<tessera_engine::Dtype> {
        match &self.draft_lower {
            Some(dl) => dl.dtype.clone(),
            None => self
                .lower
                .iter()
                .flat_map(|r| r.dtype.iter())
                .chain(&self.dtypes)
                .cloned()
                .collect(),
        }
    }

    /// Lowering choices from recipe, flags and model `pins`.
    pub fn lowering(&self, pins: Option<tessera_engine::Pins>) -> Recipe {
        crate::task::lowering(self, pins)
    }

    /// Parsed `--overlay` and `--lora` specifications.
    pub fn overlay_config(&self) -> Result<OverlayConfig, String> {
        OverlayConfig::parse_all(&self.overlays)
    }

    /// Whether the task keeps several models resident together.
    pub fn live(&self) -> bool {
        self.task == "live"
    }

    /// Optional `--manifest` value from recipe or flags.
    pub fn manifest(&self) -> Option<&str> {
        self.given
            .get("--manifest")
            .and_then(|v| v.last())
            .map(String::as_str)
    }

    /// Takes a flag with no value. `false` if unknown.
    pub fn switch(&mut self, flag: &str) -> bool {
        match flag {
            "--reject-unknown-fields" => self.strict = true,
            "--require-favored" => self.require_favored = true,
            "--explain-lowering" => self.explain_lowering = true,
            "--no-warm" if self.warm_buckets.is_empty() => self.warm = false,
            "--require-fast-path" => self.require_fast_path = true,
            "--allow-weight-streaming" => self.allow_weight_streaming = true,
            "--stage-weights" => self.stage_weights = true,
            "--no-host-embed" => self.config.device_embed(),
            "--trust-chat-template" => self.config.trust_template(),
            "--attic" => self.attic = true,
            "--return-tokens-as-token-ids" => self.return_tokens_as_token_ids = true,
            "--clamp-kv" => self.clamp_kv = true,
            _ => match task::owned(flag) {
                Some(owned) if owned.value.is_empty() => {
                    self.given.insert(owned.name, vec![String::new()]);
                }
                _ => return false,
            },
        }
        true
    }

    pub(crate) fn apply_act(&self, mut r: tessera_engine::Recipe) -> tessera_engine::Recipe {
        if let Some(act) = self.act_dtype {
            r.pins = r.pins.with_act_dtypes(act);
        }
        r
    }

    pub(crate) fn apply_target(&self, mut r: tessera_engine::Recipe) -> tessera_engine::Recipe {
        r = self.apply_act(r);
        if let Some(ps) = self.prefill_shadow {
            r.pins = r.pins.with_prefill_shadow(ps);
        }
        r
    }

    /// Takes `flag value`. `None` if either is bad.
    pub fn flag(&mut self, flag: &str, value: String) -> Option<()> {
        match flag {
            "--host" => self.host = value,
            "--port" => self.port = value.parse().ok()?,
            "--port-file" => self.port_file = Some(value.into()),
            "--max-model-len" => {
                self.max_model_len = value.parse().ok().filter(|&n| n > 0)?;
                self.max_model_len_explicit = true;
            }
            "--slots" => self.slots = value.parse().ok().filter(|&n| n > 0)?,
            "--max-batch-rows" => {
                self.max_batch_rows = Some(value.parse().ok().filter(|&n| n > 0)?)
            }
            "--warm-buckets" if self.warm => {
                let rows = value.split(',').map(|s| s.parse().ok().filter(|&n| n > 0));
                self.warm_buckets = rows.collect::<Option<_>>()?;
            }
            "--kv-dtype" => {
                self.kv_dtype = Some(form_name(&value, tessera_engine::form::kept_writable)?)
            }
            "--act-dtype" => {
                self.act_dtype = Some(tessera_engine::form::ActDtypes::parse(&value).ok()?)
            }
            "--prefill-shadow" => {
                self.prefill_shadow = Some(tessera_engine::form::PrefillShadow::parse(&value).ok()?)
            }
            "--head-dtype" => self.head_dtype = Some(form_name(&value, head_form)?),
            "--draft-head-dtype" => {
                self.config.set_draft_head(form_name(&value, head_form)?);
            }
            "--shape" => self.shapes.parse(&value).ok()?,
            "--draft-shape" => {
                let (kernel, _, _) = tessera_engine::Knobs::split_flag(&value).ok()?;
                if kernel == "spec" {
                    return None;
                }
                self.draft_shapes.parse(&value).ok()?;
            }
            "--dtype" => self.dtypes.push(tessera_engine::Dtype::parse(&value).ok()?),
            "--overlay" => {
                let mut trial = self.overlays.clone();
                trial.push(value.clone());
                OverlayConfig::parse_all(&trial).ok()?;
                self.overlays.push(value);
            }
            "--dense-overlay" => {
                if value.is_empty() {
                    return None;
                }
                self.config.set_dense_overlay(value.into());
            }
            "--lora" => {
                let parsed = OverlayConfig::parse_loras(&[value]).ok()?;
                let mut trial = self.overlays.clone();
                let next = parsed.describe();
                trial.push(next.clone());
                OverlayConfig::parse_all(&trial).ok()?;
                self.overlays.push(next);
            }
            "--kv-cache-tokens" => {
                self.kv_cache_tokens = Some(value.parse().ok().filter(|&n| n > 0)?)
            }
            "--kv-store" => {
                let mut trial = self.kv_stores.clone();
                trial.push(value.clone());
                tessera_engine::kv::KvConfig::parse_all(&trial, self.kv_keep).ok()?;
                self.kv_stores.push(value);
            }
            "--kv-keep" => {
                self.kv_keep = Some(tessera_engine::kv::Keep::parse(&value).ok()?);
            }
            "--kv-system-after" => {
                self.kv_system_after = Some(value.parse().ok().filter(|&n| n > 0)?)
            }
            "--loop-guard" => LoopGuard::add(&mut self.loop_guards, value)?,
            "--max-connections" => {
                self.max_connections = value.parse().ok()?;
                self.max_connections_explicit = true;
            }
            "--max-body" => self.max_body = Some(tessera_http::parse_size(&value)?),
            "--api-key" if !self.key_from_file => {
                self.api_key = Some((!value.is_empty()).then_some(value)?)
            }
            "--api-key-file" if self.api_key.is_none() => {
                let key = std::fs::read_to_string(value).ok()?;
                self.api_key = Some((!key.trim().is_empty()).then(|| key.trim().to_owned())?);
                self.key_from_file = true;
            }
            "--cors-origin" => {
                let ok = !value.is_empty() && !value.contains(['\r', '\n']);
                self.cors_origin = Some(ok.then_some(value)?);
            }
            "--reads" => self.reads = Some(tessera_frontend_settings::parse_reads(&value)?),
            "--read-threads" => self.read_threads = Some(value.parse().ok().filter(|&n| n > 0)?),
            "--kernel-cache" => self.kernel_cache = Some((!value.is_empty()).then_some(value)?),
            // Keeps the first n layers, for quick kernel timing.
            "--layers" => {
                let n: u64 = value.parse().ok().filter(|n| *n > 0)?;
                self.config.set("config.json", LAYERS.name, n.into());
            }
            "--served-model-name" => self.name = Some(value),
            "--default-reasoning-effort" => {
                self.default_effort = Some((!value.is_empty()).then_some(value)?);
            }
            "--default-thinking-budget" => self.default_thinking_budget = Some(value.parse().ok()?),
            "--sampling-defaults" => {
                self.sampling_source = match value.as_str() {
                    "model" => SamplingSource::Model,
                    "greedy" => SamplingSource::Greedy,
                    _ => return None,
                }
            }
            "--priority" => self.priority = value.parse().ok()?,
            "--swap-quantum" => self.quantum = value.parse().ok().filter(|q| *q >= 0.0)?,
            "--task" => self.task = task::resolve(&value)?,
            _ => match task::owned(flag) {
                Some(owned) if !owned.value.is_empty() && (owned.check)(&value) => {
                    if owned.repeat {
                        self.given.entry(owned.name).or_default().push(value);
                    } else {
                        self.given.insert(owned.name, vec![value]);
                    }
                }
                Some(_) => return None,
                None => return self.ranks.flag(flag, &value),
            },
        }
        Some(())
    }
}

impl Options {
    /// The name requests give for this model.
    fn served(&self) -> String {
        let path = || self.model.display().to_string();
        self.name.clone().unwrap_or_else(path)
    }

    /// The table's rules, from these options and `TESSERA_MEMORY`.
    fn seating(&self) -> Rules {
        let memory = tessera_frontend_settings::read().memory;
        Rules {
            budget: match memory {
                Memory::Bytes(bytes) => Some(bytes),
                Memory::Device | Memory::Off => None,
            },
            learn: memory == Memory::Device,
            quantum: self.quantum,
        }
    }
}

/// Loads the model on a thread and waits for it.
pub fn open(options: Options) -> Result<Slot, String> {
    let (models, failed) = spawn_all(options, SamplingSource::Greedy)?;
    let slot = models.named[0].1.clone();
    loop {
        match failed.recv_timeout(Duration::from_millis(20)) {
            Ok(e) => return Err(e),
            Err(RecvTimeoutError::Timeout) if slot.get().is_none() => {}
            Err(_) => break,
        }
    }
    slot.get()
        .is_some()
        .then_some(slot)
        .ok_or("no model".into())
}

/// Thread name for a model worker, fitting OS limits.
pub(crate) fn worker_name(index: usize, count: usize, ranks: &crate::ranks::Ranks) -> String {
    if !ranks.alone() {
        format!("serve-engine-r{}", ranks.rank())
    } else if count > 1 {
        format!("serve-engine-{index}")
    } else {
        "serve-engine".into()
    }
}

/// Extracts text from a panic payload.
pub(crate) fn panic_message(payload: &(dyn Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|s| (*s).to_string())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "unknown panic".into())
}

/// Records `err` on `fault` and sends it to `failures`.
fn report_fault(fault: &Fault, failures: &Sender<String>, err: String) {
    let _ = fault.set(err.clone());
    if failures.send(err.clone()).is_err() {
        eprintln!("tessera-serve: {err}");
    }
}

/// Runs one worker, catching panics and recording failure.
pub(crate) fn run_worker<F>(
    name: &str,
    model: &str,
    fault: &Fault,
    failures: &Sender<String>,
    work: F,
) where
    F: FnOnce() -> Result<(), String>,
{
    let err = match catch_unwind(AssertUnwindSafe(work)) {
        Ok(Ok(())) => return,
        Ok(Err(e)) => e,
        Err(payload) => {
            let msg = panic_message(payload.as_ref());
            format!("worker {name} ({model}) panicked: {msg}")
        }
    };
    report_fault(fault, failures, err);
}

/// Spawns one named worker thread and reports failures.
pub(crate) fn spawn_worker<F>(
    name: String,
    model: String,
    fault: Fault,
    failures: Sender<String>,
    work: F,
) where
    F: FnOnce() -> Result<(), String> + Send + 'static,
{
    // Match the main thread stack for native GPU compilers.
    let spawned = std::thread::Builder::new()
        .name(name.clone())
        .stack_size(8 << 20)
        .spawn({
            let (name, fault, failures) = (name.clone(), fault.clone(), failures.clone());
            move || run_worker(&name, &model, &fault, &failures, work)
        });
    if let Err(e) = spawned {
        report_fault(&fault, &failures, format!("spawn {name}: {e}"));
    }
}

/// Refuses two models under one served name.
fn distinct(options: &Options) -> Result<(), String> {
    let mut names = HashSet::new();
    for one in std::iter::once(options).chain(&options.also) {
        let name = one.served();
        if !names.insert(name.clone()) {
            return Err(format!(
                "two models are served as `{name}`: give each its own --served-model-name"
            ));
        }
    }
    Ok(())
}

/// Loads each model on a thread and sends back failures.
fn spawn_all(
    mut options: Options,
    default_source: SamplingSource,
) -> Result<(Models, Receiver<String>), String> {
    task::live::unshared(&options)?;
    distinct(&options)?;
    let turns = Turns::new(options.seating());
    let responses = options
        .response_store
        .take()
        .unwrap_or_else(|| Arc::new(tessera_routes::responses::MemoryStore::default()));
    let also = std::mem::take(&mut options.also);
    let count = 1 + also.len();
    let (failures, failed) = channel();
    let fault = Fault::default();
    let mut named = Vec::new();
    let check = tessera_engine::check::current_scope();
    let sizer = tessera_engine::sizer::current_scope();
    if check.is_none() && sizer.is_none() {
        let backend = tessera_frontend_settings::read().backend;
        note!(options.progress, "backend: {}", backend.name());
        if let Some(note) = tessera_frontend_settings::no_gpu() {
            note!(options.progress, "warning: {note}");
        }
    }
    for (index, mut options) in std::iter::once(options).chain(also).enumerate() {
        if options.sampling_source == SamplingSource::Auto {
            options.sampling_source = default_source;
        }
        let slot = Slot::default();
        let served = options.served();
        let name = worker_name(index, count, &options.ranks);
        named.push((served.clone(), slot.clone()));
        let (turns, check, sizer) = (turns.clone(), check.clone(), sizer.clone());
        spawn_worker(name, served, fault.clone(), failures.clone(), move || {
            let run = || load(options, slot, &turns);
            let run = || match sizer {
                Some(scope) => scope.run(run),
                None => run(),
            };
            match check {
                Some(scope) => scope.run(run),
                None => run(),
            }
        });
    }
    Ok((
        Models {
            named,
            fault,
            turns,
            responses,
        },
        failed,
    ))
}

mod http;
#[cfg(test)]
mod http_test;
pub use http::{run, run_preparing};

/// Writes `port` to `path` by rename, never in part.
fn write_port(path: &Path, port: u16) -> std::io::Result<()> {
    let mut part = path.as_os_str().to_owned();
    part.push(".part");
    std::fs::write(&part, format!("{port}\n")).and_then(|()| std::fs::rename(&part, path))
}

/// Effective HTTP connection limit, scaling default up with `slots`.
impl Options {
    pub(crate) fn effective_max_connections(&self) -> usize {
        if self.max_connections_explicit {
            self.max_connections
        } else {
            self.max_connections.max(self.slots.saturating_mul(2))
        }
    }
}

/// Builds HTTP connection and body limits from `probe`.
pub(crate) fn http_limits(probe: &Options) -> tessera_http::Limits {
    let mut limits = tessera_http::Limits {
        gate: Arc::new(tessera_http::Capped::new(probe.effective_max_connections())),
        cors: probe.cors_origin.clone(),
        ..Default::default()
    };
    match probe.max_body {
        Some(bytes) => limits.max_body = bytes,
        None => limits.route_max_body = tessera_routes::body_limits(),
    }
    limits
}

type Form = &'static dyn tessera_engine::form::Load;

/// Whether `form` is valid for `--head-dtype` and `--draft-head-dtype`.
fn head_form(form: Form) -> bool {
    (form.packs() || form.name() == "ec_mxfp8") && form.name() != "int4"
}

/// A form name `ok` takes, or `native`.
fn form_name(value: &str, ok: impl Fn(Form) -> bool) -> Option<String> {
    match value {
        "native" => Some("native".into()),
        _ => tessera_engine::form::named(value)
            .filter(|&f| ok(f))
            .map(|f| f.name().into()),
    }
}

/// Loads the model into `slot`.
fn load(mut options: Options, slot: Slot, turns: &Arc<Turns>) -> Result<(), String> {
    let mut settings = tessera_frontend_settings::read();
    if settings.asks.is_some() {
        settings.asks = Some(tessera_engine::Asks::default());
    }
    settings.names = options.names.clone().or(settings.names);
    tessera_frontend_settings::apply_streaming(&mut settings, options.allow_weight_streaming);
    settings.weight_staging |= options.stage_weights;
    tessera_frontend_settings::apply_reads(&mut settings, options.reads, options.read_threads);
    if options.attic && settings.attic.is_none() {
        settings.attic = Some(tessera_frontend_settings::attic_default());
    }
    if let Some(cache) = options.kernel_cache.as_deref() {
        settings.kernel_cache = match cache {
            "off" => None,
            path => Some(PathBuf::from(path)),
        };
    }
    let info = Info {
        name: options.served(),
        context: options.max_model_len,
    };
    let name = options.name.as_deref().unwrap_or("model");
    let step = (options.progress).step(format!("load {name}"), Unit::Items, None);
    options.progress = step.progress();
    let mut load = Load::new(&options, info, &slot, step, settings.asks.clone(), turns);
    let source = options.sampling_source;
    let samples = matches!(options.task, "generate" | "live");
    if options.ranks.rank() == 0 && (samples || source == SamplingSource::Model) {
        load.sampling = source.read(&options.model, &options.config, |msg| {
            options.progress.note(msg)
        })?;
    }
    let picked = task::pick(&options).and_then(|e| task::hooks(&options, e).map(|_| e));
    picked
        .and_then(|entry| (entry.open)(&load, settings))
        .map_err(|err| task::enrich_memory_error(&options, err))
}
