//! OpenAI-shaped HTTP routes over the `tasks::api` traits.

mod answer;
#[cfg(test)]
mod answer_test;
mod audio;
mod decide;
#[cfg(test)]
mod decide_test;
mod detect;
#[cfg(test)]
mod detect_test;
mod echo;
#[cfg(test)]
mod echo_test;
mod images;
#[cfg(test)]
mod images_test;
#[cfg(test)]
mod lib_test;
mod messages;
mod metrics;
mod steps;
#[cfg(test)]
mod tools_test;
#[cfg(test)]
mod vision_test;
mod wire;
use tessera_http as http;
#[cfg(test)]
mod fixtures;
#[cfg(any(test, feature = "testing"))]
pub mod mocks;
pub mod recall;
pub mod responses;

pub use audio::body_limits;
use http::{Body, Request, Response};
pub use images::base64;
use responses::{MemoryStore, ResponseStore};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashSet;
use std::sync::{Arc, OnceLock};
pub(crate) use steps::{CancelGuard, recv_step, watch_steps};
use tessera_chat::{RenderOptions, ResponseParser};
use tessera_engine::progress::{Event, Open, Unit};
use tessera_engine::turns::Turns;
#[doc(hidden)]
pub use tessera_frontend_registry::register;
pub use tessera_tasks::api::Model;
use tessera_tasks::api::{Finish, Tokens, ToolChoice};
use wire::{Detokenize, Messages, Tokenize};
pub use wire::{Refusal, bad, refuse};

/// The model once it loads. Until then routes answer 503.
pub type Slot = Arc<OnceLock<Model>>;

/// Worker error or panic reason, once stopped.
pub type Fault = Arc<OnceLock<String>>;

/// Each served model by name. The first is the default.
pub struct Models {
    pub named: Vec<(String, Slot)>,
    pub fault: Fault,
    pub turns: Arc<Turns>,
    pub responses: Arc<dyn ResponseStore>,
}

/// The one field of a request that picks its model.
#[derive(Deserialize)]
struct Named {
    model: Option<String>,
}

impl Models {
    /// The slot named by query or body, else the first.
    fn pick(&self, request: &Request) -> &Slot {
        if self.named.len() == 1 {
            return &self.named[0].1;
        }
        let non_empty = |v: Vec<String>| v.into_iter().find(|s| !s.is_empty());
        let asked = non_empty(request.query_params("model"))
            .or_else(|| {
                serde_json::from_slice::<Named>(&request.body)
                    .ok()?
                    .model
                    .filter(|s| !s.is_empty())
            })
            .or_else(|| non_empty(audio::multipart_models(request)));
        let found = asked.and_then(|m| {
            let exact = self
                .named
                .iter()
                .find(|(n, s)| *n == m || s.get().is_some_and(|x| x.info.name == m));
            exact.or_else(|| {
                self.named
                    .iter()
                    .find(|(_, s)| s.get().is_some_and(|x| x.has_model(&m)))
            })
        });
        found.map_or(&self.named[0].1, |(_, slot)| slot)
    }

    /// Answers one request. Health lists `open`'s load steps.
    pub fn route(&self, open: Option<&Open>, request: &Request) -> Response {
        let mut slots = self.named.iter().map(|(_, slot)| slot);
        let fault = self.fault.get().map(String::as_str);
        match (request.method.as_str(), request.path.as_str()) {
            ("GET", path) if HEALTH.contains(&path) => health(
                !self.named.is_empty() && slots.all(|s| s.get().is_some()),
                fault,
                open,
                if reports_profiles(path) && !self.named.is_empty() {
                    self.pick(request).get()
                } else {
                    None
                },
            ),
            ("GET", "/version" | "/metrics") => {
                route_with(self.pick(request), &self.responses, request)
            }
            ("POST", "/v1/messages") if fault.is_some() => {
                messages::failed(fault.unwrap_or_default())
            }
            _ if fault.is_some() => refuse(500, fault.unwrap_or_default(), None).into(),
            ("GET", "/v1/models") => cards(slots, Some(&self.turns)),
            ("GET", path) if path.starts_with("/v1/models/") => {
                model_card(slots, &path["/v1/models/".len()..], Some(&self.turns))
            }
            _ => route_with(self.pick(request), &self.responses, request),
        }
    }
}

/// Runs `f` on the model, or refuses while it loads.
pub fn with_model<T>(
    slot: &Slot,
    f: impl FnOnce(&Model) -> Result<T, Refusal>,
) -> Result<T, Refusal> {
    let loading = || refuse(503, "the model is loading", None);
    f(slot.get().ok_or_else(loading)?)
}

/// Reorders decoded request images to match rendered placeholder order.
pub(crate) fn reorder_images(
    images: Vec<Vec<u8>>,
    order: &[usize],
) -> Result<Vec<Vec<u8>>, &'static str> {
    if order.len() == images.len() && order.iter().enumerate().all(|(i, &o)| i == o) {
        return Ok(images);
    }
    order
        .iter()
        .map(|&idx| {
            images
                .get(idx)
                .cloned()
                .ok_or("rendered image order out of bounds")
        })
        .collect()
}

/// Disables thinking and response parsing for guided structured output.
pub(crate) fn unframe_guided(
    guided: bool,
    parser: &mut Option<ResponseParser>,
    think: &mut Option<bool>,
    effort: &mut Option<&str>,
) {
    if guided {
        *think = Some(false);
        *effort = None;
        *parser = None;
    }
}

/// A prompt, images, thinking budget, and whether thinking is allowed.
type Rendered = (String, Vec<Vec<u8>>, Option<u32>, bool);

/// The messages as one prompt, by the model's template.
fn render(
    model: &Model,
    m: Messages,
    (allow_tools, guided_format): (bool, bool),
    choice: &ToolChoice,
    asked: Option<u32>,
    parser: &mut Option<tessera_chat::ResponseParser>,
) -> Result<Rendered, Refusal> {
    let chat = model
        .chat
        .as_ref()
        .ok_or_else(|| bad("the model has no chat template", "messages"))?;
    let mut messages = Vec::with_capacity(m.messages.len());
    let mut images = Vec::new();
    for said in m.messages {
        let (msg, imgs) = said.into_message()?;
        messages.push(msg);
        images.extend(imgs);
    }
    if let Some(rec) = &model.recall {
        rec.augment_messages(&mut messages);
    }
    let mut tools = Vec::new();
    if allow_tools && let Some(given) = m.tools {
        for tool in given {
            tools.push(tool.to_value()?);
        }
    }
    let kwargs = &m.chat_template_kwargs;
    let effort = m.reasoning_effort.as_deref();
    let effort = effort.or(kwargs.reasoning_effort.as_deref());
    let switch = kwargs.enable_thinking.or(kwargs.thinking);
    let (mut think, mut effort) =
        tessera_chat::choose_effort(switch, effort, model.default_effort.as_deref());
    unframe_guided(guided_format, parser, &mut think, &mut effort);
    starve_think(model, asked, &mut think, &mut effort);
    let clear_thinking = match (kwargs.clear_thinking, kwargs.preserve_thinking) {
        (Some(c), Some(p)) if c == p => {
            return Err(bad(
                "`clear_thinking` and `preserve_thinking` contradict each other",
                "chat_template_kwargs",
            ));
        }
        (Some(c), _) => Some(c),
        (None, p) => p.map(|p| !p),
    };
    let options = RenderOptions {
        think,
        clear_thinking,
        reasoning_effort: effort,
        tools: &tools,
    };
    let (mut prompt, order) = chat
        .render_multimodal(&messages, &options)
        .map_err(|e| bad(e.to_string(), "messages"))?;
    let images = reorder_images(images, &order).map_err(|e| bad(e, "messages"))?;
    *parser = parser.take().map(|p| p.with_tools(&tools));
    let off = think == Some(false) && *choice == ToolChoice::Auto;
    let off = (off, !tools.is_empty() && !guided_format);
    let budget = skip_thinking(model, off, &mut prompt, asked).filter(|_| !guided_format);
    Ok((prompt, images, budget, think != Some(false)))
}

/// Thinking off when its budget is zero tokens.
pub(crate) fn starve_think(
    m: &Model,
    asked: Option<u32>,
    think: &mut Option<bool>,
    effort: &mut Option<&str>,
) {
    if asked.or(m.default_thinking_budget) == Some(0) {
        (*think, *effort) = (Some(false), None);
    }
}

/// Skips thinking when off. Gives the thinking budget.
pub(crate) fn skip_thinking(
    model: &Model,
    (off, tools): (bool, bool),
    p: &mut String,
    asked: Option<u32>,
) -> Option<u32> {
    let parser = model.chat.as_ref().and_then(|c| c.response());
    let skip = parser.and_then(|r| r.thinking_off(tools)).filter(|_| off);
    if let Some((end, _)) = skip {
        p.push_str(end);
    }
    let format = skip.and_then(|(_, budget)| budget);
    asked.or(model.default_thinking_budget).or(format)
}

/// A `thinking_budget`: whole tokens from 0, number or string.
pub(crate) fn thinking_budget<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<Option<u32>, D::Error> {
    let Some(v) = Option::<Value>::deserialize(d)?.filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let parsed = match &v {
        Value::Number(n) => n.as_u64().and_then(|u| u32::try_from(u).ok()),
        Value::String(s) => {
            let t = s.trim();
            (!t.is_empty() && t.bytes().all(|b| b.is_ascii_digit()))
                .then(|| t.parse::<u32>().ok())
                .flatten()
        }
        _ => None,
    };
    parsed.map(Some).ok_or_else(|| {
        serde::de::Error::custom(format!(
            "thinking_budget must be a whole number of tokens from 0, not {v}"
        ))
    })
}

/// A JSON answer, or the refusal.
pub fn reply(slot: &Slot, f: impl FnOnce(&Model) -> Result<Value, Refusal>) -> Response {
    with_model(slot, f).map_or_else(Into::into, |v| Response::json(200, &v))
}

/// A 200 answer of `bytes`.
pub(crate) fn full(content_type: &'static str, bytes: Vec<u8>) -> Response {
    let body = Body::Full {
        content_type,
        bytes,
    };
    Response { status: 200, body }
}

/// Paths that answer `health`.
pub const HEALTH: [&str; 4] = ["/health", "/v1/health", "/v1/health/ready", "/ping"];

fn reports_profiles(path: &str) -> bool {
    matches!(path, "/health" | "/v1/health")
}

/// Ready, loading, or failed, with open load steps.
fn health(
    ready: bool,
    fault: Option<&str>,
    open: Option<&Open>,
    model: Option<&Model>,
) -> Response {
    if let Some(message) = fault {
        let error = json!({"code": 500, "message": message, "type": "server_error"});
        return Response::json(500, &json!({"error": error}));
    }
    if ready {
        let mut body = json!({"status": "ok"});
        if let Some(model) = model {
            body["steering"] = model.steering.health();
        }
        return Response::json(200, &body);
    }
    let error =
        json!({"code": 503, "message": "the model is loading", "type": "unavailable_error"});
    let mut body = json!({"error": error});
    if let Some(open) = open {
        body["progress"] = open.steps().iter().map(step).collect();
    }
    Response::json(503, &body)
}

/// One open load step as JSON.
pub fn step(event: &Event) -> Value {
    let unit = match event.unit {
        Unit::Bytes => "bytes",
        Unit::Items => "items",
    };
    json!({
        "id": event.id,
        "parent": event.parent,
        "name": &*event.name,
        "unit": unit,
        "done": event.done,
        "total": event.total,
    })
}

fn card_base(id: &str, m: &Model) -> Value {
    json!({"id": id, "object": "model", "created": m.created, "owned_by": "tessera", "root": m.info.name})
}

fn fill_llm(out: &mut Value, m: &Model, g: &dyn tessera_tasks::api::Generator) {
    if m.info.context > 0 {
        (out["max_model_len"], out["context_length"]) =
            (m.info.context.into(), m.info.context.into());
    }
    let response = m.chat.as_ref().and_then(|c| c.response());
    out["chat"] = m.chat.as_deref().is_some_and(|c| c.has_template()).into();
    out["tools"] = response.is_some_and(|p| p.supports_tools()).into();
    out["reasoning"] = response.is_some_and(|p| p.supports_thinking()).into();
    out["guided"] = g.supports_guided_formats().into();
    if let Some(effort) = &m.default_effort {
        out["default_reasoning_effort"] = effort.as_str().into();
    }
    if let Some(budget) = m.default_thinking_budget {
        out["default_thinking_budget"] = budget.into();
    }
    if !m.default_sampling.is_empty() {
        out["default_sampling"] = json!(m.default_sampling);
    }
    if let Some(slots) = m.slots {
        out["slots"] = slots.into();
    }
    if let Some(kv) = m.kv_cache_tokens {
        out["kv_cache_tokens"] = kv.into();
    }
    if let Some(vm) = g.vision_model() {
        (out["vision"], out["vision_model"]) = (true.into(), vm.into());
    }
    if let Some(am) = g.audio_model() {
        (out["audio"], out["audio_model"]) = (true.into(), am.into());
    }
}

fn fill_speech(out: &mut Value, s: &dyn tessera_tasks::api::Speech) {
    let i = s.info();
    (out["speech"], out["speech_model"]) = (true.into(), i.model.into());
    (out["sample_rate"], out["codebooks"]) = (i.sample_rate.into(), i.codebooks.into());
}

fn fill_asr(out: &mut Value, a: &dyn tessera_tasks::api::StreamAsr, conversation: bool) {
    let i = a.info();
    (out["realtime"], out["transcribe"]) = (true.into(), true.into());
    if conversation {
        out["conversation"] = true.into();
    }
    out["stream_asr_model"] = i.model.into();
    out["stream_asr_sample_rate"] = i.sample_rate.into();
    out["stream_asr_frame_ms"] = i.frame_ms.into();
    out["stream_asr_default_lookahead"] = i.default_lookahead.into();
    out["stream_asr_lookaheads"] = i.supported_lookaheads.into();
    if a.open_vad().is_some() {
        out["vad"] = "silero_vad".into();
    }
}

/// One loaded model's OpenAI card, with its seat's numbers.
fn card(m: &Model, turns: Option<&Turns>) -> Value {
    let mut out = card_base(&m.info.name, m);
    let has_ctx =
        m.embed.is_some() || m.decide.is_some() || m.speech.is_some() || m.stream_asr.is_some();
    if has_ctx && m.info.context > 0 {
        (out["max_model_len"], out["context_length"]) =
            (m.info.context.into(), m.info.context.into());
    }
    if let Some(g) = m.generator.as_deref() {
        fill_llm(&mut out, m, g);
    }
    if let Some(e) = m.embed.as_deref() {
        out["embed"] = true.into();
        if let Some(i) = e.info() {
            (out["embedding_dimensions"], out["max_input_tokens"]) =
                (i.dimensions.into(), i.max_tokens.into());
            if i.vision {
                out["vision"] = true.into();
            }
        }
    }
    if let Some(d) = m.diarize.as_deref() {
        out["diarize"] = true.into();
        if let Some(dm) = d.diarizer_model() {
            out["diarizer_model"] = dm.into();
        }
    }
    if let Some(s) = m.speech.as_deref() {
        fill_speech(&mut out, s);
    }
    if let Some(a) = m.stream_asr.as_deref() {
        fill_asr(&mut out, a, m.generator.is_some());
    }
    if let Some(d) = m.detect.as_deref() {
        let info = d.info();
        (out["detect"], out["image_size"]) = (true.into(), info.image_size.into());
        (out["detect_task"], out["classes"]) = (info.task.into(), info.classes.into());
    }
    if let Some(img) = m.image.as_deref() {
        (out["image"], out["image_sizes"]) = (true.into(), json!(img.sizes()));
    }
    if m.video.is_some() {
        out["video"] = true.into();
    }
    if m.decide.is_some() {
        out["decide"] = true.into();
    }
    if let Some(seat) = turns.and_then(|t| t.status(&m.info.name)) {
        (out["resident"], out["bytes"]) = (seat.resident.into(), seat.bytes.into());
        (out["load_seconds"], out["loads"]) = (seat.seconds.into(), seat.loads.into());
    }
    out
}

type Fill = fn(&Model, &mut Value);
fn companions(m: &Model) -> [(Option<String>, Fill); 3] {
    [
        (m.llm_companion(), |m, c| {
            if let Some(g) = m.generator.as_deref() {
                fill_llm(c, m, g);
            }
        }),
        (m.stt_companion().map(str::to_string), |m, c| {
            if let Some(a) = m.stream_asr.as_deref() {
                fill_asr(c, a, false);
            }
        }),
        (m.tts_companion().map(str::to_string), |m, c| {
            if let Some(s) = m.speech.as_deref() {
                fill_speech(c, s);
            }
        }),
    ]
}

/// Decodes `%XX` escapes in a URL path segment.
pub(crate) use http::decode_pct as decode_id;

/// A card for each loaded model, with its seat's numbers.
fn cards<'a>(slots: impl Iterator<Item = &'a Slot>, turns: Option<&Turns>) -> Response {
    let loaded: Vec<&Model> = slots.filter_map(|slot| slot.get()).collect();
    if loaded.is_empty() {
        return refuse(503, "the model is loading", None).into();
    }
    let mut seen: HashSet<String> = loaded.iter().map(|m| m.info.name.clone()).collect();
    let mut data = Vec::with_capacity(loaded.len());
    for m in loaded {
        data.push(card(m, turns));
        for (cid, fill) in companions(m) {
            if let Some(id) = cid
                && seen.insert(id.clone())
            {
                let mut c = card_base(&id, m);
                fill(m, &mut c);
                data.push(c);
            }
        }
    }
    Response::json(200, &json!({"object": "list", "data": data}))
}

/// One model card by id, or 404 when absent.
fn model_card<'a>(
    slots: impl Iterator<Item = &'a Slot>,
    raw_id: &str,
    turns: Option<&Turns>,
) -> Response {
    let loaded: Vec<&Model> = slots.filter_map(|slot| slot.get()).collect();
    if loaded.is_empty() {
        return refuse(503, "the model is loading", None).into();
    }
    let id = decode_id(raw_id);
    if id.is_empty() {
        return refuse(404, "no such route", None).into();
    }
    let found = loaded
        .iter()
        .find(|m| m.info.name == id)
        .map(|m| card(m, turns))
        .or_else(|| {
            loaded.iter().find_map(|m| {
                let (_, fill) = companions(m)
                    .into_iter()
                    .find(|(c, _)| c.as_deref() == Some(id.as_str()))?;
                let mut c = card_base(&id, m);
                fill(m, &mut c);
                Some(c)
            })
        });
    match found {
        Some(found) => Response::json(200, &found),
        None => {
            let msg = format!("The model `{id}` does not exist.");
            refuse(404, msg, Some("model")).into()
        }
    }
}

fn tokenize(slot: &Slot, request: &Request) -> Response {
    reply(slot, |m| {
        let tokens = match wire::parse_llm(m, request)?.0 {
            Tokenize::Prompt { prompt, .. } => m.tokens.encode_prompt(&prompt),
            Tokenize::Chat { messages, .. } => {
                let auto = &ToolChoice::Auto;
                let text = render(m, messages, (true, false), auto, None, &mut None)?.0;
                m.tokens.encode_chat(&text)
            }
        };
        let tokens = tokens.map_err(|e| bad(e.to_string(), "prompt"))?;
        Ok(json!({"count": tokens.len(), "max_model_len": m.info.context, "tokens": tokens}))
    })
}

fn detokenize(slot: &Slot, request: &Request) -> Response {
    reply(slot, |m| {
        let (d, _): (Detokenize, _) = wire::parse_llm(m, request)?;
        Ok(json!({"prompt": m.tokens.decode_raw(&d.tokens)}))
    })
}

#[derive(Serialize)]
#[serde(untagged)]
enum EmbedVec {
    Float(Vec<f32>),
    Base64(String),
}

#[derive(Serialize)]
struct EmbedRow {
    object: &'static str,
    index: usize,
    embedding: EmbedVec,
}

#[derive(Serialize)]
struct EmbedUsage {
    prompt_tokens: usize,
    total_tokens: usize,
}

#[derive(Serialize)]
struct EmbedBody<'a> {
    object: &'static str,
    data: Vec<EmbedRow>,
    model: &'a str,
    usage: EmbedUsage,
}

fn embeddings(slot: &Slot, body: &[u8]) -> Response {
    with_model(slot, |m| {
        let embed = m
            .embed
            .as_ref()
            .ok_or_else(|| refuse(404, "the model does not embed text", None))?;
        let (inputs, options, as_base64) = wire::parse_embeddings(m, body)?;
        let got = embed.embed_inputs(&inputs, options).map_err(|err| {
            if let Some(why) = err.downcast_ref::<tessera_tasks::api::Refused>() {
                bad(why.0.clone(), why.1)
            } else if let Some(oom) = err.downcast_ref::<tessera_tasks::api::OverBudget>() {
                refuse(503, oom.0.clone(), None)
            } else {
                refuse(500, err.to_string(), None)
            }
        })?;
        let mut data = Vec::with_capacity(got.vectors.len());
        for (index, v) in got.vectors.into_iter().enumerate() {
            let embedding = if as_base64 {
                let mut bytes = Vec::with_capacity(v.len() * 4);
                for x in v {
                    bytes.extend_from_slice(&x.to_le_bytes());
                }
                EmbedVec::Base64(base64(&bytes))
            } else {
                EmbedVec::Float(v)
            };
            data.push(EmbedRow {
                object: "embedding",
                index,
                embedding,
            });
        }
        let reply = EmbedBody {
            object: "list",
            data,
            model: &m.info.name,
            usage: EmbedUsage {
                prompt_tokens: got.tokens,
                total_tokens: got.tokens,
            },
        };
        let bytes = serde_json::to_vec(&reply)
            .map_err(|err| refuse(500, format!("encode embeddings: {err}"), None))?;
        Ok(full("application/json", bytes))
    })
    .unwrap_or_else(Into::into)
}

tessera_engine::metric_registry!(pub(crate) API = "api");
tessera_engine::metric!(
    pub(crate) API_ERRORS in API = Counter "tessera:api_errors_total",
    "Counted API route responses with status 400 or higher."
);
tessera_engine::metric!(
    pub(crate) FINISHED_STOP in API = Counter "tessera:requests_finished_stop_total",
    "Generations that finished normally."
);
tessera_engine::metric!(
    pub(crate) FINISHED_LENGTH in API = Counter "tessera:requests_finished_length_total",
    "Generations that reached the token limit."
);
tessera_engine::metric!(
    pub(crate) FINISHED_ABORTED in API = Counter "tessera:requests_finished_aborted_total",
    "Generations aborted before finishing."
);
tessera_engine::metric!(
    pub(crate) TTFT = "tessera:time_to_first_token_seconds",
    "Seconds from generation start to first token.",
    1_000_000,
    [5_000, 10_000, 25_000, 50_000, 100_000, 250_000, 500_000, 1_000_000, 2_500_000, 5_000_000, 10_000_000, 30_000_000]
);
tessera_engine::metric!(
    pub(crate) TPOT = "tessera:time_per_output_token_seconds",
    "Average seconds per output token after the first token.",
    1_000_000,
    [1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000, 250_000, 500_000, 1_000_000]
);
tessera_engine::metric!(
    pub(crate) PROMPT_SIZE = "tessera:request_prompt_tokens",
    "Prompt tokens of one finished generation.",
    1,
    [16, 64, 256, 1_024, 4_096, 16_384, 65_536, 262_144, 1_048_576]
);
tessera_engine::metric!(
    pub(crate) CACHED_SIZE = "tessera:request_prompt_tokens_cached",
    "Prompt tokens of one finished generation that kept rows covered.",
    1,
    [0, 16, 64, 256, 1_024, 4_096, 16_384, 65_536, 262_144, 1_048_576]
);
tessera_engine::metric!(
    pub(crate) MADE_SIZE = "tessera:request_generation_tokens",
    "Tokens generated by one finished generation.",
    1,
    [1, 4, 16, 64, 256, 1_024, 4_096, 16_384, 65_536]
);
tessera_engine::metric!(
    pub(crate) DECODE = "tessera:request_decode_seconds",
    "Seconds from the first token to the end of one finished generation.",
    1_000_000,
    [10_000, 50_000, 100_000, 250_000, 500_000, 1_000_000, 2_500_000, 5_000_000, 10_000_000, 30_000_000, 60_000_000, 300_000_000]
);

/// Inputs passed to a registered HTTP route handler.
pub struct RouteCtx<'a> {
    pub slot: &'a Slot,
    pub responses: &'a Arc<dyn ResponseStore>,
    pub request: &'a Request,
}

/// One registered HTTP route.
pub struct Route {
    pub method: Option<&'static str>,
    pub path: &'static str,
    pub workload: Option<&'static str>,
    pub generation: bool,
    pub handle: fn(&RouteCtx) -> Option<Response>,
}

tessera_frontend_registry::registry! {
    /// Every HTTP route, by method and path.
    pub static ROUTES: ByName<Route>;
}

/// Registers an exact, counted, or prefix HTTP route.
#[macro_export]
macro_rules! endpoint {
    (@add $key:expr, $method:expr, $path:literal, $workload:expr, $generation:expr, $handle:expr) => {
        $crate::register! {
            [$crate::ROUTES]: ByName<$crate::Route>,
            $key => $crate::Route {
                method: $method,
                path: $path,
                workload: $workload,
                generation: $generation,
                handle: $handle,
            }
        }
    };
    (@exact $method:literal, $path:literal, $workload:expr, $generation:expr $(, $metric:literal, $help:literal)? => $handle:expr) => {
        const _: () = {
            $(use $crate::API; tessera_engine::metric!(COUNT in API = Counter $metric, $help);)?
            fn call(ctx: &$crate::RouteCtx) -> Option<$crate::http::Response> {
                let f: fn(&$crate::RouteCtx) -> $crate::http::Response = $handle;
                $(let _ = $metric; COUNT.add(1);)?
                let resp = f(ctx);
                $(
                    let _ = $metric;
                    if resp.status >= 400 {
                        $crate::API_ERRORS.add(1);
                    }
                )?
                Some(resp)
            }
            $crate::endpoint!(@add concat!($method, " ", $path), Some($method), $path, $workload, $generation, call);
        };
    };
    ($method:literal, $path:literal, system $(, $metric:literal, $help:literal)? => $handle:expr) => {
        $crate::endpoint!(@exact $method, $path, None, false $(, $metric, $help)? => $handle);
    };
    ($method:literal, $path:literal, workload = $workload:literal, generation $(, $metric:literal, $help:literal)? => $handle:expr) => {
        $crate::endpoint!(@exact $method, $path, Some($workload), true $(, $metric, $help)? => $handle);
    };
    ($method:literal, $path:literal, workload = $workload:literal $(, $metric:literal, $help:literal)? => $handle:expr) => {
        $crate::endpoint!(@exact $method, $path, Some($workload), false $(, $metric, $help)? => $handle);
    };
    (prefix $path:literal, system => $handle:expr) => {
        const _: () = { $crate::endpoint!(@add concat!("* ", $path), None, $path, None, false, $handle); };
    };
    (prefix $path:literal, workload = $workload:literal => $handle:expr) => {
        const _: () = { $crate::endpoint!(@add concat!("* ", $path), None, $path, Some($workload), false, $handle); };
    };
}

endpoint!("GET", "/version", system => |_| Response::json(200, &json!({"version": env!("CARGO_PKG_VERSION")})));
endpoint!("POST", "/tokenize", workload = "llm" => |ctx| tokenize(ctx.slot, ctx.request));
endpoint!("POST", "/detokenize", workload = "llm" => |ctx| detokenize(ctx.slot, ctx.request));
endpoint!("POST", "/v1/completions", workload = "llm", generation, "tessera:completion_requests_total", "Requests to /v1/completions." => |ctx| answer::completions(ctx.slot, ctx.request));
endpoint!("POST", "/v1/chat/completions", workload = "llm", generation, "tessera:chat_requests_total", "Requests to /v1/chat/completions." => |ctx| answer::chat_completions(ctx.slot, ctx.request));
endpoint!("POST", "/v1/embeddings", workload = "embed", "tessera:embedding_requests_total", "Requests to /v1/embeddings." => |ctx| embeddings(ctx.slot, &ctx.request.body));

/// Shared default in-memory store for `route`.
fn default_store() -> Arc<dyn ResponseStore> {
    static STORE: OnceLock<Arc<dyn ResponseStore>> = OnceLock::new();
    Arc::clone(STORE.get_or_init(|| Arc::new(MemoryStore::default())))
}

/// Dispatches `request` through the registered routes.
pub(crate) fn route_with(
    slot: &Slot,
    responses: &Arc<dyn ResponseStore>,
    request: &Request,
) -> Response {
    let ctx = RouteCtx {
        slot,
        responses,
        request,
    };
    let (method, path) = (request.method.as_str(), request.path.as_str());
    for prefix in [false, true] {
        for r in ROUTES.iter() {
            let hit = (r.path.ends_with('/') == prefix)
                && (if prefix {
                    path.starts_with(r.path)
                } else {
                    r.path == path
                });
            if hit
                && r.method.is_none_or(|m| m == method)
                && let Some(resp) = (r.handle)(&ctx)
            {
                return resp;
            }
        }
    }
    refuse(404, "no such route", None).into()
}

/// Token counts and optional speculative totals for one answer.
pub(crate) type Usage = (usize, usize, usize, Option<tessera_engine::SpecStats>);

/// Captures `Logprob` or `Spec` metadata steps.
pub(crate) fn take_meta(
    step: tessera_tasks::api::Step,
    lps: &mut Vec<tessera_tasks::api::StepLogprob>,
    spec: &mut Option<tessera_engine::SpecStats>,
) -> Option<tessera_tasks::api::Step> {
    match step {
        tessera_tasks::api::Step::Logprob(lp) => {
            lps.push(lp);
            None
        }
        tessera_tasks::api::Step::PromptLogprobs(_) => None,
        tessera_tasks::api::Step::Spec(s) => {
            *spec = Some(s);
            None
        }
        other => Some(other),
    }
}

/// Ids of thinking closers that are one control token each.
pub(crate) fn control_close_ids(tokens: &dyn Tokens, parser: Option<&ResponseParser>) -> Vec<u32> {
    let Some(parser) = parser.filter(|p| p.control_thinking_close()) else {
        return Vec::new();
    };
    let markers = parser.markers().think_close;
    if markers.is_empty() {
        return Vec::new();
    }
    let mut ids = Vec::with_capacity(markers.len());
    for marker in markers {
        let Ok(encoded) = tokens.encode(marker) else {
            return Vec::new();
        };
        let [id] = encoded.as_slice() else {
            return Vec::new();
        };
        if tokens.decode_raw(&[*id]) != marker {
            return Vec::new();
        }
        ids.push(*id);
    }
    ids
}

/// Parsed events, and the reasoning tokens so far.
#[derive(Default)]
pub(crate) struct Fed {
    pub(crate) events: Vec<tessera_chat::ResponseEvent>,
    pub(crate) reasoning: usize,
}

impl Fed {
    /// Feeds one token's text to `stream` and updates reasoning count.
    pub(crate) fn feed(
        &mut self,
        stream: &mut tessera_chat::ResponseStream<'_>,
        token: Option<usize>,
        text: &str,
        end: Option<Finish>,
        control: bool,
    ) {
        if let Some(id) = token
            && (end.is_none() || !text.is_empty())
        {
            if control {
                stream.push_control(id, text, &mut self.events);
            } else {
                stream.push_for(id, text, &mut self.events);
            }
        }
        if let Some(finish) = end {
            stream.finish_with(finish == Finish::Stop, &mut self.events);
        }
        self.reasoning = stream.reasoning_tokens();
    }
}

/// Answers one request before `Models` exists.
pub fn loading_route(open: Option<&Open>, fault: Option<&str>, request: &Request) -> Response {
    match (request.method.as_str(), request.path.as_str()) {
        ("GET", path) if HEALTH.contains(&path) => health(false, fault, open, None),
        ("GET", "/metrics") => metrics::metrics(),
        ("GET", "/v1/models") => Response::json(200, &json!({"object": "list", "data": []})),
        _ => health(false, fault, None, None),
    }
}

/// Answers one request.
pub fn route(slot: &Slot, request: &Request) -> Response {
    match (request.method.as_str(), request.path.as_str()) {
        ("GET", path) if HEALTH.contains(&path) => {
            let model = slot.get();
            health(
                model.is_some(),
                None,
                None,
                model.filter(|_| reports_profiles(path)),
            )
        }
        ("GET", "/v1/models") => cards(std::iter::once(slot), None),
        ("GET", path) if path.starts_with("/v1/models/") => {
            model_card(std::iter::once(slot), &path["/v1/models/".len()..], None)
        }
        _ => route_with(slot, &default_store(), request),
    }
}
