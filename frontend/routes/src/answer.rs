//! Completions and chat completions, whole or streamed.

use crate::echo::{EchoPrompt, format_logprobs, parse_logprobs, parse_prompt_lp};
mod format;
pub(crate) use crate::echo::{insert_spec, next_step, step_refusal};
use crate::http::{Body, Peer, Request, Response};
use crate::wire::{self, Chat, Common, Completion, Prompt, Refusal, ResponseFormat, bad, refuse};
use crate::{CancelGuard, Fed, Model, Slot, Usage, recv_step, take_meta, with_model};
use format::object;
pub(crate) use format::{format_args, format_call, next_call_id};
use serde_json::{Map, Value, json};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use tessera_chat::{ParsedResponse, ResponseEvent, ResponseParser, ToolCall};
use tessera_engine::{Ask, Cancel};
use tessera_tasks::api::{Finish, Params, Refused, Step, StepLogprob, ToolChoice, ToolSpec};

/// Validates a body's raw sampling knobs. `model` fills unset ones.
macro_rules! sampling {
    ($model:expr, $c:expr) => {
        $model
            .default_sampling
            .resolve(
                $c.temperature,
                $c.think_temperature,
                $c.top_p,
                $c.top_k,
                $c.min_p,
                $c.seed,
            )
            .map_err(|(msg, field)| $crate::wire::bad(msg, field))
    };
}
pub(crate) use sampling;

/// An answer's OpenAI shape.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Kind {
    Text,
    Chat,
}

/// How a chat answer parses structured output blocks.
#[derive(Default)]
struct Parsing {
    parser: Option<ResponseParser>,
    tools: bool,
    parallel_tools: bool,
    thinking: bool,
    content: bool,
    tool_choice: ToolChoice,
    guide_choice: ToolChoice,
    tool_specs: Vec<ToolSpec>,
    allowed_tools: Vec<String>,
    forced_prefix: String,
    control_close: Vec<u32>,
    thinking_budget: Option<u32>,
}

/// An answer in flight, and how to report it.
struct Started {
    kind: Kind,
    id: String,
    model: String,
    prompt_tokens: usize,
    stats: Arc<crate::steps::StepStats>,
    stream: bool,
    usage: bool,
    logprobs: bool,
    token_ids: bool,
    echo: Option<EchoPrompt>,
    parsing: Parsing,
    steps: mpsc::Receiver<Step>,
    ask: AskHold,
    cancel: Cancel,
}

fn finish(f: Finish, called: bool) -> &'static str {
    match (f, called) {
        (Finish::Stop, true) => "tool_calls",
        (Finish::Stop, false) => "stop",
        (Finish::Length, _) => "length",
    }
}

/// A process-unique answer id, and the route it answers.
fn fresh_id(kind: Kind) -> (String, &'static str) {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let (prefix, route) = match kind {
        Kind::Text => ("cmpl", "/v1/completions"),
        Kind::Chat => ("chatcmpl", "/v1/chat/completions"),
    };
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    (format!("{prefix}-{:x}{n:x}", wire::now()), route)
}

/// The tokens asked for, or the room the context leaves.
pub(crate) fn budget(
    model: &Model,
    prompt: usize,
    asked: Option<usize>,
    param: &'static str,
) -> Result<usize, Refusal> {
    let context = model.info.context;
    let room = context.saturating_sub(prompt);
    match asked {
        Some(0) => Err(bad(format!("{param} must be at least 1"), param)),
        Some(n) if n <= room => Ok(n),
        None if room > 0 => Ok(room),
        _ => {
            let n = asked.unwrap_or(0);
            let message = format!(
                "This model's maximum context length is {context} tokens. However, you \
                 requested {} tokens ({prompt} in the messages, {n} in the completion). \
                 Please reduce the length of the messages or completion.",
                prompt + n
            );
            Err(bad(message, param))
        }
    }
}

/// Shared handle releasing a request's profile hold once.
#[derive(Clone)]
pub(crate) struct AskHold(Option<Arc<Mutex<Option<Ask>>>>);
impl AskHold {
    pub(crate) fn release(&self) {
        let ask = self
            .0
            .as_ref()
            .and_then(|a| a.lock().unwrap_or_else(|e| e.into_inner()).take());
        drop(ask);
    }
}
impl Drop for AskHold {
    fn drop(&mut self) {
        self.release();
    }
}
/// Sends steps to `sink`, releasing `ask` before `Done`.
pub(crate) fn sender(
    sink: mpsc::Sender<Step>,
    ask: Option<Ask>,
    cancel: Cancel,
) -> (impl FnMut(Step) -> bool, AskHold) {
    let shared = ask.map(|a| Arc::new(Mutex::new(Some(a))));
    let hold = AskHold(shared.clone());
    let emit = move |step: Step| {
        if cancel.is_set() {
            hold.release();
            return false;
        }
        if matches!(step, Step::Done { .. } | Step::Error { .. }) {
            hold.release();
        }
        let sent = sink.send(step).is_ok();
        if !sent {
            hold.release();
        }
        sent
    };
    (emit, AskHold(shared))
}

/// Starts the answer to `prompt` on the model's generator.
fn start(
    model: &Model,
    (kind, echoed): (Kind, String),
    (prompt, images): (Vec<u32>, Vec<Vec<u8>>),
    common: Common,
    echo: Option<EchoPrompt>,
    mut parsing: Parsing,
    (ask, cancel): (Option<Ask>, Cancel),
) -> Result<Started, Refusal> {
    let generator = model
        .generator
        .as_ref()
        .ok_or_else(|| refuse(404, "the model does not generate text", None))?;
    if prompt.is_empty() {
        return Err(bad("the prompt is empty", "prompt"));
    }
    let (sampling, steering) = (sampling!(model, common)?, common.steering(model));
    let penalties = common.penalties()?;
    let thinking = common.thinking()?;
    let sequence = common.sequence()?;
    let (prompt, visual) =
        crate::images::prepare_visual(&**generator, prompt, &images, model.info.context)
            .map_err(|e| bad(e.to_string(), "messages"))?;
    let logprobs = parse_logprobs(kind, common.logprobs.as_ref(), common.top_logprobs)?;
    let token_ids = common
        .return_tokens_as_token_ids
        .unwrap_or(model.return_tokens_as_token_ids);
    let echo = echo.map(|mut e| {
        if e.text.is_some() {
            e.echo_top = logprobs;
        }
        e.first_token = model.tokens.decode_raw(&prompt[..1]);
        e.first_id = token_ids.then_some(prompt[0]);
        e
    });
    let prompt_logprobs = echo.as_ref().and_then(EchoPrompt::need_top);
    let max_tokens = match (common.max_tokens, prompt_logprobs.is_some()) {
        (Some(0), true) if prompt.len() <= model.info.context => 0,
        _ => budget(model, prompt.len(), common.max_tokens, "max_tokens")?,
    };
    let min_tokens = common.min_tokens.unwrap_or(0);
    if min_tokens > max_tokens {
        return Err(bad("min_tokens must not exceed max_tokens", "min_tokens"));
    }
    let params = Params {
        steering: steering.map_err(|(msg, field)| bad(msg, field))?,
        max_tokens,
        min_tokens,
        stop: common.stop.map(wire::Strings::list).unwrap_or_default(),
        format: common.response_format.and_then(ResponseFormat::format),
        raw: parsing.parser.is_some(),
        sampling,
        penalties,
        thinking,
        sequence,
        loop_guard: common.loop_guard.clone().unwrap_or_default(),
        starts_thinking: parsing.thinking,
        starts_content: parsing.content,
        logprobs,
        prompt_logprobs,
        tool_choice: parsing.guide_choice.clone(),
        tools: std::mem::take(&mut parsing.tool_specs),
        parallel_tool_calls: parsing.parallel_tools,
        thinking_budget: parsing.thinking_budget,
        cancel: Some(cancel.clone()),
    };
    let (sink, steps) = mpsc::channel();
    let prompt_tokens = prompt.len();
    let (id, route) = fresh_id(kind);
    let (each, ask) = sender(sink, ask, cancel.clone());
    let (each, meter) = crate::watch_steps(&id, route, &model.info.name, prompt_tokens, each);
    generator
        .generate_visual(prompt, visual, params, Box::new(each))
        .map_err(|e| match e.downcast_ref::<Refused>() {
            Some(why) => bad(why.0.clone(), why.1),
            None => refuse(500, e.to_string(), None),
        })?;
    Ok(Started {
        kind,
        id,
        model: echoed,
        prompt_tokens,
        stats: meter.admit(),
        stream: common.stream,
        usage: common.stream_options.is_some_and(|o| o.include_usage),
        logprobs: logprobs.is_some(),
        token_ids,
        echo,
        parsing,
        steps,
        ask,
        cancel,
    })
}

fn complete(
    model: &Model,
    request: &Request,
    ctx: (Option<Ask>, Cancel),
) -> Result<Started, Refusal> {
    let (c, echoed): (Completion, _) = wire::parse_llm(model, request)?;
    let echo_on = c.echo.unwrap_or(false);
    let prompt_top = parse_prompt_lp(c.prompt_logprobs.as_ref())?;
    let shows_prompt = echo_on || prompt_top.is_some();
    let mut parsing = Parsing {
        parallel_tools: true,
        ..Parsing::default()
    };
    let (prompt, prompt_text) = match c.prompt {
        Prompt::Ids(ids) => {
            let text = echo_on.then(|| model.tokens.decode_raw(&ids));
            (ids, text)
        }
        Prompt::Text(texts) => match texts.list().as_slice() {
            [text] => {
                let aug = match &model.recall {
                    Some(rec) if !shows_prompt => rec.augment_prompt(text),
                    _ => std::borrow::Cow::Borrowed(text.as_str()),
                };
                let text = aug.as_ref();
                let parser = model.chat.as_ref().and_then(|ch| ch.response());
                parsing.thinking = parser.is_some_and(|p| p.starts_thinking(text));
                let ids = model
                    .tokens
                    .encode_prompt(text)
                    .map_err(|e| bad(e.to_string(), "prompt"))?;
                (ids, echo_on.then(|| text.to_string()))
            }
            _ => return Err(bad("give one prompt per request", "prompt")),
        },
    };
    let echo = shows_prompt.then(|| EchoPrompt::new(prompt_text, prompt_top));
    start(
        model,
        (Kind::Text, echoed),
        (prompt, vec![]),
        c.common,
        echo,
        parsing,
        ctx,
    )
}

fn chat(model: &Model, request: &Request, ctx: (Option<Ask>, Cancel)) -> Result<Started, Refusal> {
    let (mut c, echoed): (Chat, _) = wire::parse_llm(model, request)?;
    let given_tools = c.messages.tools.as_deref().unwrap_or(&[]);
    let allowed_tools: Vec<String> = given_tools
        .iter()
        .map(|t| t.function.name.clone())
        .collect();
    let (allow_tools, tool_choice) = match &c.tool_choice {
        Some(choice) => choice.resolve(given_tools)?,
        None => (true, ToolChoice::Auto),
    };
    let tool_specs = if allow_tools {
        given_tools
            .iter()
            .map(|t| ToolSpec {
                name: t.function.name.clone(),
                parameters: t.function.parameters.clone(),
                strict: t.function.strict.unwrap_or(false),
            })
            .collect()
    } else {
        Vec::new()
    };
    let guided = !matches!(c.common.response_format, None | Some(ResponseFormat::Text));
    if tool_choice != ToolChoice::Auto && guided {
        return Err(bad(
            "`tool_choice` cannot force a tool call with `response_format`",
            "tool_choice",
        ));
    }
    let mut parser = model.chat.as_ref().and_then(|ch| ch.response().cloned());
    let has_tools = allow_tools && !given_tools.is_empty();
    if has_tools && parser.as_ref().is_none_or(|p| !p.supports_tools()) {
        return Err(bad("this model does not support tool calling", "tools"));
    }
    let (mut prompt, images, thinking_budget, think_on) = crate::render(
        model,
        c.messages,
        (allow_tools, guided),
        &tool_choice,
        c.thinking_budget,
        &mut parser,
    )?;
    let (thinking, content, forced_prefix, guide_choice) =
        force_prefix(model, parser.as_ref(), &mut prompt, &tool_choice)?;
    let prompt = model
        .tokens
        .encode_chat(&prompt)
        .map_err(|e| bad(e.to_string(), "messages"))?;
    c.common.max_tokens = c.max_completion_tokens.or(c.common.max_tokens);
    let control_close = if think_on {
        crate::control_close_ids(model.tokens.as_ref(), parser.as_ref())
    } else {
        Vec::new()
    };
    let parsing = Parsing {
        parser,
        tools: has_tools,
        parallel_tools: c.parallel_tool_calls.unwrap_or(true),
        thinking,
        content,
        tool_choice,
        guide_choice,
        tool_specs,
        allowed_tools,
        forced_prefix,
        control_close,
        thinking_budget,
    };
    start(
        model,
        (Kind::Chat, echoed),
        (prompt, images),
        c.common,
        None,
        parsing,
        ctx,
    )
}

impl Started {
    /// One choice: whole text, or a piece of a stream.
    fn choice(
        &self,
        text: &str,
        end: Option<Finish>,
        logprobs: &[StepLogprob],
        parsed: ParsedResponse,
    ) -> Result<Value, Refusal> {
        let reason = end.map(|f| finish(f, false));
        let lp = format_logprobs(self.kind, self.logprobs, self.token_ids, logprobs);
        match (self.kind, self.stream) {
            (Kind::Text, _) => {
                Ok(json!({"index": 0, "text": text, "logprobs": lp, "finish_reason": reason}))
            }
            (Kind::Chat, false) => self.chat_choice(text, end, lp, parsed),
            (Kind::Chat, true) => {
                let delta = match text.is_empty() {
                    true => json!({}),
                    false => json!({"content": text}),
                };
                Ok(self.delta_choice(delta, reason, lp))
            }
        }
    }

    fn delta_choice(&self, delta: Value, reason: Option<&str>, logprobs: Value) -> Value {
        json!({"index": 0, "delta": delta, "logprobs": logprobs, "finish_reason": reason})
    }

    fn chat_choice(
        &self,
        text: &str,
        end: Option<Finish>,
        logprobs: Value,
        parsed: ParsedResponse,
    ) -> Result<Value, Refusal> {
        let Some(parser) = &self.parsing.parser else {
            return Ok(json!({
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "logprobs": logprobs,
                "finish_reason": end.map(|f| finish(f, false)),
            }));
        };
        let p = &self.parsing;
        let parsed = if p.control_close.is_empty() {
            parser.parse_in(
                text,
                p.tools,
                p.thinking,
                p.content,
                end == Some(Finish::Stop),
            )
        } else {
            parsed
        };
        let limit = match self.parsing.parallel_tools {
            true => parsed.tool_calls.len(),
            false => 1.min(parsed.tool_calls.len()),
        };
        let (calls, cut) = (&parsed.tool_calls[..limit], end == Some(Finish::Length));
        let chosen = check_calls(&p.tool_choice, &p.allowed_tools, calls, cut)?;
        let called = !chosen.is_empty();
        let mut msg = Map::new();
        msg.insert("role".into(), json!("assistant"));
        let content = match (called, parsed.content.is_empty()) {
            (true, true) => Value::Null,
            _ => Value::String(parsed.content),
        };
        msg.insert("content".into(), content);
        if !parsed.commentary.is_empty() {
            msg.insert("commentary".into(), Value::String(parsed.commentary));
        }
        if !parsed.reasoning.is_empty() {
            msg.insert("reasoning_content".into(), Value::String(parsed.reasoning));
        }
        if called {
            let calls: Vec<Value> = chosen.iter().map(|c| format_call(c, None)).collect();
            msg.insert("tool_calls".into(), Value::Array(calls));
        }
        Ok(json!({
            "index": 0,
            "message": Value::Object(msg),
            "logprobs": logprobs,
            "finish_reason": end.map(|f| finish(f, called)),
        }))
    }

    /// Formats a response body with optional `usage`.
    fn body(&self, choices: Value, usage: Option<&Usage>) -> Value {
        let mut body = json!({
            "id": self.id,
            "object": object(self.kind, self.stream),
            "created": wire::now(),
            "model": self.model,
            "choices": choices,
        });
        if let Some(counts) = usage {
            body["usage"] = crate::echo::completion_usage(self.prompt_tokens, counts);
        }
        // Without usage, the finish choice ends the stream.
        let last =
            usage.is_some() || (!self.usage && body["choices"][0]["finish_reason"].is_string());
        if last && let Some(timings) = self.stats.report(self.prompt_tokens) {
            body["timings"] = timings;
        }
        body
    }

    /// Waits for the end and answers in one body.
    fn whole(self, peer: &Peer) -> Response {
        if let Some(echo) = &self.echo {
            return match echo.collect_whole(&self.steps, peer, self.logprobs, finish) {
                Ok((choice, usage)) => {
                    Response::json(200, &self.body(json!([choice]), Some(&usage)))
                }
                Err(err) => step_refusal(err).into(),
            };
        }
        let p = &self.parsing;
        let flags = (p.control_close.as_slice(), p.tools, p.thinking, p.content);
        let (text, finish, usage, logprobs, parsed) = match collect_steps(
            &self.steps,
            peer,
            p.parser.as_ref(),
            flags,
            &p.forced_prefix,
        ) {
            Ok(got) => got,
            Err(err) => return step_refusal(err).into(),
        };
        let choice = match self.choice(&text, Some(finish), &logprobs, parsed) {
            Ok(choice) => choice,
            Err(refused) => return refused.into(),
        };
        Response::json(200, &self.body(json!([choice]), Some(&usage)))
    }

    /// Sends each step as a chunk, then `[DONE]`.
    fn forward(self, out: &mpsc::Sender<String>) {
        let send = |v: Value| out.send(v.to_string()).is_ok();
        if self.kind == Kind::Chat
            && let Some(parser) = self.parsing.parser.clone()
        {
            self.forward_parsed(&parser, out);
            return;
        }
        if self.kind == Kind::Chat {
            let delta = json!([{"index": 0, "delta": {"role": "assistant", "content": ""},
                "logprobs": null, "finish_reason": null}]);
            if !send(self.body(delta, None)) {
                return;
            }
        }
        let mut step_lp: Vec<StepLogprob> = Vec::new();
        let mut prompt_lp: Vec<StepLogprob> = Vec::new();
        let mut echo_sent = false;
        let (mut text_off, mut held) = (0usize, Vec::new());
        let mut spec = None;
        while let Some(step) = recv_step(&self.steps, || self.cancel.is_set()) {
            if let Step::PromptLogprobs(chunk) = step {
                prompt_lp.extend(chunk);
                continue;
            }
            let Some(step) = take_meta(step, &mut step_lp, &mut spec) else {
                continue;
            };
            let (text, end) = match step {
                Step::Error { message, retryable } => {
                    return self.done(out, Some(step_refusal(Some((message, retryable))).body()));
                }
                Step::Token { text, .. } | Step::Text { text, .. } if text.is_empty() => continue,
                Step::Token { text, .. } | Step::Text { text, .. } => (text, None),
                Step::Done {
                    text,
                    finish,
                    tokens,
                    cached,
                } => (text, Some((finish, (tokens, 0, cached, spec.take())))),
                _ => continue,
            };
            if !echo_sent && let Some(echo) = &self.echo {
                echo_sent = true;
                let (chunk, off) = echo.stream_chunk(&prompt_lp);
                text_off = off;
                if !send(self.body(json!([chunk]), None)) {
                    return;
                }
            }
            let chunk_lps = if text.is_empty() {
                Vec::new()
            } else {
                std::mem::take(&mut step_lp)
            };
            let mut choice = match self.choice(
                &text,
                end.as_ref().map(|(f, _)| *f),
                &chunk_lps,
                ParsedResponse::default(),
            ) {
                Ok(choice) => choice,
                Err(refused) => return self.done(out, Some(refused.body())),
            };
            crate::echo::stream_offsets(&mut choice, text_off, &chunk_lps, &mut held);
            text_off += text.chars().count();
            if !send(self.body(json!([choice]), None)) {
                return;
            }
            if let Some((_, usage)) = end {
                if self.usage {
                    send(self.body(json!([]), Some(&usage)));
                }
                return self.done(out, None);
            }
        }
        // The steps stopped before `Done`.
        if !self.cancel.is_set() {
            self.done(out, Some(refuse(500, STOPPED, None).body()));
        }
    }

    /// Streams parsed content, reasoning and tool calls.
    fn forward_parsed(&self, parser: &ResponseParser, out: &mpsc::Sender<String>) {
        let send = |v: Value| out.send(v.to_string()).is_ok();
        let forced = self.parsing.tool_choice != ToolChoice::Auto;
        let send_role = || {
            let init = json!([{"index": 0, "delta": {"role": "assistant", "content": ""},
                "logprobs": null, "finish_reason": null}]);
            send(self.body(init, None))
        };
        let mut role_sent = !forced;
        if role_sent && !send_role() {
            return;
        }
        let mut send_delta = |delta: Value, reason: Option<&str>, lps: &[StepLogprob]| -> bool {
            if !role_sent {
                if !send_role() {
                    return false;
                }
                role_sent = true;
            }
            let lp = format_logprobs(self.kind, self.logprobs, self.token_ids, lps);
            let choice = self.delta_choice(delta, reason, lp);
            send(self.body(json!([choice]), None))
        };
        let p = &self.parsing;
        let check = |name: &str, n| drop_call(&p.tool_choice, &p.allowed_tools, name, n);
        let mut stream = if p.control_close.is_empty() {
            parser.stream_with(p.tools, p.thinking, p.content)
        } else {
            parser.stream_control(p.tools, p.thinking, p.content)
        };
        let mut fed = Fed::default();
        let mut pending_content: Vec<String> = Vec::new();
        let mut calls = 0usize;
        let mut active_call: Option<usize> = None;
        let mut suppress_call = false;
        let mut seen = 0usize;
        if !p.forced_prefix.is_empty() {
            fed.feed(&mut stream, Some(0), &p.forced_prefix, None, false);
        }
        let mut step_lp: Vec<StepLogprob> = Vec::new();
        let mut spec = None;
        while let Some(step) = recv_step(&self.steps, || self.cancel.is_set()) {
            let Some(step) = take_meta(step, &mut step_lp, &mut spec) else {
                continue;
            };
            if let Step::Error { message, retryable } = step {
                return self.done(out, Some(step_refusal(Some((message, retryable))).body()));
            }
            let (tok, text, end, control) = next_step(step, &mut seen, &p.control_close);
            fed.feed(&mut stream, tok, &text, end.map(|e| e.0), control);
            for event in fed.events.drain(..) {
                let delta = match event {
                    ResponseEvent::Content(s) => {
                        if forced && calls == 0 {
                            pending_content.push(s);
                            continue;
                        }
                        json!({"content": s})
                    }
                    ResponseEvent::Commentary(s) => json!({"commentary": s}),
                    ResponseEvent::Reasoning(s) => json!({"reasoning_content": s}),
                    ResponseEvent::ToolCall(tc) => {
                        if !self.parsing.parallel_tools && calls > 0 {
                            continue;
                        }
                        match check(&tc.function.name, calls) {
                            Ok(true) => continue,
                            Ok(false) => {}
                            Err(refused) => return self.done(out, Some(refused.body())),
                        }
                        for held in pending_content.drain(..) {
                            if !send_delta(json!({"content": held}), None, &[]) {
                                return;
                            }
                        }
                        let chunk = format_call(&tc, Some(calls));
                        calls += 1;
                        json!({"tool_calls": [chunk]})
                    }
                    ResponseEvent::ToolCallStart { id, kind, name } => {
                        let dropped = match check(&name, calls) {
                            Ok(dropped) => dropped,
                            Err(refused) => return self.done(out, Some(refused.body())),
                        };
                        if dropped || (!self.parsing.parallel_tools && calls > 0) {
                            suppress_call = true;
                            continue;
                        }
                        for held in pending_content.drain(..) {
                            if !send_delta(json!({"content": held}), None, &[]) {
                                return;
                            }
                        }
                        suppress_call = false;
                        let idx = calls;
                        calls += 1;
                        active_call = Some(idx);
                        let cid = id.unwrap_or_else(next_call_id);
                        json!({"tool_calls": [{
                            "index": idx,
                            "id": cid,
                            "type": kind,
                            "function": {"name": name, "arguments": ""},
                        }]})
                    }
                    ResponseEvent::ToolCallArgs(args) => {
                        if suppress_call || args.is_empty() {
                            continue;
                        }
                        let Some(idx) = active_call else {
                            continue;
                        };
                        json!({"tool_calls": [{
                            "index": idx,
                            "function": {"arguments": args},
                        }]})
                    }
                    ResponseEvent::ToolCallEnd => {
                        active_call = None;
                        suppress_call = false;
                        continue;
                    }
                };
                let chunk_lps = std::mem::take(&mut step_lp);
                if !send_delta(delta, None, &chunk_lps) {
                    return;
                }
            }
            if let Some((reason, tokens, cached)) = end {
                if forced && calls == 0 && reason != Finish::Length {
                    return self.done(out, Some(missing_call(&p.tool_choice).body()));
                }
                let chunk_lps = std::mem::take(&mut step_lp);
                if !send_delta(json!({}), Some(finish(reason, calls > 0)), &chunk_lps) {
                    return;
                }
                if self.usage {
                    let u = (tokens, fed.reasoning.min(tokens), cached, spec.take());
                    send(self.body(json!([]), Some(&u)));
                }
                return self.done(out, None);
            }
        }
        if !self.cancel.is_set() {
            self.done(out, Some(refuse(500, STOPPED, None).body()));
        }
    }

    /// Releases any profile hold, then sends `last` and `[DONE]`.
    fn done(&self, out: &mpsc::Sender<String>, last: Option<Value>) {
        self.ask.release();
        if let Some(v) = last {
            let _ = out.send(v.to_string());
        }
        let _ = out.send("[DONE]".into());
    }

    fn respond(self, peer: &Peer) -> Response {
        if !self.stream {
            return self.whole(peer);
        }
        let (out, events) = mpsc::channel();
        let guard = (self.ask.clone(), CancelGuard(self.cancel.clone()));
        std::thread::spawn(move || self.forward(&out));
        Response {
            status: 200,
            body: Body::Events(crate::http::Events::guarded(events, guard)),
        }
    }
}

/// The error when steps end before `Done`.
pub(crate) const STOPPED: &str = "the inference worker stopped";

/// Asks to profile launches while the answer runs.
const PROFILE: &str = "x-tessera-profile";

/// Reports whether `prompt` starts inside thinking or framed content.
pub(crate) fn prompt_state(parser: Option<&ResponseParser>, prompt: &str) -> (bool, bool) {
    let thinking = parser.is_some_and(|p| p.starts_thinking(prompt));
    (
        thinking,
        !thinking && parser.is_some_and(|p| p.starts_content(prompt)),
    )
}

/// Forces a tool call prefix when guides are absent.
pub(crate) fn force_prefix(
    model: &Model,
    parser: Option<&ResponseParser>,
    prompt: &mut String,
    choice: &ToolChoice,
) -> Result<(bool, bool, String, ToolChoice), Refusal> {
    let (mut thinking, content) = prompt_state(parser, prompt);
    if *choice == ToolChoice::Auto || model.generator.as_ref().is_none_or(|g| g.supports_guides()) {
        return Ok((thinking, content, String::new(), choice.clone()));
    }
    let name = match choice {
        ToolChoice::Function(n) => Some(n.as_str()),
        ToolChoice::Required | ToolChoice::Auto => None,
    };
    let cannot = || bad("this model cannot force a tool call", "tool_choice");
    let open = parser
        .and_then(|p| p.call_prefix_for(name, thinking, content))
        .ok_or_else(cannot)?;
    let shown = match (name, model.chat.as_ref(), parser) {
        (Some(n), Some(chat), Some(p)) => {
            let data = chat
                .data(n)
                .map_err(|e| bad(e.to_string(), "tool_choice"))?;
            p.call_prefix_for(Some(&data), thinking, content)
                .ok_or_else(cannot)?
        }
        _ => open.clone(),
    };
    if thinking {
        let close = parser
            .and_then(|p| p.markers().think_close.into_iter().next())
            .ok_or_else(cannot)?;
        let framed = parser.is_some_and(ResponseParser::has_framed_content);
        *prompt += &match framed {
            true => close.into(),
            false => format!("\n{close}\n\n"),
        };
        thinking = false;
    }
    prompt.push_str(&shown);
    Ok((thinking, content, open, ToolChoice::Auto))
}

/// Error when a required tool call is absent.
pub(crate) fn missing_call(choice: &ToolChoice) -> Refusal {
    let msg = match choice {
        ToolChoice::Function(name) => format!("model did not call required tool `{name}`"),
        _ => "model did not produce the required tool call".into(),
    };
    refuse(500, msg, None)
}

/// Validates one called tool name against `choice`.
pub(crate) fn check_call_name(
    choice: &ToolChoice,
    allowed: &[String],
    name: &str,
) -> Result<(), Refusal> {
    match choice {
        ToolChoice::Auto => Ok(()),
        ToolChoice::Required if allowed.iter().any(|t| t == name) => Ok(()),
        ToolChoice::Required => Err(refuse(
            500,
            format!("model called undeclared tool `{name}`"),
            None,
        )),
        ToolChoice::Function(want) if name == want => Ok(()),
        ToolChoice::Function(want) => {
            let msg = format!("model called `{name}` instead of required tool `{want}`");
            Err(refuse(500, msg, None))
        }
    }
}

/// True to drop a refused call after `calls` allowed ones.
pub(crate) fn drop_call(
    choice: &ToolChoice,
    allowed: &[String],
    name: &str,
    calls: usize,
) -> Result<bool, Refusal> {
    match check_call_name(choice, allowed, name) {
        Ok(()) => Ok(false),
        Err(_) if calls > 0 => Ok(true),
        Err(refused) => Err(refused),
    }
}

/// The calls `choice` allows. A `cut` answer may lack one.
pub(crate) fn check_calls(
    choice: &ToolChoice,
    allowed: &[String],
    calls: &[ToolCall],
    cut: bool,
) -> Result<Vec<ToolCall>, Refusal> {
    let mut kept = Vec::new();
    for call in calls {
        let auto = *choice == ToolChoice::Auto;
        if auto || !drop_call(choice, allowed, &call.function.name, kept.len())? {
            kept.push(call.clone());
        }
    }
    if *choice != ToolChoice::Auto && kept.is_empty() && !cut {
        return Err(missing_call(choice));
    }
    Ok(kept)
}

/// A hold on the profile count, if `request` asks.
pub(crate) fn ask(model: &Model, request: &Request) -> Result<Option<Ask>, Refusal> {
    let Some(value) = request.header(PROFILE).filter(|v| *v != "0") else {
        return Ok(None);
    };
    match (&model.asks, value) {
        (Some(asks), "1") => Ok(Some(asks.hold())),
        (Some(_), _) => Err(bad(format!("{PROFILE} must be 0 or 1"), PROFILE)),
        (None, _) => Err(bad(
            "start the server with TESSERA_PROFILE=dynamic",
            PROFILE,
        )),
    }
}

pub(crate) fn completions(slot: &Slot, request: &Request) -> Response {
    let cancel = request.peer.cancel();
    match with_model(slot, |m| complete(m, request, (ask(m, request)?, cancel))) {
        Ok(started) => started.respond(&request.peer),
        Err(refused) => refused.into(),
    }
}

pub(crate) fn chat_completions(slot: &Slot, request: &Request) -> Response {
    let cancel = request.peer.cancel();
    match with_model(slot, |m| chat(m, request, (ask(m, request)?, cancel))) {
        Ok(started) => started.respond(&request.peer),
        Err(refused) => refused.into(),
    }
}

/// Drains `steps` into text, finish, usage, logprobs and reply.
pub(crate) fn collect_steps(
    steps: &mpsc::Receiver<Step>,
    peer: &Peer,
    parser: Option<&ResponseParser>,
    (control_close, tools, thinking, content): (&[u32], bool, bool, bool),
    forced_prefix: &str,
) -> Result<(String, Finish, Usage, Vec<StepLogprob>, ParsedResponse), crate::echo::StepErr> {
    let mut text = forced_prefix.to_string();
    let mut stream = parser.map(|p| {
        if control_close.is_empty() {
            p.stream_with(tools, thinking, content)
        } else {
            p.stream_control(tools, thinking, content)
        }
    });
    let mut fed = Fed::default();
    let mut events = Vec::new();
    let mut seen = 0usize;
    let mut logprobs = Vec::new();
    let mut spec = None;
    if !forced_prefix.is_empty()
        && let Some(s) = &mut stream
    {
        fed.feed(s, Some(0), forced_prefix, None, false);
        fed.events.clear();
    }
    while let Some(step) = recv_step(steps, || peer.disconnected()) {
        let Some(step) = take_meta(step, &mut logprobs, &mut spec) else {
            continue;
        };
        if let Step::Error { message, retryable } = step {
            return Err(Some((message, retryable)));
        }
        let (tok, piece, end, control) = next_step(step, &mut seen, control_close);
        if let Some(s) = &mut stream {
            fed.events.clear();
            fed.feed(s, tok, &piece, end.map(|e| e.0), control);
            events.append(&mut fed.events);
        }
        text += &piece;
        if let Some((finish, tokens, cached)) = end {
            let mut parsed = tessera_chat::parse_events(events);
            if finish == Finish::Stop
                && stream
                    .as_ref()
                    .is_some_and(|s| s.unclosed_initial_thinking())
            {
                fed.reasoning = 0;
                if let Some(p) = parser {
                    parsed = p.parse_in(&text, tools, false, content, false);
                }
            }
            let usage = (tokens, fed.reasoning.min(tokens), cached, spec);
            return Ok((text, finish, usage, logprobs, parsed));
        }
    }
    Err(None)
}
