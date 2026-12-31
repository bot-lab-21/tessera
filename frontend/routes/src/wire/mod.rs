//! Request bodies, their checks, and the OpenAI error object.

mod embed;
#[cfg(test)]
mod embed_test;
#[cfg(test)]
mod wire_test;

use crate::http::{Request, Response};
use crate::{Model, thinking_budget};
pub(crate) use embed::parse_embeddings;
use serde::Deserialize;
use serde::de::{self, DeserializeOwned};
use serde_json::{Map, Value, json};
use std::hash::{BuildHasher, RandomState};
use std::time::{SystemTime, UNIX_EPOCH};
use tessera_chat::{FunctionCall, Message, ToolCall};
use tessera_engine::Penalties;
use tessera_tasks::api::{Format, ToolChoice as TaskToolChoice};
use tessera_tasks::scopes::{Boost, Sequence, Thinking};

/// Why a request was refused, in OpenAI's error format.
#[derive(Debug)]
pub struct Refusal {
    pub(crate) status: u16,
    pub(crate) message: String,
    pub(crate) param: Option<String>,
}

impl Refusal {
    pub(crate) fn body(&self) -> Value {
        let kind = match self.status {
            404 => "NotFoundError",
            503 => "ServiceUnavailableError",
            500 => "InternalServerError",
            _ => "BadRequestError",
        };
        json!({"error": {
            "message": self.message,
            "type": kind,
            "param": self.param,
            "code": self.status,
        }})
    }
}

impl From<Refusal> for Response {
    fn from(refused: Refusal) -> Response {
        Response::json(refused.status, &refused.body())
    }
}

pub fn refuse(status: u16, message: impl Into<String>, param: Option<&str>) -> Refusal {
    Refusal {
        status,
        message: message.into(),
        param: param.map(str::to_string),
    }
}

pub fn bad(message: impl Into<String>, param: &str) -> Refusal {
    refuse(400, message, Some(param))
}

/// Seconds since 1970, for `created`.
pub(crate) fn now() -> u64 {
    let since = SystemTime::now().duration_since(UNIX_EPOCH);
    since.map_or(0, |d| d.as_secs())
}

/// An id that starts with `prefix`, then 128 random bits.
pub(crate) fn next_id(prefix: &str) -> String {
    let keys = RandomState::new();
    let [a, b] = [0u8, 1].map(|half| keys.hash_one(half));
    format!("{prefix}_{a:016x}{b:016x}")
}

/// Whether `value` changes nothing. `None`: an unknown field.
fn neutral(key: &str, value: &Value) -> Option<bool> {
    let numbers: &[f64] = match key {
        "user" | "prompt_cache_key" | "safety_identifier" | "client_metadata" => return Some(true),
        "n" | "best_of" => &[1.0],
        "echo" | "store" => return Some(value.is_null() || *value == json!(false)),
        "metadata" => return Some(value.is_null() || *value == json!({})),
        "service_tier" => {
            return Some(value.is_null() || ["auto", "default"].map(Value::from).contains(value));
        }
        "modalities" => return Some(value.is_null() || *value == json!(["text"])),
        "tools" | "functions" => return Some(value.is_null() || *value == json!([])),
        "tool_choice" => {
            return Some(value.is_null() || ["none", "auto"].map(Value::from).contains(value));
        }
        "encoding_format" => return Some(value.is_null() || *value == json!("float")),
        "dimensions" => return Some(value.is_null()),
        _ => return None,
    };
    Some(value.is_null() || value.as_f64().is_some_and(|v| numbers.contains(&v)))
}

/// Fields a body names that every route ignores.
pub(crate) type Bag = Map<String, Value>;

/// A body that bags the fields it does not read.
pub(crate) trait Bagged {
    /// The top bag, and the paths of nested unknown fields.
    fn bags(&self) -> (&Bag, Vec<String>);
}

/// The keys of `bag`, under `path`.
pub(crate) fn paths(path: &str, bag: &Bag) -> impl Iterator<Item = String> {
    bag.keys().map(move |k| format!("{path}.{k}"))
}

/// The body as one JSON object.
pub(crate) fn object(body: &[u8]) -> Result<Map<String, Value>, Refusal> {
    serde_json::from_slice(body).map_err(|e| refuse(400, e.to_string(), None))
}

/// Validates `got` with `accept`, returning the echoed model name.
fn check_model(
    model: &Model,
    got: Option<&Value>,
    accept: impl FnOnce(&str) -> bool,
) -> Result<String, Refusal> {
    match got {
        None | Some(Value::Null) => Ok(model.info.name.clone()),
        Some(Value::String(m)) if accept(m) => Ok(m.clone()),
        Some(m) => {
            let m = m.as_str().map_or_else(|| m.to_string(), str::to_string);
            Err(refuse(
                404,
                format!("The model `{m}` does not exist."),
                Some("model"),
            ))
        }
    }
}

/// The body, for this model only.
pub(crate) fn parse<T: DeserializeOwned + Bagged>(
    model: &Model,
    body: &[u8],
) -> Result<T, Refusal> {
    let body = object(body)?;
    check_model(model, body.get("model"), |m| m == model.info.name)?;
    fields(model, body)
}

/// The body, accepting this model or its LLM companion.
pub(crate) fn parse_llm<T: DeserializeOwned + Bagged>(
    model: &Model,
    request: &Request,
) -> Result<(T, String), Refusal> {
    let body = object(&request.body)?;
    let query = request
        .unique_query_param("model")
        .map_err(|_| bad("conflicting `model` query parameters", "model"))?;
    let body_model = body.get("model");
    if let (Some(q), Some(Value::String(b))) = (&query, body_model)
        && q != b
    {
        return Err(bad("query and body `model` parameters disagree", "model"));
    }
    let qval = query.map(Value::String);
    let asked = match body_model {
        None | Some(Value::Null) => qval.as_ref(),
        some => some,
    };
    let name = check_model(model, asked, |m| model.accepts_llm(m))?;
    Ok((fields(model, body)?, name))
}

/// Validates unknown fields in `top` and `nested` against `model.strict`.
pub(crate) fn check_bag(model: &Model, top: &Bag, nested: Vec<String>) -> Result<(), Refusal> {
    let mut unknown = Vec::new();
    for (key, value) in top {
        match neutral(key, value) {
            _ if key == "model" => {}
            Some(true) => {}
            Some(false) => {
                return Err(bad(
                    format!("`{key}`: only its neutral value is supported"),
                    key,
                ));
            }
            None => unknown.push(key.clone()),
        }
    }
    unknown.extend(nested);
    match (unknown.first(), model.strict) {
        (None, _) => Ok(()),
        (Some(first), true) => Err(bad(format!("`{first}` is not supported"), first)),
        (Some(_), false) => {
            eprintln!("tessera-serve: ignored fields: {}", unknown.join(", "));
            Ok(())
        }
    }
}

/// The body's fields. Unknown fields warn, or refuse if strict.
pub(crate) fn fields<T: DeserializeOwned + Bagged>(
    model: &Model,
    body: Map<String, Value>,
) -> Result<T, Refusal> {
    let parsed: T = serde_json::from_value(Value::Object(body))
        .map_err(|e| refuse(400, e.to_string(), None))?;
    let (top, nested) = parsed.bags();
    check_bag(model, top, nested)?;
    Ok(parsed)
}

/// One string, or a list of strings.
#[derive(Deserialize)]
#[serde(untagged)]
pub(crate) enum Strings {
    One(String),
    Many(Vec<String>),
}

impl Strings {
    pub(crate) fn list(self) -> Vec<String> {
        match self {
            Strings::One(s) => vec![s],
            Strings::Many(v) => v,
        }
    }
}

#[derive(Deserialize)]
pub(crate) struct StreamOptions {
    #[serde(default, deserialize_with = "nullable")]
    pub(crate) include_usage: bool,
    #[serde(flatten)]
    extra: Bag,
}

/// The required shape of an answer.
#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(crate) enum ResponseFormat {
    Text,
    JsonObject,
    JsonSchema { json_schema: JsonSchema },
}

impl ResponseFormat {
    /// The answer's shape. `None` allows any JSON.
    pub(crate) fn format(self) -> Option<Format> {
        match self {
            ResponseFormat::Text => None,
            ResponseFormat::JsonObject => Some(Format::Object),
            ResponseFormat::JsonSchema { json_schema } => {
                Some(Format::Schema(json_schema.schema.unwrap_or(json!({}))))
            }
        }
    }
}

/// A named schema. Answers always follow it, `strict` or not.
#[derive(Deserialize)]
pub(crate) struct JsonSchema {
    pub(crate) schema: Option<Value>,
    #[serde(rename = "name")]
    _name: Option<String>,
    #[serde(rename = "description")]
    _description: Option<String>,
    #[serde(rename = "strict")]
    _strict: Option<bool>,
    #[serde(flatten)]
    extra: Bag,
}

/// Fields completions and chat share.
#[derive(Deserialize)]
pub(crate) struct Common {
    pub(crate) steering_profile: Option<String>,
    pub(crate) steering_scale: Option<f64>,
    pub(crate) max_tokens: Option<usize>,
    pub(crate) min_tokens: Option<usize>,
    #[serde(default, deserialize_with = "nullable")]
    pub(crate) stream: bool,
    pub(crate) stream_options: Option<StreamOptions>,
    pub(crate) stop: Option<Strings>,
    pub(crate) response_format: Option<ResponseFormat>,
    pub(crate) temperature: Option<f32>,
    pub(crate) think_temperature: Option<f32>,
    pub(crate) top_p: Option<f32>,
    pub(crate) top_k: Option<i64>,
    pub(crate) min_p: Option<f32>,
    pub(crate) seed: Option<i64>,
    pub(crate) logprobs: Option<Value>,
    pub(crate) top_logprobs: Option<i64>,
    pub(crate) return_tokens_as_token_ids: Option<bool>,
    pub(crate) presence_penalty: Option<f32>,
    pub(crate) frequency_penalty: Option<f32>,
    pub(crate) repetition_penalty: Option<f32>,
    pub(crate) thinking_presence_penalty: Option<f32>,
    pub(crate) thinking_frequency_penalty: Option<f32>,
    pub(crate) think_end_boost: Option<Switch>,
    pub(crate) sequence_penalty: Option<Switch>,
    pub(crate) loop_guard: Option<tessera_loopguard::Ask>,
}

/// A spec string, or `false` for off.
#[derive(Deserialize)]
#[serde(untagged)]
pub(crate) enum Switch {
    Flag(bool),
    Spec(String),
}

impl Common {
    /// Validated logit penalties for this request.
    pub(crate) fn penalties(&self) -> Result<Penalties, Refusal> {
        let repetition = self.repetition_penalty.unwrap_or(1.0);
        if !repetition.is_finite() || repetition <= 0.0 {
            return Err(bad(
                "repetition_penalty must be positive",
                "repetition_penalty",
            ));
        }
        Ok(Penalties {
            presence: within(self.presence_penalty, "presence_penalty")?,
            frequency: within(self.frequency_penalty, "frequency_penalty")?,
            repetition,
        })
    }

    /// Validated changes inside a think block.
    pub(crate) fn thinking(&self) -> Result<Thinking, Refusal> {
        const KEY: &str = "think_end_boost";
        let boost = match &self.think_end_boost {
            None | Some(Switch::Flag(false)) => None,
            Some(Switch::Spec(s)) if s.trim() == "off" => None,
            Some(Switch::Spec(s)) => {
                Boost::parse(s).map_err(|e| bad(format!("{KEY}: {e}"), KEY))?
            }
            Some(Switch::Flag(true)) => {
                let why = r#"think_end_boost must be a string like "start=0.5x,per1k=2,max=10", "off" or false"#;
                return Err(bad(why, KEY));
            }
        };
        Ok(Thinking {
            presence: within(self.thinking_presence_penalty, "thinking_presence_penalty")?,
            frequency: within(
                self.thinking_frequency_penalty,
                "thinking_frequency_penalty",
            )?,
            boost,
        })
    }
    /// Validated penalties for copies of earlier runs.
    pub(crate) fn sequence(&self) -> Result<Sequence, Refusal> {
        const KEY: &str = "sequence_penalty";
        match &self.sequence_penalty {
            None | Some(Switch::Flag(false)) => Ok(Sequence::default()),
            Some(Switch::Spec(s)) if s.trim() == "off" => Ok(Sequence::default()),
            Some(Switch::Spec(s)) => {
                Sequence::parse(s).map_err(|e| bad(format!("{KEY}: {e}"), KEY))
            }
            Some(Switch::Flag(true)) => {
                let why = r#"sequence_penalty must be a string like "thinking=1:1.5:8:10,answer=1:1.5:8:10", "off" or false"#;
                Err(bad(why, KEY))
            }
        }
    }

    pub(crate) fn steering(
        &self,
        m: &Model,
    ) -> Result<tessera_engine::SteerSelection, (String, &'static str)> {
        m.steering
            .resolve(self.steering_profile.as_deref(), self.steering_scale)
    }

    fn nested(&self) -> Vec<String> {
        let options = self.stream_options.as_ref().map(|o| &o.extra);
        let mut out: Vec<String> =
            options.map_or_else(Vec::new, |bag| paths("stream_options", bag).collect());
        if let Some(ResponseFormat::JsonSchema { json_schema }) = &self.response_format {
            out.extend(paths("response_format.json_schema", &json_schema.extra));
        }
        out
    }
}

/// A penalty in [-2, 2]. Missing is 0.
fn within(v: Option<f32>, key: &str) -> Result<f32, Refusal> {
    match v.unwrap_or(0.0) {
        v if (-2.0..=2.0).contains(&v) => Ok(v),
        _ => Err(bad(format!("{key} must be in [-2, 2]"), key)),
    }
}

/// A prompt as ids, a text or texts.
#[derive(Deserialize)]
#[serde(untagged)]
pub(crate) enum Prompt {
    Ids(Vec<u32>),
    Text(Strings),
}

#[derive(Deserialize)]
pub(crate) struct Completion {
    pub(crate) prompt: Prompt,
    pub(crate) echo: Option<bool>,
    pub(crate) prompt_logprobs: Option<Value>,
    #[serde(flatten)]
    pub(crate) common: Common,
    #[serde(flatten)]
    extra: Bag,
}

impl Bagged for Completion {
    fn bags(&self) -> (&Bag, Vec<String>) {
        (&self.extra, self.common.nested())
    }
}

use crate::images::{ChatPart, decode_chat_parts};

#[derive(Deserialize)]
#[serde(untagged)]
pub(crate) enum Content {
    Text(String),
    Parts(Vec<ChatPart>),
}

#[derive(Deserialize)]
pub(crate) struct WireFunction {
    name: String,
    #[serde(default)]
    arguments: Value,
    #[serde(flatten)]
    extra: Bag,
}

#[derive(Deserialize)]
pub(crate) struct WireToolCall {
    id: Option<String>,
    #[serde(rename = "type")]
    kind: Option<String>,
    function: WireFunction,
    #[serde(flatten)]
    extra: Bag,
}

#[derive(Deserialize)]
pub(crate) struct Said {
    role: String,
    content: Option<Content>,
    reasoning: Option<String>,
    reasoning_content: Option<String>,
    commentary: Option<String>,
    tool_calls: Option<Vec<WireToolCall>>,
    tool_call_id: Option<String>,
    name: Option<String>,
    #[serde(flatten)]
    extra: Bag,
}

impl Said {
    pub(crate) fn into_message(self) -> Result<(Message, Vec<Vec<u8>>), Refusal> {
        let (content, parts, images) = match self.content {
            None => (None, None, Vec::new()),
            Some(Content::Text(text)) => (Some(text), None, Vec::new()),
            Some(Content::Parts(parts)) => decode_chat_parts(parts)?,
        };
        let tool_calls = match self.tool_calls {
            None => None,
            Some(calls) => {
                let mut out = Vec::with_capacity(calls.len());
                for call in calls {
                    out.push(call.into_call()?);
                }
                Some(out)
            }
        };
        let content = match (content, &parts, &tool_calls) {
            (None, None, None) => Some(String::new()),
            (None, None, Some(_)) if self.role == "assistant" => self.commentary,
            (other, _, _) => other,
        };
        Ok((
            Message {
                role: self.role,
                content,
                parts,
                reasoning: self.reasoning_content.or(self.reasoning),
                tool_calls,
                tool_call_id: self.tool_call_id,
                name: self.name,
            },
            images,
        ))
    }
}

impl WireToolCall {
    fn into_call(self) -> Result<ToolCall, Refusal> {
        let kind = self.kind.unwrap_or_else(|| "function".into());
        if kind != "function" {
            return Err(bad("tool call type must be \"function\"", "messages"));
        }
        let arguments = parse_args(self.function.arguments)?;
        Ok(ToolCall {
            id: self.id,
            kind,
            function: FunctionCall {
                name: self.function.name,
                arguments,
            },
        })
    }
}

pub(crate) fn parse_args(value: Value) -> Result<Value, Refusal> {
    match value {
        Value::Null => Ok(json!({})),
        Value::Object(map) => Ok(Value::Object(map)),
        Value::String(s) if s.trim().is_empty() => Ok(json!({})),
        Value::String(s) => match serde_json::from_str::<Value>(&s) {
            Ok(Value::Object(map)) => Ok(Value::Object(map)),
            Err(_) if s.trim_start().starts_with('{') => Ok(tessera_chat::repair_tool_args(&s)),
            _ => Err(bad("tool call arguments must be a JSON object", "messages")),
        },
        _ => Err(bad("tool call arguments must be a JSON object", "messages")),
    }
}

#[derive(Deserialize)]
pub(crate) struct ToolFunction {
    pub(crate) name: String,
    pub(crate) description: Option<String>,
    pub(crate) parameters: Option<Value>,
    pub(crate) strict: Option<bool>,
    #[serde(flatten)]
    extra: Bag,
}

#[derive(Deserialize)]
pub(crate) struct Tool {
    #[serde(rename = "type")]
    pub(crate) kind: String,
    pub(crate) function: ToolFunction,
    #[serde(flatten)]
    extra: Bag,
}

impl Tool {
    pub(crate) fn to_value(&self) -> Result<Value, Refusal> {
        if self.kind != "function" {
            return Err(bad("tool type must be \"function\"", "tools"));
        }
        if self.function.name.trim().is_empty() {
            return Err(bad("tool function name is empty", "tools"));
        }
        let mut func = Map::new();
        func.insert("name".into(), Value::String(self.function.name.clone()));
        if let Some(desc) = &self.function.description {
            func.insert("description".into(), Value::String(desc.clone()));
        }
        if let Some(params) = &self.function.parameters {
            func.insert("parameters".into(), params.clone());
        }
        Ok(json!({"type": "function", "function": Value::Object(func)}))
    }
}

#[derive(Deserialize)]
pub(crate) struct ToolChoice(Value);

impl ToolChoice {
    /// Resolves whether tools stay enabled and any forced choice.
    pub(crate) fn resolve(&self, tools: &[Tool]) -> Result<(bool, TaskToolChoice), Refusal> {
        if let Some(mode) = self.0.as_str() {
            return choice_mode(mode, tools.is_empty());
        }
        let Some(obj) = self.0.as_object() else {
            return Err(bad(
                "`tool_choice` must be a string or function object",
                "tool_choice",
            ));
        };
        let kind = obj.get("type").and_then(Value::as_str);
        let func = obj.get("function").and_then(Value::as_object);
        let name = func.and_then(|f| f.get("name")).and_then(Value::as_str);
        let extra = obj.keys().any(|k| k != "type" && k != "function")
            || func.is_some_and(|f| f.keys().any(|k| k != "name"));
        if kind != Some("function") || name.is_none_or(|n| n.trim().is_empty()) || extra {
            return Err(bad(
                "`tool_choice` object must be `{\"type\": \"function\", \"function\": {\"name\": ...}}`",
                "tool_choice",
            ));
        }
        let name = name.unwrap();
        if !tools.iter().any(|t| t.function.name == name) {
            return Err(bad(
                format!("tool `{name}` is not in `tools`"),
                "tool_choice",
            ));
        }
        Ok((true, TaskToolChoice::Function(name.to_string())))
    }
}

/// The tools switch and choice for a `tool_choice` string.
pub(crate) fn choice_mode(mode: &str, no_tools: bool) -> Result<(bool, TaskToolChoice), Refusal> {
    match mode {
        "auto" => Ok((true, TaskToolChoice::Auto)),
        "none" => Ok((false, TaskToolChoice::Auto)),
        "required" if no_tools => Err(bad(
            "`tool_choice` \"required\" needs at least one tool",
            "tool_choice",
        )),
        "required" => Ok((true, TaskToolChoice::Required)),
        _ => Err(bad(
            "`tool_choice` must be \"auto\", \"none\", \"required\", or a function object",
            "tool_choice",
        )),
    }
}

/// An effort as text. Numbers keep their JSON form.
pub(crate) fn effort<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<String>, D::Error> {
    match Option::<Value>::deserialize(d)? {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s)),
        Some(Value::Number(n)) => Ok(Some(n.to_string())),
        Some(_) => Err(de::Error::custom("reasoning effort is a name or a number")),
    }
}

/// The field's default when the value is null.
pub(crate) fn nullable<'de, D, T>(d: D) -> Result<T, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de> + Default,
{
    Ok(Option::<T>::deserialize(d)?.unwrap_or_default())
}

/// A message role that the Anthropic Messages API defines.
pub(crate) fn anthropic_role<'de, D: serde::Deserializer<'de>>(d: D) -> Result<String, D::Error> {
    let role = String::deserialize(d)?;
    match role.as_str() {
        "user" | "assistant" | "system" => Ok(role),
        _ => Err(de::Error::custom(format!(
            "unsupported message role `{role}`"
        ))),
    }
}

#[derive(Deserialize, Default)]
pub(crate) struct Kwargs {
    pub(crate) enable_thinking: Option<bool>,
    /// An alias. `enable_thinking` wins when both are set.
    pub(crate) thinking: Option<bool>,
    pub(crate) clear_thinking: Option<bool>,
    pub(crate) preserve_thinking: Option<bool>,
    #[serde(default, deserialize_with = "effort")]
    pub(crate) reasoning_effort: Option<String>,
    #[serde(flatten)]
    extra: Bag,
}

/// Messages and how to lay them out.
#[derive(Deserialize)]
pub(crate) struct Messages {
    pub(crate) messages: Vec<Said>,
    pub(crate) tools: Option<Vec<Tool>>,
    #[serde(default, deserialize_with = "effort")]
    pub(crate) reasoning_effort: Option<String>,
    #[serde(default, deserialize_with = "nullable")]
    pub(crate) chat_template_kwargs: Kwargs,
}

impl Messages {
    fn nested(&self) -> Vec<String> {
        let mut out: Vec<String> =
            paths("chat_template_kwargs", &self.chat_template_kwargs.extra).collect();
        if let Some(tools) = &self.tools {
            for (i, tool) in tools.iter().enumerate() {
                out.extend(paths(&format!("tools[{i}]"), &tool.extra));
                out.extend(paths(&format!("tools[{i}].function"), &tool.function.extra));
            }
        }
        for (i, said) in self.messages.iter().enumerate() {
            out.extend(paths(&format!("messages[{i}]"), &said.extra));
            if let Some(calls) = &said.tool_calls {
                for (j, call) in calls.iter().enumerate() {
                    out.extend(paths(
                        &format!("messages[{i}].tool_calls[{j}]"),
                        &call.extra,
                    ));
                    out.extend(paths(
                        &format!("messages[{i}].tool_calls[{j}].function"),
                        &call.function.extra,
                    ));
                }
            }
            let Some(Content::Parts(parts)) = &said.content else {
                continue;
            };
            for (j, part) in parts.iter().enumerate() {
                part.extra_paths(&format!("messages[{i}].content[{j}]"), &mut out);
            }
        }
        out
    }
}

#[derive(Deserialize)]
pub(crate) struct Chat {
    #[serde(flatten)]
    pub(crate) messages: Messages,
    pub(crate) tool_choice: Option<ToolChoice>,
    pub(crate) parallel_tool_calls: Option<bool>,
    pub(crate) max_completion_tokens: Option<usize>,
    #[serde(default, deserialize_with = "thinking_budget")]
    pub(crate) thinking_budget: Option<u32>,
    #[serde(flatten)]
    pub(crate) common: Common,
    #[serde(flatten)]
    extra: Bag,
}

impl Bagged for Chat {
    fn bags(&self) -> (&Bag, Vec<String>) {
        let mut nested = self.common.nested();
        nested.extend(self.messages.nested());
        (&self.extra, nested)
    }
}

/// The `/tokenize` body: a prompt or messages.
#[derive(Deserialize)]
#[serde(untagged)]
pub(crate) enum Tokenize {
    Prompt {
        prompt: String,
        #[serde(flatten)]
        extra: Bag,
    },
    Chat {
        #[serde(flatten)]
        messages: Messages,
        #[serde(flatten)]
        extra: Bag,
    },
}

impl Bagged for Tokenize {
    fn bags(&self) -> (&Bag, Vec<String>) {
        match self {
            Tokenize::Prompt { extra, .. } => (extra, Vec::new()),
            Tokenize::Chat { messages, extra } => (extra, messages.nested()),
        }
    }
}

/// A body of one read field, and a bag.
macro_rules! single {
    ($name:ident, $field:ident: $ty:ty) => {
        #[derive(Deserialize)]
        pub(crate) struct $name {
            pub(crate) $field: $ty,
            #[serde(flatten)]
            extra: Bag,
        }

        impl Bagged for $name {
            fn bags(&self) -> (&Bag, Vec<String>) {
                (&self.extra, Vec::new())
            }
        }
    };
}

/// The `/v1/images/generations` body. `seed` is ours.
#[derive(Deserialize)]
pub(crate) struct Images {
    pub(crate) prompt: String,
    pub(crate) n: Option<usize>,
    pub(crate) size: Option<String>,
    pub(crate) response_format: Option<String>,
    pub(crate) seed: Option<u32>,
    #[serde(flatten)]
    extra: Bag,
}

impl Bagged for Images {
    fn bags(&self) -> (&Bag, Vec<String>) {
        (&self.extra, Vec::new())
    }
}

/// One reference entry in `/v1/images/edits`.
#[derive(Deserialize)]
#[serde(untagged)]
pub(crate) enum EditImageItem {
    Uri(String),
    Spec {
        image: String,
        strength: Option<f32>,
        origin: Option<[u32; 2]>,
        crop: Option<[usize; 4]>,
        stride: Option<[u32; 2]>,
    },
}

/// Single or multiple reference images in `/v1/images/edits`.
#[derive(Deserialize)]
#[serde(untagged)]
pub(crate) enum EditImages {
    One(EditImageItem),
    Many(Vec<EditImageItem>),
}

/// The `/v1/images/edits` JSON body.
#[derive(Deserialize)]
pub(crate) struct ImageEdits {
    pub(crate) prompt: String,
    pub(crate) image: EditImages,
    pub(crate) n: Option<usize>,
    pub(crate) size: Option<String>,
    pub(crate) response_format: Option<String>,
    pub(crate) seed: Option<u32>,
    pub(crate) noise_strength: Option<f32>,
    pub(crate) schedule_truncation: Option<f32>,
    #[serde(flatten)]
    extra: Bag,
}

impl Bagged for ImageEdits {
    fn bags(&self) -> (&Bag, Vec<String>) {
        (&self.extra, Vec::new())
    }
}

single!(Detokenize, tokens: Vec<u32>);
