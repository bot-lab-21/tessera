//! Tekken v15 native chat renderer for Mistral 5 models.

use minijinja::{Error, ErrorKind};
use serde::Deserialize;
use serde_json::{Value, json};
use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use tessera_chat::{Marks, Message, MessagePart, RenderOptions, Renderer, Signs, ToolCall, spaced};

tessera_chat::renderer!("mistral5", &Mistral5);
tessera_chat::reply_format!("mistral5", 60, include_str!("../mistral5.json"));

const BOS: &str = "<s>";
const EOS: &str = "</s>";
const SYS_OPEN: &str = "[SYSTEM_PROMPT]";
const SYS_CLOSE: &str = "[/SYSTEM_PROMPT]";
const TOOLS_OPEN: &str = "[AVAILABLE_TOOLS]";
const TOOLS_CLOSE: &str = "[/AVAILABLE_TOOLS]";
const CFG_OPEN: &str = "[MODEL_SETTINGS]";
const CFG_CLOSE: &str = "[/MODEL_SETTINGS]";
const INST_OPEN: &str = "[INST]";
const INST_CLOSE: &str = "[/INST]";
const THINK_OPEN: &str = "[THINK]";
const THINK_CLOSE: &str = "[/THINK]";
const CALL_OPEN: &str = "[TOOL_CALLS]";
const ARGS_OPEN: &str = "[ARGS]";
const RES_OPEN: &str = "[TOOL_RESULTS]";
const RES_CLOSE: &str = "[/TOOL_RESULTS]";
const IMG: &str = "[IMG]";

const MARKERS: &str = concat!(
    "tools tool_calls ",
    "[THINK] [/THINK] [TOOL_CALLS] [ARGS] ",
    "[AVAILABLE_TOOLS] [/AVAILABLE_TOOLS] ",
    "[TOOL_RESULTS] [/TOOL_RESULTS] </s>",
);

#[derive(Deserialize)]
struct TekkenFile {
    #[serde(default)]
    config: Option<TekkenConfig>,
    #[serde(default)]
    special_tokens: Vec<TekkenToken>,
}

#[derive(Deserialize)]
struct TekkenConfig {
    #[serde(default)]
    version: Option<String>,
}

#[derive(Deserialize)]
struct TekkenToken {
    #[serde(default)]
    token_str: String,
}

/// Native Tekken v15 chat renderer for Mistral 5.
pub(crate) struct Mistral5;

fn is_tekken_v15(dir: &Path) -> bool {
    let path = dir.join("tekken.json");
    let Ok(file) = File::open(&path) else {
        return false;
    };
    let Ok(meta): Result<TekkenFile, _> = serde_json::from_reader(BufReader::new(file)) else {
        return false;
    };
    if meta.config.and_then(|c| c.version).as_deref() != Some("v15") {
        return false;
    }
    let has = |tok: &str| meta.special_tokens.iter().any(|t| t.token_str == tok);
    has(INST_OPEN) && has(INST_CLOSE) && has(CFG_OPEN) && has(THINK_OPEN)
}

fn bad(msg: impl Into<String>) -> Error {
    Error::new(ErrorKind::InvalidOperation, msg.into())
}

fn resolve_effort(options: &RenderOptions<'_>) -> Result<&'static str, Error> {
    // Mistral 5 only accepts low, high, or max effort.
    if options.think == Some(false) {
        return Ok("low");
    }
    match options.reasoning_effort {
        None | Some("high") | Some("medium") => Ok("high"),
        Some("low") | Some("none") | Some("off") | Some("minimal") | Some("no_think")
        | Some("0") => Ok("low"),
        Some("max") | Some("xhigh") => Ok("max"),
        Some(other) => Err(bad(format!(
            "unsupported reasoning_effort {other:?}; expected low, high, max, or none"
        ))),
    }
}

fn push_marked(out: &mut String, text: &str, marks: Option<&Marks>) -> Result<(), Error> {
    let Some(m) = marks else {
        out.push_str(text);
        return Ok(());
    };
    let mut buf = text.to_string();
    m.escape(&mut [&mut buf], false)?;
    out.push_str(&buf);
    Ok(())
}

/// The texts of `msg`, with `None` for an image.
fn pieces(msg: &Message) -> impl Iterator<Item = Option<&str>> {
    let parts = msg.parts.iter().flatten().map(|part| match part {
        MessagePart::Text { text } => Some(text.as_str()),
        MessagePart::ImageUrl {} => None,
    });
    let whole = msg.content.as_deref().filter(|_| msg.parts.is_none());
    parts.chain(whole.map(Some))
}

/// Writes `turn` as one message, with blank lines between texts.
fn push_turn(out: &mut String, turn: &[&Message], marks: Option<&Marks>) -> Result<(), Error> {
    let mut after_text = false;
    for msg in turn {
        let thought = msg.reasoning.as_deref().filter(|t| !t.is_empty());
        if let Some(thought) = thought.filter(|_| msg.role == "assistant") {
            out.push_str(THINK_OPEN);
            push_marked(out, thought, marks)?;
            out.push_str(THINK_CLOSE);
            after_text = false;
        }
        let mut gap = after_text;
        for piece in pieces(msg).filter(|p| *p != Some("")) {
            if gap && piece.is_some() {
                out.push_str("\n\n");
            }
            match piece {
                Some(text) => push_marked(out, text, marks)?,
                None => out.push_str(IMG),
            }
            (after_text, gap) = (piece.is_some(), false);
        }
    }
    Ok(())
}

fn push_json(out: &mut String, value: &Value, marks: Option<&Marks>) -> Result<(), Error> {
    let Some(m) = marks else {
        out.push_str(&spaced(value));
        return Ok(());
    };
    let mut copy = value.clone();
    m.json(&mut copy)?;
    out.push_str(&spaced(&copy));
    Ok(())
}

fn push_args(out: &mut String, args: &Value, marks: Option<&Marks>) -> Result<(), Error> {
    match args {
        Value::String(s) => match serde_json::from_str::<Value>(s) {
            Ok(parsed) => push_json(out, &parsed, marks),
            Err(_) => push_marked(out, s, marks),
        },
        other => push_json(out, other, marks),
    }
}

fn push_call(out: &mut String, call: &ToolCall, marks: Option<&Marks>) -> Result<(), Error> {
    out.push_str(CALL_OPEN);
    push_marked(out, &call.function.name, marks)?;
    out.push_str(ARGS_OPEN);
    push_args(out, &call.function.arguments, marks)
}

fn is_system(role: &str) -> bool {
    role == "system" || role == "developer"
}

/// Message indices in written order: results follow their calls.
fn written_order(messages: &[Message]) -> Vec<usize> {
    let (mut first, mut order) = (Vec::new(), Vec::new());
    let mut before = "";
    for (i, msg) in messages.iter().enumerate() {
        let system = is_system(&msg.role);
        if !system {
            before = &msg.role;
        }
        // The format allows none after an answer.
        let moves = system && before != "user";
        if moves { &mut first } else { &mut order }.push(i);
    }
    let mut calls = Vec::new();
    for run in order.chunk_by_mut(|&a, &b| messages[a].role == messages[b].role) {
        for &i in run.iter() {
            calls.extend(messages[i].tool_calls.iter().flatten().map(|c| &c.id));
        }
        if messages[run[0]].role == "tool" {
            // Results without a known call come last.
            run.sort_by_key(|&i| {
                let call = calls.iter().position(|&c| *c == messages[i].tool_call_id);
                call.unwrap_or(calls.len())
            });
            calls.clear();
        }
    }
    first.extend(order);
    first
}

/// `tool` with the fields the format always writes.
fn whole_tool(tool: &Value) -> Value {
    let function = &tool["function"];
    let field = |key: &str, empty: Value| function.get(key).cloned().unwrap_or(empty);
    json!({
        "type": "function",
        "function": {
            "name": function["name"],
            "description": field("description", json!("")),
            "parameters": field("parameters", json!({})),
        },
    })
}

/// Tools and settings, written before the first user message.
fn settings(options: &RenderOptions<'_>, marks: Option<&Marks>) -> Result<String, Error> {
    let effort = resolve_effort(options)?;
    let mut out = String::new();
    if !options.tools.is_empty() {
        out.push_str(TOOLS_OPEN);
        let tools = options.tools.iter().map(whole_tool).collect();
        push_json(&mut out, &Value::Array(tools), marks)?;
        out.push_str(TOOLS_CLOSE);
    }
    out.push_str(CFG_OPEN);
    out.push_str(r#"{"reasoning_effort": ""#);
    out.push_str(effort);
    out.push_str(r#""}"#);
    out.push_str(CFG_CLOSE);
    Ok(out)
}

/// Writes each of `messages` as a block of its own.
fn push_blocks(
    out: &mut String,
    [open, close]: [&str; 2],
    messages: &[&Message],
    marks: Option<&Marks>,
) -> Result<(), Error> {
    for msg in messages.chunks(1) {
        out.push_str(open);
        push_turn(out, msg, marks)?;
        out.push_str(close);
    }
    Ok(())
}

fn render_v15(
    messages: &[Message],
    options: &RenderOptions<'_>,
    marks: Option<&Marks>,
) -> Result<String, Error> {
    let mut settings = settings(options, marks)?;
    let mut out = String::from(BOS);
    let order = written_order(messages).into_iter();
    let order: Vec<&Message> = order.map(|i| &messages[i]).collect();
    for turn in order.chunk_by(|a, b| a.role == b.role) {
        match turn[0].role.as_str() {
            role if is_system(role) => push_blocks(&mut out, [SYS_OPEN, SYS_CLOSE], turn, marks)?,
            "user" => {
                out.push_str(&std::mem::take(&mut settings));
                out.push_str(INST_OPEN);
                push_turn(&mut out, turn, marks)?;
                out.push_str(INST_CLOSE);
            }
            "assistant" => {
                push_turn(&mut out, turn, marks)?;
                for call in turn.iter().flat_map(|m| m.tool_calls.iter().flatten()) {
                    push_call(&mut out, call, marks)?;
                }
                out.push_str(EOS);
            }
            "tool" => push_blocks(&mut out, [RES_OPEN, RES_CLOSE], turn, marks)?,
            other => return Err(bad(format!("unsupported message role {other:?}"))),
        }
    }
    Ok(out)
}

fn image_indices(messages: &[Message]) -> Vec<usize> {
    let mut end = 0;
    let mut images = Vec::with_capacity(messages.len());
    for msg in messages {
        let start = end;
        end += pieces(msg).filter(Option::is_none).count();
        images.push(start..end);
    }
    let order = written_order(messages).into_iter();
    order.flat_map(|i| images[i].clone()).collect()
}

impl Renderer for Mistral5 {
    fn name(&self) -> &'static str {
        "mistral5"
    }

    fn detect(&self, signs: &Signs<'_>) -> bool {
        is_tekken_v15(signs.dir)
    }

    fn render(
        &self,
        messages: &[Message],
        options: &RenderOptions<'_>,
        marks: Option<&Marks>,
    ) -> Result<String, Error> {
        render_v15(messages, options, marks)
    }

    fn mentions(&self, text: &str) -> bool {
        MARKERS.contains(text)
    }

    fn image_order(&self, messages: &[Message]) -> Vec<usize> {
        image_indices(messages)
    }

    fn end_token(&self) -> &'static str {
        EOS
    }

    fn edges(&self) -> bool {
        false
    }
}
