//! Tool-call formatting for answer payloads.

use super::Kind;
use serde_json::{Value, json};
use tessera_chat::ToolCall;

/// A tool-call id unique within this process.
pub(crate) fn next_call_id() -> String {
    crate::wire::next_id("call")
}

/// A tool-call id unique within this process.
fn call_id(call: &ToolCall) -> String {
    call.id.clone().unwrap_or_else(next_call_id)
}

/// Serializes tool call arguments into a JSON string.
pub(crate) fn format_args(arguments: &Value) -> String {
    match arguments {
        Value::String(s) => s.clone(),
        other => serde_json::to_string(other).unwrap_or_else(|_| "{}".into()),
    }
}

/// Formats one tool call in OpenAI's JSON shape.
pub(crate) fn format_call(call: &ToolCall, index: Option<usize>) -> Value {
    let args = format_args(&call.function.arguments);
    let mut obj = json!({
        "id": call_id(call),
        "type": call.kind,
        "function": {"name": call.function.name, "arguments": args},
    });
    if let Some(i) = index {
        obj["index"] = json!(i);
    }
    obj
}

/// The OpenAI object name for an answer shape.
pub(crate) fn object(kind: Kind, stream: bool) -> &'static str {
    match (kind, stream) {
        (Kind::Text, _) => "text_completion",
        (Kind::Chat, false) => "chat.completion",
        (Kind::Chat, true) => "chat.completion.chunk",
    }
}
