use super::{MemoryStore, ResponseStore, StoreError, StoredResponse, to_messages};
use crate::fixtures::{TemplateChat, chat_slot, glm53v, loaded_glm53, tags_parser};
use crate::mocks::{MockGenerator, MockTokens, call, events, exchange, on_chat, refused};
use crate::{Slot, route_with};
use serde_json::{Value, json};
use std::sync::{Arc, OnceLock};
use tessera_tasks::api::{Finish, Tokens};
type Route<'a> = (&'a Slot, &'a Arc<dyn ResponseStore>);
fn send((slot, store): Route<'_>, method: &str, path: &str, body: Option<Value>) -> (u16, String) {
    exchange(method, path, body, |r| route_with(slot, store, r))
}
fn send_json(rt: Route<'_>, method: &str, path: &str, body: Option<Value>) -> (u16, Value) {
    let (status, text) = send(rt, method, path, body);
    (status, serde_json::from_str(&text).unwrap())
}
#[test]
fn responses_crud_and_chain() {
    let store: Arc<dyn ResponseStore> = Arc::new(MemoryStore::default());
    let empty: Slot = Arc::new(OnceLock::new());
    let (status, _) = send_json((&empty, &store), "POST", "/v1/responses", Some(json!({})));
    assert_eq!(status, 503);
    let slot = chat_slot(Arc::new(MockGenerator::default()), None);
    let req = json!({
        "model": "m", "instructions": "be brief", "input": "hi", "max_output_tokens": 2,
        "text": {"format": {"type": "json_schema", "name": "ans", "schema": {"type": "object"}}},
        "metadata": {"k": "v"}, "stream": null
    });
    let post = |b| send_json((&slot, &store), "POST", "/v1/responses", Some(b));
    let get = |p: &str| send_json((&slot, &store), "GET", p, None);
    let (status, first) = post(req);
    assert_eq!(status, 200, "{first}");
    let id = first["id"].as_str().unwrap().to_string();
    assert!(first["object"] == "response" && first["status"] == "completed");
    assert!(id.starts_with("resp_") && first["output"][0]["content"][0]["text"] == "hello");
    assert_eq!(first["metadata"]["k"], "v");
    assert_eq!(get(&format!("/v1/responses/{id}")), (200, first.clone()));
    let (cs, second) = post(json!({"model": "m", "previous_response_id": id, "input": "next"}));
    let id2 = second["id"].as_str().unwrap();
    assert!(cs == 200 && second["previous_response_id"] == id.as_str());
    let (is, items) = get(&format!("/v1/responses/{id2}/input_items"));
    assert!(is == 200 && items["object"] == "list" && items["has_more"] == false);
    assert_eq!(items["data"].as_array().unwrap().len(), 3);
    let del_path = format!("/v1/responses/{id2}");
    let (ds, del) = send_json((&slot, &store), "DELETE", &del_path, None);
    assert!(ds == 200 && del["deleted"] == true && del["object"] == "response.deleted");
    assert_eq!(get(&del_path).0, 404);
    let refs = json!([{"type": "item_reference", "id": items["data"][0]["id"]}, {"id": first["output"][0]["id"]}, {"role": "user", "content": "next"}]);
    let (ts, temp) = post(json!({"model": "m", "input": refs, "store": false}));
    assert!(ts == 200 && temp["usage"] == second["usage"], "{temp}");
    assert!(get(&format!("/v1/responses/{}", temp["id"].as_str().unwrap())).0 == 404);
    let missing = json!({"model": "m", "previous_response_id": "missing", "input": "a"});
    for (bad_body, want) in [
        (json!({"model": "m", "input": [{"id": "msg_0"}]}), 404),
        (missing, 400),
        (json!({"model": "m", "input": "a", "background": true}), 400),
    ] {
        assert_eq!(post(bad_body).0, want);
    }
}
#[test]
fn responses_tools_and_stream() {
    let history = json!([
        {"type": "message", "role": "developer", "content": "rule"},
        {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "plan"}]},
        {"type": "function_call", "call_id": "c1", "name": "save", "arguments": "{\"a\":1}"},
        {"type": "function_call_output", "call_id": "c1", "output": "ok"}
    ]);
    let (msgs, imgs) = to_messages(None, history.as_array().unwrap()).unwrap();
    assert!(imgs.is_empty() && msgs.len() == 3 && msgs[0].role == "system");
    assert!(msgs[1].reasoning.as_deref() == Some("plan") && msgs[2].role == "tool");
    let pieces = [
        "<think>plan</think>",
        "<tool_call>save\n<arg_key>body</arg_key><arg_value>",
        "alpha ",
        "beta</arg_value></tool_call>",
    ];
    let mock = Arc::new(MockGenerator::saying(&pieces));
    let slot = chat_slot(mock, Some(tags_parser(true)));
    let store: Arc<dyn ResponseStore> = Arc::new(MemoryStore::default());
    let mut body = json!({
        "model": "m", "input": "go", "client_metadata": {"client": "codex"},
        "tools": [
            {"type": "namespace", "name": "ns", "tools": [{"type": "function", "name": "save", "parameters": {"type": "object"}}]},
            {"type": "web_search", "external_web_access": true}
        ],
        "tool_choice": {"type": "function", "name": "save"}
    });
    let (status, whole) = send_json((&slot, &store), "POST", "/v1/responses", Some(body.clone()));
    let (o0, o1) = (&whole["output"][0], &whole["output"][1]);
    assert!(status == 200 && o0["type"] == "reasoning" && o1["type"] == "function_call");
    assert!(o1["name"] == "save" && o1["namespace"] == "ns");
    body["stream"] = Value::Bool(true);
    let (ss, sse) = send((&slot, &store), "POST", "/v1/responses", Some(body.clone()));
    assert_eq!((ss, sse.matches(r#""namespace":"ns""#).count()), (200, 3));
    let (mut args, mut completed_id) = (String::new(), String::new());
    for (seq, v) in events(&sse).into_iter().enumerate() {
        assert_eq!(v["sequence_number"].as_u64(), Some(seq as u64));
        match v["type"].as_str() {
            Some("response.function_call_arguments.delta") => {
                args.push_str(v["delta"].as_str().unwrap())
            }
            Some("response.completed") => {
                completed_id = v["response"]["id"].as_str().unwrap().into()
            }
            _ => {}
        }
    }
    assert!(sse.contains("event: response.reasoning_text.delta\n"));
    assert!(serde_json::from_str::<Value>(&args).unwrap() == json!({"body": "alpha beta"}));
    let get_path = format!("/v1/responses/{completed_id}");
    assert_eq!(send_json((&slot, &store), "GET", &get_path, None).0, 200);
    body["tools"][1] = json!({"type": "namespace", "name": "crm", "tools": [{"type": "function", "name": "save"}]});
    let (ss, sse) = send((&slot, &store), "POST", "/v1/responses", Some(body.clone()));
    assert!(ss == 200 && sse.contains(r#""type":"function_call""#) && !sse.contains("namespace"));
    body["tools"] = json!([{"type": "bogus"}]);
    refused(&slot, "/v1/responses", body, "tools");
}
struct FailingStore;
impl ResponseStore for FailingStore {
    fn save(&self, _: StoredResponse) -> Result<(), StoreError> {
        Err("disk full".into())
    }
    fn get(&self, _: &str) -> Result<Option<StoredResponse>, StoreError> {
        Err("db offline".into())
    }
    fn delete(&self, _: &str) -> Result<bool, StoreError> {
        Err("db offline".into())
    }
}
#[test]
fn pluggable_store_errors() {
    let slot = chat_slot(Arc::new(MockGenerator::default()), None);
    let store: Arc<dyn ResponseStore> = Arc::new(FailingStore);
    let hi = json!({"model": "m", "input": "hi"});
    for (m, p, b) in [
        ("POST", "/v1/responses", Some(hi)),
        ("GET", "/v1/responses/resp_1", None),
        ("DELETE", "/v1/responses/resp_1", None),
    ] {
        assert_eq!(send_json((&slot, &store), m, p, b).0, 500);
    }
}
/// `--sampling-defaults model` values fill knobs a request leaves out.
#[test]
fn model_sampling_fills() {
    let generator = Arc::new(MockGenerator::saying(&["Yes.<|end_message|>"]));
    let mut slot = crate::fixtures::inkling(&generator, "none", None);
    let model = Arc::get_mut(&mut slot).and_then(|s| s.get_mut()).unwrap();
    model.default_sampling = tessera_tasks::api::SamplingDefaults {
        temperature: Some(0.6),
        think_temperature: Some(0.9),
        top_p: Some(0.9),
        top_k: Some(20),
        min_p: Some(0.05),
    };
    let heard = |s: &Slot, path: &str, body: Value| {
        assert_eq!(crate::mocks::call(s, path, Some(body)).0, 200, "{path}");
        generator.took()
    };
    let said = json!([{"role": "user", "content": "hi"}]);
    let routes = [
        ("/v1/completions", json!({"prompt": "hi"})),
        ("/v1/chat/completions", json!({"messages": said})),
        ("/v1/responses", json!({"input": "hi"})),
        ("/v1/messages", json!({"max_tokens": 4, "messages": said})),
    ];
    for (path, mut body) in routes {
        let s = heard(&slot, path, body.clone()).sampling;
        assert!((s.temperature, s.think_temperature, s.top_p) == (0.6, Some(0.9), 0.9));
        assert!((s.top_k, s.min_p) == (20, 0.05));
        body["temperature"] = Value::Null;
        if path == "/v1/chat/completions" {
            body["chat_template_kwargs"] = json!({"enable_thinking":false});
        }
        assert_eq!(heard(&slot, path, body.clone()).sampling, s);
        (body["temperature"], body["top_k"]) = (json!(0), json!(-1));
        let s = heard(&slot, path, body.clone()).sampling;
        assert!((s.temperature, s.think_temperature, s.top_k) == (0.0, None, 0));
        body["think_temperature"] = json!(1.0);
        let s = heard(&slot, path, body.clone()).sampling;
        assert_eq!(s.think_temperature, Some(1.0));
        body["think_temperature"] = json!(-0.1);
        assert_eq!(crate::mocks::call(&slot, path, Some(body)).0, 400, "{path}");
    }
    let cfg = r#"{"response_template":{"fields":{"thinking":{"open":"<think>","close":"</think>","content":"text"}}}}"#;
    let p = tessera_chat::ResponseParser::from_config(cfg).unwrap();
    let tslot = crate::mocks::loaded_with(&generator, true, p);
    for (text, want) in [("hi", false), ("hi\n<think>\n", true)] {
        let b = json!({"prompt": text, "think_temperature": 0.9});
        assert_eq!(heard(&tslot, "/v1/completions", b).starts_thinking, want);
    }
}
/// Guided JSON closes thinking on unframed-content models.
#[test]
fn guided_disables_thinking() {
    let payload = r#"{"tag":"<think>raw</think>"}"#;
    let mock = Arc::new(MockGenerator::saying(&[payload]));
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/hf/qwen35/chat_template.jinja");
    let src = std::fs::read_to_string(path).unwrap();
    let mut m = on_chat(Arc::new(TemplateChat::new(&src, None)), mock.clone());
    (m.info.context, m.default_thinking_budget) = (2048, Some(12288));
    let (qwen, glm) = (Arc::new(OnceLock::from(m)), loaded_glm53(&mock));
    let ask = |slot: &Slot, path: &str, body: Value| {
        let (st, got) = call(slot, path, Some(body));
        let asked = mock.took();
        let prompt = MockTokens.decode(&mock.prompt.lock().unwrap());
        (st, prompt, got, asked)
    };
    let chat = "/v1/chat/completions";
    let msgs = json!([{"role": "user", "content": "hi"}]);
    let text_req = json!({"messages": msgs, "response_format": {"type": "text"}});
    let (_, pp, _, plain) = ask(&qwen, chat, text_req);
    assert!(pp.ends_with("<think>\n") && plain.starts_thinking);
    let mut body = json!({
        "messages": msgs, "response_format": {"type": "json_object"},
        "chat_template_kwargs": {"enable_thinking": true}
    });
    let (st, p, raw, a) = ask(&qwen, chat, body.clone());
    let v: Value = serde_json::from_str(&raw).unwrap();
    let msg = &v["choices"][0]["message"];
    assert!(st == 200 && p.ends_with("</think>\n\n") && !a.starts_thinking && !a.raw);
    assert!(a.thinking_budget.is_none() && msg["content"] == payload);
    assert!(msg.get("reasoning_content").is_none());
    body["stream"] = json!(true);
    let (ss, _, sse, sa) = ask(&qwen, chat, body);
    assert!(ss == 200 && !sa.starts_thinking && sse.contains(r#"\"<think>raw</think>\""#));
    assert!(!sse.contains("reasoning_content"));
    let r_req = json!({"input": "hi", "text": {"format": {"type": "json_object"}}});
    let (rs, rp, _, ra) = ask(&qwen, "/v1/responses", r_req);
    assert!(rs == 200 && rp.ends_with("</think>\n\n") && !ra.starts_thinking);
    assert!(ra.thinking_budget.is_none());
    let g_req = json!({"messages": msgs, "response_format": {"type": "json_object"}});
    let (gs, gp, _, ga) = ask(&glm, chat, g_req);
    assert!(gs == 200 && gp.ends_with("</think>") && !ga.starts_thinking);
}
/// Unclosed initial thinking obeys stop reason in `/v1/responses`.
#[test]
fn responses_unclosed_thinking() {
    let store: Arc<dyn ResponseStore> = Arc::new(MemoryStore::default());
    let post = |s: &Slot, b| send_json((s, &store), "POST", "/v1/responses", Some(b));
    let rtok = |v: &Value| v["usage"]["output_tokens_details"]["reasoning_tokens"].as_u64();
    let stop = glm53v(&["Direct ", "answer."], None);
    let req = json!({"model": "m", "input": "hi"});
    let (st, w) = post(&stop, req.clone());
    assert!(st == 200 && w["status"] == "completed" && rtok(&w) == Some(0));
    assert_eq!(w["output"][0]["type"], "message");
    assert_eq!(w["output"][0]["content"][0]["text"], "Direct answer.");
    let xml = "<tool_call>save<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>";
    let treq = json!({
        "model": "m", "input": "hi",
        "tools": [{"type": "function", "name": "save", "parameters": {"type": "object"}}],
        "tool_choice": {"type": "function", "name": "save"}
    });
    let (tst, t) = post(&glm53v(&[xml], None), treq);
    assert!(tst == 200 && t["output"][0]["type"] == "function_call" && rtok(&t) == Some(0));
    assert!(t["output"][0]["name"] == "save" && t["output"][0]["arguments"] == r#"{"k":"v"}"#);
    let think = || (crate::REASONING.get(), crate::REASONING_SIZE.count());
    let thought = think();
    let (cst, inc) = post(&glm53v(&["Think ", "more"], Some(Finish::Length)), req);
    assert!(cst == 200 && inc["status"] == "incomplete" && rtok(&inc) == Some(2));
    assert!(think().0 >= thought.0 + 2 && think().1 > thought.1);
    assert_eq!(inc["output"][0]["type"], "reasoning");
    assert_eq!(inc["output"][0]["content"][0]["text"], "Think more");
    let sreq = json!({"model": "m", "input": "hi", "stream": true});
    let (ss, sse) = send((&stop, &store), "POST", "/v1/responses", Some(sreq));
    let evs = events(&sse);
    let done = evs.iter().find(|v| v["type"] == "response.completed");
    let r = &done.unwrap()["response"];
    let out = &r["output"][0];
    assert!(ss == 200 && out["type"] == "reasoning" && rtok(r) == Some(2));
    assert_eq!(out["content"][0]["text"], "Direct answer.");
}
#[test]
fn responses_input_image() {
    let url = "data:image/png;base64,AQID";
    let img = json!({"type": "input_image", "image_url": url, "detail": "high"});
    let u = json!({"role": "user", "content": [img, {"type": "input_text", "text": "see"}]});
    let mut g = MockGenerator::saying(&["Red."]);
    g.vision_model = Some("glm53v");
    let (mock, db): (_, Arc<dyn ResponseStore>) = (Arc::new(g), Arc::new(MemoryStore::default()));
    let (slot, cslot) = (loaded_glm53(&mock), chat_slot(mock.clone(), None));
    let post = |s: &Slot, b| send_json((s, &db), "POST", "/v1/responses", Some(b));
    let imgs = || mock.images.lock().unwrap().clone();
    let req = json!({"model": "m", "input": [u]});
    let (st, f) = post(&slot, req.clone());
    assert!(st == 200 && f["output"][0]["content"][0]["text"] == "Red." && imgs() == [[1, 2, 3]]);
    let p = MockTokens.decode(&mock.prompt.lock().unwrap());
    let prev = json!({"model": "m", "previous_response_id": f["id"], "input": "again"});
    assert!(p.contains("<|image|>") && post(&slot, prev).0 == 200 && imgs() == [[1, 2, 3]]);
    let sreq = json!({"model": "m", "input": [u], "stream": true, "reasoning": {"effort": "none"}});
    let (ss, sse) = send((&slot, &db), "POST", "/v1/responses", Some(sreq));
    let plain = chat_slot(Arc::new(MockGenerator::default()), None);
    assert!(ss == 200 && sse.contains("response.output_text.delta") && post(&plain, req).0 == 400);
    let fi = json!({"model": "m", "input": [u, {"type": "function_call_output", "call_id": "c1", "output": [{"type": "input_image", "image_url": "data:image/png;base64,BAUG"}]}]});
    assert!(post(&cslot, fi).0 == 200 && imgs() == [[1, 2, 3], [4, 5, 6]]);
    let bad = json!([{"role": "user", "content": [{"type": "input_image"}]}, {"role": "user", "content": [{"type": "input_image", "image_url": url, "detail": 1}]}, {"role": "user", "content": [{"type": "input_image", "image_url": "https://a/b.png"}]}, {"role": "user", "content": [{"type": "input_image", "image_url": "data:image/png;base64,!!!"}]}, {"type": "reasoning", "content": [img]}]);
    for item in bad.as_array().unwrap() {
        assert_eq!(post(&slot, json!({"model": "m", "input": [item]})).0, 400);
    }
}
