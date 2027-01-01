use crate::mocks::{
    HfTokens, MockChat, MockGenerator, call, json, loaded, loaded_as, models_call, served,
};
use crate::{Fault, Model, Slot};
use serde_json::json;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use tessera_tasks::Error;
use tessera_tasks::api::{
    AsrStream, Embed, EmbedInfo, Embedded, SamplingDefaults, Speech, SpeechInfo, SpeechParams,
    SpeechSink, StreamAsr, StreamAsrConfig, StreamAsrInfo, TranscriptDelta, VadDetector,
};
const CHAT: &str = r#"{"messages":[{"role":"user","content":"hi"}]}"#;
const LLM: &str = "qwen4-35b-a3b";
const ASR: &str = "nemotron-3.5-asr-0.6b";
const NAMED_CHAT: &str = r#"{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"hi"}]}"#;
fn request(method: &str, path: &str, query: &str, body: &str) -> crate::http::Request {
    crate::http::Request {
        method: method.into(),
        path: path.into(),
        query: query.into(),
        body: body.into(),
        ..Default::default()
    }
}
struct VisionEmbed;
impl Embed for VisionEmbed {
    fn info(&self) -> Option<EmbedInfo> {
        Some(EmbedInfo {
            dimensions: 1024,
            max_tokens: 8192,
            vision: true,
        })
    }
    fn embed(&self, _: &[String]) -> Result<Embedded, Error> {
        Ok(Embedded::default())
    }
}
struct StubAsrStream;
impl AsrStream for StubAsrStream {
    fn push_pcm_16k(&mut self, _: &[f32]) -> Result<Vec<TranscriptDelta>, Error> {
        Ok(vec![])
    }
    fn flush(&mut self) -> Result<TranscriptDelta, Error> {
        Ok(TranscriptDelta {
            text: "ok".into(),
            is_final: true,
        })
    }
    fn reset(&mut self) -> Result<(), Error> {
        Ok(())
    }
}
struct StubVad;
impl VadDetector for StubVad {
    fn frame_samples(&self) -> usize {
        512
    }
    fn step(&mut self, _: &[f32]) -> Result<f32, Error> {
        Ok(0.0)
    }
    fn reset(&mut self) {}
}
struct AsrOnly(&'static str, bool, AtomicUsize);
impl AsrOnly {
    fn new(name: &'static str, vad: bool) -> Self {
        Self(name, vad, AtomicUsize::new(0))
    }
}
impl StreamAsr for AsrOnly {
    fn info(&self) -> StreamAsrInfo {
        StreamAsrInfo {
            model: self.0,
            sample_rate: 16_000,
            frame_ms: 80,
            default_lookahead: 0,
            supported_lookaheads: vec![0],
        }
    }
    fn open_stream(&self, _: &StreamAsrConfig) -> Result<Box<dyn AsrStream>, Error> {
        Ok(Box::new(StubAsrStream))
    }
    fn open_vad(&self) -> Option<Box<dyn VadDetector>> {
        self.2.fetch_add(1, Ordering::Relaxed);
        self.1.then(|| Box::new(StubVad) as Box<dyn VadDetector>)
    }
}
struct StubSpeech(&'static str);
impl Speech for StubSpeech {
    fn info(&self) -> SpeechInfo {
        SpeechInfo {
            sample_rate: 44_100,
            codebooks: 10,
            frame_samples: 2048,
            eos_token: 1,
            semantic_start: 10,
            max_prompt_rows: 1024,
            model: self.0,
        }
    }
    fn synthesize(
        &self,
        _: Vec<i32>,
        _: usize,
        _: SpeechParams,
        mut s: SpeechSink,
    ) -> Result<(), Error> {
        let finish = tessera_tasks::api::Finish::Stop;
        let _ = s(tessera_tasks::api::SpeechStep::Done { finish, frames: 0 });
        Ok(())
    }
}
#[test]
fn health_waits() {
    let (empty, text) = (Arc::new(OnceLock::new()), json!({"prompt":"hi"}));
    let (s, e) = json(&empty, "/v1/health", None);
    assert!(s == 503 && e["error"]["type"] == "unavailable_error");
    assert_eq!(call(&empty, "/v1/completions", Some(text.clone())).0, 503);
    assert_eq!(call(&empty, "/v1/diarize", Some(json!({}))).0, 503);
    let mock = Arc::new(MockGenerator::default());
    let (slot, tmp) = (loaded(&mock, false), tessera_testkit::Scratch::new("s"));
    let f = tmp.join("d.safetensors");
    tessera_testkit::steer_fixture(&f, "demo", "full", "project", 4, 2);
    let p = tessera_engine::SteeringPlan::load(f.to_str().unwrap(), Some(1.5), 4, 2, None);
    let on = loaded_as(&mock, |m| m.steering = p.unwrap());
    assert_eq!(json(&slot, "/ping", None).1, json!({"status": "ok"}));
    assert!(json(&slot, "/version", None).1["version"] == env!("CARGO_PKG_VERSION"));
    assert!(json(&on, "/health", None).1["steering"]["forced_scale"] == 1.5);
    let chat = serde_json::from_str(CHAT).unwrap();
    for (url, mut b) in [("/v1/completions", text), ("/v1/chat/completions", chat)] {
        let go = |s, v: &serde_json::Value| json(s, url, Some(v.clone()));
        assert!(go(&on, &b).0 == 200 && mock.took().steering.scale_bits == 1.5f32.to_bits());
        b["steering_profile"] = json!("demo");
        assert_eq!((go(&slot, &b).0, go(&on, &b).0), (400, 400));
        b["steering_scale"] = json!(-1);
        assert!(matches!(go(&on, &b), (400, r) if r["error"]["param"] == "steering_scale"));
        b["steering_scale"] = json!(1.5);
        assert_eq!(go(&on, &b).0, 200);
    }
}
#[test]
fn small_routes() {
    let slot = loaded(&Arc::new(MockGenerator::default()), false);
    let (_, models) = json(&slot, "/v1/models", None);
    let first = &models["data"][0];
    assert!(first["id"] == "m" && first["max_model_len"] == 16 && first["context_length"] == 16);
    assert!(first["image"] == true);
    assert!(first["chat"] == true && first["tools"] == false && first["reasoning"] == false);
    assert!(first["guided"] == true && first.get("default_sampling").is_none());
    let (_, tokens) = json(&slot, "/tokenize", Some(json!({"prompt": "ab"})));
    assert!(tokens == json!({"count": 2, "max_model_len": 16, "tokens": [97, 98]}));
    let (_, text) = json(&slot, "/detokenize", Some(json!({"tokens": [55296, 98]})));
    assert_eq!(text["prompt"], "<|55296|>b");
    let inputs = json!({"input": ["a", "bcd"]});
    let (_, embedded) = json(&slot, "/v1/embeddings", Some(inputs));
    assert_eq!(embedded["data"][1]["embedding"], json!([3.0]));
    assert_eq!(embedded["usage"]["prompt_tokens"], 2);
    assert_eq!(call(&slot, "/v1/diarize", Some(json!({}))).0, 404);
}
#[test]
fn metrics_text() {
    let slot = loaded(&Arc::new(MockGenerator::default()), false);
    let (status, text) = call(&slot, "/metrics", None);
    let has = |line: String| assert!(text.lines().any(|l| l == line), "{line}");
    assert_eq!(status, 200);
    let gauges = "vllm:kv_cache_size_tokens tessera:requests_running tessera:http_connections_open";
    for name in gauges.split(' ') {
        has(format!("# TYPE {name} gauge"));
    }
    let counters = "completion_requests diarize_requests api_errors http_aborted
        requests_finished_stop requests_finished_length requests_finished_aborted
        spec_verify_steps spec_draft_tokens
        spec_accepted_tokens spec_drafter_steps spec_drafter_draft_tokens
        spec_drafter_accepted_tokens spec_suffix_steps spec_suffix_bypass_steps
        spec_suffix_draft_tokens spec_suffix_accepted_tokens";
    for name in counters.split_whitespace() {
        has(format!("# TYPE tessera:{name}_total counter"));
    }
    let hists = "http_ttfb_seconds http_request_duration_seconds
        time_to_first_token_seconds time_per_output_token_seconds";
    for name in hists.split_whitespace() {
        has(format!("# TYPE tessera:{name} histogram"));
    }
    let req = request("GET", "/metrics", "", "");
    assert_eq!(crate::loading_route(None, None, &req).status, 200);
}
/// Speculative stats appear under `usage.speculative` on all endpoints.
#[test]
fn speculative_usage() {
    let mut spec = tessera_engine::SpecStats::default();
    spec.record(4, 2);
    spec.record(4, 0);
    let want = json!({"steps": 2, "drafted": 8, "accepted": 2, "accepted_hist": [1, 0, 1]});
    let mock = MockGenerator {
        spec: Some(spec),
        ..MockGenerator::default()
    };
    let slot = loaded(&Arc::new(mock), false);
    let msgs = json!([{"role": "user", "content": "hi"}]);
    for (path, body) in [
        ("/v1/chat/completions", json!({"messages": msgs})),
        ("/v1/responses", json!({"input": "hi"})),
        ("/v1/messages", json!({"max_tokens": 4, "messages": msgs})),
    ] {
        let (_, got) = json(&slot, path, Some(body));
        assert_eq!(got["usage"]["speculative"], want);
    }
    let stream =
        json!({"messages": msgs, "stream": true, "stream_options": {"include_usage": true}});
    let (_, sse) = call(&slot, "/v1/chat/completions", Some(stream));
    let last = crate::mocks::events(&sse).pop().unwrap();
    assert_eq!(last["usage"]["speculative"], want);
}
/// Conversations need both a generator and streaming ASR.
#[test]
fn conversation_card() {
    let mock = Arc::new(MockGenerator::default());
    let card = |change: fn(&mut Model)| {
        let slot = crate::mocks::loaded_as(&mock, change);
        json(&slot, "/v1/models/m", None).1
    };
    let both = card(|m| m.stream_asr = Some(Arc::new(AsrOnly::new("asr", false))));
    assert!(both["realtime"] == true && both["conversation"] == true && both["transcribe"] == true);
    let asr_only = card(|m| {
        m.generator = None;
        m.stream_asr = Some(Arc::new(AsrOnly::new("asr", false)));
    });
    assert!(asr_only["realtime"] == true && asr_only["transcribe"] == true);
    assert!(absent(&asr_only, "conversation"));
    assert!(absent(&card(|_| {}), "conversation realtime transcribe"));
}
fn live_slot(mock: &Arc<MockGenerator>, name: &str, asr: Arc<AsrOnly>) -> Slot {
    let n = name.to_string();
    crate::mocks::loaded_as(mock, |m| {
        m.info.name = n;
        m.info.context = 256;
        m.stream_asr = Some(asr);
        m.speech = Some(Arc::new(StubSpeech("drama-3")));
    })
}
fn transcribe_req(query: &str, model: Option<&str>) -> crate::http::Request {
    let wav =
        b"RIFF(\0\0\0WAVEfmt \x10\0\0\0\x01\0\x01\0\x80>\0\0\0}\0\0\x02\0\x10\0data\x04\0\0\0\0\0\0\0";
    let part = |head: &str| format!("--B\r\nContent-Disposition: form-data; {head}\r\n\r\n");
    let mut body = part("name=\"file\"; filename=\"a.wav\"").into_bytes();
    body.extend_from_slice(wav);
    if let Some(name) = model {
        body.extend(format!("\r\n{}{name}", part("name=\"model\"")).as_bytes());
    }
    body.extend_from_slice(b"\r\n--B--\r\n");
    let mut req = request("POST", "/v1/audio/transcriptions", query, "");
    let kind = "multipart/form-data; boundary=B";
    (req.headers, req.body) = (vec![("content-type".into(), kind.into())], body);
    req
}
fn check_live_routes(slot: &Slot) {
    let msgs = json!([{"role": "user", "content": "hi"}]);
    let anthropic = json!({"max_tokens": 4, "messages": msgs});
    for (p, mut b, echo) in [
        ("/v1/chat/completions", json!({"messages": msgs}), true),
        ("/v1/completions", json!({"prompt": "hi"}), true),
        ("/v1/responses", json!({"input": "hi"}), true),
        ("/v1/messages", anthropic, true),
        ("/tokenize", json!({"prompt": "hi"}), false),
    ] {
        b["model"] = json!(LLM);
        let (st, got) = json(slot, p, Some(b.clone()));
        assert!(st == 200 && (!echo || got["model"] == LLM), "{p}");
        for bad in [ASR, "drama-3"] {
            b["model"] = json!(bad);
            assert_eq!(json(slot, p, Some(b.clone())).0, 404, "{p} {bad}");
        }
    }
    for (q, f, want) in [
        ("", Some("qwen4-35b-a3b-live"), 200),
        ("", Some(ASR), 200),
        ("", Some(LLM), 404),
        ("", Some("drama-3"), 404),
        ("model=drama-3", None, 404),
        ("model=drama%2D3", None, 404),
        ("model=nemotron-3.5-asr-0.6b", None, 200),
        ("model=&model=drama-3", None, 400),
        ("model=qwen4-35b-a3b-live", Some(ASR), 400),
    ] {
        let got = crate::route(slot, &transcribe_req(q, f)).status;
        assert_eq!(got, want, "{q} {f:?}");
    }
    for (q, want) in [
        ("intent=conversation&model=qwen4-35b-a3b-live", 426),
        ("intent=conversation&model=nemotron-3.5-asr-0.6b", 404),
        ("intent=transcription&model=nemotron-3.5-asr-0.6b", 426),
        ("intent=transcription&model=qwen4-35b-a3b", 404),
        ("intent=transcription&model=drama-3", 404),
        ("intent=transcription&model=&model=drama-3", 400),
        ("intent=transcription&intent=conversation", 400),
    ] {
        let req = request("GET", "/v1/realtime", q, "");
        assert_eq!(crate::route(slot, &req).status, want, "{q}");
    }
    for (n, sp_want, vc_want) in [
        ("qwen4-35b-a3b-live", 200, 400),
        ("drama-3", 200, 400),
        ("qwen4-35b-a3b", 404, 404),
        ("nemotron-3.5-asr-0.6b", 404, 404),
    ] {
        let sp = json!({"model": n, "input": "Hi", "stream": false, "max_new_tokens": 4});
        assert_eq!(call(slot, "/v1/audio/speech", Some(sp)).0, sp_want, "{n}");
        let vc = json!({"model": n, "name": "default"});
        assert_eq!(json(slot, "/v1/audio/voices", Some(vc)).0, vc_want, "{n}");
        let q = format!("model={n}");
        let get = request("GET", "/v1/audio/voices", &q, "");
        assert_eq!(crate::route(slot, &get).status, sp_want, "GET {n}");
        let del = request("DELETE", "/v1/audio/voices/default", &q, "");
        assert_eq!(crate::route(slot, &del).status, vc_want, "DELETE {n}");
    }
    let dup = request("GET", "/v1/audio/voices", "model=&model=drama-3", "");
    assert_eq!(crate::route(slot, &dup).status, 400);
    let body = r#"{"model":"qwen4-35b-a3b-live","input":"Hi","stream":false}"#;
    let clash = request("POST", "/v1/audio/speech", "model=drama-3", body);
    assert_eq!(crate::route(slot, &clash).status, 400);
    let msg = r#"{"max_tokens":4,"messages":[{"role":"user","content":"hi"}]}"#;
    let named_msg = msg.replacen('{', r#"{"model":"qwen4-35b-a3b","#, 1);
    let (chat, msgs) = ("/v1/chat/completions", "/v1/messages");
    for (path, q, body, want) in [
        (chat, "model=drama-3", CHAT, 404),
        (chat, "model=qwen4-35b-a3b", CHAT, 200),
        (chat, "model=drama-3", NAMED_CHAT, 400),
        (chat, "model=&model=drama-3", CHAT, 400),
        (msgs, "model=drama-3", msg, 404),
        (msgs, "model=drama-3", &named_msg, 400),
        ("/tokenize", "model=drama-3", r#"{"prompt":"hi"}"#, 404),
    ] {
        let req = request("POST", path, q, body);
        let resp = crate::route(slot, &req);
        assert_eq!(resp.status, want, "{path}?{q}");
        if want == 200 {
            let crate::http::Body::Full { bytes, .. } = resp.body else {
                panic!("expected full JSON body");
            };
            let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(v["model"], LLM);
        }
    }
}
/// True when `card` has none of the space-separated `keys`.
fn absent(card: &serde_json::Value, keys: &str) -> bool {
    keys.split(' ').all(|k| card.get(k).is_none())
}
/// The ids of a model list, in order.
fn ids(list: &serde_json::Value) -> Vec<&str> {
    let cards = list["data"].as_array().unwrap().iter();
    cards.map(|c| c["id"].as_str().unwrap()).collect()
}
fn multi_models(named: Vec<(&str, Slot)>) -> crate::Models {
    let mut m = served(named[0].1.clone(), Fault::default());
    m.named = named.into_iter().map(|(n, s)| (n.into(), s)).collect();
    m
}
fn check_multi_slot(mock: &Arc<MockGenerator>) {
    let explicit_gen = Arc::new(MockGenerator {
        pieces: vec!["explicit".into()],
        ..MockGenerator::default()
    });
    let foo = crate::mocks::loaded_as(&explicit_gen, |m| {
        m.info.name = "foo".into();
        m.info.context = 64;
    });
    let foo_live = live_slot(mock, "foo-live", nemotron_asr());
    let bar_live = live_slot(mock, "bar-live", nemotron_asr());
    let named = vec![
        ("foo-live", foo_live.clone()),
        ("foo", foo),
        ("bar-live", bar_live),
    ];
    let models = multi_models(named);
    let (_, ml) = models_call(&models, None, "/v1/models", None);
    let want = "foo-live nemotron-3.5-asr-0.6b drama-3 foo bar-live bar";
    assert_eq!(ids(&ml).join(" "), want);
    let (_, fc) = models_call(&models, None, "/v1/models/foo", None);
    assert!(fc["root"] == "foo" && fc["max_model_len"] == 64);
    let (_, sc) = models_call(&models, None, &format!("/v1/models/{ASR}"), None);
    assert_eq!(sc["root"], "foo-live");
    let chat = json!({"model": "foo", "messages": [{"role": "user", "content": "hi"}]});
    let (st, cr) = models_call(&models, None, "/v1/chat/completions", Some(chat));
    assert!(st == 200 && cr["choices"][0]["message"]["content"] == "explicit");
    let body = r#"{"model":"foo","messages":[{"role":"user","content":"hi"}]}"#;
    let qclash = request("POST", "/v1/chat/completions", "model=foo-live", body);
    assert_eq!(models.route(None, &qclash).status, 400);
    let mp = multi_models(vec![("m", loaded(mock, false)), ("foo-live", foo_live)]);
    for name in ["foo-live", ASR] {
        let req = transcribe_req("", Some(name));
        assert_eq!(mp.route(None, &req).status, 200, "{name}");
    }
}
fn nemotron_asr() -> Arc<AsrOnly> {
    Arc::new(AsrOnly::new("nemotron_asr_stream", true))
}
#[test]
fn live_companions() {
    let mock = Arc::new(MockGenerator::default());
    let asr = nemotron_asr();
    let slot = live_slot(&mock, "qwen4-35b-a3b-live", asr.clone());
    let (_, list) = json(&slot, "/v1/models", None);
    let data = list["data"].as_array().unwrap();
    let ids = ids(&list);
    let want = "qwen4-35b-a3b-live qwen4-35b-a3b nemotron-3.5-asr-0.6b drama-3";
    assert_eq!(ids.join(" "), want);
    let (llm, stt, tts) = (&data[1], &data[2], &data[3]);
    assert!(llm["root"] == "qwen4-35b-a3b-live" && llm["chat"] == true);
    assert!(llm["max_model_len"] == 256 && absent(llm, "realtime speech"));
    assert!(stt["realtime"] == true && stt["transcribe"] == true && stt["vad"] == "silero_vad");
    assert!(absent(stt, "chat conversation speech") && absent(tts, "chat realtime"));
    assert!(tts["speech"] == true && tts["speech_model"] == "drama-3" && tts["codebooks"] == 10);
    assert_eq!(tts["sample_rate"], 44_100);
    asr.2.store(0, Ordering::Relaxed);
    for (i, id) in ids.iter().enumerate() {
        let card = json(&slot, &format!("/v1/models/{id}"), None);
        assert_eq!(card, (200, data[i].clone()));
    }
    assert_eq!(asr.2.load(Ordering::Relaxed), 2);
    let fb = crate::mocks::loaded_as(&mock, |m| {
        m.info.name = "plain".into();
        m.stream_asr = Some(Arc::new(AsrOnly::new("plain", false)));
    });
    let (_, fl) = json(&fb, "/v1/models", None);
    assert!(fl["data"].as_array().unwrap().len() == 2 && fl["data"][1]["id"] == "plain-llm");
    check_live_routes(&slot);
    let non_live = crate::mocks::loaded_as(&mock, |m| {
        m.generator = None;
        m.stream_asr = Some(Arc::new(AsrOnly::new("asr", false)));
    });
    let whisper = transcribe_req("", Some("whisper-1"));
    assert_eq!(crate::route(&non_live, &whisper).status, 200);
    check_multi_slot(&mock);
}
#[test]
fn card_metadata() {
    let mock = Arc::new(MockGenerator::default());
    let cfg = r#"{"response_template":{"fields":{"thinking":{"open":"<think>","close":"</think>"},"tool_calls":{"open":"<tool_call>","close":"</tool_call>","content":"json"}}}}"#;
    let parser = tessera_chat::ResponseParser::from_config(cfg).unwrap();
    let slot = crate::mocks::loaded_as(&mock, |m| {
        m.created = 1_700_000_000;
        m.chat = Some(Arc::new(MockChat { response: parser }));
        m.default_effort = Some("medium".into());
        m.default_thinking_budget = Some(256);
        m.default_sampling = SamplingDefaults {
            temperature: Some(0.5),
            top_p: Some(0.75),
            ..SamplingDefaults::default()
        };
        (m.slots, m.kv_cache_tokens) = (Some(8), Some(4096));
        m.embed = Some(Arc::new(VisionEmbed));
    });
    let (_, list) = json(&slot, "/v1/models", None);
    let (_, one) = json(&slot, "/v1/models/m", None);
    assert!(list["data"][0]["created"] == 1_700_000_000 && one["created"] == 1_700_000_000);
    assert!(one["chat"] == true && one["tools"] == true && one["reasoning"] == true);
    assert!(one["guided"] == true && one["default_reasoning_effort"] == "medium");
    assert!(one["default_thinking_budget"] == 256 && one["slots"] == 8);
    assert!(one["kv_cache_tokens"] == 4096 && one["embed"] == true && one["vision"] == true);
    assert!(one["embedding_dimensions"] == 1024 && one["max_input_tokens"] == 8192);
    assert!(one["default_sampling"] == json!({"temperature": 0.5, "top_p": 0.75}));
    let sizes = json!({"step": 2, "largest": 8, "default": 2, "rectangular": true});
    assert_eq!(one["image_sizes"], sizes);
    let img_only = crate::mocks::loaded_as(&mock, |m| {
        (m.generator, m.embed, m.decide) = (None, None, None);
    });
    let (_, img) = json(&img_only, "/v1/models/m", None);
    assert!(img["image"] == true && absent(&img, "max_model_len context_length chat"));
}
#[test]
fn retrieve_model() {
    let empty: Slot = Arc::new(OnceLock::new());
    assert_eq!(json(&empty, "/v1/models/m", None).0, 503);
    let slot = loaded(&Arc::new(MockGenerator::default()), false);
    let (status, found) = json(&slot, "/v1/models/m", None);
    assert!(status == 200 && found["id"] == "m" && found["object"] == "model");
    assert_eq!(found["max_model_len"], 16);
    let (status, decoded) = json(&slot, "/v1/models/%6D", None);
    assert!(status == 200 && decoded["id"] == "m");
    let (status, missing) = json(&slot, "/v1/models/other", None);
    let error = &missing["error"];
    assert!(status == 404 && error["type"] == "NotFoundError" && error["param"] == "model");
    let (status, card) = json(&crate::fixtures::glm53v(&[], None), "/v1/models/m", None);
    assert!(status == 200 && card["vision"] == true && card["vision_model"] == "glm53v");
    let reordered = crate::reorder_images(vec![vec![1], vec![2]], &[1, 0]).unwrap();
    assert_eq!(reordered, vec![vec![2], vec![1]]);
}
#[test]
fn models_fault_routes() {
    let fault = Fault::default();
    let models = served(Arc::new(OnceLock::new()), fault.clone());
    assert_eq!(models_call(&models, None, "/health", None).0, 503);
    assert_eq!(models_call(&models, None, "/v1/models", None).0, 503);
    let msg = "worker serve-engine-r0 (m) panicked: drive_step boom";
    let _ = fault.set(msg.into());
    for path in ["/health", "/v1/models", "/v1/models/m"] {
        let (status, body) = models_call(&models, None, path, None);
        assert_eq!(status, 500, "{path}: {body}");
        assert_eq!(body["error"]["message"], msg);
    }
    let (status, body) = models_call(&models, None, "/v1/messages", Some(json!({})));
    let kind = body["error"]["type"].as_str();
    assert_eq!((status, kind), (500, Some("api_error")));
    assert_eq!(models_call(&models, None, "/version", None).0, 200);
    // Post-load crash flips `/health` from 200 to 500.
    let crashed = Fault::default();
    let up = loaded(&Arc::new(MockGenerator::default()), false);
    let live = served(up, crashed.clone());
    assert_eq!(models_call(&live, None, "/health", None).0, 200);
    let _ = crashed.set(msg.into());
    let (status, body) = models_call(&live, None, "/health", None);
    let kind = body["error"]["type"].as_str();
    assert_eq!((status, kind), (500, Some("server_error")));
    let chat = models_call(&live, None, "/v1/chat/completions", Some(json!({})));
    assert_eq!(chat.0, 500);
}

#[test]
fn control_close_ids() {
    let dir = tessera_testkit::Scratch::new("m5-close");
    let doc = json!({
        "config": {"pattern": ".", "default_num_special_tokens": 10},
        "vocab": [],
        "special_tokens": [
            {"rank": 5, "token_str": "[THINK]", "is_control": false},
            {"rank": 6, "token_str": "[/THINK]", "is_control": false},
        ],
    });
    std::fs::write(dir.join("tekken.json"), doc.to_string()).unwrap();
    let hf = tessera_tokenize::hf::Hf::open_dir(&dir).unwrap();
    let cfg = r#"{"response_template":{"fields":{"thinking":{"open":"[THINK]","close":"[/THINK]","control_close":true}}}}"#;
    let parser = tessera_chat::ResponseParser::from_config(cfg)
        .unwrap()
        .unwrap();
    assert_eq!(crate::control_close_ids(&HfTokens(hf), Some(&parser)), [6]);
}
