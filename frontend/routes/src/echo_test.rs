use crate::mocks::{done, json, stream, token};
use crate::{answer::Kind, echo::format_logprobs, fixtures::steps_slot};
use serde_json::json;
use tessera_chat::ResponseParser;
use tessera_tasks::api::{Step, StepLogprob, TopLogprob};
#[test]
fn echo_and_prompt_logprobs() {
    let cfg = json!({"response_template": {"fields": {}}}).to_string();
    let parser = ResponseParser::from_config(&cfg).unwrap().unwrap();
    let top = |id: u32, raw: &[u8], logprob: f32| TopLogprob {
        id,
        token: String::from_utf8_lossy(raw).into(),
        bytes: raw.to_vec(),
        logprob,
    };
    let entry = |id: u32, raw: &[u8], lp: f32| StepLogprob {
        id,
        token: String::from_utf8_lossy(raw).into(),
        bytes: raw.to_vec(),
        logprob: lp,
        top_logprobs: vec![top(id, raw, lp), top(99, b"z", -2.5)],
    };
    let steps = vec![
        Step::PromptLogprobs(vec![entry(98, b"b", -0.4), entry(99, b"c", -0.8)]),
        Step::Logprob(entry(100, b"x\xE2", -0.2)),
        token(100, "x"),
        Step::Logprob(entry(101, &[0x82], -0.2)),
        Step::Logprob(entry(102, &[0xAC], -0.2)),
        token(102, "€"),
        done("", 3),
    ];
    let mock = |steps, p| steps_slot(steps, true, p);
    let slot = mock(steps.clone(), Some(parser.clone()));
    let (text, chat) = ("/v1/completions", "/v1/chat/completions");
    let (_, w) = json(&slot, text, Some(json!({"prompt": "abc", "logprobs": 0})));
    assert_eq!(w["choices"][0]["logprobs"]["text_offset"], json!([0, 1, 1]));
    let invalid = [entry(1, b"x\xE2", 0.0), entry(2, b"a", 0.0)];
    assert!(format_logprobs(Kind::Text, true, false, &invalid)["text_offset"] == json!([0, 2]));
    let req = json!({"prompt": "abc", "max_tokens": 3, "echo": true, "logprobs": 0});
    let (status, got) = json(&slot, "/v1/completions", Some(req.clone()));
    let c = &got["choices"][0];
    let lps = &c["logprobs"];
    assert!(status == 200 && c["text"] == "abcx€" && c.get("prompt_logprobs").is_none());
    assert!(lps["tokens"] == json!(["a", "b", "c", "x\u{fffd}", "\u{fffd}", "\u{fffd}"]));
    assert_eq!(lps["text_offset"], json!([0, 1, 2, 3, 4, 4]));
    assert!(lps["token_logprobs"][0].is_null() && lps["top_logprobs"][0].is_null());
    assert_eq!(lps["token_logprobs"].as_array().unwrap().len(), 6);
    assert_eq!(lps["top_logprobs"][1].as_object().unwrap().len(), 1);
    let mut collision = steps.clone();
    collision[0] = Step::PromptLogprobs(vec![StepLogprob {
        top_logprobs: vec![top(98, b"b", -0.5), top(99, b"b", -2.5)],
        ..entry(98, b"b", -0.5)
    }]);
    let cslot = mock(collision, None);
    let creq = json!({"prompt": "abc", "max_tokens": 3, "echo": true, "logprobs": 2});
    let by_text = json(&cslot, text, Some(creq.clone())).1;
    let mut ireq = creq;
    ireq["return_tokens_as_token_ids"] = json!(true);
    let by_id = json(&cslot, text, Some(ireq)).1;
    let t = &by_text["choices"][0]["logprobs"];
    let i = &by_id["choices"][0]["logprobs"];
    assert_eq!(t["top_logprobs"][1].as_object().unwrap().len(), 1);
    assert!(i["top_logprobs"][1] == json!({"token_id:98": -0.5, "token_id:99": -2.5}));
    let ids = [97, 98, 100, 101, 102].map(|n| format!("token_id:{n}"));
    assert!(i["tokens"] == json!(ids) && t["text_offset"] == i["text_offset"]);
    let (s_status, sse) = stream(&slot, "/v1/completions", req);
    assert!(s_status == 200 && sse.contains("\"text\":\"abc\"") && sse.contains("\"text\":\"x\""));
    assert!(sse.contains("\"text_offset\":[3]") && sse.contains("\"text_offset\":[4,4]"));
    let slot2 = mock(vec![steps[0].clone(), done("", 0)], Some(parser));
    let req2 = json!({"prompt": "abc", "max_tokens": 0, "prompt_logprobs": 0});
    let (status2, got2) = json(&slot2, "/v1/completions", Some(req2));
    let plp = got2["choices"][0]["prompt_logprobs"].as_array().unwrap();
    assert!(status2 == 200 && plp.len() == 3 && plp[0].is_null());
    assert!(plp[1].as_object().unwrap().len() == 1 && plp[1]["98"]["decoded_token"] == "b");
    let msgs = json!([{"role": "user", "content": "hi"}]);
    let echo_none = json!({"prompt": "abc", "max_tokens": 0, "echo": true});
    for (p, b) in [
        (text, json!({"prompt": "abc", "prompt_logprobs": 25})),
        (text, echo_none),
        (chat, json!({"messages": msgs, "echo": true})),
    ] {
        assert_eq!(json(&slot2, p, Some(b)).0, 400);
    }
    let anthropic = json!({"max_tokens": 4, "messages": msgs});
    let cases = [
        (chat, json!({"messages": msgs}), "[DONE]"),
        (text, json!({"prompt": "hi"}), "[DONE]"),
        ("/v1/responses", json!({"input": "hi"}), "response.failed"),
        ("/v1/messages", anthropic, "event: error"),
    ];
    for (retryable, want) in [(true, 503u16), (false, 413u16)] {
        let message = "needs 72256902400 over 60129542144".into();
        let bad = mock(vec![Step::Error { message, retryable }], None);
        for (path, body, mark) in &cases {
            let (s1, got) = json(&bad, path, Some(body.clone()));
            let (s2, sse) = stream(&bad, path, body.clone());
            let m = got["error"]["message"].as_str().unwrap_or("");
            assert!(s1 == want && m.contains("72256902400") && m.contains("60129542144"));
            assert!(s2 == 200 && sse.contains("72256902400") && sse.contains(mark));
        }
    }
}
