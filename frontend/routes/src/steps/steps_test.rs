use crate::mocks::{MockChat, MockGenerator, json, loaded, on_chat, stream};
use crate::{
    API_ERRORS, CACHED_SIZE, DECODE, FINISHED_ABORTED, FINISHED_LENGTH, FINISHED_STOP, MADE_SIZE,
    Model, PROMPT_SIZE, Slot, TPOT, TTFT,
};
use serde_json::json;
use std::sync::{Arc, OnceLock};
use tessera_tasks::Error;
use tessera_tasks::api::{Finish, Generator, Params, Read, Score, Sink};

#[test]
fn steps_count_finishes() {
    let ask = |slot: &Slot| json(slot, "/v1/completions", Some(json!({"prompt": "abcd"})));
    let (errors, ttft, tpot) = (API_ERRORS.get(), TTFT.count(), TPOT.count());
    let decodes = DECODE.count();
    let finishes = || [&FINISHED_STOP, &FINISHED_LENGTH, &FINISHED_ABORTED].map(|c| c.get());
    let before = finishes();
    let sizes = || [&PROMPT_SIZE, &CACHED_SIZE, &MADE_SIZE].map(|h| (h.count(), h.sum()));
    let small = sizes();
    assert_eq!(ask(&Slot::default()).0, 503);
    assert!(API_ERRORS.get() > errors);
    let (status, got) = ask(&loaded(&Arc::default(), false));
    assert_eq!(status, 200);
    let t = &got["timings"];
    assert!(t["prompt_n"] == 1 && t["cache_n"] == 3 && t["predicted_n"] == 2);
    for ((now, was), n) in sizes().into_iter().zip(small).zip([4, 3, 2]) {
        assert!(now.0 > was.0 && now.1 >= was.1 + n);
    }
    let n = t["predicted_per_second"].as_f64().unwrap() * t["predicted_ms"].as_f64().unwrap();
    assert!((n - 1000.).abs() < 1e-6);
    let capped = MockGenerator {
        pieces: vec!["a".into(), "b".into()],
        finish: Some(Finish::Length),
        ..MockGenerator::default()
    };
    assert_eq!(ask(&loaded(&Arc::new(capped), false)).0, 200);
    assert_eq!(ask(&dead_slot(false)).0, 500);
    assert!(TTFT.count() >= ttft + 2 && TPOT.count() >= tpot + 2);
    assert!(DECODE.count() >= decodes + 2);
    assert!(finishes().iter().zip(before).all(|(now, was)| *now > was));
    let one = loaded(&Arc::new(MockGenerator::saying(&["x"])), false);
    let (_, got) = ask(&one);
    let t = &got["timings"];
    assert!(t["predicted_n"] == 1 && t.get("predicted_per_second").is_none());
}

struct DeadGenerator {
    reject_enqueue: bool,
}
impl Generator for DeadGenerator {
    fn generate(&self, _prompt: Vec<u32>, _params: Params, _sink: Sink) -> Result<(), Error> {
        if self.reject_enqueue {
            return Err("the engine stopped".into());
        }
        Ok(())
    }
}
impl Score for DeadGenerator {
    fn score(&self, _prompt: Vec<u32>, _reads: Vec<Read>) -> Result<Vec<Vec<f32>>, Error> {
        Err("the engine stopped".into())
    }
}
fn dead_slot(reject_enqueue: bool) -> Slot {
    let dead = Arc::new(DeadGenerator { reject_enqueue });
    let chat = Arc::new(MockChat { response: None });
    let mut model = Model {
        strict: false,
        score: Some(dead.clone()),
        ..on_chat(chat, dead)
    };
    model.info.context = 512;
    Arc::new(OnceLock::from(model))
}
#[test]
fn stopped_worker_errors() {
    let chat = json!({"messages": [{"role": "user", "content": "hi"}]});
    let msg = json!({"max_tokens": 2, "messages": [{"role": "user", "content": "hi"}]});
    for reject in [true, false] {
        let slot = dead_slot(reject);
        let (status, body) = json(&slot, "/v1/chat/completions", Some(chat.clone()));
        assert_eq!((status, body["error"]["code"].as_u64()), (500, Some(500)));
        let (status, body) = json(&slot, "/v1/messages", Some(msg.clone()));
        let kind = body["error"]["type"].as_str();
        assert_eq!((status, kind), (500, Some("api_error")));
    }
    let dropped = dead_slot(false);
    let (_, sse) = stream(&dropped, "/v1/chat/completions", chat);
    let failed = sse.contains("\"code\":500") && sse.contains("InternalServerError");
    assert!(failed, "{sse}");
    let (_, sse) = stream(&dropped, "/v1/messages", msg);
    assert!(sse.contains("\"type\":\"api_error\""), "{sse}");
    let decide = json!({"state": "x",
        "questions": {"c": {"type": "choice", "criteria": {"a": null, "b": null}}}});
    assert_eq!(json(&dropped, "/v1/systemone", Some(decide)).0, 500);
}
