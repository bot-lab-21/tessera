use crate::start::Options;
use crate::task::Load;
use crate::task::draft::{SpecBatch, drive_batch, drive_tuned};
use crate::task::intake::{Arrival, Feed};
use crate::task::tune::{ReloadMode, Served, Tuner};
use serde_json::{Value, json};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, mpsc};
use tessera_engine::progress::{Open, Progress, Unit};
use tessera_engine::settings::FAST_MAX_ROWS;
use tessera_engine::testing::{host_settings, open_engine};
use tessera_engine::turns::Turns;
use tessera_engine::{Batch, Engine, Error, Fair, Graph, Norm, Recipe, Request, Sink};
use tessera_models::decoder::{Config, stepper};
use tessera_models::shared::Swiglu;
use tessera_routes::Slot;
use tessera_routes::mocks::{MockGenerator, RULES, json, loaded};
use tessera_tasks::api::{Info, Params};
use tessera_tasks::{Generate, Job, Steer};
use tessera_testkit::{Noise, weights};
use tessera_tokenize::hf::Hf;
fn auth_status(method: &str, path: &str, hdr: Option<(&str, &str)>) -> Option<u16> {
    let headers = hdr.into_iter().map(|(a, b)| (a.into(), b.into())).collect();
    let req = tessera_http::Request {
        method: method.into(),
        path: path.into(),
        headers,
        ..tessera_http::Request::default()
    };
    crate::start::check_auth("k", &req).map(|r| r.status)
}
#[test]
fn api_key_auth() {
    let mut o = crate::start::Options::default();
    assert!(o.flag("--api-key", String::new()).is_none());
    assert!(o.flag("--api-key", "k".into()).is_some());
    let key = "--api-key-file";
    assert!(o.flag(key, "Cargo.toml".into()).is_none());
    let mut file = crate::start::Options::default();
    assert!(file.flag(key, "Cargo.toml".into()).is_some());
    assert!(file.flag("--api-key", "k".into()).is_none());
    let (chat, messages) = ("/v1/chat/completions", "/v1/messages");
    let protocol = "sec-websocket-protocol";
    let ws = (protocol, "realtime, openai-insecure-api-key.k");
    for (method, path, header, want) in [
        ("GET", "/health", None, None),
        ("POST", chat, None, Some(401)),
        ("GET", "/tune/schema", None, Some(401)),
        ("POST", "/tune/apply", None, Some(401)),
        ("POST", messages, Some(("x-api-key", "x")), Some(401)),
        ("POST", chat, Some(("authorization", "Bearer k")), None),
        ("POST", messages, Some(("x-api-key", "k")), None),
        ("GET", "/v1/realtime", Some(ws), None),
    ] {
        assert_eq!(auth_status(method, path, header), want, "{path}");
    }
    let slot = loaded(&Arc::new(MockGenerator::default()), false);
    assert_eq!(json(&slot, "/tune/schema", None).0, 404);
    assert_eq!(json(&slot, "/tune/apply", Some(json!({}))).0, 404);
}
#[test]
fn warm_rows_buckets() {
    use crate::task::{warm, warm_rows};
    assert!(warm_rows(1, None) == [1] && warm_rows(8, Some(4)) == [1, 2, 4, 8, 3]);
    assert_eq!(warm_rows(6, Some(12)), vec![1, 2, 4, 6, 3, 5, 7, 8, 9, 12]);
    let some = [1, 2, 4, 8, 3, 5, 6, 7, 9, 12, 16, 24, 32];
    assert_eq!(warm_rows(8, Some(32)), some);
    let many = [
        1, 2, 4, 8, 16, 32, 3, 5, 6, 7, 9, 12, 24, 40, 48, 56, 64, 96, 128, 160, 192, 224, 256,
    ];
    assert_eq!(warm_rows(32, Some(256)), many);
    let wp = warm::warm_prefill_rows;
    assert!(wp(1, false).is_empty() && wp(4, false) == [4]);
    assert_eq!(wp(64, false), [64, 56, 48, 40, 32, 24, 16]);
    let base = [
        2048, 1792, 1536, 1280, 1024, 768, 512, 256, 224, 192, 160, 128, 96, 64, 56, 48, 40, 32,
        24, 16,
    ];
    let hi = [16384, 12288, 8192, 6144, 4096, 3584, 3072, 2560];
    assert!(wp(2048, false) == base && wp(16384, false) == [&hi[..], &base].concat());
    let fine = wp(2048, true);
    assert!(fine.len() == base.len() + 7 && fine.windows(2).all(|w| w[0] > w[1]));
    let steps = [1920, 1664, 1408, 1152, 896, 640, 384];
    assert!(steps.iter().all(|r| fine.contains(r)));
    let (sw, mw) = (crate::task::spec_warm_rows, crate::task::mtp_warm_rows);
    assert!(sw(1, 7, 64, 0, 256) == 8 && sw(1, 7, 64, 15, 256) == 16);
    assert!(sw(4, 15, 64, 15, 256) == 64 && sw(4, 15, 64, 64, 256) == 65);
    assert!(sw(4, 15, 64, 128, 256) == 129 && sw(4, 15, 64, 128, 64) == 64);
    assert!(sw(16, 12, 64, 128, 256) == 208 && mw(16, 3, 64, 256) == 64);
    assert!(mw(16, 3, 0, 256) == 64 && mw(128, 3, 0, 256) == 256);
    let sc = crate::task::spec_warm_ceiling;
    assert!(sc(1, (7, 0), (15, 0)) == (7, 256) && sc(32, (3, 7), (15, 0)) == (15, 512));
    assert!(sc(128, (3, 7), (15, 0)) == (15, 1024) && sc(128, (3, 7), (0, 0)) == (6, 896));
    let ord = warm::warm_plan_buckets(2048, false, &many);
    let mut exp: Vec<_> = base.iter().map(|&r| (true, r)).collect();
    exp.extend(many.iter().map(|&r| (false, r)));
    let mut got: Vec<_> = ord.iter().map(|&(_, r, p, _)| (p, r)).collect();
    exp.sort_unstable();
    got.sort_unstable();
    let tail: Vec<_> = ord[ord.len() - 6..].iter().map(|x| x.1).collect();
    assert_eq!((got, tail), (exp, vec![16, 8, 4, 2, 1, 2048]));
    assert_eq!(ord[0], ("decode", 256, false, 1));
    assert_eq!(ord[ord.len() - 1], ("prefill", 2048, true, 2048));
}
/// A plain batch for a speculative one. Fails once stopped.
struct Plain<'a>(Batch<'a>, &'a AtomicBool, bool);
impl SpecBatch for Plain<'_> {
    fn busy(&self) -> bool {
        self.0.busy()
    }
    fn submit(&mut self, request: Request, mut sink: Sink) {
        if self.2 {
            sink(tessera_engine::Event::Done(tessera_engine::Reason::Context));
            return;
        }
        self.0.submit(request, sink);
    }
    fn settle(&mut self) -> Result<(), Error> {
        self.0.settle()
    }
    fn step(&mut self) -> Result<bool, Error> {
        match self.1.load(Ordering::Acquire) {
            true => Err(Error::Stateful),
            false => self.0.step(),
        }
    }
    fn follow(&mut self) -> Result<(), Error> {
        Ok(())
    }
}
/// A generator over 32 one-word tokens.
fn words() -> Generate {
    let vocab: Vec<String> = (0..32).map(|i| format!("\"w{i}\": {i}")).collect();
    let file = format!(
        r#"{{"model": {{"type": "WordLevel", "vocab": {{{}}}, "unk_token": "w0"}}}}"#,
        vocab.join(", ")
    );
    Generate {
        tokenizer: Hf::from_json(file.as_bytes()).unwrap(),
        template: None,
        response: None,
        stop: Vec::new(),
        steer: Steer::Unguided("speculative decoding"),
        sampling: false,
        vision: None,
        audio: None,
        loop_guard: None,
    }
}
/// A `--tune` host engine at `shape`, its load and slot.
fn spec_load(
    shape: &[&str],
    peers: Option<&str>,
    check: impl FnOnce(&Load, &mut Engine, (&Graph, &Recipe), &Slot),
) {
    let g = stepper::<Norm, Swiglu>(&Config::toy(2, 32));
    let mut recipe = Recipe::default();
    for knob in shape {
        recipe.shape.parse(knob).unwrap();
    }
    let settings = host_settings();
    let mut engine = open_engine(&g, &weights(&g, &mut Noise(3)), 32, &recipe, &settings);
    let mut options = Options::default();
    options.given.insert("--tune", vec![String::new()]);
    if let Some(peers) = peers {
        options.ranks.flag("--peers", peers).unwrap();
    }
    let (slot, open) = (Arc::new(OnceLock::new()), Arc::new(Open::default()));
    let step = Progress::new(open).step("m", Unit::Items, None);
    let turns = Turns::new(RULES);
    let load = Load::new(&options, INFO, &slot, step, None, &turns);
    check(&load, &mut engine, (&g, &recipe), &slot);
}
/// The sizing dry run leaves the recall store closed.
#[test]
fn sizing_store_unlocked() {
    let dir = tessera_testkit::Scratch::new("sizing-recall");
    let (mut options, rs) = (Options::default(), dir.join("rs").display().to_string());
    options.given.insert("--recall-store", vec![rs]);
    let (slot, open) = (Arc::new(OnceLock::new()), Arc::new(Open::default()));
    let step = Progress::new(open).step("m", Unit::Items, None);
    let turns = Turns::new(RULES);
    let load = Load::new(&options, INFO, &slot, step, None, &turns);
    let _sizing = tessera_engine::sizer::sizing();
    let got = crate::recall::open(&load, &host_settings()).unwrap();
    assert!(got.is_some() && !dir.join("rs").exists());
}
/// Answers that each take three steps.
#[derive(Default)]
struct Answers {
    left: Vec<usize>,
    submitted: usize,
    steps: usize,
    count: Option<Arc<AtomicUsize>>,
}
impl SpecBatch for Answers {
    fn busy(&self) -> bool {
        !self.left.is_empty()
    }
    fn submit(&mut self, _: Request, _: Sink) {
        self.left.push(3);
        self.submitted += 1;
    }
    fn settle(&mut self) -> Result<(), Error> {
        Ok(())
    }
    fn step(&mut self) -> Result<bool, Error> {
        if let Some(count) = &self.count {
            count.fetch_add(1, Ordering::AcqRel);
        }
        self.steps += 1;
        for left in &mut self.left {
            *left -= 1;
        }
        self.left.retain(|&l| l > 0);
        Ok(true)
    }
    fn follow(&mut self) -> Result<(), Error> {
        Ok(())
    }
}
/// Verifies `drive_tuned` drains running answers while an apply waits.
fn drain_on_apply(tuner: &Tuner) {
    let (queue, jobs) = mpsc::channel();
    let mut feed = Feed::new(jobs, Box::new(Arrival::default()));
    let mut batch = Answers::default();
    batch.submit(Request::default(), Box::new(|_| true));
    let sink: Sink = Box::new(|_| true);
    queue.send(Job::new(Request::default(), sink)).unwrap();
    // The running answer finishes. The queued one waits.
    let asked = drive_tuned(&mut batch, &mut feed, Some(tuner), None).unwrap();
    let warps = asked.unwrap().recipe.shape.get("attn_res", "warps");
    assert!(warps == Some(4) && (batch.steps, batch.submitted) == (3, 1));
    assert_eq!(feed.ready(false).len(), 1);
    drop(queue);
    let idle = drive_tuned(&mut batch, &mut feed, None, None).unwrap();
    assert!(idle.is_none());
}
fn check_spec(immediate: bool) {
    spec_load(&[], None, |load, engine, at, slot| {
        if !immediate {
            let (live, tuner) = Served::new(load, words(), engine, Some(at), None, true, FULL);
            let b = br#"{"recipe":{"shape":[["attn_res:warps",4]]}}"#;
            assert!(live.tune.unwrap().apply(b).is_ok());
            drain_on_apply(&tuner.unwrap());
        }
        let served = Served::new(load, words(), engine, Some(at), None, true, None).0;
        let stop = AtomicBool::new(false);
        let (ended, (got, refused)) = std::thread::scope(|s| {
            let asked = s.spawn(|| ask(slot, &stop));
            let mut b = Plain(Batch::new(engine, Box::new(Fair)), &stop, immediate);
            let e = drive_batch(load, &mut b, served).unwrap_err();
            (e, asked.join().unwrap())
        });
        let got = got.unwrap();
        let l = got["launches"].as_u64();
        let ok = if immediate { l == Some(0) } else { l > Some(0) };
        let tok = if immediate { 0 } else { 2 };
        assert!(ok && got["tokens"] == tok, "{got}");
        assert!(refused.unwrap_err().contains("cannot reload"));
        assert_eq!(ended, Error::Stateful.to_string());
        let (m, mock) = (slot.wait(), MockGenerator::default());
        let (t, tk) = (m.tune.as_deref().unwrap(), m.tokens.as_ref());
        let b = br#"{"prompt_tokens":3,"tokens":1}"#;
        assert_eq!(t.measure(b, tk, &mock).unwrap_err(), ended);
    });
}
/// A prompt nobody waits for stops between two steps.
#[test]
fn halt_leaves_prompt() {
    static STEPS: crate::stop::Steps = crate::stop::Steps::new();
    let ((queue, jobs), (client, left)) = (mpsc::channel(), mpsc::channel::<()>());
    let sink: Sink = Box::new(move |_| client.send(()).is_err());
    queue.send(Job::new(Request::default(), sink)).unwrap();
    drop(queue);
    let gates = Arc::new(crate::task::priority::Gates::default());
    let (step, held) = (gates.input.hold(), gates.clone());
    let count = Arc::new(AtomicUsize::new(0));
    let engine = {
        let count = count.clone();
        std::thread::spawn(move || {
            let mut feed = Feed::new(jobs, Box::new(Arrival::default()));
            feed.steps = &STEPS;
            let mut batch = Answers {
                count: Some(count),
                ..Answers::default()
            };
            drive_tuned(&mut batch, &mut feed, None, Some(&held)).map(drop)
        })
    };
    assert!(left.recv().is_err(), "a step runs");
    assert!(!STEPS.is_idle(), "a step runs");
    let done = Arc::new(AtomicBool::new(false));
    let halt = {
        let done = done.clone();
        std::thread::spawn(move || {
            STEPS.halt_and_wait();
            done.store(true, Ordering::Release);
        })
    };
    while !STEPS.is_halted() {
        std::thread::yield_now();
    }
    assert!(!done.load(Ordering::Acquire), "halt waits for step");
    assert!(STEPS.begin().is_none(), "halted step refused");
    drop(step);
    halt.join().unwrap();
    assert!(done.load(Ordering::Acquire));
    engine.join().unwrap().unwrap();
    assert_eq!(count.load(Ordering::Acquire), 1, "no later step");
}

#[test]
fn closed_pull_stays_idle() {
    static STEPS: crate::stop::Steps = crate::stop::Steps::new();
    let (queue, jobs) = mpsc::channel::<Job>();
    drop(queue);
    let mut feed = Feed::new(jobs, Box::new(Arrival::default()));
    feed.steps = &STEPS;
    assert!(feed.pull(false).is_none());
    assert!(STEPS.is_idle(), "closed pull stays idle");
}
#[test]
fn spec_measures() {
    [false, true].into_iter().for_each(check_spec);
}
#[test]
fn spec_schema() {
    let peers = Some("127.0.0.1:12001,127.0.0.1:12002");
    spec_load(&["batch:rows=2"], peers, |load, engine, at, _| {
        let draft = Some((engine.probe(), at.1));
        let mut serve = |draft, batched, mode| {
            Served::new(load, words(), engine, Some(at), draft, batched, mode)
        };
        let (solo, no_live) = serve(None, false, FULL);
        assert!(no_live.is_none());
        let refused = solo.tune.unwrap().apply(br#"{"recipe": {}}"#).unwrap_err();
        assert!(refused.contains("cannot reload"), "{refused}");
        let (fixed, live) = serve(None, true, FULL);
        assert!(live.is_some());
        let tune = fixed.tune.unwrap();
        assert_eq!(tune.schema()["reload_mode"], "live_only");
        let slow = br#"{"recipe": {"shape": [["attn_res:warps", 4]]}}"#;
        let refused = tune.apply(slow).unwrap_err();
        assert!(refused.contains("cannot reload"), "{refused}");
        let (rt, lr) = serve(draft, true, Some(ReloadMode::Retune));
        lr.unwrap().set_draft_k(2);
        let rs = rt.tune.unwrap().schema();
        let modes = ["can_reload", "draft_reload", "reload_mode"].map(|k| &rs[k]);
        assert_eq!(modes, [&json!(true), &json!(false), &json!("retune")]);
        assert_eq!(rs["draft"]["draft_k"], 2);
        let mut schema = |batched| serve(None, batched, None).0.tune.unwrap().schema();
        let (one, many) = (schema(false), schema(true));
        assert_eq!(one["ranked"], true);
        let rows = [&one["prefill_rows"], &many["prefill_rows"]];
        assert_eq!(rows, [&json!(FAST_MAX_ROWS), &json!(2)]);
        assert_eq!([&one["slots"], &many["slots"]], [&json!(1), &json!(4)]);
    });
}
/// Measures and applies through `slot`, then stops the loop.
fn ask(slot: &Slot, stop: &AtomicBool) -> (Result<Value, String>, Result<Value, String>) {
    let model = slot.wait();
    let tune = model.tune.as_deref().unwrap();
    let generator = model.generator.as_deref().unwrap();
    let ask = br#"{"prompt_tokens": 3, "tokens": 2}"#;
    let got = tune.measure(ask, model.tokens.as_ref(), generator);
    let refused = tune.apply(br#"{"recipe": {}}"#);
    // A last job wakes the loop, which then stops.
    stop.store(true, Ordering::Release);
    let _ = generator.generate(vec![1], Params::default(), Box::new(|_| true));
    (got, refused)
}
#[test]
fn ranked_retune_rollback() {
    use crate::task::tune::{follow_retune, sync_retune};
    use tessera_engine::comm::Transport;
    use tessera_engine::testing::{float_weights, loopback_links, row, two_place};
    let open = |[sums, ctl]: [tessera_engine::comm::Sockets; 2], r: &Recipe| {
        let g = stepper::<Norm, Swiglu>(&Config::qwen3_small());
        let s = host_settings();
        let (w, ctl): (_, Box<dyn Transport>) = (float_weights(&g, 3), Box::new(ctl));
        let mut e = Engine::open_ranked(g, 16, (r, &s), two_place(false), sums, ctl).unwrap();
        e.load(&w).unwrap();
        e
    };
    let ([[s0, s1], [c0, c1]], r0) = (loopback_links(), Recipe::default());
    let r1 = r0.clone();
    let f = std::thread::spawn(move || {
        let (mut e, mut cur) = (open([s1, c1], &r1), r1);
        let follow = |e: &mut Engine| e.follow().map_err(|e| e.to_string());
        follow_retune(&mut e, &mut cur, None, follow, |_, _| Ok(())).unwrap();
        cur
    });
    let (mut lead, mut cur, mut next) = (open([s0, c0], &r0), r0.clone(), r0.clone());
    let ask = br#"{"recipe":{"shape":[["batch:rows",4]]}}"#;
    next.shape.parse("batch:rows=4").unwrap();
    let n0 = lead.step(&[row(0, 1, 0)]).unwrap().len();
    let slow = Err("fast path required".to_string());
    for (verdict, want, p) in [(slow, &r0, row(0, 2, 1)), (Ok(()), &next, row(0, 3, 2))] {
        lead.dismiss().unwrap();
        lead.tune_ranks(ask).unwrap();
        lead.agree(Ok(())).unwrap().unwrap();
        let ok = verdict.is_ok();
        let synced = sync_retune(&mut lead, &mut cur, next.clone(), |_, _| verdict);
        let (err, fatal) = synced.unwrap();
        assert!(fatal.is_none() && cur == *want && err.is_none() == ok);
        assert!(err.is_none_or(|e| e.contains("fast path")));
        assert_eq!(lead.step(&[p]).unwrap().len(), n0);
    }
    let _ = (0..2).try_for_each(|_| lead.dismiss());
    assert_eq!(f.join().unwrap(), next);
}
const FULL: Option<ReloadMode> = Some(ReloadMode::SpecFull);
pub(crate) const INFO: Info = Info {
    name: String::new(),
    context: 32,
};
