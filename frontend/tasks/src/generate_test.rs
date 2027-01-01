use crate::Error;
use crate::api::*;
use crate::generate::{
    Generate, Queued, SPEC_ACCEPTED, SPEC_DRAFTED, STRICT_BYPASSED, STRICT_ENFORCED, Steer,
};
use crate::guided::Guides;
use crate::scopes::{think_limit, think_phase};
use std::sync::{Arc, Mutex, mpsc};
use tessera_chat::ResponseParser;
use tessera_engine::{Event, Guide, Prefix, Reason, ThinkLimit, ThinkPhase, TokenSeq};
use tessera_tokenize::hf::Hf;

/// A tokenizer with the one word `a`.
const TINY: &[u8] = br#"{"model": {"type": "WordLevel", "vocab": {"a": 0}, "unk_token": "a"}}"#;

struct Open;

impl Guides for Open {
    fn guide(&self, _: &Format) -> Result<Box<dyn Guide>, Error> {
        Ok(Box::new(Prefix(Vec::new())))
    }
}

fn make_queued(file: &[u8], steer: Steer, jobs: mpsc::Sender<crate::generate::Job>) -> Queued {
    Queued {
        generate: Arc::new(Generate {
            tokenizer: Hf::from_json(file).unwrap(),
            template: None,
            response: None,
            stop: Vec::new(),
            steer,
            sampling: false,
            vision: None,
            audio: None,
            loop_guard: None,
        }),
        jobs: Mutex::new(jobs),
        sent: None,
        live: None,
        speech_start: None,
    }
}

/// Queues `params` and drops the steps.
fn ask(queued: &Queued, tokens: Vec<u32>, params: Params) -> Result<(), Error> {
    queued.generate(tokens, params, Box::new(|_| true))
}

/// The request field that refuses `params`.
fn refused(queued: &Queued, params: Params) -> &'static str {
    let err = ask(queued, vec![0], params).unwrap_err();
    err.downcast_ref::<Refused>().unwrap().1
}

/// Thinking params with room for 40 tokens.
fn thinking(thinking_budget: Option<u32>) -> Params {
    let mut p = Params::default();
    (p.max_tokens, p.starts_thinking, p.thinking_budget) = (40, true, thinking_budget);
    p
}

type Change = fn(&mut Params);

fn done(tokens: usize, cached: usize) -> Step {
    Step::Done {
        text: String::new(),
        finish: Finish::Stop,
        tokens,
        cached,
    }
}

/// An answer needs `Done`. A closed channel is an error.
#[test]
fn collect_needs_done() {
    for ends in [false, true] {
        let (mut sink, steps) = channel();
        assert!(sink(Step::Token {
            id: 3,
            text: "a".into()
        }));
        let _ = ends && sink(done(1, 0));
        drop(sink);
        let got = collect(steps, &mut |_| {}).map_err(|e| e.to_string());
        let want = (vec![3], "a".to_string(), Finish::Stop);
        assert_eq!(got, ends.then_some(want).ok_or("the engine stopped".into()));
    }
}

#[test]
fn speculative_engine_gate() {
    let (jobs, queue) = mpsc::channel();
    let solo = make_queued(TINY, Steer::Guided(Some(Arc::new(Open))), jobs.clone());
    let b = &make_queued(TINY, Steer::Unguided("batched speculative decoding"), jobs);
    assert!(
        solo.supports_guides()
            && solo.supports_guided_formats()
            && !crate::api::Chat::has_template(&*solo.generate)
    );
    assert!(!b.supports_guides() && !b.supports_guided_formats());
    let with = |f: Change| {
        let mut p = Params::default();
        f(&mut p);
        p
    };
    let format: Change = |p| (p.format, p.penalties.presence) = (Some(Format::Object), 0.5);
    ask(&solo, vec![0], with(format)).unwrap();
    ask(b, vec![0], with(|p| p.logprobs = Some(2))).unwrap();
    assert!(queue.try_recv().unwrap().request.guide.is_some());
    let tt: Change = |p| p.sampling.think_temperature = Some(0.9);
    let cases: [(&Queued, Change, &str); 8] = [
        (b, format, "response_format"),
        (b, |p| p.penalties.presence = 0.5, "presence_penalty"),
        (b, |p| p.penalties.frequency = 0.5, "frequency_penalty"),
        (b, |p| p.penalties.repetition = 1.1, "repetition_penalty"),
        (b, |p| p.min_tokens = 4, "min_tokens"),
        (b, |p| p.tool_choice = ToolChoice::Required, "tool_choice"),
        (&solo, |p| p.sampling.temperature = 0.8, "temperature"),
        (&solo, tt, "think_temperature"),
    ];
    for (queued, change, field) in cases {
        assert_eq!(refused(queued, with(change)), field);
    }
    check_stop_token_identity();
}

fn check_stop_token_identity() {
    let file = r#"{"normalizer":{"type":"Prepend","prepend":"▁"},"model":{"type":"WordLevel","vocab":{"▁preface▁":0,"<think>é":1},"unk_token":"▁preface▁"},"decoder":{"type":"Sequence","decoders":[{"type":"Replace","pattern":{"String":"▁"},"content":" "},{"type":"Fuse"},{"type":"Strip","content":" ","start":1,"stop":0}]}}"#.as_bytes();
    let (jobs, queue) = mpsc::channel();
    let queued = make_queued(file, Steer::Guided(None), jobs);
    assert!(queued.supports_guides() && !queued.supports_guided_formats());
    let start = |stop: &str| {
        let (sink, rx) = channel();
        let mut params = Params::default();
        (params.stop, params.logprobs) = (vec![stop.into()], Some(0));
        queued.generate(vec![0], params, sink).unwrap();
        (rx, queue.recv().unwrap().into_parts().1)
    };
    let (rx, mut engine_sink) = start("ZZ");
    let sp = Event::Spec {
        drafted: 4,
        accepted: 2,
    };
    let (acc, dra) = (SPEC_ACCEPTED.sum() + 2, SPEC_DRAFTED.sum() + 4);
    let steps = (SPEC_ACCEPTED.count() + 1, SPEC_DRAFTED.count() + 1);
    assert!(engine_sink(sp) && engine_sink(Event::Token(0)) && engine_sink(Event::Token(1)));
    assert_eq!((SPEC_ACCEPTED.sum(), SPEC_DRAFTED.sum()), (acc, dra));
    assert_eq!((SPEC_ACCEPTED.count(), SPEC_DRAFTED.count()), steps);
    assert!(!engine_sink(Event::Done(Reason::Stop)));
    let mut want_spec = tessera_engine::SpecStats::default();
    want_spec.record(4, 2);
    let t = |token, s: &str| Step::Text {
        token,
        id: token as u32 - 1,
        text: s.into(),
    };
    let mut want = vec![t(1, " preface"), t(1, " "), t(2, "<think>"), t(2, "é")];
    want.extend([Step::Spec(want_spec), done(2, 0)]);
    assert_eq!(rx.try_iter().collect::<Vec<_>>(), want);
    let (rx, mut engine_sink) = start("é");
    let lp = serde_json::from_str(r#"{"token":1,"logprob":-0.5,"top":[]}"#);
    assert!(engine_sink(Event::Logprob(lp.unwrap())) && !engine_sink(Event::Token(1)));
    let steps: Vec<Step> = rx.try_iter().collect();
    assert!(matches!(&steps[0], Step::Logprob(e) if e.token == "<think>é"));
    assert_eq!(steps[1], Step::Stopped("é".into()));
    assert!(matches!(&steps[2..], [Step::Done { text, .. }] if text == "<think>"));
}

/// Thinking limits and phases accept up to four-token markers.
#[test]
fn think_limit_markers() {
    let vocab = r#"{"model":{"type":"WordLevel","unk_token":"a","vocab":{"a":0,"<think>":1,"</think>":2,"<|open|>":3,"<|close|>":4,"think":5,"<|sep|>":6}},"pre_tokenizer":{"type":"WhitespaceSplit"}}"#;
    let cfg =
        r#"{"response_template":{"fields":{"thinking":{"open":"<think>","close":"</think>"}}}}"#;
    let (tok, p, d) = (
        Hf::from_json(vocab.as_bytes()).unwrap(),
        ResponseParser::from_config(cfg).unwrap(),
        Params::default(),
    );
    let (mut p0, mut pp) = (Params::default(), Params::default());
    (p0.thinking_budget, p0.starts_thinking) = (Some(0), true);
    (pp.starts_thinking, pp.sampling.think_temperature) = (true, Some(0.9));
    assert!(
        think_limit(p.as_ref(), &tok, &d).unwrap().is_none()
            && think_phase(p.as_ref(), &tok, &d).unwrap().is_none()
    );
    // 3-token XTML-style markers are accepted (up to 4 tokens).
    let xcfg = r#"{"response_template":{"fields":{"thinking":{"open":"<|open|> think <|sep|>","close":"<|close|> think <|sep|>"}}}}"#;
    let xp = ResponseParser::from_config(xcfg).unwrap();
    let (xo, xc) = (
        TokenSeq::from_slice(&[3, 5, 6]).unwrap(),
        TokenSeq::from_slice(&[4, 5, 6]).unwrap(),
    );
    for (rp, open, close) in [(&p, TokenSeq::one(1), TokenSeq::one(2)), (&xp, xo, xc)] {
        let wl = ThinkLimit {
            open,
            close,
            budget: 0,
            inside: true,
        };
        let wp = ThinkPhase {
            open,
            close,
            inside: true,
        };
        assert_eq!(think_limit(rp.as_ref(), &tok, &p0).unwrap(), Some(wl));
        assert_eq!(think_phase(rp.as_ref(), &tok, &pp).unwrap(), Some(wp));
    }
    // Markers exceeding 4 tokens are still refused.
    let long = ResponseParser::from_config(&cfg.replace("</think>", "</think> a a a a")).unwrap();
    for rp in [None, long.as_ref()] {
        assert_eq!(think_limit(rp, &tok, &p0).unwrap_err().1, "thinking_budget");
        assert_eq!(
            think_phase(rp, &tok, &pp).unwrap_err().1,
            "think_temperature"
        );
    }
}

#[test]
fn think_temp_defaults() {
    let defaults = crate::api::SamplingDefaults {
        temperature: Some(0.6),
        think_temperature: Some(0.9),
        top_p: Some(0.95),
        top_k: Some(20),
        min_p: Some(0.0),
    };
    let pick = |temperature, think| {
        let s = defaults.resolve(temperature, think, None, None, None, None);
        s.map(|s| (s.temperature, s.think_temperature))
    };
    assert_eq!(pick(None, None).unwrap(), (0.6, Some(0.9)));
    assert_eq!(pick(Some(0.0), None).unwrap(), (0.0, None));
    assert_eq!(pick(Some(0.7), None).unwrap(), (0.7, None));
    assert_eq!(pick(Some(0.6), Some(1.0)).unwrap(), (0.6, Some(1.0)));
    assert_eq!(pick(None, Some(1.0)).unwrap(), (0.6, Some(1.0)));
    assert_eq!(pick(None, Some(-0.1)).unwrap_err().1, "think_temperature");
    assert_eq!(
        pick(None, Some(f32::NAN)).unwrap_err().1,
        "think_temperature"
    );
}

#[cfg(feature = "guided")]
#[test]
fn grammar_guide_forks() {
    let json = br#"{"version":"1.0","added_tokens":[{"id":5,"content":"<eos>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}],"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true},"decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true},"model":{"type":"BPE","vocab":{"{":0,"}":1,"\"a\"":2,":":3,"1":4},"merges":[]}}"#;
    let tok = Hf::from_json(json).unwrap();
    let set = crate::guided::guides(&tok, &[5], 1).unwrap();
    let schema = serde_json::json!({"type":"object","properties":{"a":{"type":"integer"}},"required":["a"],"additionalProperties":false});
    let mut g = set.guide(&Format::Schema(schema)).unwrap();
    let mut fork = g.fork().unwrap();
    let one = tessera_engine::Allowed::One;
    assert!(fork.allowed().unwrap() == one(0) && fork.accept(0).is_ok());
    assert!(fork.allowed().unwrap() == one(2) && g.allowed().unwrap() == one(0));
}

/// A thinking model with a loop guard, and its queue.
fn guarded(server: Option<&str>) -> (Queued, mpsc::Receiver<crate::generate::Job>) {
    let vocab = r#"{"model":{"type":"WordLevel","unk_token":"a","vocab":{"a":0,"b":1,"c":2,"x":3,"z":4,"<think>":5,"</think>":6,"y":7}},"pre_tokenizer":{"type":"WhitespaceSplit"}}"#;
    let cfg =
        r#"{"response_template":{"fields":{"thinking":{"open":"<think>","close":"</think>"}}}}"#;
    let (jobs, queue) = mpsc::channel();
    let mut queued = make_queued(vocab.as_bytes(), Steer::Guided(None), jobs);
    let g = Arc::get_mut(&mut queued.generate).unwrap();
    g.response = ResponseParser::from_config(cfg).unwrap();
    g.loop_guard = server.map(|s| tessera_loopguard::Spec::parse(s).unwrap().unwrap());
    (queued, queue)
}

/// A looping answer's run requests, client ids and last step.
fn guard_run(mode: &str, after: &[u32]) -> (Vec<tessera_engine::Request>, Vec<u32>, Step) {
    let (queued, queue) = guarded(Some(&format!("{mode},min=4,text=z")));
    let (sink, rx) = channel();
    let req = thinking(Some(100));
    queued.generate(vec![7, 7], req, sink).unwrap();
    let (first, mut engine) = queue.try_recv().unwrap().into_parts();
    assert!(engine(Event::Kept(2)));
    let seq = [0, 1, 2, 3].repeat(3);
    assert_eq!(
        seq.into_iter().filter(|&t| engine(Event::Token(t))).count(),
        11
    );
    assert!(!engine(Event::Done(Reason::Stop)));
    let (second, mut engine) = queue.try_recv().unwrap().into_parts();
    assert!(engine(Event::Kept(14)));
    after.iter().for_each(|&t| _ = engine(Event::Token(t)));
    engine(Event::Done(Reason::Stop));
    let steps: Vec<Step> = rx.try_iter().collect();
    let id = |s: &Step| match s {
        Step::Token { id, .. } => Some(*id),
        _ => None,
    };
    let ids = steps.iter().filter_map(id).collect();
    (vec![first, second], ids, steps.last().unwrap().clone())
}

#[test]
fn guard_resumes_run() {
    let (runs, ids, last) = guard_run("phrase", &[6, 7]);
    let reply = [[0, 1, 2, 3].repeat(3), vec![4]].concat();
    assert_eq!(runs[1].tokens, [vec![7, 7], reply.clone()].concat());
    assert_eq!((runs[1].max_tokens, runs[0].max_tokens), (40 - 13, 40));
    let mut limit = runs[0].think.unwrap();
    limit.budget = 100 - 13;
    assert_eq!(runs[1].think, Some(limit));
    assert_eq!((ids, last), ([reply, vec![6, 7]].concat(), done(15, 2)));
    // A close goes on outside the block.
    let (runs, ids, _) = guard_run("close", &[7]);
    assert!(runs[1].tokens[15..] == [6] && !runs[1].think.unwrap().inside);
    assert_eq!(ids[12..], [4, 6, 7]);
}

#[test]
fn guard_keeps_budget() {
    let (queued, queue) = guarded(Some("phrase,min=4,text=z"));
    let feed = |budget, ids: &[u32]| {
        ask(&queued, vec![7, 7], thinking(Some(budget))).unwrap();
        let (_, mut engine) = queue.try_recv().unwrap().into_parts();
        let fed = ids.iter().all(|&t| engine(Event::Token(t)));
        engine(Event::Done(Reason::Stop));
        (fed, queue.try_recv().ok().map(|j| j.into_parts().0))
    };
    let loops = [0, 1, 2, 3].repeat(3);
    // The phrase fits budget 13 only: one token.
    assert!(matches!(feed(12, &loops), (true, None)));
    let (fed, next) = feed(13, &loops);
    assert!(!fed && next.unwrap().think.unwrap().budget == 0);
    // Copies in an earlier think block do not count.
    let blocks = [[0, 1, 2, 3].repeat(2), vec![6, 7, 5, 0, 1, 2, 3]].concat();
    assert!(matches!(feed(100, &blocks), (true, None)));
}

#[test]
fn guard_steps_aside() {
    let (queued, queue) = guarded(Some("phrase,min=4"));
    let mut logprobs = thinking(None);
    logprobs.logprobs = Some(1);
    ask(&queued, vec![7], logprobs.clone()).unwrap();
    let (_, mut engine) = queue.try_recv().unwrap().into_parts();
    let loops = [0, 1, 2, 3].repeat(6);
    assert!(loops.into_iter().all(|t| engine(Event::Token(t))));
    let mut asked = logprobs;
    asked.loop_guard = tessera_loopguard::Ask::On;
    assert_eq!(refused(&queued, asked.clone()), "loop_guard");
    let plain = make_queued(TINY, Steer::Guided(None), mpsc::channel().0);
    asked.logprobs = None;
    let err = ask(&plain, vec![0], asked).unwrap_err();
    assert!(err.to_string().contains("think markers"));
}

#[test]
fn strict_tool_bypass() {
    let (tx, _rx) = mpsc::channel();
    let (b, e) = (STRICT_BYPASSED.get(), STRICT_ENFORCED.get());
    let mut p = Params::default();
    let parameters = Some(serde_json::json!({}));
    let spec = ToolSpec {
        name: "p".into(),
        parameters,
        strict: true,
    };
    p.tools.push(spec);
    assert!(p.parallel_tool_calls && p.tools[0].parameters.is_some());
    for steer in [Steer::Guided(None), Steer::Unguided("unguided")] {
        ask(&make_queued(TINY, steer, tx.clone()), vec![0], p.clone()).unwrap();
    }
    p.tools[0].strict = false;
    let g0 = make_queued(TINY, Steer::Guided(None), tx);
    ask(&g0, vec![0], p.clone()).unwrap();
    assert!(STRICT_BYPASSED.get() - b == 2 && STRICT_ENFORCED.get() == e);
    #[cfg(feature = "guided")]
    {
        let mut v = serde_json::json!({"Ġ": 94, "Ċ": 95});
        (33..127u8).for_each(|c| v[(c as char).to_string()] = (c - 33).into());
        let tj = serde_json::to_vec(&serde_json::json!({"version":"1.0","added_tokens":[{"id":96,"content":"<eos>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}],"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true},"decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true},"model":{"type":"BPE","vocab":v,"merges":[]}})).unwrap();
        let tok = Hf::from_json(&tj).unwrap();
        let set = crate::guided::guides(&tok, &[96], 4).unwrap();
        let qwen = std::fs::read_to_string("../chat/formats/qwen3.json").unwrap();
        let cfg = format!(r#"{{"response_template":{qwen}}}"#);
        let rp = ResponseParser::from_config(&cfg).unwrap();
        let (tx, rx) = mpsc::channel();
        let mut q = make_queued(&tj, Steer::Guided(Some(set)), tx);
        Arc::get_mut(&mut q.generate).unwrap().response = rp.clone();
        (p.tool_choice, p.tools[0].strict) = (ToolChoice::Function("p".into()), true);
        let good = serde_json::json!({"type":"object","properties":{"a":{"type":"integer"}},"required":["a"],"additionalProperties":false});
        p.tools[0].parameters = Some(good);
        ask(&q, vec![0], p.clone()).unwrap();
        assert!(STRICT_ENFORCED.get() - e == 1 && STRICT_BYPASSED.get() - b == 2);
        let mut g = rx.try_recv().unwrap().request.guide.unwrap();
        let pre = rp.unwrap().call_prefix_for(Some("p"), false, false);
        for id in tok.encode_marked(&pre.unwrap()).unwrap() {
            assert_eq!(g.allowed().unwrap(), tessera_engine::Allowed::One(id));
            g.accept(id).unwrap();
        }
        assert!(g.allowed().unwrap().allows(b'{' as u32 - 33) && !g.allowed().unwrap().allows(0));
        p.tools[0].parameters = Some(serde_json::json!({"$ref": "#/defs/missing"}));
        ask(&q, vec![0], p).unwrap();
        assert!(STRICT_ENFORCED.get() - e == 1 && STRICT_BYPASSED.get() - b == 3);
    }
}
