use crate::http::route_with;
use crate::prompt::{
    Drama3History, HistoryTurn, PromptSegment, ReferenceItem, STRUCTURAL_TOKENS, build_rows_with,
    build_segments, split_text, validate_text,
};
use crate::qwen3_tts::{Q3Audio, Q3Model, Qwen3TtsScheduler, SlotFrames};
use crate::sched::{Codec, Runner, Scheduler, max_stride, parse_strides};
use crate::voices::validate_name;
use crate::wav::{decode_wav_rate, encode_wav};
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex, mpsc};
use tessera_http::{Body, Request, base64};
use tessera_tasks::Error;
use tessera_tasks::api::*;

const CB: usize = 10;
const SEM0: i32 = 248_099;

struct ByteTokens;
impl Tokens for ByteTokens {
    fn encode(&self, s: &str) -> Result<Vec<u32>, Error> {
        Ok(s.bytes().map(u32::from).collect())
    }
    fn decode(&self, ids: &[u32]) -> String {
        ids.iter().map(|&b| b as u8 as char).collect()
    }
}

static ENCODES: AtomicUsize = AtomicUsize::new(0);
struct MockSpeech(Option<(u16, &'static str)>);
impl Speech for MockSpeech {
    fn info(&self) -> SpeechInfo {
        SpeechInfo {
            sample_rate: 44_100,
            codebooks: CB,
            frame_samples: 2048,
            eos_token: 248_046,
            semantic_start: SEM0 as u32,
            max_prompt_rows: 8192,
            model: "drama-3",
        }
    }
    fn synthesize(
        &self,
        _: Vec<i32>,
        _: usize,
        p: SpeechParams,
        mut s: SpeechSink,
    ) -> Result<(), Error> {
        if let Some((status, message)) = self.0.map(|(st, m)| (st, m.to_string())) {
            let _ = status == 0 || s(SpeechStep::Error { status, message });
            return Ok(());
        }
        let codes = if p.emit_codes { vec![7; CB] } else { vec![] };
        let chunk = SpeechChunk {
            frames: 1,
            pcm: vec![1, 0, 2, 0, 3, 0, 4, 0],
            codes,
        };
        if s(SpeechStep::Chunk(chunk)) {
            let _ = s(SpeechStep::Done {
                finish: Finish::Stop,
                frames: 1,
            });
        }
        Ok(())
    }
    fn encode_audio(&self, pcm: &[f32]) -> Result<Vec<i32>, Error> {
        assert!(!pcm.is_empty());
        ENCODES.fetch_add(1, Relaxed);
        Ok((0..CB as i32).collect())
    }
}

fn mock_model(speech: Option<Arc<dyn Speech>>) -> Model {
    let info = Info {
        name: "drama-3".into(),
        context: 32_768,
    };
    let mut m = Model::new(info, Arc::new(ByteTokens));
    m.speech = speech;
    m
}

fn call(model: &Model, dir: &Path, m: &str, p: &str, body: &str) -> (u16, Vec<u8>) {
    let (path, query) = p.split_once('?').unwrap_or((p, ""));
    let req = Request {
        method: m.into(),
        path: path.into(),
        query: query.into(),
        body: body.as_bytes().to_vec(),
        ..Request::default()
    };
    let resp = route_with(model, &req, dir);
    match resp.body {
        Body::Full { bytes, .. } => (resp.status, bytes),
        Body::Stream { chunks, .. } => chunks
            .iter()
            .collect::<Result<Vec<_>, _>>()
            .map_or((0, vec![]), |c| (resp.status, c.concat())),
        Body::Events(_) | Body::Upgrade { .. } => (resp.status, Vec::new()),
    }
}

fn arr(v: &Value) -> &[Value] {
    v.as_array().unwrap()
}

fn txt<'a>(v: &'a Value, k: &str) -> &'a str {
    v[k].as_str().unwrap()
}

fn flat(v: &Value) -> Vec<i32> {
    let ints = arr(v).iter().flat_map(arr);
    ints.map(|x| x.as_i64().unwrap() as i32).collect()
}

/// A sink that keeps every step, and its receiver.
fn sink_all() -> (SpeechSink, mpsc::Receiver<SpeechStep>) {
    let (tx, rx) = mpsc::channel();
    (Box::new(move |s| tx.send(s).is_ok()), rx)
}

fn sink_once(tx: mpsc::Sender<SpeechStep>) -> SpeechSink {
    Box::new(move |s| {
        let _ = tx.send(s);
        false
    })
}

type Drained = (Vec<(usize, usize, usize)>, Option<(Finish, usize)>);

fn drain_steps(rx: mpsc::Receiver<SpeechStep>) -> Drained {
    let (mut chunks, mut fin) = (vec![], None);
    for step in rx {
        match step {
            SpeechStep::Chunk(c) => chunks.push((c.frames, c.pcm.len(), c.codes.len())),
            SpeechStep::Done { finish, frames } => {
                fin = Some((finish, frames));
                break;
            }
            SpeechStep::Error { message, .. } => panic!("{message}"),
        }
    }
    (chunks, fin)
}

#[test]
fn golden_cases() {
    let raw = include_str!("../tests/cases/drama3_golden.json");
    let cases: Vec<Value> = serde_json::from_str(raw).unwrap();
    assert_eq!(cases.len(), 50);
    let open = |d: std::path::PathBuf| {
        tessera_tokenize::hf::Hf::open_dir(&d.join("drama-3"))
            .or_else(|_| tessera_tokenize::hf::Hf::open_dir(&d))
            .ok()
    };
    let tok = tessera_frontend_settings::check_dir()
        .and_then(open)
        .filter(|t| t.id("<|semantic:0|>").is_some());
    for c in &cases {
        let (name, text, pt) = (txt(c, "name"), txt(c, "text"), txt(c, "prompt_text"));
        let mb = c["max_bytes"].as_u64().unwrap() as usize;
        let ms = c["max_speakers"].as_u64().unwrap() as usize;
        let ec = arr(&c["expected_chunks"]);
        let exp_c: Vec<_> = ec.iter().map(|v| v.as_str().unwrap()).collect();
        assert_eq!(split_text(text, mb, ms), exp_c, "{name}");
        let mut refs = Vec::new();
        for r in arr(&c["refs"]) {
            let (text, codes) = (txt(r, "text").into(), flat(&r["codes"]));
            refs.push(ReferenceItem { text, codes });
        }
        let mut hist = Vec::new();
        for h in arr(&c["history"]) {
            let (text, codes) = (txt(h, "text").into(), flat(&h["codes"]));
            hist.push(HistoryTurn { text, codes });
        }
        let segs = build_segments(pt, &refs, &hist, CB).unwrap();
        let exp_segs = arr(&c["expected_segments"]);
        assert_eq!(segs.len(), exp_segs.len(), "{name}");
        let mut map = HashMap::new();
        for (seg, exp) in segs.iter().zip(exp_segs) {
            match seg {
                PromptSegment::Text(st) => {
                    assert_eq!(st, txt(exp, "text"), "{name}");
                    let xs = arr(&exp["ids"]);
                    let ids: Vec<_> = xs.iter().map(|x| x.as_u64().unwrap() as u32).collect();
                    map.insert(st.clone(), ids);
                }
                PromptSegment::Audio(a) => assert_eq!(a, &flat(&exp["audio"])),
            }
        }
        let exp = flat(&c["expected_rows"]);
        let f = |k: &str| Ok(map[k].clone());
        let (rows, n) = build_rows_with(pt, &refs, &hist, CB, SEM0, 8192, f).unwrap();
        assert!(n * (CB + 1) == exp.len() && rows == exp, "{name}");
        if let Some(t) = &tok {
            let enc = |k: &str| t.encode(k).map_err(|e| e.to_string());
            let (real, _) = build_rows_with(pt, &refs, &hist, CB, SEM0, 8192, enc).unwrap();
            assert_eq!(real, exp, "real tok {name}");
        }
    }
    if let Some(t) = &tok {
        for (k, id) in [
            ("<|im_start|>", 248_045),
            ("<|im_end|>", 248_046),
            ("<|voice|>", 248_081),
            ("<|speaker:0|>", 248_083),
            ("<|semantic:4095|>", 252_194),
        ] {
            assert_eq!(t.id(k), Some(id));
        }
    }
}

#[test]
fn speech_routes() {
    for tok in STRUCTURAL_TOKENS {
        assert!(validate_text(&format!("a {tok} b"), "text").is_err());
    }
    for s in ["", " \t\u{3000}", "<|speaker:16|> a", "<|speaker:01|> a"] {
        assert!(validate_text(s, "text").is_err());
    }
    assert!(validate_text("<|speaker:15|> ok", "text").is_ok());
    let mut h = Drama3History::new(1);
    assert!((0..3).map(|i| h.keeps(i, 3)).eq([true, false, true]));
    for (t, v) in [("c0", 0), ("c1", 1), ("c2", 2)] {
        h.push(t.into(), vec![v; CB]);
    }
    assert!(h.candidates().len() == 3 && h.candidates()[0][1].text == "c2");
    let pcm = [16384i16, 0, -16384, 8192].map(i16::to_le_bytes).concat();
    let wav = encode_wav(&pcm, 44_100).unwrap();
    let dec = decode_wav_rate(&wav, 44_100, &Default::default()).unwrap();
    assert!(dec.len() == 4 && (dec[0] - 0.5).abs() < 1e-3);
    let long = encode_wav(&vec![0u8; 61 * 8_000 * 2], 8_000).unwrap();
    let err = decode_wav_rate(&long, 44_100, &Default::default()).unwrap_err();
    assert!(err.contains("exceeds maximum"));
    let dir = tessera_testkit::scratch("speech-routes");
    assert!(validate_name("default").is_err() && validate_name("../x").is_err());
    let off = mock_model(None);
    let go = |m: &Model, k: &str, p: &str, b: &str| call(m, &dir, k, p, b);
    let (p_sp, p_vc) = ("/v1/audio/speech", "/v1/audio/voices");
    assert_eq!(go(&off, "POST", p_sp, r#"{"input":"hi"}"#).0, 400);
    assert_eq!(go(&off, "GET", p_vc, "").0, 400);
    let m = mock_model(Some(Arc::new(MockSpeech(None))));
    let sp = |b: &str| go(&m, "POST", p_sp, b);
    let (st, raw) = sp(r#"{"model":"drama-3","input":"Hi!","stream":true,"top_k":30}"#);
    let (stw, w) = sp(r#"{"model":"drama-3","input":"Hi!","response_format":"wav"}"#);
    assert!(st == 200 && raw.len() == 8 && stw == 200 && &w[..4] == b"RIFF");
    let b64 = base64(&wav);
    let up = format!(r#"{{"name":"narrator","text":"Hi.","audio":"{b64}"}}"#);
    assert_eq!(go(&m, "POST", p_vc, &up).0, 200);
    let (st, ls) = go(&m, "GET", p_vc, "");
    let lv: Value = serde_json::from_slice(&ls).unwrap();
    assert!(st == 200 && lv["voices"][0]["name"] == "narrator");
    let clone = format!(
        r#"{{"input":"Hi","voice":"narrator","references":[{{"text":"R","audio":"{b64}"}}],"vq_codes":[[0],[1],[2],[3],[4],[5],[6],[7],[8],[9]],"reference_text":"V","previous_takes":[{{"text":"P","codes":[0,1,2,3,4,5,6,7,8,9]}}]}}"#
    );
    let del = format!("{p_vc}/narrator");
    assert_eq!(sp(&clone).0, 200);
    let many = vec![format!(r#"{{"text":"R","audio":"{b64}"}}"#); 8193].join(",");
    let (st, why) = sp(&format!(r#"{{"input":"Hi","references":[{many}]}}"#));
    assert!(st == 400 && String::from_utf8_lossy(&why).contains("prompt rows"));
    ENCODES.store(0, Relaxed);
    let st = sp(&format!(r#"{{"input":"Hi","previous_takes":[{many}]}}"#)).0;
    assert_eq!((st, ENCODES.load(Relaxed)), (200, 2));
    assert_eq!(go(&m, "DELETE", &del, "").0, 200);
    assert_eq!(go(&m, "DELETE", &del, "").0, 404);
    for (b, want) in [
        (r#"{"input":"hi","max_new_tokens":9000}"#, 400),
        (r#"{"model":"other","input":"hi"}"#, 404),
        (r#"{"input":"hi","speed":1.5}"#, 400),
        (r#"{"input":"hi","response_format":"mp3"}"#, 400),
        (&format!(r#"{{"input":"Hi. [{}]"}}"#, "w".repeat(8000)), 0),
    ] {
        assert_eq!(sp(b).0, want);
    }
    let fm = |st| mock_model(Some(Arc::new(MockSpeech(Some((st, "busy"))))));
    let r = |st| go(&fm(st), "POST", p_sp, r#"{"input":"hi"}"#).0;
    assert_eq!((r(503), r(0)), (503, 500));
    // Standalone non-live speech ignores voices/query model fields.
    let sv = format!(r#"{{"model":"other","name":"sv","text":"Hi.","audio":"{b64}"}}"#);
    let other = |p: &str| format!("{p}?model=other");
    for (method, path, body) in [
        ("POST", other(p_sp), r#"{"input":"Hi!"}"#),
        ("POST", p_vc.to_string(), &sv),
        ("GET", other(p_vc), ""),
        ("DELETE", other(&format!("{p_vc}/sv")), ""),
    ] {
        assert_eq!(go(&m, method, &path, body).0, 200, "{method} {path}");
    }
}

#[derive(Default)]
struct Trace {
    off: Vec<usize>,
    dec: Vec<usize>,
    log: Vec<String>,
}

struct FakeRunner(Vec<usize>, Arc<Mutex<Trace>>, Option<usize>, usize);
impl FakeRunner {
    fn load(&mut self, kind: &str, s: usize, r: &[i32]) -> Result<(), String> {
        self.0[s] = r[0] as usize;
        let text: String = r.chunks(11).map(|c| c[0] as u8 as char).collect();
        self.1.lock().unwrap().log.push(format!("{kind}:{text}"));
        Ok(())
    }
}
impl Runner for FakeRunner {
    fn prefill_slot(
        &mut self,
        s: usize,
        r: &[i32],
        _: usize,
        _: &SpeechParams,
        _: u64,
    ) -> Result<(), String> {
        self.load("prefill", s, r)
    }
    fn append_rows(
        &mut self,
        s: usize,
        r: &[i32],
        _: usize,
        _: &SpeechParams,
        _: u64,
    ) -> Result<(), String> {
        self.load("append", s, r)
    }
    fn step_tower(&mut self, slots: &[usize]) -> Result<Vec<[i32; 11]>, String> {
        Ok(slots
            .iter()
            .map(|&s| match self.0[s] as i32 {
                0 => [248_046, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                v => {
                    self.0[s] -= 1;
                    [SEM0 + v, v, v, v, v, v, v, v, v, v, v]
                }
            })
            .collect())
    }
    fn step_backbone(&mut self, slots: &[usize]) -> Result<(), String> {
        self.3 += 1;
        self.1.lock().unwrap().log.push(format!("bb:{slots:?}"));
        if self.2 == Some(self.3) {
            return Err("backbone fault".into());
        }
        Ok(())
    }
    fn deactivate_slot(&mut self, s: usize) {
        self.1.lock().unwrap().off.push(s);
    }
}

struct FakeCodec(Arc<Mutex<Trace>>, Option<Vec<i16>>);
impl Codec for FakeCodec {
    fn reset_slot(&mut self, _: usize) -> Result<(), String> {
        self.0.lock().unwrap().log.push("reset".into());
        Ok(())
    }
    fn decode_frames(&mut self, slots: &[usize], c: &[i32], st: usize) -> Result<Vec<i16>, String> {
        assert_eq!(c.len(), slots.len() * st * CB);
        self.0.lock().unwrap().dec.push(st);
        Ok(vec![42i16; slots.len() * st * 4])
    }
    fn supports_overlap(&self) -> bool {
        true
    }
    fn launch_decode_frames(&mut self, sl: &[usize], c: &[i32], st: usize) -> Result<(), String> {
        assert!(c.len() == sl.len() * st * CB && self.1.is_none());
        let mut t = self.0.lock().unwrap();
        t.dec.push(st);
        t.log.push(format!("launch:{sl:?}:{st}"));
        self.1 = Some(vec![42i16; sl.len() * st * 4]);
        Ok(())
    }
    fn finish_decode_frames(&mut self) -> Result<Vec<i16>, String> {
        self.0.lock().unwrap().log.push("finish".into());
        self.1.take().ok_or_else(|| "no pending".into())
    }
    fn encode_audio(&mut self, pcm: &[f32]) -> Result<Vec<i32>, String> {
        Ok(vec![pcm.len() as i32; CB])
    }
}

fn spawn_fake(fail_bb: Option<usize>) -> (Scheduler, Arc<Mutex<Trace>>) {
    let tr = Arc::new(Mutex::new(Trace::default()));
    let mut info = MockSpeech(None).info();
    info.frame_samples = 4;
    info.max_prompt_rows = 600;
    let tc = tr.clone();
    let mk = move || {
        let r = FakeRunner(vec![0; 4], tc.clone(), fail_bb, 0);
        Ok((r, FakeCodec(tc, None), info))
    };
    let voices = std::path::PathBuf::from("/no-voices");
    let sc = Scheduler::spawn(4, vec![1, 1, 2, 4], Arc::new(ByteTokens), voices, mk).unwrap();
    (sc, tr)
}

fn say(c: &mut dyn SpeechClauses, text: &str) -> mpsc::Receiver<SpeechStep> {
    let (sink, rx) = sink_all();
    c.say(text, sink).unwrap();
    rx
}

fn clause_params(max_frames: usize) -> SpeechParams {
    SpeechParams {
        max_frames,
        temperature: 1.0,
        top_p: 0.98,
        top_k: 30,
        repetition_penalty: 1.0,
        seed: Some(1),
        emit_pcm: true,
        emit_codes: false,
    }
}

#[test]
fn clauses_keep_state() {
    let (sc, tr) = spawn_fake(None);
    let mut c = sc.open_clauses(None, clause_params(3)).unwrap();
    let (a, b) = (say(&mut *c, "one"), say(&mut *c, "two"));
    for rx in [a, b] {
        assert_eq!(drain_steps(rx).1, Some((Finish::Length, 3)));
    }
    let log = tr.lock().unwrap().log.join("|");
    assert!(log.contains("prefill:<|im_start|>system\n"));
    assert!(log.contains("append:<|im_end|>\n<|im_start|>user\n<|speaker:0|> two<|im_end|>"));
    assert_eq!(log.matches("reset").count(), 1);
}

#[test]
fn clauses_free_slots() {
    let (sc, _) = spawn_fake(None);
    let params = clause_params(8);
    let open = || sc.open_clauses(None, params).unwrap();
    let mut first = open();
    let (tx, rx) = mpsc::channel();
    first.say("one", sink_once(tx)).unwrap();
    rx.recv().unwrap();
    let mut held: Vec<_> = (0..4).map(|_| open()).collect();
    assert!(sc.open_clauses(None, params).is_err());
    static STEPS: AtomicUsize = AtomicUsize::new(0);
    sc.before_step(Box::new(|| _ = STEPS.fetch_add(1, Relaxed)))
        .unwrap();
    let (sink, job) = sink_all();
    sc.synthesize(vec![7], 1, clause_params(0), sink).unwrap();
    std::thread::sleep(std::time::Duration::from_millis(50));
    assert_eq!(STEPS.load(Relaxed), 0);
    held.pop();
    let mut last = open();
    let (ok, long) = (say(&mut *last, "a"), say(&mut *last, &"b".repeat(500)));
    assert_eq!(drain_steps(ok).1, Some((Finish::Length, 8)));
    let end = long.into_iter().last();
    assert!(matches!(end, Some(SpeechStep::Error { message, .. }) if message.contains("full")));
    assert_eq!(drain_steps(job).1, Some((Finish::Length, 0)));
}

#[test]
fn sched_flow() {
    assert_eq!(parse_strides(None).unwrap(), vec![1, 1, 2, 4]);
    assert_eq!(max_stride(&parse_strides(Some("2, 4")).unwrap()), 4);
    assert!(parse_strides(Some("3")).is_err() && parse_strides(Some("x")).is_err());
    let (sc, tr) = spawn_fake(None);
    assert_eq!(sc.encode_audio(&[0.0; 8]).unwrap(), vec![8; CB]);
    let p = SpeechParams {
        emit_codes: true,
        ..clause_params(10)
    };
    let (sink, rx) = sink_all();
    sc.synthesize(vec![7], 1, p, sink).unwrap();
    let (chunks, fin) = drain_steps(rx);
    let want = vec![(1, 8, 10), (1, 8, 10), (2, 16, 20), (3, 24, 30)];
    assert_eq!((chunks, fin), (want, Some((Finish::Stop, 7))));
    let (tx2, rx2) = mpsc::channel();
    let p2 = SpeechParams {
        max_frames: 5,
        seed: None,
        ..p
    };
    sc.synthesize(vec![9], 1, p2, sink_once(tx2)).unwrap();
    assert!(matches!(rx2.recv().unwrap(), SpeechStep::Chunk(c) if c.frames == 1));
    drop(sc);
    let g = tr.lock().unwrap();
    assert_eq!(&g.dec[..5], &[1, 1, 2, 2, 1]);
    assert!(g.off.contains(&overlapped_slot(&g.log)));
    let (sc2, tr2) = spawn_fake(Some(2));
    let (sink, rx3) = sink_all();
    sc2.synthesize(vec![5], 1, p, sink).unwrap();
    let mut steps = rx3.into_iter();
    assert!(steps.any(|s| matches!(s, SpeechStep::Error { .. })));
    drop(sc2);
    overlapped_slot(&tr2.lock().unwrap().log);
}

/// Returns the slot whose first launch overlaps one backbone step.
fn overlapped_slot(log: &[String]) -> usize {
    let at = log.iter().position(|e| e.starts_with("launch:[")).unwrap();
    let (slot, _) = log[at]["launch:[".len()..].split_once(']').unwrap();
    let slot: usize = slot.parse().unwrap();
    let want = [
        format!("launch:[{slot}]:1"),
        format!("bb:[{slot}]"),
        "finish".into(),
    ];
    assert_eq!(&log[at..at + 3], want);
    slot
}

const Q3_CB: usize = 16;

type Q3Gate = Arc<(Mutex<u8>, std::sync::Condvar)>;
type Log<T> = Arc<Mutex<Vec<T>>>;
struct FakeQ3Model(Vec<usize>, Log<TextSpeechReq>, Log<usize>, Q3Gate);
impl Q3Model for FakeQ3Model {
    fn prefill(&mut self, s: usize, req: &TextSpeechReq, _: u64) -> Result<(), String> {
        self.1.lock().unwrap().push(req.clone());
        if req.text == "fail" {
            return Err("bad prompt".into());
        }
        self.0[s] = req.text.parse().unwrap_or(1);
        Ok(())
    }
    fn step_active(&mut self, slots: &[usize]) -> Result<SlotFrames, String> {
        let mut g = self.3.0.lock().unwrap();
        if *g == 1 {
            *g = 2;
            self.3.1.notify_all();
        }
        drop(self.3.1.wait_while(g, |g| *g == 2).unwrap());
        let mut step = |s: usize| match self.0[s] {
            0 => (s, None),
            _ => {
                self.0[s] -= 1;
                (s, Some(vec![(s as u32) + 1; Q3_CB]))
            }
        };
        Ok(slots.iter().map(|&s| step(s)).collect())
    }
    fn deactivate(&mut self, s: usize) {
        let _g = self.3.0.lock().unwrap();
        self.2.lock().unwrap().push(s);
        self.3.1.notify_all();
    }
}

struct FakeQ3Audio(Log<(usize, usize, bool)>, Option<Vec<i16>>);
impl Q3Audio for FakeQ3Audio {
    fn reset_slot(&mut self, _: usize) -> Result<(), String> {
        assert!(self.1.is_none());
        Ok(())
    }
    fn decode_frames(&mut self, sl: &[usize], c: &[i32], st: usize) -> Result<Vec<i16>, String> {
        assert!(self.1.is_none() && c.len() == sl.len() * st * Q3_CB);
        self.0.lock().unwrap().push((sl.len(), st, false));
        Ok(vec![700i16; sl.len() * st * 4])
    }
    fn can_overlap(&self) -> bool {
        true
    }
    fn start_decode_async(&mut self, sl: &[usize], c: &[i32], st: usize) -> Result<(), String> {
        assert!(self.1.is_none() && c.len() == sl.len() * st * Q3_CB);
        self.0.lock().unwrap().push((sl.len(), st, true));
        self.1 = Some(vec![9i16; sl.len() * st * 4]);
        Ok(())
    }
    fn collect_decode_async(&mut self) -> Result<Vec<i16>, String> {
        self.1.take().ok_or_else(|| "no in-flight".into())
    }
    fn encode_audio(&mut self, pcm: &[f32]) -> Result<Vec<i32>, String> {
        Ok(vec![pcm.len() as i32; Q3_CB])
    }
    fn extract_speaker(&mut self, pcm: &[f32]) -> Result<Option<Vec<f32>>, String> {
        Ok(Some(vec![pcm.len() as f32; 3]))
    }
}

#[test]
fn qwen3_tts_flow() {
    let raw_pcm = [8192i16, -8192, 4096, 0].map(i16::to_le_bytes).concat();
    let mut wav24 = encode_wav(&raw_pcm, 24_000).unwrap();
    (4..8).chain(40..44).for_each(|i| wav24[i] = 0xFF);
    let dec24 = decode_wav_rate(&wav24, 24_000, &Default::default()).unwrap();
    assert!(dec24.len() == 4 && (dec24[0] - 0.25).abs() < 1e-3);
    let (seen, dropped, calls): (Log<_>, Log<_>, Log<_>) = Default::default();
    let gate: Q3Gate = Arc::default();
    let (s_c, d_c, c_c, g_c) = (seen.clone(), dropped.clone(), calls.clone(), gate.clone());
    let dir = tessera_testkit::scratch("qwen3-tts-routes");
    let mk_q3 = move || {
        let mut info = MockSpeech(None).info();
        (info.sample_rate, info.codebooks, info.frame_samples) = (24_000, Q3_CB, 4);
        (info.eos_token, info.semantic_start, info.model) = (2150, 0, "qwen3-tts");
        let m = FakeQ3Model(vec![0; 4], s_c, d_c, g_c);
        Ok((m, FakeQ3Audio(c_c, None), info))
    };
    let tok = Arc::new(ByteTokens);
    let sc =
        Arc::new(Qwen3TtsScheduler::spawn(4, vec![1, 1, 2, 4], tok, dir.clone(), mk_q3).unwrap());
    let dp = sc.default_params();
    assert_eq!((dp.max_frames, dp.top_k, dp.emit_pcm), (600, 50, true));
    assert!((dp.temperature - 0.9).abs() < 1e-6 && (dp.repetition_penalty - 1.05).abs() < 1e-6);
    let mut m = mock_model(Some(sc.clone()));
    m.info.name = "qwen3-tts".into();
    let post = |p: &str, b: &str| call(&m, &dir, "POST", p, b);
    let (sp, vc, b64) = ("/v1/audio/speech", "/v1/audio/voices", base64(&wav24));
    let q = r#"{"model":"qwen3-tts","input":"7","language":"english","non_streaming_mode":true}"#;
    let (st, raw) = post(sp, q);
    let (stw, w) = post(sp, r#"{"input":"1","response_format":"wav"}"#);
    let sr = u32::from_le_bytes(w[24..28].try_into().unwrap());
    assert_eq!((st, raw.len(), stw, sr), (200, 56, 200, 24_000));
    let icl = format!(r#"{{"name":"icl","text":"Ref.","audio":"{b64}"}}"#);
    let ref_d = format!(r#"{{"input":"D","references":[{{"audio":"{b64}"}}]}}"#);
    let c_req = r#"{"input":"C","voice":"icl","x_vector_only_mode":true}"#.into();
    for (p, b) in [
        (vc, format!(r#"{{"name":"xvec","audio":"{b64}"}}"#)),
        (vc, icl),
        (sp, r#"{"input":"A","voice":"xvec"}"#.into()),
        (sp, r#"{"input":"B","voice":"icl"}"#.into()),
        (sp, c_req),
        (sp, ref_d),
    ] {
        assert_eq!(post(p, &b).0, 200);
    }
    let long = format!(r#"{{"input":"{}"}}"#, "a".repeat(8192));
    let vq = |text: &str, frames: usize| {
        let c = vec!["0"; frames * Q3_CB].join(",");
        format!(r#"{{"input":"hi","vq_codes":[{{"text":"{text}","codes":[{c}]}}]}}"#)
    };
    for (b, want) in [
        (r#"{"input":"fail","stream":true}"#, 500),
        (r#"{"input":"hi","max_new_tokens":9000}"#, 400),
        (long.as_str(), 400),
        (&vq(&"a".repeat(8192), 1), 400),
        (&vq("Ref.", 8193), 400),
        (r#"{"input":"hi","language":42}"#, 400),
        (r#"{"input":"hi","non_streaming_mode":"yes"}"#, 400),
        (r#"{"input":"hi","x_vector_only_mode":1}"#, 400),
    ] {
        assert_eq!(post(sp, b).0, want);
    }
    let base = {
        let r = seen.lock().unwrap();
        assert_eq!((r.len(), r[0].non_streaming_mode), (7, true));
        assert_eq!(r[0].language.as_deref(), Some("english"));
        assert!((r[0].params.temperature - 0.9).abs() < 1e-6);
        assert_eq!(r[2].speaker_embed.as_deref(), Some(&[4.0; 3][..]));
        assert_eq!(r[2].ref_text.as_deref(), None);
        assert_eq!(r[3].ref_text.as_deref(), Some("Ref."));
        assert_eq!(r[3].ref_codes.as_ref().map(Vec::len), Some(Q3_CB));
        assert!(r[4].speaker_embed.is_some() && r[4].ref_text.is_none());
        assert!(r[5].speaker_embed.is_some());
        r[0].clone()
    };
    let mk = |text: &str, max_frames: usize| {
        let mut r = base.clone();
        (r.text, r.params.max_frames) = (text.into(), max_frames);
        r
    };
    let drain = |rx| {
        let (cs, fin) = drain_steps(rx);
        (cs.into_iter().map(|(f, _, _)| f).collect::<Vec<_>>(), fin)
    };
    let send = |r: TextSpeechReq| {
        let (sink, rx) = sink_all();
        sc.synthesize_text(r, sink).unwrap();
        rx
    };
    let (rx1, rx2) = (send(mk("7", 10)), send(mk("9", 3)));
    assert_eq!(drain(rx1), (vec![1, 1, 2, 3], Some((Finish::Stop, 7))));
    let (f2, fin2) = drain(rx2);
    assert!(f2.iter().sum::<usize>() == 3 && fin2 == Some((Finish::Length, 3)));
    let (txc, rxc) = mpsc::channel();
    sc.synthesize_text(mk("8", 8), sink_once(txc)).unwrap();
    assert!(matches!(rxc.recv().unwrap(), SpeechStep::Chunk(c) if c.frames == 1));
    let busy = |_: &mut u8| dropped.lock().unwrap().len() < 9;
    let mut g = gate.1.wait_while(gate.0.lock().unwrap(), busy).unwrap();
    calls.lock().unwrap().clear();
    *g = 1;
    drop(g);
    let r0 = send(mk("20", 30));
    let g = gate.0.lock().unwrap();
    drop(gate.1.wait_while(g, |g| *g < 2).unwrap());
    let rxs = [
        (r0, 20, Finish::Stop),
        (send(mk("20", 30)), 20, Finish::Stop),
        (send(mk("20", 30)), 20, Finish::Stop),
        (send(mk("20", 14)), 14, Finish::Length),
    ];
    *gate.0.lock().unwrap() = 3;
    gate.1.notify_all();
    for (rx, want, fin) in rxs {
        let (fs, got) = drain(rx);
        assert_eq!((fs.iter().sum::<usize>(), got), (want, Some((fin, want))));
    }
    let log = calls.lock().unwrap();
    let has_a = log.iter().any(|&(b, st, _)| b == 3 && st == 1);
    let has_b = log.iter().any(|&(b, st, ov)| b == 4 && st == 4 && ov);
    assert!(has_a && has_b, "{log:?}");
    drop(log);
    // Priority hook, voices, clause streaming, and slot release.
    static HITS: AtomicUsize = AtomicUsize::new(0);
    sc.before_step(Box::new(|| _ = HITS.fetch_add(1, Relaxed)))
        .unwrap();
    assert!(sc.before_step(Box::new(|| {})).is_err());
    let voices = ["xvec", "icl", "none"].map(|v| sc.has_voice(v));
    assert!(sc.tokens().is_some() && voices == [true, true, false]);
    let mut cl = sc.open_clauses(None, clause_params(16)).unwrap();
    let rxs = ["3", "15", "2"].map(|t| say(&mut *cl, t));
    let want = [3, 15, 2].map(|n| Some((Finish::Stop, n)));
    assert_eq!(rxs.map(|rx| drain(rx).1), want);
    assert!(HITS.load(Relaxed) > 0);
    let log_seen = seen.lock().unwrap();
    let last = log_seen.last().unwrap();
    assert!(last.non_streaming_mode && last.speaker_embed.as_deref() == Some(&[60.0; 3][..]));
    assert!(log_seen[log_seen.len() - 2].speaker_embed.is_none());
    drop(log_seen);
    let mut cl_v = sc.open_clauses(Some("icl"), clause_params(4)).unwrap();
    assert_eq!(drain(say(&mut *cl_v, "2")).1, Some((Finish::Stop, 2)));
    let ref_text = seen.lock().unwrap().last().unwrap().ref_text.clone();
    assert_eq!(ref_text.as_deref(), Some("Ref."));
    let open4 = || sc.open_clauses(None, clause_params(4));
    let mut held: Vec<_> = (0..2).map(|_| open4().unwrap()).collect();
    assert!(open4().is_err());
    let (h0, rx_q) = (HITS.load(Relaxed), send(mk("5", 9)));
    std::thread::sleep(std::time::Duration::from_millis(50));
    assert_eq!(HITS.load(Relaxed), h0);
    drop((cl, cl_v, held.pop()));
    assert_eq!(drain(rx_q).1, Some((Finish::Stop, 5)));
    assert!(open4().is_ok());
    drop((m, sc));
    assert!(dropped.lock().unwrap().contains(&0));
}
