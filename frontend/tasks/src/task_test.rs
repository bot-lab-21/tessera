use crate::api::watch::{End, Run, Running};
use crate::api::{Finish, Step};
use crate::task::{Image, Task, path};
use serde_json::json;
use std::path::PathBuf;
use std::sync::Arc;

/// The words of `line`, split on spaces.
fn args(line: &str) -> Vec<String> {
    line.split(' ').map(String::from).collect()
}

/// The `--clip <dir>` pipeline flag.
fn clip(flag: &str) -> Option<bool> {
    (flag == "--clip").then_some(true)
}

#[test]
fn flags_and_words() {
    let got = Image::parse(&args("--n 2 --seed 7 --clip c -o a.png big pizza"), &clip);
    let got = got.ok().unwrap();
    assert_eq!(
        (got.n, got.seed, got.prompt.as_str()),
        (Some(2), Some(7), "big pizza")
    );
    assert_eq!(got.load_flags(), ["--clip", "c"]);
    assert!(Image::parse(&args("--n x a"), &clip).is_err());
    assert!(Image::parse(&args("--bad 1 a"), &clip).is_err());
    let usage = "image [--n <k>] [--seed <s>] [--image-size <px>] [--clip <dir>] [--ref <path[:strength]>] [--noise-strength <f>] [--schedule-trunc <f>] [-o <path>] [prompt...]";
    assert_eq!(Image::usage("[--clip <dir>]"), usage);
    let edit = Image::parse(
        &args("--ref a.png:0.5 --ref b.png --noise-strength 0.7 --schedule-trunc 0.8 edit"),
        &clip,
    )
    .ok()
    .unwrap();
    assert_eq!(edit.refs, ["a.png:0.5", "b.png"]);
    assert_eq!(
        (edit.noise_strength, edit.schedule_trunc),
        (Some(0.7), Some(0.8))
    );
    let help = |flag, extra: &dyn Fn(&str) -> Option<bool>| {
        let err = Image::parse(&args(flag), extra).err();
        err.is_some_and(|e| e.is_help())
    };
    assert!(help("--help", &clip) && help("-h", &clip) && help("--help", &|_| Some(true)));
    let escaped = Image::parse(&args("-- --help"), &clip).ok().unwrap();
    assert_eq!(escaped.prompt, "--help");
    let text = Image::help("[--clip <dir>]");
    assert!(text.contains(usage) && text.contains("--n <k>"));
}

#[test]
fn tool_calls() {
    let schema = Image::schema();
    assert_eq!(schema["required"], json!(["prompt"]));
    assert_eq!(schema["properties"]["n"]["minimum"], json!(1));
    assert_eq!(Image::function()["function"]["name"], json!("image"));
    let words = Image::tool_args(&Image::example()).ok().unwrap();
    assert_eq!(words, ["--n", "2", "a red bicycle"]);
    assert!(Image::from_json(&json!({"prompt": "a", "n": 0})).is_err());
    assert!(Image::from_json(&json!({"prompt": "a", "seed": 1})).is_err());
}

#[test]
fn output_paths() {
    let out = Some(PathBuf::from("d/out.png"));
    assert_eq!(path(&out, 1, 0, 1), PathBuf::from("d/out.png"));
    assert_eq!(path(&out, 1, 1, 3), PathBuf::from("d/out-2.png"));
    assert_eq!(path(&None, 9, 0, 1), PathBuf::from("image-9.png"));
}

#[test]
fn tokens_end_drop() {
    let token = |id| Step::Token {
        id,
        text: "a".into(),
    };
    let new_run = |id| Arc::new(Run::new(id, "/v1/chat/completions", "m", 3));
    let run = new_run("chatcmpl-1");
    let running = Running(run.clone());
    assert!(running.step(&token(1)) && running.step(&token(2)));
    assert!(run.tokens() == 2 && run.first().is_some());
    let done = Step::Done {
        text: "ab".into(),
        finish: Finish::Length,
        tokens: 2,
        cached: 1,
    };
    assert!(running.step(&done));
    let end = |r: &Run| r.end().map(|(_, e)| e);
    assert_eq!((end(&run), run.cached()), (Some(End::Length), 1));
    drop(running);
    assert_eq!(end(&run), Some(End::Length));
    let early = new_run("chatcmpl-2");
    let r = Running(early.clone());
    r.step(&token(1));
    drop(r);
    assert_eq!(end(&early), Some(End::Early));
    // Buffered text counts by the token it came from.
    let stopped = new_run("chatcmpl-3");
    let (r, text) = (Running(stopped.clone()), |token| Step::Text {
        token,
        id: 0,
        text: "a".into(),
    });
    assert!([1, 2, 2, 3].into_iter().all(|t| r.step(&text(t))));
    assert_eq!(stopped.tokens(), 3);
    stopped.stop();
    assert!(!r.step(&text(4)));
}
