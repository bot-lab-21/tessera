use crate::kernels::Kernels;
use crate::overrides::{LaunchOverride, Outcome, Overrides, Pending, apply_launch, set_flattener};
use tessera_gpukit::backend::Backend;
use tessera_lower::ByBackend;
use tessera_lower::{Kernel, KernelRef, Launch as Call, Shape, Slot, Source, Step};
use tessera_testkit::Scratch;

fn put(path: impl AsRef<std::path::Path>, text: &str) {
    std::fs::write(path, text).unwrap();
}

fn check(files: &mut Overrides<(String, Vec<String>)>) -> Option<Outcome> {
    let compile = |text: &str, flags: &[&str]| match text.contains("bad") {
        true => Err("bad".to_string()),
        false => Ok((
            text.to_string(),
            flags.iter().map(|s| (*s).to_string()).collect(),
        )),
    };
    files
        .check("k", false, || "planned".to_string(), compile)
        .map(|r| r.outcome)
}

#[test]
fn files_replace_kernels() {
    let dir = Scratch::new("overrides-basic");
    let mut files = Overrides::new(dir.to_path_buf(), Backend::Cuda);
    assert_eq!(check(&mut files), None);
    assert!(files.write("k", "planned").unwrap().is_some());
    assert_eq!(check(&mut files), None);
    // Each write changes the length, whatever the clock's grain.
    put(files.path("k"), "edited");
    assert_eq!(check(&mut files), Some(Outcome::Loaded));
    assert_eq!(files.text("k"), Some("edited"));
    put(files.path("k"), "bad!!");
    assert!(matches!(check(&mut files), Some(Outcome::Failed(_))));
    assert_eq!(files.text("k"), Some("edited"));
    std::fs::remove_file(files.path("k")).unwrap();
    assert_eq!(check(&mut files), Some(Outcome::Planned));
    assert_eq!(files.kernel("k"), None);
}

#[test]
fn rejects_escaping_entries() {
    let dir = Scratch::new("overrides-entry");
    let files = Overrides::<()>::new(dir.to_path_buf(), Backend::Cuda);
    for entry in ["../escape", "/tmp/escape", "a/../../escape"] {
        assert!(files.write(entry, "bad").is_err());
        assert!(matches!(
            files.scan(entry, false, String::new),
            Some(Pending::Failed { .. })
        ));
        assert!(files.path(entry).starts_with(dir.to_path_buf()));
    }
}

#[test]
fn headers_expand_watch() {
    let dir = Scratch::new("overrides-hdr");
    let mut files = Overrides::new(dir.to_path_buf(), Backend::Cuda);
    // Missing header fails, then creating it reloads automatically.
    let body = "#include \"h.cuh\"\n#include \"h.cuh\"\nbody\n";
    put(files.path("k"), body);
    assert!(matches!(check(&mut files), Some(Outcome::Failed(_))));
    put(dir.join("h.cuh"), "#pragma once\nint x = 1;\n");
    assert_eq!(check(&mut files), Some(Outcome::Loaded));
    let txt = files.text("k").unwrap();
    assert_eq!(txt.matches("int x = 1;").count(), 1);
    assert_eq!(check(&mut files), None);
    // Editing only the header reloads the kernel.
    put(dir.join("h.cuh"), "#pragma once\nint x = 22;\n");
    assert_eq!(check(&mut files), Some(Outcome::Loaded));
    assert!(files.text("k").unwrap().contains("int x = 22;"));
    // Mutually including #pragma once headers terminate cleanly.
    let m1 = "#pragma once\n#include \"m2.cuh\"\nint m1 = 1;\n";
    put(dir.join("m1.cuh"), m1);
    let m2 = "#pragma once\n#include \"m1.cuh\"\nint m2 = 2;\n";
    put(dir.join("m2.cuh"), m2);
    put(files.path("k"), "#include \"m1.cuh\"\nmain_body\n");
    assert_eq!(check(&mut files), Some(Outcome::Loaded));
    let mutual = files.text("k").unwrap();
    assert_eq!(mutual.matches("int m1 = 1;").count(), 1);
    assert_eq!(mutual.matches("int m2 = 2;").count(), 1);
    // Escapes and unguarded cycles fail while keeping the last kernel.
    put(files.path("k"), "#include \"../escape.cuh\"\n");
    assert!(matches!(check(&mut files), Some(Outcome::Failed(_))));
    put(dir.join("a.cuh"), "#include \"b.cuh\"\n");
    put(dir.join("b.cuh"), "#include \"a.cuh\"\n");
    put(files.path("k"), "#include \"a.cuh\"\n");
    assert!(matches!(check(&mut files), Some(Outcome::Failed(_))));
    assert!(files.text("k").unwrap().contains("int m2 = 2;"));
}

#[test]
fn sidecar_flattener_work() {
    let dir = Scratch::new("overrides-cfg");
    let mut files = Overrides::new(dir.to_path_buf(), Backend::Cuda);
    let cfg = "threads = 128\ndynamic_shared = 4096\nnvrtc_flags = [\"--maxrregcount=64\"]\n";
    put(files.launch_path("k"), cfg);
    assert_eq!(check(&mut files), Some(Outcome::Loaded));
    assert_eq!(files.kernel("k").unwrap().1, vec!["--maxrregcount=64"]);
    let want = LaunchOverride {
        threads: Some(128),
        dynamic_shared: Some(4096),
        nvrtc_flags: vec!["--maxrregcount=64".into()],
    };
    assert_eq!(files.launch("k"), Some(&want));
    let (sh, sm) = apply_launch(Shape::Line(300), 0, Some(&want));
    assert_eq!(
        sh,
        Shape::Grid {
            across: 3,
            down: 1,
            threads: 128
        }
    );
    assert_eq!(sm, 4096);
    put(files.launch_path("k"), "threads = 0\n");
    assert!(matches!(check(&mut files), Some(Outcome::Failed(_))));
    assert_eq!(files.launch("k"), Some(&want));
    std::fs::remove_file(files.launch_path("k")).unwrap();
    assert_eq!(check(&mut files), Some(Outcome::Planned));
    set_flattener(|_, _, src, load| {
        Ok(format!("FLAT:{}:{src}", load("p.cuh").unwrap_or_default()))
    });
    put(dir.join("p.cuh"), "HDR");
    put(files.path("k"), "#include <tessera/1/core>\nbody");
    assert_eq!(check(&mut files), Some(Outcome::Loaded));
    assert!(files.text("k").unwrap().starts_with("FLAT:HDR:"));
    // Transitive <tessera/...> import inside a quoted local header flattens too.
    let wrap = "#pragma once\n#include <tessera/1/core>\nint wrap_v = 7;\n";
    put(dir.join("wrap.cuh"), wrap);
    put(files.path("k"), "#include \"wrap.cuh\"\nuse_wrap\n");
    assert_eq!(check(&mut files), Some(Outcome::Loaded));
    let trans = files.text("k").unwrap();
    assert!(trans.starts_with("FLAT:HDR:"));
    for want in ["#include <tessera/1/core>", "int wrap_v = 7;", "use_wrap"] {
        assert!(trans.contains(want), "{trans}");
    }
    // Editing the transitive header reloads and reflattens automatically.
    let wrap_next = "#pragma once\n#include <tessera/1/core>\nint wrap_v = 99;\n";
    put(dir.join("wrap.cuh"), wrap_next);
    assert_eq!(check(&mut files), Some(Outcome::Loaded));
    assert!(files.text("k").unwrap().contains("int wrap_v = 99;"));
}

#[test]
fn apply_launch_indirect() {
    let mut slot = Slot::floats(3, 16);
    slot.offset = 64;
    let base = Shape::indirect(slot, 16, 64);
    assert_eq!(
        base,
        Shape::Indirect {
            buffer: 3,
            offset: 80,
            threads: 64,
        }
    );
    let with_threads = LaunchOverride {
        threads: Some(128),
        dynamic_shared: Some(4096),
        nvrtc_flags: Vec::new(),
    };
    assert_eq!(
        apply_launch(base, 512, Some(&with_threads)),
        (
            Shape::Indirect {
                buffer: 3,
                offset: 80,
                threads: 128,
            },
            4096,
        )
    );
    let keep_threads = LaunchOverride {
        threads: None,
        dynamic_shared: Some(2048),
        nvrtc_flags: Vec::new(),
    };
    assert_eq!(apply_launch(base, 512, Some(&keep_threads)), (base, 2048));
    assert_eq!(apply_launch(base, 512, None), (base, 512));
}

#[derive(Debug)]
struct BodyKernel(&'static str);

impl Kernel for BodyKernel {
    fn name(&self) -> &'static str {
        "same"
    }
    fn source(&self) -> Source {
        Source::Fixed {
            text: ByBackend::from_fn(|_| self.0),
            entry: "same",
        }
    }
    fn launches(&self, _: &Step) -> Vec<Call> {
        Vec::new()
    }
}

#[test]
fn cache_key_hash() {
    let mut cache = Kernels::<usize>::default();
    let mut count = 0usize;
    let slot = Slot::floats(0, 16);
    let step = |body| Step::new(KernelRef::new(BodyKernel(body)), "test", vec![slot], slot);
    let mut compile = |body| {
        cache
            .get::<()>(
                &step(body),
                Backend::Cuda,
                |_, _, _| {
                    count += 1;
                    Ok(count)
                },
                |_, _| unreachable!(),
            )
            .unwrap()
            .kernel
    };
    assert_eq!((compile("a"), compile("b"), compile("a")), (1, 2, 1));
    let mut made = Kernels::<usize>::default();
    let mut mb = 0usize;
    let mut mg = |rows| {
        let k = KernelRef::new(tessera_lower::kernels::Map::plain(vec![]));
        let st = Step {
            write: Slot::floats(0, rows),
            kernel: k,
            ..step("a")
        };
        made.get::<()>(
            &st,
            Backend::Cuda,
            |_, _, _| unreachable!(),
            |_, _| {
                mb += 1;
                Ok(mb)
            },
        )
        .unwrap()
        .kernel
    };
    assert_eq!((mg(16), mg(32)), (1, 1));
    let st = Step {
        kernel: KernelRef::new(tessera_lower::kernels::Map::plain(vec![])),
        ..step("a")
    };
    assert!(made.pending(&[st], Backend::Cuda, |_| false).is_empty());
    let s = tessera_lower::kernels::Stage {
        bytes: 64,
        batch: 0,
    };
    let no = s.step(Slot::floats(0, 16), vec![]);
    let mut k = Kernels::<usize>::default();
    assert!(k.pending(&[no], Backend::Cuda, |_| false).is_empty());
}

#[cfg(target_os = "linux")]
#[test]
fn edits_wake_watch() {
    fn quiet(files: &mut Overrides<(String, Vec<String>)>) -> bool {
        let stale = files.stale();
        files.settle([]);
        !stale
    }
    let dir = Scratch::new("overrides-watch");
    let mut files = Overrides::new(dir.to_path_buf(), Backend::Cuda);
    assert!(!quiet(&mut files));
    assert!(quiet(&mut files));
    put(files.path("k"), "#include \"sub/h.cuh\"\n");
    assert!(!quiet(&mut files));
    assert!(matches!(check(&mut files), Some(Outcome::Failed(_))));
    assert!(quiet(&mut files));
    // A header folder made after the scan is watched too.
    std::fs::create_dir(dir.join("sub")).unwrap();
    assert!(!quiet(&mut files));
    put(dir.join("sub/h.cuh"), "int x;\n");
    assert!(!quiet(&mut files));
    assert!(quiet(&mut files));
}
