use crate::program_test::{compile_roundtrip, with_itself};
use crate::session::Stay;
use crate::{COMPILER, driver::*};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

#[test]
fn driver_abi_and_cmm() {
    const {
        assert!(size_of::<AxNpuIoMeta>() == 0x30 && size_of::<AxNpuIoInfo>() == 0x60);
        assert!(size_of::<AxNpuStreamAttr>() == 2 && size_of::<AxNpuStreamId>() == 4);
        assert!(size_of::<AxNpuIoBuf>() == 0x18 && size_of::<AxNpuTask>() == 0x20);
        assert!(
            size_of::<AxNpuTaskAttr>() == 0x10 && size_of::<crate::axcl::AxclDevMemDesc>() == 32
        );
    };
    let mut t = HashMap::from([(0x1000, CmmBlock(0x8000, 256, true))]);
    assert_eq!(
        resolve_cmm(&t, 0x1040, 128),
        Ok(CmmBlock(0x8040, 192, true))
    );
    assert_eq!(resolve_cmm(&t, 0x1080, 0).unwrap().0, 0x8080);
    for (p, s) in [(0x1000, 257), (0x1080, 129), (0x1100, 0), (0, 0)] {
        assert!(resolve_cmm(&t, p, s).is_err());
    }
    t.remove(&0x1000);
    assert!(resolve_cmm(&t, 0x1000, 0).is_err());
    let tok = Arc::new(CompletionToken::new());
    let raw = Arc::into_raw(Arc::clone(&tok)).cast_mut().cast();
    unsafe { on_task_finish(1, 2, 0, 0, raw) };
    assert!(tok.wait(u64::MAX, 10).is_ok());
    tok.complete(-1);
    assert!(tok.wait(0, 10).is_err());
}

#[test]
fn concurrent_drain_waits() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let q = Arc::new(PendingQueue::<()>::new(None, 0, 5_000));
    let tok = Arc::new(CompletionToken::new());
    q.push((), 1, Arc::clone(&tok));
    let drain = || {
        let q = Arc::clone(&q);
        let t = std::thread::spawn(move || q.drain(false, |_| {}, |_| {}));
        std::thread::sleep(Duration::from_millis(20));
        t
    };
    let threads = [drain(), drain()];
    assert!(threads.iter().all(|t| !t.is_finished()));
    tok.complete(0);
    let _ = threads.map(|t| t.join().unwrap().unwrap());
    let (bad, hit) = (Arc::new(CompletionToken::new()), AtomicBool::new(false));
    bad.complete(-5);
    q.push((), 7, bad);
    let cancel = |id| hit.store(id == 7, Ordering::Relaxed);
    assert!(q.drain(false, cancel, |_| {}).is_err());
    assert!(hit.load(Ordering::Relaxed) && q.drain_failures() == 1);
    assert!(q.drain(false, |_| {}, |_| {}).is_ok());
}

#[test]
fn plans_take_turns() {
    simulate();
    let driver = Driver::open(0).unwrap();
    let [a, b, c, d] = [(); 4].map(|()| driver.alloc_cmm(512, false).unwrap());
    let pin = format!("open-npu-tinyc\", version = \"={}\"", &COMPILER[15..]);
    assert!(COMPILER.starts_with("open-npu-tinyc-"));
    assert!(include_str!("../Cargo.toml").contains(&pin));
    let two =
        |k: &KernelHandle, x, y| vec![(k.clone(), vec![x], vec![y]), (k.clone(), vec![y], vec![x])];
    let [(double, doubles), (_, squares)] = ["add", "mul"].map(|op| {
        let kernel = compile_roundtrip(&driver, &with_itself(op), op);
        (kernel.clone(), driver.graph(two(&kernel, a, b)).unwrap())
    });
    let set = |at, value: f32| driver.upload(at, &value.to_le_bytes()[2..].repeat(256));
    let is = |at, value: f32| {
        let mut bytes = [0; 512];
        driver.download(at, &mut bytes)?;
        Ok::<_, String>(bytes[..] == value.to_le_bytes()[2..].repeat(256))
    };
    let s_dbl = doubles.program(0).unwrap().session().unwrap();
    let s_sq = squares.program(0).unwrap().session().unwrap();
    assert!(doubles.is_resident() && squares.is_resident() && !Arc::ptr_eq(s_dbl, s_sq));
    assert!(driver.graph(two(&double, 0, b)).is_err());

    let ms = Duration::from_millis;
    let mk_stay = |idle, run| Stay {
        idle: ms(idle),
        run: ms(run),
        ..Default::default()
    };
    let stay = mk_stay(80, 30_000);
    assert!(driver.set_stay(stay).is_ok() && driver.stay() == stay);
    assert!(driver.set_stay(mk_stay(0, 30_000)).is_err());
    let g1 = driver.graph(two(&double, a, b)).unwrap();
    let s1 = Arc::clone(g1.program(0).unwrap().session().unwrap());
    let g2 = driver.graph(two(&double, c, d)).unwrap();
    let s2 = g2.program(0).unwrap().session().unwrap();
    assert!(Arc::ptr_eq(&s1, s2) && s2.stay() == stay && set(c, 1.5).is_ok());
    assert!(driver.replay(&g2).is_ok() && is(c, 6.0) == Ok(true));
    // Changing Stay invalidates old sessions, and dropping graphs frees cache.
    let stay2 = mk_stay(90, 30_000);
    driver.set_stay(stay2).unwrap();
    let g3 = driver.graph(two(&double, a, b)).unwrap();
    let s3 = g3.program(0).unwrap().session().unwrap();
    assert!(!Arc::ptr_eq(&s1, s3) && s3.stay() == stay2);
    let weak_s1 = Arc::downgrade(&s1);
    drop((g1, g2, g3, s1));
    assert_eq!(weak_s1.strong_count(), 0);
    let _ = [c, d].map(|p| driver.free_cmm(p));

    set(a, 1.0).unwrap();
    driver.replay(&doubles).unwrap();
    driver.replay(&squares).unwrap();
    driver.enqueue(&double, &[a], &[b]).unwrap();
    assert_eq!((is(a, 256.0), is(b, 512.0)), (Ok(true), Ok(true)));
    assert!(driver.replay(&doubles).is_ok() && is(a, 1024.0).unwrap());

    let stuck = Arc::<CompletionToken>::default();
    driver.add_stuck(stuck.clone());
    drop(doubles);
    assert!(driver.replay(&squares).is_err() && is(a, 1024.0).is_err());
    assert!(driver.enqueue(&double, &[a], &[b]).is_err());
    stuck.complete(0);
    set(a, 2.0).unwrap();
    assert!(driver.replay(&squares).is_ok() && is(a, 16.0).unwrap());

    let session = squares.program(0).unwrap().session().unwrap();
    assert!(!session.is_idle());
    driver.drain(true).unwrap();
    assert!(session.is_idle() && driver.replay(&squares).is_err());
    let dk = double.key();
    drop((double, squares));
    assert!(!dk.is_alive());
}
