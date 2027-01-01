use crate::driver::*;
use std::collections::HashMap;
use std::sync::Arc;

#[test]
fn driver_abi_and_cmm() {
    const { assert!(size_of::<AxNpuIoMeta>() == 0x30 && size_of::<AxNpuIoInfo>() == 0x60) };
    const { assert!(size_of::<AxNpuStreamAttr>() == 2 && size_of::<AxNpuStreamId>() == 4) };
    const { assert!(size_of::<AxNpuIoBuf>() == 0x18 && size_of::<AxNpuTask>() == 0x20) };
    const { assert!(size_of::<AxNpuTaskAttr>() == 0x10) };
    let mut t = HashMap::from([(0x1000, CmmBlock(0x8000, 256, true))]);
    assert_eq!(
        resolve_cmm(&t, 0x1040, 128).unwrap(),
        CmmBlock(0x8040, 192, true)
    );
    assert_eq!(resolve_cmm(&t, 0x1080, 0).unwrap().0, 0x8080);
    for (p, s) in [(0x1000, 257), (0x1080, 129), (0x1100, 0), (0, 0)] {
        assert!(resolve_cmm(&t, p, s).is_err());
    }
    assert!(resolve_cmm(&t, 0x1010, usize::MAX).is_err());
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
    use std::{thread, time::Duration};

    let q = Arc::new(PendingQueue::<()>::new(None, 0, 5_000));
    let tok = Arc::new(CompletionToken::new());
    q.push((), 1, Arc::clone(&tok));

    let drain = || {
        let q = Arc::clone(&q);
        let thread = thread::spawn(move || q.drain(false, |_| {}, |_| {}));
        thread::sleep(Duration::from_millis(20));
        thread
    };
    let threads = [drain(), drain()];
    assert!(threads.iter().all(|t| !t.is_finished()));
    tok.complete(0);
    for thread in threads {
        thread.join().unwrap().unwrap();
    }

    let bad = Arc::new(CompletionToken::new());
    bad.complete(-5);
    let cancelled = AtomicBool::new(false);
    q.push((), 7, bad);
    let cancel = |tid| cancelled.store(tid == 7, Ordering::Relaxed);
    assert!(q.drain(false, cancel, |_| {}).is_err());
    assert!(cancelled.load(Ordering::Relaxed));
    assert_eq!(q.drain_failures(), 1);
    assert!(q.drain(false, |_| {}, |_| {}).is_ok());
}

#[test]
fn plans_take_turns() {
    simulate();
    let driver = Driver::open(0).unwrap();
    let [a, b] = [(); 2].map(|()| driver.alloc_cmm(256, false).unwrap());
    let [(double, doubles), (_, squares)] = ["add", "mul"].map(|op| {
        let load = "input x bf16[8, 16]\noutput y bf16[8, 16]\nsegment {\na = load x[:]";
        let text = format!("kernel {op}\n{load}\ny[:] = store teng.{op}(a, a)\n}}\n");
        let kernel = driver.compile(&text).unwrap();
        let steps = [(a, b), (b, a)].map(|(x, y)| (kernel.clone(), vec![x], vec![y]));
        (kernel, driver.graph(steps.to_vec()))
    });
    let set = |value: f32| driver.upload(a, &value.to_le_bytes()[2..].repeat(128));
    let is = |at, value: f32| {
        let mut bytes = [0; 256];
        driver.download(at, &mut bytes)?;
        Ok::<_, String>(bytes[..] == value.to_le_bytes()[2..].repeat(128))
    };
    set(1.0).unwrap();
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
    set(2.0).unwrap();
    assert!(driver.replay(&squares).is_ok() && is(a, 16.0).unwrap());

    let session = &squares.1.as_ref().unwrap().session;
    assert!(!session.is_idle());
    driver.drain(true).unwrap();
    assert!(session.is_idle() && driver.replay(&squares).is_err());
}

#[test]
fn axcl_span_offsets() {
    let mut map = HashMap::new();
    map.insert(0x1_0000_0000u64, 4096usize);
    assert_eq!(
        crate::axcl::resolve_span_map(&map, 0x1_0000_0000, 4096),
        Ok((0x1_0000_0000, 4096))
    );
    assert_eq!(
        crate::axcl::resolve_span_map(&map, 0x1_0000_0400, 1024),
        Ok((0x1_0000_0400, 3072))
    );
    assert!(crate::axcl::resolve_span_map(&map, 0x1_0000_0f00, 512).is_err());
    assert!(crate::axcl::resolve_span_map(&map, 0x2_0000_0000, 64).is_err());
}
