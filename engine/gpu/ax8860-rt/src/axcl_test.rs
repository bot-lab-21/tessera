use crate::axcl::{AXCL_API, AxclApi, AxclDriver, AxclModel, CPtr, Fault, Ptr, lock};
use crate::program_test::{compile_roundtrip, large, with_itself};
use crate::session::mark;
use std::ffi::{c_char, c_int};
use std::sync::atomic::{AtomicI32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

static SERIAL: Mutex<()> = Mutex::new(());
static LOG: Mutex<Vec<String>> = Mutex::new(Vec::new());
static HOST_BUFS: Mutex<Vec<(usize, Box<[u8]>)>> = Mutex::new(Vec::new());
static SYNC_RC: AtomicI32 = AtomicI32::new(0);
static STOP: AtomicUsize = AtomicUsize::new(0);
static NOUT: AtomicU64 = AtomicU64::new(1);
static DESC_MODE: AtomicU64 = AtomicU64::new(0);
static DEVADDR_CALLS: AtomicU64 = AtomicU64::new(0);
static NEXT: AtomicU64 = AtomicU64::new(0x1000_0000);

macro_rules! cfn {
    ($(fn $n:ident($($a:ident: $t:ty),*) -> $r:ty $b:block)*) => {
        $(unsafe extern "C" fn $n($($a: $t),*) -> $r $b)*
    };
}

cfn! {
    fn count(p: *mut u32) -> c_int { unsafe { *p = 2 }; 0 }
    fn mkctx(p: *mut Ptr, _d: i32) -> c_int { unsafe { *p = NEXT.fetch_add(0x1000, Ordering::Relaxed) as Ptr }; 0 }
    fn rmctx(p: Ptr) -> c_int { lock(&LOG).push(format!("destroy_context {p:?}")); 0 }
    fn setctx(p: Ptr) -> c_int { lock(&LOG).push(format!("set_context {p:?}")); 0 }
    fn mkptr(p: *mut Ptr) -> c_int { unsafe { *p = NEXT.fetch_add(0x1000, Ordering::Relaxed) as Ptr }; 0 }
    fn rmstream(_p: Ptr) -> c_int { lock(&LOG).push("destroy_stream".into()); 0 }
    fn ok1(_p: Ptr) -> c_int { 0 }
    fn synct(_p: Ptr, _t: i32) -> c_int { let rc = SYNC_RC.load(Ordering::Relaxed); lock(&LOG).push(format!("sync {rc}")); rc }
    fn malloc(p: *mut Ptr, _s: usize, _a: u32) -> c_int { unsafe { *p = NEXT.fetch_add(0x1000, Ordering::Relaxed) as Ptr }; 0 }
    fn mhost(p: *mut Ptr, s: usize) -> c_int { let mut b = vec![0u8; s].into_boxed_slice(); let raw = b.as_mut_ptr(); lock(&HOST_BUFS).push((raw as usize, b)); unsafe { *p = raw.cast() }; 0 }
    fn fhost(p: Ptr) -> c_int { lock(&LOG).push("free_host".into()); lock(&HOST_BUFS).retain(|(a, _)| *a != p as usize); 0 }
    fn free(p: Ptr) -> c_int { lock(&LOG).push(format!("free {p:?}")); 0 }
    fn memset(_p: Ptr, _v: u8, _n: usize, _s: Ptr) -> c_int { 0 }
    // The card is at the next stop after each write.
    fn memcpy(d: Ptr, _s: CPtr, n: usize, k: u32) -> c_int { lock(&LOG).push("memcpy".into()); let stop = STOP.fetch_add((k == 1).into(), Ordering::Relaxed); if k == 2 { unsafe { std::slice::from_raw_parts_mut(d.cast::<u32>(), n / 4) }.fill(mark(stop)); } 0 }
    fn memcpya(_d: Ptr, _s: CPtr, _n: usize, k: u32, _st: Ptr) -> c_int { lock(&LOG).push(format!("memcpy_async {k}")); 0 }
    fn einit(_v: u32) -> c_int { 0 }
    fn load(_b: CPtr, _n: u64, id: *mut u64) -> c_int { lock(&LOG).push("load".into()); unsafe { *id = NEXT.fetch_add(0x1000, Ordering::Relaxed) }; 0 }
    fn unload(_id: u64) -> c_int { lock(&LOG).push("unload".into()); 0 }
    fn mkectx(_m: u64, id: *mut u64) -> c_int { unsafe { *id = 1 }; 0 }
    fn getio(_m: u64, p: *mut Ptr) -> c_int { unsafe { *p = NEXT.fetch_add(0x1000, Ordering::Relaxed) as Ptr }; 0 }
    fn one(_p: Ptr) -> u32 { 1 }
    fn nout(_p: Ptr) -> u32 { NOUT.load(Ordering::Relaxed) as u32 }
    fn devaddr(p: CPtr, n: u64, d: *mut crate::axcl::AxclDevMemDesc) -> c_int { DEVADDR_CALLS.fetch_add(1, Ordering::Relaxed); let (pa, sz) = match DESC_MODE.load(Ordering::Relaxed) { 1 => (if n == 256 { 0x8000 } else { 0 }, n), 2 => (p as u64, n.saturating_sub(1)), _ => (p as u64, n) }; unsafe { (*d).device_va = 0xffff_8000_0000_0000; (*d).device_pa = pa; (*d).size = sz; } 0 }
    fn size(_p: Ptr, _g: u32, _i: u32) -> u64 { 64 }
    fn name(_p: Ptr, _i: u32) -> *const c_char { c"x".as_ptr() }
    fn mkio(_p: Ptr, o: *mut Ptr) -> c_int { unsafe { *o = NEXT.fetch_add(0x1000, Ordering::Relaxed) as Ptr }; 0 }
    fn setbuf(_p: Ptr, _i: u32, _b: CPtr, _n: u64) -> c_int { 0 }
    fn exec(_m: u64, _c: u64, _g: u32, _io: Ptr, _s: Ptr) -> c_int { STOP.store(0, Ordering::Relaxed); lock(&LOG).push("execute".into()); 0 }
}

type Guard = MutexGuard<'static, ()>;

macro_rules! stub_api {
    ($($k:ident: $v:expr),* $(,)?) => {
        AxclApi { $($k: $v),* }
    };
}

fn setup() -> (Guard, Arc<AxclDriver>, Arc<AxclModel>, u64, u64) {
    let guard = lock(&SERIAL);
    SYNC_RC.store(0, Ordering::Relaxed);
    NOUT.store(1, Ordering::Relaxed);
    DESC_MODE.store(0, Ordering::Relaxed);
    lock(&LOG).clear();
    let _ = AXCL_API.set(Ok(stub_api!(
        get_device_count: count, get_device_info: None, create_context: mkctx, destroy_context: rmctx,
        set_current_context: setctx, create_stream: mkptr, destroy_stream: rmstream,
        sync_stream: ok1, sync_stream_timeout: Some(synct), get_mem_info: None,
        mem_get_dev_addr: Some(devaddr), malloc: malloc, malloc_cached: None,
        malloc_host: Some(mhost), free: free, free_host: Some(fhost),
        mem_flush: None, mem_invalidate: None, memset_async: memset, memcpy: memcpy,
        memcpy_async: memcpya, engine_init: einit, load_from_host_mem: load, unload: unload,
        create_engine_ctx: mkectx, get_io_info: getio, destroy_io_info: ok1,
        num_inputs: one, num_outputs: nout, input_size: size, output_size: size,
        input_name: name, output_name: name, create_io: mkio, destroy_io: ok1,
        set_input_buf: setbuf, set_output_buf: setbuf, execute_async: exec,
        finalize: None, err_str: None
    )));
    let d = AxclDriver::open(0).unwrap();
    let m = d.load_axmodel(&[1], None, None).unwrap();
    let (a, b) = (d.alloc(64, false).unwrap(), d.alloc(64, false).unwrap());
    (guard, d, m, a, b)
}

fn at(s: &str) -> Option<usize> {
    lock(&LOG).iter().rposition(|l| l.starts_with(s))
}

#[test]
fn lifecycle_and_faults() {
    {
        let (_g, d, m, a, b) = setup();
        d.enqueue(&m, &[a], &[b]).unwrap();
        SYNC_RC.store(-1, Ordering::Relaxed);
        d.free(b);
        assert!(at(&format!("free {:?}", b as Ptr)).is_none());
        drop((m, d));
        assert!(at("unload") < at("destroy_context"));
    }
    let f = Fault::new();
    assert!(!f.is_faulted() && f.check().is_ok());
    f.trip("first");
    f.trip("second");
    assert!(f.is_faulted() && f.check().unwrap_err().contains("first"));
    {
        let (_g, d, m, a, b) = setup();
        d.enqueue(&m, &[a], &[b]).unwrap();
        SYNC_RC.store(0x8006008bu32 as i32, Ordering::Relaxed);
        assert!(d.drain(false).is_err() && d.enqueue(&m, &[a], &[b]).is_err());
        assert!(d.zero(a, 64).is_err() && d.copy_d2d(b, a, 64).is_err());
        assert!(d.upload(a, &[0u8; 64]).is_err() && d.download(b, &mut [0u8; 64]).is_err());
    }
    // Idle drain skips sync. Async upload drains on reuse.
    let (_g, d, _m, a, b) = setup();
    lock(&LOG).clear();
    assert!(
        d.drain(false).is_ok() && d.download(b, &mut [0u8; 64]).is_ok() && at("sync").is_none()
    );
    assert!(
        d.upload(a, &[1u8; 64]).is_ok() && at("sync").is_none() && at("memcpy_async 1").is_some()
    );
    assert!(d.upload(a, &[2u8; 64]).is_ok() && at("sync").is_some());
    lock(&LOG).clear();
    assert!(d.download(a, &mut [0u8; 64]).is_ok() && at("sync").is_some());
    drop(d);
    assert!(at("free_host").is_some());
}

#[test]
fn other_card_and_shot() {
    let (_g, d, m, ..) = setup();
    let e = AxclDriver::open(1).unwrap();
    let (ea, eb) = (e.alloc(64, false).unwrap(), e.alloc(64, false).unwrap());
    assert!(e.enqueue(&m, &[ea], &[eb]).is_err());
    let (big, short) = (d.alloc(256, false).unwrap(), d.alloc(256, false).unwrap());
    DESC_MODE.store(1, Ordering::Relaxed);
    DEVADDR_CALLS.store(0, Ordering::Relaxed);
    assert_eq!(d.phys_addr(big + 64, 64), Ok(0x8040));
    assert_eq!(d.phys_addr(big, 64), Ok(0x8000));
    assert!(DEVADDR_CALLS.load(Ordering::Relaxed) == 1 && d.phys_addr(big + 192, 65).is_err());
    DESC_MODE.store(2, Ordering::Relaxed);
    assert!(d.phys_addr(short, 64).is_err());
    DESC_MODE.store(0, Ordering::Relaxed);
    drop((d, m, e));

    let drv = crate::driver::Driver::open(0).unwrap();
    assert!(!drv.is_host_mapped() && drv.set_stay(crate::session::Stay::default()).is_err());
    let k = compile_roundtrip(&drv, &with_itself("add"), "axcl-kc");
    let big = drv.compile(&large("big")).unwrap();
    let [a, b] = [512; 2].map(|n| drv.alloc_cmm(n, false).unwrap());
    NOUT.store(3, Ordering::Relaxed);
    let step = |k: &_, x, y| (Clone::clone(k), vec![x], vec![y]);
    let g = drv.graph(vec![step(&k, a, b), step(&k, b, a)]).unwrap();
    assert!(g.is_resident() && drv.replay(&g).is_ok());
    // The third round has two launches for four graphs.
    let one = |k: &_, x, y| drv.graph(vec![step(k, x, y)]).unwrap();
    let run = |round: &[crate::graph::Graph]| {
        lock(&LOG).clear();
        for graph in round {
            drv.replay(graph).unwrap();
            drv.drain(false).unwrap();
        }
        let launched = lock(&LOG).iter().filter(|l| *l == "execute").count();
        (launched, at("load").is_some())
    };
    // New graphs use the kernels of the graphs before them.
    for loads in [true, false] {
        let pairs = [(&k, a, b), (&k, b, a), (&big, a, b), (&big, b, a)];
        let round = pairs.map(|(k, x, y)| one(k, x, y));
        let counts = [(); 3].map(|()| run(&round));
        assert_eq!(counts, [(4, false), (4, false), (2, loads)]);
    }
    drv.free_cmm(b);
    assert!(drv.replay(&g).is_err());
    // A line stays when a round ends early.
    let round = [(); 3].map(|()| one(&k, a, a));
    let counts = [3, 2, 3, 2, 3, 2].map(|n| run(&round[..n]).0);
    assert_eq!(counts[4..], [1, 1]);
    // The line that waits ends before the stream.
    lock(&LOG).clear();
    drv.axcl().unwrap().shutdown();
    assert!(at("memcpy").unwrap() < at("sync").unwrap());
}

#[test]
fn finalize_guards() {
    let (_g, d, m, a, b) = setup();
    d.enqueue(&m, &[a], &[b]).unwrap();
    crate::axcl::finalize_on_exit();
    lock(&LOG).clear();
    d.free(a);
    assert_eq!(d.drain_failures(), 0);
    drop((d, m));
    assert!(lock(&LOG).is_empty());
}
