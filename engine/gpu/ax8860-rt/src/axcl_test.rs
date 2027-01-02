use crate::axcl::{AXCL_API, AxclApi, AxclDriver, AxclModel, CPtr, Fault, Ptr, lock};
use std::ffi::{c_char, c_int};
use std::sync::atomic::{AtomicI32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

static SERIAL: Mutex<()> = Mutex::new(());
static LOG: Mutex<Vec<String>> = Mutex::new(Vec::new());
static SYNC_RC: AtomicI32 = AtomicI32::new(0);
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
    fn free(p: Ptr) -> c_int { lock(&LOG).push(format!("free {p:?}")); 0 }
    fn memset(_p: Ptr, _v: u8, _n: usize, _s: Ptr) -> c_int { 0 }
    fn memcpy(_d: Ptr, _s: CPtr, _n: usize, _k: u32) -> c_int { lock(&LOG).push("memcpy".into()); 0 }
    fn memcpya(_d: Ptr, _s: CPtr, _n: usize, _k: u32, _st: Ptr) -> c_int { 0 }
    fn einit(_v: u32) -> c_int { 0 }
    fn load(_b: CPtr, _n: u64, id: *mut u64) -> c_int { unsafe { *id = NEXT.fetch_add(0x1000, Ordering::Relaxed) }; 0 }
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
    fn exec(_m: u64, _c: u64, _g: u32, _io: Ptr, _s: Ptr) -> c_int { lock(&LOG).push("execute".into()); 0 }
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
        get_device_count: count, get_device_info: None, create_context: mkctx,
        destroy_context: rmctx, set_current_context: setctx, create_stream: mkptr,
        destroy_stream: rmstream, sync_stream: ok1, sync_stream_timeout: Some(synct),
        get_mem_info: None, mem_get_dev_addr: Some(devaddr), malloc: malloc,
        malloc_cached: None, free: free, mem_flush: None, mem_invalidate: None,
        memset_async: memset, memcpy: memcpy, memcpy_async: memcpya, engine_init: einit,
        load_from_host_mem: load, unload: unload, create_engine_ctx: mkectx,
        get_io_info: getio, destroy_io_info: ok1, num_inputs: one, num_outputs: nout,
        input_size: size, output_size: size, input_name: name, output_name: name,
        create_io: mkio, destroy_io: ok1, set_input_buf: setbuf, set_output_buf: setbuf,
        execute_async: exec, finalize: None, err_str: None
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
    {
        let (_g, d, m, ..) = setup();
        drop((d, m));
        assert!(at("unload") < at("destroy_context"));
    }
    let f = Fault::new();
    assert!(!f.is_faulted() && f.check().is_ok());
    f.trip("first");
    f.trip("second");
    assert!(f.is_faulted() && f.check().unwrap_err().contains("first"));
    let (_g, d, m, a, b) = setup();
    d.enqueue(&m, &[a], &[b]).unwrap();
    SYNC_RC.store(0x8006008bu32 as i32, Ordering::Relaxed);
    assert!(d.drain(false).is_err() && d.enqueue(&m, &[a], &[b]).is_err());
    assert!(d.zero(a, 64).is_err() && d.copy_d2d(b, a, 64).is_err());
    assert!(d.upload(a, &[0u8; 64]).is_err() && d.download(b, &mut [0u8; 64]).is_err());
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
    let src = "kernel add\ncores 4\ninput x bf16[4, 64]\noutput y bf16[4, 64]\n\
        segment {\n a = load x[core, :]\n y[core, :] = store teng.add(a, a)\n}\n";
    let k = drv.compile(src).unwrap();
    let [a, b] = [512; 2].map(|n| drv.alloc_cmm(n, false).unwrap());
    NOUT.store(3, Ordering::Relaxed);
    let steps = vec![(k.clone(), vec![a], vec![b]), (k.clone(), vec![b], vec![a])];
    let g = drv.graph(steps).unwrap();
    assert!(g.is_resident() && drv.replay(&g).is_ok());
    drv.free_cmm(b);
    assert!(drv.replay(&g).is_err());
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
