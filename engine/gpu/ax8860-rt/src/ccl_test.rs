use crate::axcl::{CPtr, Ptr, lock};
use crate::ccl::{AxCclComm, CclApi, CclDType, OP_SUM, ROOT_INFO_BYTES, RootInfo, check_peers};
use std::sync::Mutex;
use std::sync::atomic::{AtomicI32, Ordering};

static LOG: Mutex<Vec<String>> = Mutex::new(Vec::new());
static ASYNC_ERR: AtomicI32 = AtomicI32::new(0);
macro_rules! ccl_fn {
    ($(fn $n:ident($($a:ident: $t:ty),*) -> $r:ty $b:block)*) => {
        $(unsafe extern "C" fn $n($($a: $t),*) -> $r $b)*
    };
}
ccl_fn! {
    // SAFETY: test callbacks receive valid pointers from `AxCclComm`.
    fn get_root(p: *mut RootInfo) -> i32 { unsafe { (*p).0.fill(0x5a) }; 0 }
    fn init_rank(c: *mut Ptr, d: i32, _r: *const RootInfo, n: i32, k: i32) -> i32 {
        lock(&LOG).push(format!("init {d} {n} {k}"));
        // SAFETY: `c` is valid out pointer from `init_with`.
        unsafe { *c = 0x2000 as Ptr };
        0
    }
    fn finalize(_c: Ptr) -> i32 { lock(&LOG).push("fin".into()); 0 }
    fn destroy(_c: Ptr) -> i32 { lock(&LOG).push("rm".into()); 0 }
    // SAFETY: `o` is valid out pointer from `check_async`.
    fn async_err(_c: Ptr, o: *mut i32) -> i32 { unsafe { *o = ASYNC_ERR.load(Ordering::Relaxed) }; 0 }
    fn all_reduce(_s: CPtr, _r: Ptr, n: usize, d: u32, o: u32, _c: Ptr, _t: Ptr) -> i32 { lock(&LOG).push(format!("ar {n} {d} {o}")); 0 }
    fn all_gather(_s: CPtr, _r: Ptr, n: usize, d: u32, _c: Ptr, _t: Ptr) -> i32 { lock(&LOG).push(format!("ag {n} {d}")); 0 }
    fn reduce_scatter(_s: CPtr, _r: Ptr, n: usize, d: u32, o: u32, _c: Ptr, _t: Ptr) -> i32 { lock(&LOG).push(format!("rs {n} {d} {o}")); 0 }
}
static FAKE_API: CclApi = CclApi {
    get_root_info: get_root,
    comm_init_rank: init_rank,
    comm_finalize: finalize,
    comm_destroy: destroy,
    comm_async_err: async_err,
    all_reduce,
    all_gather,
    reduce_scatter,
    err_str: None,
};

#[test]
fn ccl_contract() {
    use CclDType::*;
    lock(&LOG).clear();
    ASYNC_ERR.store(0, Ordering::Relaxed);
    assert_eq!((Fp16 as u32, Fp32 as u32, Bf16 as u32), (8, 9, 11));
    assert_eq!((OP_SUM, ROOT_INFO_BYTES), (0, 128));
    let mk = |c: u32, d: i32| [c.to_le_bytes(), d.to_le_bytes()].concat();
    let p0: [u8; 8] = mk(7, 0).try_into().unwrap();
    let bad: [u8; 8] = mk(u32::MAX, 0).try_into().unwrap();
    assert!(check_peers(p0, &[mk(7, 0), mk(7, 1)], 2).is_ok());
    assert!(check_peers(p0, &[mk(7, 0), mk(8, 1)], 2).is_err());
    assert!(check_peers(p0, &[mk(7, 0), mk(7, 0)], 2).is_err());
    assert!(check_peers(bad, &[mk(u32::MAX, 0)], 1).is_err());
    let c = AxCclComm::init_with(&FAKE_API, 1, &[0x5a; 128], 2, 1, None).unwrap();
    let st = 0x1000 as Ptr;
    assert_eq!(c.world_size(), 2);
    c.ar_on(st, 0x10, 0x10, 8, Bf16)
        .and_then(|()| c.ag_on(st, 0x10, 0x20, 4, Fp32))
        .and_then(|()| c.rs_on(st, 0x10, 0x20, 4, Bf16))
        .unwrap();
    assert!(c.check_async().is_ok());
    ASYNC_ERR.store(-5, Ordering::Relaxed);
    assert!(c.check_async().is_err());
    drop(c);
    assert_eq!(
        lock(&LOG).join("|"),
        "init 1 2 1|ar 8 11 0|ag 4 9|rs 4 11 0|fin|rm"
    );
}
