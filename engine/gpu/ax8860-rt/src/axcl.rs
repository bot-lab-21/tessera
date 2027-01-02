//! Host-side AXCL runtime over `libaxcl_rt.so` and `libaxcl_engine.so`.

use crate::driver::IoSpec;
use crate::program::{BlockCache, ShotModel};
use npu_tinyc::compile::Source;
use std::collections::HashMap;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, Once, OnceLock, Weak};
use tessera_dl::Library;

pub(crate) type Ptr = *mut c_void;
pub(crate) type CPtr = *const c_void;

const MEM_HUGE_FIRST: u32 = 0;
const MEM_ATTR_CMM: u32 = 0;
const DEV_ATTR_CARD_ID: u32 = 15;
const INVALID_CARD_ID: u64 = 0xffff_ffff;
const MEMCPY_H2D: u32 = 1;
const MEMCPY_D2H: u32 = 2;
const MEMCPY_D2D: u32 = 3;
const VNPU_DISABLE: u32 = 0;

const RT_LIBS: &[&str] = &[
    "/usr/local/axhelix/lib/libaxcl_rt.so",
    "/usr/lib/libaxcl_rt.so",
    "/usr/lib/x86_64-linux-gnu/libaxcl_rt.so",
    "/usr/lib/aarch64-linux-gnu/libaxcl_rt.so",
    "libaxcl_rt.so",
];

const ENGINE_LIBS: &[&str] = &[
    "/usr/local/axhelix/lib/libaxcl_engine.so",
    "/usr/lib/libaxcl_engine.so",
    "/usr/lib/x86_64-linux-gnu/libaxcl_engine.so",
    "/usr/lib/aarch64-linux-gnu/libaxcl_engine.so",
    "libaxcl_engine.so",
];

pub(crate) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn need(ok: bool, msg: &str) -> Result<(), String> {
    ok.then_some(()).ok_or_else(|| msg.to_string())
}

/// Device memory descriptor filled by `axclrtMemGetDevAddr`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct AxclDevMemDesc {
    pub device_id: i32,
    pub flags: u32,
    pub device_pa: u64,
    pub device_va: u64,
    pub size: u64,
}

pub(crate) struct AxclApi {
    pub(crate) get_device_count: unsafe extern "C" fn(*mut u32) -> c_int,
    pub(crate) get_device_info: Option<unsafe extern "C" fn(i32, u32, *mut u64) -> c_int>,
    pub(crate) create_context: unsafe extern "C" fn(*mut Ptr, i32) -> c_int,
    pub(crate) destroy_context: unsafe extern "C" fn(Ptr) -> c_int,
    pub(crate) set_current_context: unsafe extern "C" fn(Ptr) -> c_int,
    pub(crate) create_stream: unsafe extern "C" fn(*mut Ptr) -> c_int,
    pub(crate) destroy_stream: unsafe extern "C" fn(Ptr) -> c_int,
    pub(crate) sync_stream: unsafe extern "C" fn(Ptr) -> c_int,
    pub(crate) sync_stream_timeout: Option<unsafe extern "C" fn(Ptr, i32) -> c_int>,
    pub(crate) get_mem_info: Option<unsafe extern "C" fn(u32, *mut usize, *mut usize) -> c_int>,
    pub(crate) mem_get_dev_addr:
        Option<unsafe extern "C" fn(CPtr, u64, *mut AxclDevMemDesc) -> c_int>,
    pub(crate) malloc: unsafe extern "C" fn(*mut Ptr, usize, u32) -> c_int,
    pub(crate) malloc_cached: Option<unsafe extern "C" fn(*mut Ptr, usize, u32) -> c_int>,
    pub(crate) free: unsafe extern "C" fn(Ptr) -> c_int,
    pub(crate) mem_flush: Option<unsafe extern "C" fn(Ptr, usize) -> c_int>,
    pub(crate) mem_invalidate: Option<unsafe extern "C" fn(Ptr, usize) -> c_int>,
    pub(crate) memset_async: unsafe extern "C" fn(Ptr, u8, usize, Ptr) -> c_int,
    pub(crate) memcpy: unsafe extern "C" fn(Ptr, CPtr, usize, u32) -> c_int,
    pub(crate) memcpy_async: unsafe extern "C" fn(Ptr, CPtr, usize, u32, Ptr) -> c_int,
    pub(crate) engine_init: unsafe extern "C" fn(u32) -> c_int,
    pub(crate) load_from_host_mem: unsafe extern "C" fn(CPtr, u64, *mut u64) -> c_int,
    pub(crate) unload: unsafe extern "C" fn(u64) -> c_int,
    pub(crate) create_engine_ctx: unsafe extern "C" fn(u64, *mut u64) -> c_int,
    pub(crate) get_io_info: unsafe extern "C" fn(u64, *mut Ptr) -> c_int,
    pub(crate) destroy_io_info: unsafe extern "C" fn(Ptr) -> c_int,
    pub(crate) num_inputs: unsafe extern "C" fn(Ptr) -> u32,
    pub(crate) num_outputs: unsafe extern "C" fn(Ptr) -> u32,
    pub(crate) input_size: unsafe extern "C" fn(Ptr, u32, u32) -> u64,
    pub(crate) output_size: unsafe extern "C" fn(Ptr, u32, u32) -> u64,
    pub(crate) input_name: unsafe extern "C" fn(Ptr, u32) -> *const c_char,
    pub(crate) output_name: unsafe extern "C" fn(Ptr, u32) -> *const c_char,
    pub(crate) create_io: unsafe extern "C" fn(Ptr, *mut Ptr) -> c_int,
    pub(crate) destroy_io: unsafe extern "C" fn(Ptr) -> c_int,
    pub(crate) set_input_buf: unsafe extern "C" fn(Ptr, u32, CPtr, u64) -> c_int,
    pub(crate) set_output_buf: unsafe extern "C" fn(Ptr, u32, CPtr, u64) -> c_int,
    pub(crate) execute_async: unsafe extern "C" fn(u64, u64, u32, Ptr, Ptr) -> c_int,
    pub(crate) finalize: Option<unsafe extern "C" fn() -> c_int>,
    pub(crate) err_str: Option<unsafe extern "C" fn(c_int) -> *const c_char>,
}

static LIVE_DRIVERS: Mutex<Vec<Weak<AxclDriver>>> = Mutex::new(Vec::new());
static ATEXIT_REGISTERED: Once = Once::new();
static FINALIZED: AtomicBool = AtomicBool::new(false);

unsafe extern "C" {
    fn atexit(func: extern "C" fn()) -> c_int;
}

pub(crate) extern "C" fn finalize_on_exit() {
    let live: Vec<Arc<AxclDriver>> = lock(&LIVE_DRIVERS)
        .drain(..)
        .filter_map(|w| w.upgrade())
        .collect();
    for drv in live {
        drv.shutdown();
    }
    FINALIZED.store(true, Ordering::Release);
    if let Some(Ok(api)) = AXCL_API.get()
        && let Some(fin) = api.finalize
    {
        let _ = unsafe { fin() };
    }
}

unsafe impl Send for AxclApi {}
unsafe impl Sync for AxclApi {}

pub(crate) unsafe fn load_fn<F: Copy>(
    find: &dyn Fn(&str) -> Option<Ptr>,
    name: &str,
) -> Result<F, String> {
    assert_eq!(size_of::<F>(), size_of::<Ptr>());
    let raw = find(name).ok_or_else(|| format!("missing symbol {name}"))?;
    Ok(unsafe { std::mem::transmute_copy::<Ptr, F>(&raw) })
}

pub(crate) fn open_first_global(paths: &[&str]) -> Result<Library, String> {
    let mut last = String::new();
    for path in paths {
        match Library::open_global(path) {
            Ok(lib) => return Ok(lib),
            Err(e) => last = format!("{path}: {e}"),
        }
    }
    Err(last)
}

pub(crate) fn check_c_err(
    rc: c_int,
    op: &str,
    err_str: Option<unsafe extern "C" fn(c_int) -> *const c_char>,
) -> Result<(), String> {
    if rc == 0 {
        return Ok(());
    }
    let detail = err_str
        .and_then(|f| {
            let p = unsafe { f(rc) };
            (!p.is_null()).then(|| unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned())
        })
        .unwrap_or_default();
    if detail.is_empty() {
        Err(format!("{op}: {rc:#x}"))
    } else {
        Err(format!("{op}: {rc:#x} ({detail})"))
    }
}

impl AxclApi {
    fn check(&self, rc: c_int, op: &str) -> Result<(), String> {
        check_c_err(rc, op, self.err_str)
    }

    fn open() -> Result<Self, String> {
        let rt = open_first_global(RT_LIBS)?;
        let eng = open_first_global(ENGINE_LIBS)?;
        let find = |name: &str| -> Option<Ptr> {
            unsafe { rt.function::<Ptr>(name) }
                .or_else(|_| unsafe { eng.function::<Ptr>(name) })
                .ok()
        };
        unsafe {
            let init: unsafe extern "C" fn(*const c_char) -> c_int = load_fn(&find, "axclInit")?;
            let rc = init(null());
            need(rc == 0, &format!("axclInit: {rc:#x}"))?;
            Ok(Self {
                get_device_count: load_fn(&find, "axclrtGetDeviceCount")?,
                get_device_info: load_fn(&find, "axclrtGetDeviceInfo").ok(),
                create_context: load_fn(&find, "axclrtCreateContext")?,
                destroy_context: load_fn(&find, "axclrtDestroyContext")?,
                set_current_context: load_fn(&find, "axclrtSetCurrentContext")?,
                create_stream: load_fn(&find, "axclrtCreateStream")?,
                destroy_stream: load_fn(&find, "axclrtDestroyStream")?,
                sync_stream: load_fn(&find, "axclrtSynchronizeStream")?,
                sync_stream_timeout: load_fn(&find, "axclrtSynchronizeStreamWithTimeout").ok(),
                get_mem_info: load_fn(&find, "axclrtGetMemInfo").ok(),
                mem_get_dev_addr: load_fn(&find, "axclrtMemGetDevAddr").ok(),
                malloc: load_fn(&find, "axclrtMalloc")?,
                malloc_cached: load_fn(&find, "axclrtMallocCached").ok(),
                free: load_fn(&find, "axclrtFree")?,
                mem_flush: load_fn(&find, "axclrtMemFlush").ok(),
                mem_invalidate: load_fn(&find, "axclrtMemInvalidate").ok(),
                memset_async: load_fn(&find, "axclrtMemsetAsync")?,
                memcpy: load_fn(&find, "axclrtMemcpy")?,
                memcpy_async: load_fn(&find, "axclrtMemcpyAsync")?,
                engine_init: load_fn(&find, "axclrtEngineInit")?,
                load_from_host_mem: load_fn(&find, "axclrtEngineLoadFromHostMem")?,
                unload: load_fn(&find, "axclrtEngineUnload")?,
                create_engine_ctx: load_fn(&find, "axclrtEngineCreateContext")?,
                get_io_info: load_fn(&find, "axclrtEngineGetIOInfo")?,
                destroy_io_info: load_fn(&find, "axclrtEngineDestroyIOInfo")?,
                num_inputs: load_fn(&find, "axclrtEngineGetNumInputs")?,
                num_outputs: load_fn(&find, "axclrtEngineGetNumOutputs")?,
                input_size: load_fn(&find, "axclrtEngineGetInputSizeByIndex")?,
                output_size: load_fn(&find, "axclrtEngineGetOutputSizeByIndex")?,
                input_name: load_fn(&find, "axclrtEngineGetInputNameByIndex")?,
                output_name: load_fn(&find, "axclrtEngineGetOutputNameByIndex")?,
                create_io: load_fn(&find, "axclrtEngineCreateIO")?,
                destroy_io: load_fn(&find, "axclrtEngineDestroyIO")?,
                set_input_buf: load_fn(&find, "axclrtEngineSetInputBufferByIndex")?,
                set_output_buf: load_fn(&find, "axclrtEngineSetOutputBufferByIndex")?,
                execute_async: load_fn(&find, "axclrtEngineExecuteAsync")?,
                finalize: load_fn(&find, "axclFinalize").ok(),
                err_str: load_fn(&find, "axclrtGetErrorString").ok(),
            })
        }
    }
}

pub(crate) static AXCL_API: OnceLock<Result<AxclApi, String>> = OnceLock::new();

fn axcl_api() -> Result<&'static AxclApi, String> {
    AXCL_API
        .get_or_init(AxclApi::open)
        .as_ref()
        .map_err(Clone::clone)
}

/// Tracked allocation span and cached base physical address.
#[derive(Clone, Copy)]
struct AllocEntry {
    size: usize,
    id: u64,
    pa: Option<u64>,
}

fn find_span(
    allocs: &HashMap<u64, AllocEntry>,
    ptr: u64,
    size: usize,
) -> Result<(u64, AllocEntry), String> {
    for (&base, &entry) in allocs {
        let off = match ptr.checked_sub(base).and_then(|o| usize::try_from(o).ok()) {
            Some(o) if o < entry.size => o,
            _ => continue,
        };
        let end = off
            .checked_add(size)
            .ok_or_else(|| "AXCL span overflow".to_string())?;
        need(end <= entry.size, "AXCL span out of bounds")?;
        return Ok((base, entry));
    }
    Err(format!("unknown AXCL buffer {ptr:#x}+{size}"))
}

/// Tracked device buffer span `(ptr, size, alloc_id)`.
pub(crate) type SpanId = (u64, usize, u64);

/// Resolved physical addresses and their tracked source spans.
pub(crate) type TrackedTensors = (Vec<u64>, Vec<SpanId>);

/// Explicit fault latch for an AXCL context.
pub(crate) struct Fault(Mutex<Option<String>>);

impl Fault {
    pub(crate) fn new() -> Self {
        Self(Mutex::new(None))
    }

    pub(crate) fn is_faulted(&self) -> bool {
        lock(&self.0).is_some()
    }

    pub(crate) fn check(&self) -> Result<(), String> {
        match lock(&self.0).as_ref() {
            Some(reason) => Err(format!("AXCL context faulted: {reason}")),
            None => Ok(()),
        }
    }

    pub(crate) fn trip(&self, reason: &str) {
        let mut state = lock(&self.0);
        if state.is_none() {
            *state = Some(reason.to_string());
        }
    }
}

/// Shared AXCL runtime context handle.
pub(crate) struct AxclContext {
    api: &'static AxclApi,
    raw: Ptr,
}

unsafe impl Send for AxclContext {}
unsafe impl Sync for AxclContext {}

impl AxclContext {
    fn is_closed(&self) -> bool {
        FINALIZED.load(Ordering::Acquire)
    }

    fn bind(&self) -> Result<(), String> {
        need(!self.is_closed(), "AXCL context closed")?;
        self.api.check(
            unsafe { (self.api.set_current_context)(self.raw) },
            "axclrtSetCurrentContext",
        )
    }
}

impl Drop for AxclContext {
    fn drop(&mut self) {
        if !FINALIZED.load(Ordering::Acquire) {
            let _ = unsafe { (self.api.destroy_context)(self.raw) };
        }
    }
}

/// Loaded `.axmodel` kernel on an AXCL host device.
pub(crate) struct AxclModel {
    ctx: Arc<AxclContext>,
    model_id: u64,
    ctx_id: u64,
    io_info: Ptr,
    pub inputs: Vec<IoSpec>,
    pub outputs: Vec<IoSpec>,
    /// Per input: `None` for zero offset, else `(idx, bytes)`.
    in_slots: Vec<Option<(usize, u64)>>,
    /// Per engine output index: `(user_idx, bytes)`.
    out_slots: Vec<(usize, u64)>,
    pub source: Option<Source>,
    free_io: Mutex<Vec<Ptr>>,
}

unsafe impl Send for AxclModel {}
unsafe impl Sync for AxclModel {}

impl Drop for AxclModel {
    fn drop(&mut self) {
        if self.ctx.is_closed() || self.ctx.bind().is_err() {
            return;
        }
        for io in lock(&self.free_io).drain(..) {
            let _ = unsafe { (self.ctx.api.destroy_io)(io) };
        }
        let _ = unsafe { (self.ctx.api.destroy_io_info)(self.io_info) };
        let _ = unsafe { (self.ctx.api.unload)(self.model_id) };
    }
}

struct StreamState {
    stream: Option<Ptr>,
    pending: Vec<(Arc<AxclModel>, Ptr)>,
}

unsafe impl Send for StreamState {}

/// Per-device AXCL host driver handle.
pub(crate) struct AxclDriver {
    device_id: i32,
    zero: u64,
    closed: AtomicBool,
    fault: Fault,
    allocs: Mutex<HashMap<u64, AllocEntry>>,
    next_alloc: AtomicU64,
    free_gen: AtomicU64,
    stream: Mutex<StreamState>,
    shots: Mutex<BlockCache<ShotModel>>,
    timeout_ms: AtomicU64,
    drain_fails: AtomicU64,
    ctx: Arc<AxclContext>,
}

unsafe impl Send for AxclDriver {}
unsafe impl Sync for AxclDriver {}

impl Drop for AxclDriver {
    fn drop(&mut self) {
        self.shutdown();
    }
}

impl AxclDriver {
    pub(crate) fn shutdown(&self) {
        if self.closed.swap(true, Ordering::AcqRel) || FINALIZED.load(Ordering::Acquire) {
            return;
        }
        let drained = self.drain(true);
        if drained.is_ok() && !self.fault.is_faulted() {
            lock(&self.shots).clear();
            let _ = self.bind();
            for (ptr, _) in lock(&self.allocs).drain() {
                let _ = unsafe { (self.ctx.api.free)(ptr as Ptr) };
            }
            if self.zero != 0 {
                let _ = unsafe { (self.ctx.api.free)(self.zero as Ptr) };
            }
        }
    }

    pub fn open(ordinal: usize) -> Result<Arc<Self>, String> {
        let api = axcl_api()?;
        let mut count = 0u32;
        api.check(
            unsafe { (api.get_device_count)(&mut count) },
            "axclrtGetDeviceCount",
        )?;
        need(
            (ordinal as u32) < count,
            &format!("AXCL ordinal {ordinal} >= {count}"),
        )?;
        let device_id = i32::try_from(ordinal).map_err(|_| "ordinal overflow".to_string())?;
        let mut raw_ctx: Ptr = null_mut();
        api.check(
            unsafe { (api.create_context)(&mut raw_ctx, device_id) },
            "axclrtCreateContext",
        )?;
        let ctx = Arc::new(AxclContext { api, raw: raw_ctx });
        ctx.bind()?;
        api.check(
            unsafe { (api.engine_init)(VNPU_DISABLE) },
            "axclrtEngineInit",
        )?;
        let mut stream: Ptr = null_mut();
        api.check(
            unsafe { (api.create_stream)(&mut stream) },
            "axclrtCreateStream",
        )?;
        let mut zero_ptr: Ptr = null_mut();
        if let Err(e) = api.check(
            unsafe { (api.malloc)(&mut zero_ptr, 64, MEM_HUGE_FIRST) },
            "axclrtMalloc(zero)",
        ) {
            let _ = unsafe { (api.destroy_stream)(stream) };
            return Err(e);
        }
        let z_res = api
            .check(
                unsafe { (api.memset_async)(zero_ptr, 0, 64, stream) },
                "axclrtMemsetAsync(zero)",
            )
            .and_then(|()| {
                api.check(
                    unsafe { (api.sync_stream)(stream) },
                    "axclrtSynchronizeStream(zero)",
                )
            });
        if let Err(e) = z_res {
            let _ = unsafe { (api.free)(zero_ptr) };
            let _ = unsafe { (api.destroy_stream)(stream) };
            return Err(e);
        }
        let drv = Arc::new(Self {
            device_id,
            zero: zero_ptr as u64,
            closed: AtomicBool::new(false),
            fault: Fault::new(),
            allocs: Mutex::default(),
            next_alloc: AtomicU64::new(1),
            free_gen: AtomicU64::new(0),
            stream: Mutex::new(StreamState {
                stream: Some(stream),
                pending: Vec::new(),
            }),
            shots: Mutex::default(),
            timeout_ms: AtomicU64::new(30_000),
            drain_fails: AtomicU64::new(0),
            ctx,
        });
        let mut live = lock(&LIVE_DRIVERS);
        live.retain(|w| w.strong_count() > 0);
        live.push(Arc::downgrade(&drv));
        ATEXIT_REGISTERED.call_once(|| {
            let _ = unsafe { atexit(finalize_on_exit) };
        });
        Ok(drv)
    }

    pub fn bind(&self) -> Result<(), String> {
        self.ctx.bind()
    }

    pub fn device_id(&self) -> i32 {
        self.device_id
    }

    pub(crate) fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    pub fn card_id(&self) -> Option<u32> {
        let f = self.ctx.api.get_device_info?;
        let mut val = INVALID_CARD_ID;
        // SAFETY: `f` writes one `u64` into valid `val`.
        let rc = unsafe { f(self.device_id, DEV_ATTR_CARD_ID, &mut val) };
        (rc == 0 && val != INVALID_CARD_ID).then_some(val as u32)
    }

    pub fn with_stream<T>(&self, f: impl FnOnce(Ptr) -> Result<T, String>) -> Result<T, String> {
        self.fault.check()?;
        self.bind()?;
        let st = lock(&self.stream);
        let stream = st.stream.ok_or_else(|| "AXCL stream closed".to_string())?;
        f(stream)
    }

    pub fn set_wait_tuning(&self, _spin_us: u64, timeout_ms: u64) {
        self.timeout_ms.store(timeout_ms, Ordering::Relaxed);
    }

    pub fn memory_info(&self) -> Option<(u64, u64)> {
        let f = self.ctx.api.get_mem_info?;
        self.bind().ok()?;
        let (mut free, mut total) = (0usize, 0usize);
        let rc = unsafe { f(MEM_ATTR_CMM, &mut free, &mut total) };
        (rc == 0 && total > 0).then_some((free as u64, total as u64))
    }

    pub fn alloc(&self, sz: usize, cached: bool) -> Result<u64, String> {
        self.fault.check()?;
        self.bind()?;
        let size = sz.max(64).next_multiple_of(128);
        let mut ptr: Ptr = null_mut();
        let f = match cached {
            true => self.ctx.api.malloc_cached.unwrap_or(self.ctx.api.malloc),
            false => self.ctx.api.malloc,
        };
        self.ctx
            .api
            .check(unsafe { f(&mut ptr, size, MEM_HUGE_FIRST) }, "axclrtMalloc")?;
        need(!ptr.is_null(), "axclrtMalloc returned null")?;
        let addr = ptr as u64;
        let id = self.next_alloc.fetch_add(1, Ordering::Relaxed);
        lock(&self.allocs).insert(addr, AllocEntry { size, id, pa: None });
        Ok(addr)
    }

    pub fn free(&self, ptr: u64) {
        if self.closed.load(Ordering::Acquire) || FINALIZED.load(Ordering::Acquire) {
            return;
        }
        if self.drain(false).is_err() || self.fault.is_faulted() {
            return;
        }
        if lock(&self.allocs).remove(&ptr).is_some() {
            self.free_gen.fetch_add(1, Ordering::AcqRel);
            if self.bind().is_ok() {
                let _ = unsafe { (self.ctx.api.free)(ptr as Ptr) };
            }
        }
    }

    pub(crate) fn free_gen(&self) -> u64 {
        self.free_gen.load(Ordering::Acquire)
    }

    pub(crate) fn check_span_id(&self, ptr: u64, size: usize, id: u64) -> Result<(), String> {
        let (_, entry) = find_span(&lock(&self.allocs), ptr, size)?;
        need(entry.id == id, "graph buffer was freed")
    }

    pub fn cache_op(&self, ptr: u64, sz: usize, flush: bool) -> Result<(), String> {
        self.fault.check()?;
        if sz == 0 {
            return Ok(());
        }
        self.bind()?;
        self.resolve_span(ptr, sz)?;
        let f = if flush {
            self.ctx.api.mem_flush
        } else {
            self.ctx.api.mem_invalidate
        };
        if let Some(op) = f {
            self.ctx.api.check(
                unsafe { op(ptr as Ptr, sz) },
                if flush {
                    "axclrtMemFlush"
                } else {
                    "axclrtMemInvalidate"
                },
            )?;
        }
        Ok(())
    }

    pub fn resolve_span(&self, ptr: u64, size: usize) -> Result<(u64, usize), String> {
        let (base, entry) = find_span(&lock(&self.allocs), ptr, size)?;
        Ok((ptr, entry.size - (ptr - base) as usize))
    }

    pub fn has_phys_addr(&self) -> bool {
        self.ctx.api.mem_get_dev_addr.is_some()
    }

    fn phys_addr_with_id(&self, ptr: u64, size: usize) -> Result<(u64, u64), String> {
        self.fault.check()?;
        let f = self
            .ctx
            .api
            .mem_get_dev_addr
            .ok_or_else(|| "axclrtMemGetDevAddr unavailable".to_string())?;
        let (base, entry) = find_span(&lock(&self.allocs), ptr, size)?;
        let off = ptr - base;
        let base_pa = match entry.pa {
            Some(pa) => pa,
            None => {
                self.bind()?;
                let mut desc = AxclDevMemDesc::default();
                let full = entry.size as u64;
                self.ctx.api.check(
                    unsafe { f(base as CPtr, full, &mut desc) },
                    "axclrtMemGetDevAddr",
                )?;
                need(desc.device_pa != 0, "axclrtMemGetDevAddr returned zero pa")?;
                need(
                    desc.size >= full,
                    "axclrtMemGetDevAddr span shorter than allocation",
                )?;
                let mut allocs = lock(&self.allocs);
                let cur = allocs
                    .get_mut(&base)
                    .filter(|e| e.id == entry.id)
                    .ok_or_else(|| "AXCL buffer was freed".to_string())?;
                cur.pa = Some(desc.device_pa);
                desc.device_pa
            }
        };
        let pa = base_pa
            .checked_add(off)
            .ok_or_else(|| "axclrtMemGetDevAddr pa overflow".to_string())?;
        Ok((pa, entry.id))
    }

    pub fn phys_addr(&self, ptr: u64, size: usize) -> Result<u64, String> {
        self.phys_addr_with_id(ptr, size).map(|(pa, _)| pa)
    }

    pub fn resolve_tensors_tracked(
        &self,
        model: &AxclModel,
        ins: &[u64],
        outs: &[u64],
    ) -> Result<TrackedTensors, String> {
        need(
            ins.len() == model.inputs.len() && outs.len() == model.outputs.len(),
            "AXCL io count mismatch",
        )?;
        let mut out = Vec::with_capacity(ins.len() + outs.len());
        let mut tracked = Vec::with_capacity(ins.len() + outs.len());
        for (&ptr, spec) in ins
            .iter()
            .zip(&model.inputs)
            .chain(outs.iter().zip(&model.outputs))
        {
            let sz = usize::try_from(spec.bytes).map_err(|_| "io size overflow".to_string())?;
            let (pa, id) = self.phys_addr_with_id(ptr, sz)?;
            need(pa.is_multiple_of(32), "unaligned AXCL tensor pa")?;
            out.push(pa);
            tracked.push((ptr, sz, id));
        }
        Ok((out, tracked))
    }

    pub fn load_axmodel(
        &self,
        bytes: &[u8],
        shapes: Option<&HashMap<String, Vec<i32>>>,
        source: Option<Source>,
    ) -> Result<Arc<AxclModel>, String> {
        self.fault.check()?;
        need(!bytes.is_empty(), "axmodel payload empty")?;
        self.bind()?;
        let api = self.ctx.api;
        let mut model_id = 0u64;
        api.check(
            unsafe {
                (api.load_from_host_mem)(bytes.as_ptr().cast(), bytes.len() as u64, &mut model_id)
            },
            "axclrtEngineLoadFromHostMem",
        )?;
        let build = (|| -> Result<Arc<AxclModel>, String> {
            let mut ctx_id = 0u64;
            api.check(
                unsafe { (api.create_engine_ctx)(model_id, &mut ctx_id) },
                "axclrtEngineCreateContext",
            )?;
            let mut io_info: Ptr = null_mut();
            api.check(
                unsafe { (api.get_io_info)(model_id, &mut io_info) },
                "axclrtEngineGetIOInfo",
            )?;
            let n_in = unsafe { (api.num_inputs)(io_info) };
            let n_out = unsafe { (api.num_outputs)(io_info) };
            let mut inputs = Vec::new();
            let mut in_slots = Vec::with_capacity(n_in as usize);
            for i in 0..n_in {
                let raw = unsafe { (api.input_name)(io_info, i) };
                let name = if raw.is_null() {
                    String::new()
                } else {
                    unsafe { CStr::from_ptr(raw) }
                        .to_string_lossy()
                        .into_owned()
                };
                let sz = unsafe { (api.input_size)(io_info, 0, i) };
                if name.ends_with("_offset") && sz == 4 {
                    in_slots.push(None);
                    continue;
                }
                let sh = shapes
                    .and_then(|s| s.get(&name).cloned())
                    .unwrap_or_default();
                in_slots.push(Some((inputs.len(), sz)));
                inputs.push(IoSpec {
                    name,
                    bytes: sz,
                    shape: sh,
                });
            }
            let mut outputs = Vec::with_capacity(n_out as usize);
            let mut out_slots = Vec::with_capacity(n_out as usize);
            for i in 0..n_out {
                let raw = unsafe { (api.output_name)(io_info, i) };
                let name = if raw.is_null() {
                    String::new()
                } else {
                    unsafe { CStr::from_ptr(raw) }
                        .to_string_lossy()
                        .into_owned()
                };
                let sz = unsafe { (api.output_size)(io_info, 0, i) };
                let sh = shapes
                    .and_then(|s| s.get(&name).cloned())
                    .unwrap_or_default();
                out_slots.push((outputs.len(), sz));
                outputs.push(IoSpec {
                    name,
                    bytes: sz,
                    shape: sh,
                });
            }
            Ok(Arc::new(AxclModel {
                ctx: Arc::clone(&self.ctx),
                model_id,
                ctx_id,
                io_info,
                inputs,
                outputs,
                in_slots,
                out_slots,
                source,
                free_io: Mutex::default(),
            }))
        })();
        match build {
            Ok(m) => Ok(m),
            Err(e) => {
                let _ = unsafe { (api.unload)(model_id) };
                Err(e)
            }
        }
    }

    pub fn enqueue(&self, model: &Arc<AxclModel>, ins: &[u64], outs: &[u64]) -> Result<(), String> {
        self.fault.check()?;
        need(
            Arc::ptr_eq(&model.ctx, &self.ctx),
            "AXCL model belongs to a different device context",
        )?;
        need(
            ins.len() == model.inputs.len() && outs.len() == model.outputs.len(),
            "AXCL io count mismatch",
        )?;
        self.bind()?;
        // Validate every user buffer span against tracked allocations before binding.
        {
            let allocs = lock(&self.allocs);
            for slot in model.in_slots.iter().flatten() {
                let req = usize::try_from(slot.1).map_err(|_| "io size overflow".to_string())?;
                find_span(&allocs, ins[slot.0], req)?;
            }
            for &(idx, bytes) in &model.out_slots {
                let req = usize::try_from(bytes).map_err(|_| "io size overflow".to_string())?;
                find_span(&allocs, outs[idx], req)?;
            }
        }
        let api = self.ctx.api;
        let io = match lock(&model.free_io).pop() {
            Some(existing) => existing,
            None => {
                let mut created: Ptr = null_mut();
                api.check(
                    unsafe { (api.create_io)(model.io_info, &mut created) },
                    "axclrtEngineCreateIO",
                )?;
                created
            }
        };
        let bind_res = (|| -> Result<(), String> {
            for (ei, &slot) in model.in_slots.iter().enumerate() {
                let (ptr, sz) = match slot {
                    None => (self.zero, 4),
                    Some((idx, bytes)) => (ins[idx], bytes),
                };
                api.check(
                    unsafe { (api.set_input_buf)(io, ei as u32, ptr as CPtr, sz) },
                    "axclrtEngineSetInputBufferByIndex",
                )?;
            }
            for (eo, &(idx, bytes)) in model.out_slots.iter().enumerate() {
                api.check(
                    unsafe { (api.set_output_buf)(io, eo as u32, outs[idx] as CPtr, bytes) },
                    "axclrtEngineSetOutputBufferByIndex",
                )?;
            }
            let mut st = lock(&self.stream);
            let stream = st.stream.ok_or_else(|| "AXCL stream closed".to_string())?;
            api.check(
                unsafe { (api.execute_async)(model.model_id, model.ctx_id, 0, io, stream) },
                "axclrtEngineExecuteAsync",
            )?;
            st.pending.push((Arc::clone(model), io));
            Ok(())
        })();
        if bind_res.is_err() {
            lock(&model.free_io).push(io);
        }
        bind_res
    }

    pub fn drain(&self, close: bool) -> Result<(), String> {
        if !close {
            self.fault.check()?;
        }
        let bind_res = self.bind();
        let (res, dropped) = {
            let mut st = lock(&self.stream);
            let res = if self.fault.is_faulted() {
                self.fault.check()
            } else if let Err(e) = bind_res {
                Err(e)
            } else {
                match st.stream {
                    Some(stream) => {
                        let timeout = self.timeout_ms.load(Ordering::Relaxed);
                        let rc = match (timeout, self.ctx.api.sync_stream_timeout) {
                            (ms, Some(f)) if ms > 0 => {
                                let clamped = i32::try_from(ms).unwrap_or(i32::MAX);
                                unsafe { f(stream, clamped) }
                            }
                            _ => unsafe { (self.ctx.api.sync_stream)(stream) },
                        };
                        self.ctx.api.check(rc, "axclrtSynchronizeStream")
                    }
                    None => Ok(()),
                }
            };
            let mut dropped = Vec::new();
            if res.is_ok() {
                for (model, io) in st.pending.drain(..) {
                    lock(&model.free_io).push(io);
                    dropped.push(model);
                }
            } else {
                if let Err(e) = &res
                    && !self.fault.is_faulted()
                {
                    self.fault.trip(e);
                    self.drain_fails.fetch_add(1, Ordering::AcqRel);
                }
                if close {
                    dropped.extend(st.pending.drain(..).map(|(model, _)| model));
                }
            }
            if close
                && let Some(stream) = st.stream.take()
                && !FINALIZED.load(Ordering::Acquire)
            {
                let _ = unsafe { (self.ctx.api.destroy_stream)(stream) };
            }
            (res, dropped)
        };
        drop(dropped);
        res
    }

    pub fn drain_failures(&self) -> u64 {
        self.drain_fails.load(Ordering::Acquire)
    }

    pub(crate) fn shots(&self) -> &Mutex<BlockCache<ShotModel>> {
        &self.shots
    }

    pub fn upload(&self, ptr: u64, b: &[u8]) -> Result<(), String> {
        self.fault.check()?;
        if b.is_empty() {
            return Ok(());
        }
        self.drain(false)?;
        self.resolve_span(ptr, b.len())?;
        self.ctx.api.check(
            unsafe { (self.ctx.api.memcpy)(ptr as Ptr, b.as_ptr().cast(), b.len(), MEMCPY_H2D) },
            "axclrtMemcpy(H2D)",
        )
    }

    pub fn download(&self, ptr: u64, b: &mut [u8]) -> Result<(), String> {
        self.fault.check()?;
        if b.is_empty() {
            return Ok(());
        }
        self.drain(false)?;
        self.resolve_span(ptr, b.len())?;
        self.ctx.api.check(
            unsafe {
                (self.ctx.api.memcpy)(b.as_mut_ptr().cast(), ptr as CPtr, b.len(), MEMCPY_D2H)
            },
            "axclrtMemcpy(D2H)",
        )
    }

    pub fn zero(&self, ptr: u64, size: usize) -> Result<(), String> {
        self.fault.check()?;
        if size == 0 {
            return Ok(());
        }
        self.bind()?;
        self.resolve_span(ptr, size)?;
        let st = lock(&self.stream);
        let stream = st.stream.ok_or_else(|| "AXCL stream closed".to_string())?;
        self.ctx.api.check(
            unsafe { (self.ctx.api.memset_async)(ptr as Ptr, 0, size, stream) },
            "axclrtMemsetAsync",
        )
    }

    pub fn copy_d2d(&self, dst: u64, src: u64, n: usize) -> Result<(), String> {
        self.fault.check()?;
        if n == 0 || dst == src {
            return Ok(());
        }
        self.bind()?;
        self.resolve_span(dst, n)?;
        self.resolve_span(src, n)?;
        let st = lock(&self.stream);
        let stream = st.stream.ok_or_else(|| "AXCL stream closed".to_string())?;
        self.ctx.api.check(
            unsafe { (self.ctx.api.memcpy_async)(dst as Ptr, src as CPtr, n, MEMCPY_D2D, stream) },
            "axclrtMemcpyAsync(D2D)",
        )
    }
}
