//! Device buffers and caches, shared by every GPU backend.

use crate::backend::Backend;
use crate::{Error, Platform};
use std::collections::HashMap;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

/// Static register and memory counts for one compiled kernel.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KernelStats {
    pub regs: u32,
    pub shared_bytes: u32,
    pub local_bytes: u32,
    pub max_threads: u32,
}
/// Kernel resource usage and SM occupancy at one launch shape.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KernelAttrs {
    pub regs: u32,
    pub local_bytes: u32,
    pub shared_bytes: u32,
    pub ctas_per_sm: u32,
}
/// Opaque 64-byte handle for GPU IPC memory sharing.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IpcHandle(pub [u8; 64]);
/// Shares allocations between GPU processes.
pub trait Ipc {
    /// Exports a device allocation for peer GPU processes.
    fn export(&self, ptr: u64) -> Result<IpcHandle, Error>;
    /// Maps a peer GPU allocation into this device's address space.
    fn import(&self, handle: IpcHandle) -> Result<u64, Error>;
    /// Unmaps an allocation that `import` mapped.
    fn unmap(&self, ptr: u64);
}
/// Controls which mapped peer memory stays resident.
pub trait Residency {
    /// Makes a mapped peer allocation resident on this device.
    fn make_resident(&self, ptr: u64, len: usize) -> Result<(), Error>;
    /// Drops residency for a range `make_resident` pinned. Best effort.
    fn evict(&self, ptr: u64, len: usize);
    /// Page size residency ranges of `size` bytes must align to.
    fn page(&self, size: usize) -> usize;
}
/// Streams beside lane 0. Each thread has an active lane.
pub trait Lanes {
    /// Makes `lane` active.
    fn select(&self, lane: u8);
    /// The active lane.
    fn active(&self) -> u8;
    /// Records sync event `slot` on `lane`.
    fn record(&self, lane: u8, slot: usize) -> Result<(), Error>;
    /// Makes `lane` wait on sync event `slot`.
    fn wait(&self, lane: u8, slot: usize) -> Result<(), Error>;
    /// Allocates a private device sync event (`0` if unsupported).
    fn new_event(&self) -> Result<u64, Error> {
        Ok(0)
    }
    /// Records (`wait=false`) or waits (`wait=true`) `event` on `lane`.
    fn sync_event(&self, _lane: u8, _event: u64, _wait: bool) -> Result<(), Error> {
        Ok(())
    }
    /// Destroys a private sync event from `new_event`.
    fn drop_event(&self, _event: u64) {}
}
/// Settings for one capture.
#[derive(Clone, Copy, Debug, Default)]
pub struct CaptureOpts<'a> {
    /// L2 persistence window for the graph.
    pub l2: (u64, usize, usize),
    /// Spans whose launches `rebind` can move.
    pub track: &'a [(u64, u64)],
}

/// Queues the launches of a capture.
pub type Launches<'a> = &'a mut dyn FnMut() -> Result<(), Error>;
/// One moved span: `(lo, hi, dst, len)`.
pub type Remap = (u64, u64, u64, usize);

/// Records launches once and replays them.
pub trait Graphs {
    type Graph;

    /// Whether this thread is recording a graph now.
    fn recording(&self) -> bool;

    /// Runs `run` and keeps its launches as one graph.
    fn capture(&self, opts: CaptureOpts<'_>, run: Launches<'_>) -> Result<Self::Graph, Error>;

    /// Runs a captured graph, after copies.
    fn replay(&self, graph: &Self::Graph) -> Result<(), Error>;

    /// Runs a captured graph with chunked flush limits.
    fn replay_chunks(&self, graph: &Self::Graph, _chunks: (usize, usize)) -> Result<(), Error> {
        self.replay(graph)
    }

    /// True when `graph` can safely rebind all pointers in `spans`.
    fn can_rebind(&self, _graph: &Self::Graph, _spans: &[(u64, u64)]) -> bool {
        false
    }

    /// Rebinds `graph` pointers for relocated spans.
    fn rebind(&self, _graph: &mut Self::Graph, _remaps: &[Remap]) -> Result<bool, Error> {
        Ok(false)
    }

    /// Configures resident stay policy `(most_ms, idle_ms, run_ms, spin_us)`.
    fn set_stay(&self, _policy: [u64; 4]) -> Result<(), Error> {
        Ok(())
    }
}

/// Launch settings for this thread.
pub trait Hints {
    /// Lets this thread's launches overlap the one before.
    fn overlap(&self, on: bool);

    /// Sets this thread's next launch L2 access window.
    fn launch_l2(&self, l2: (u64, usize, usize, bool));

    /// Runs `f` with a persisting L2 window.
    fn persist_l2(&self, l2: (u64, usize, usize), f: &mut dyn FnMut()) -> Result<(), Error>;
}

/// The graph recorder of `ctx`, or an error without one.
pub fn graphs<D: Device>(ctx: &D) -> Result<&dyn Graphs<Graph = D::Graph>, Error> {
    ctx.graphs()
        .ok_or_else(|| D::error("this device cannot record graphs".into()))
}

/// Captures `record` as one graph and keeps its error type.
pub fn capture<D: Device, E: From<Error>>(
    ctx: &D,
    opts: CaptureOpts<'_>,
    record: impl FnOnce() -> Result<(), E>,
) -> Result<D::Graph, E> {
    let (mut record, mut failed) = (Some(record), None);
    let graph = graphs(ctx)?.capture(opts, &mut || {
        let record = record.take().expect("a capture records once");
        record().map_err(|e| {
            failed = Some(e);
            D::error("the recorded launches failed".into())
        })
    });
    match failed {
        Some(e) => Err(e),
        None => Ok(graph?),
    }
}

/// Sets launch overlap on this thread, where supported.
pub fn overlap<D: Device>(ctx: &D, on: bool) {
    if let Some(hints) = ctx.hints() {
        hints.overlap(on);
    }
}

/// Selects a lane again on drop.
struct Restore<'a>(&'a dyn Lanes, u8);
impl Drop for Restore<'_> {
    fn drop(&mut self) {
        self.0.select(self.1);
    }
}
/// The lane host copies queue on, below compute priority.
pub const COPY_LANE: u8 = 2;
/// Side lane past plan lanes `0..=3`, skipped by `finish_work`.
pub const OVERLAP_LANE: u8 = 4;
static ORDINAL: AtomicUsize = AtomicUsize::new(0);
/// Sets the GPU ordinal opened on first context use.
pub fn select(ordinal: usize) {
    ORDINAL.store(ordinal, Ordering::Relaxed);
}
/// The GPU ordinal selected for the process-wide context.
#[cfg(any(
    feature = "cuda",
    feature = "rocm",
    feature = "intel",
    feature = "ax8860"
))]
pub fn ordinal() -> usize {
    ORDINAL.load(Ordering::Relaxed)
}

/// A backend context: memory, kernels and process-wide caches.
pub trait Device: Clone + Send + Sync + 'static {
    type Kernel: Clone + Send + 'static;
    /// A whole plan's launches, recorded once.
    type Graph: Send + 'static;

    const BACKEND: Backend;

    /// Opens the default device.
    fn open() -> Result<Self, Error>;
    /// Wraps a message as this backend's error.
    fn error(msg: String) -> Error;
    fn caches() -> &'static Caches<Self>;
    fn name(&self) -> String;
    /// The device as asked, with its table row.
    fn platform(&self) -> Platform;
    fn alloc(&self, size: usize) -> Result<u64, Error>;
    /// Allocates device memory for kept KV rows.
    fn alloc_kept(&self, size: usize) -> Result<u64, Error> {
        self.alloc(size)
    }
    /// Allocates device memory for model weights.
    fn alloc_weight(&self, size: usize) -> Result<u64, Error> {
        self.alloc(size)
    }
    /// Carveout bytes backing `ptr`, or zero.
    fn attic_bytes(&self, _ptr: u64) -> u64 {
        0
    }
    /// Skipped when the context is already gone.
    fn free(&self, ptr: u64);
    /// Device bytes free now, where the backend can tell.
    fn free_memory(&self) -> Option<u64> {
        None
    }
    fn upload(&self, ptr: u64, bytes: &[u8]) -> Result<(), Error>;
    fn download(&self, ptr: u64, bytes: &mut [u8]) -> Result<(), Error>;
    /// Uploads spans in one async batch, then waits.
    fn upload_batch(&self, spans: &[(u64, &[u8])]) -> Result<(), Error> {
        for &(ptr, bytes) in spans {
            self.upload(ptr, bytes)?;
        }
        Ok(())
    }
    /// Downloads spans in one async batch, then waits.
    fn download_batch(&self, spans: &mut [(u64, &mut [u8])]) -> Result<(), Error> {
        for (ptr, bytes) in spans {
            self.download(*ptr, bytes)?;
        }
        Ok(())
    }
    fn zero(&self, ptr: u64, size: usize) -> Result<(), Error>;
    /// Copies `size` bytes from `src` to `dst` on device.
    fn copy_d2d(&self, dst: u64, src: u64, size: usize) -> Result<(), Error> {
        if size == 0 || dst == src {
            return Ok(());
        }
        let mut tmp = vec![0u8; size];
        self.download(src, &mut tmp)?;
        self.upload(dst, &tmp)
    }
    fn compile(&self, source: &str, entry: &str) -> Result<Self::Kernel, Error>;
    /// Whether `compile` would load a stored image.
    fn image_cached(&self, _source: &str, _entry: &str) -> bool {
        false
    }
    /// Compiles `source` with extra backend compiler flags.
    fn compile_with(
        &self,
        source: &str,
        entry: &str,
        flags: &[&str],
    ) -> Result<Self::Kernel, Error> {
        let _ = flags;
        self.compile(source, entry)
    }
    /// Waits for every launch. Returns the device's own seconds.
    fn finish(&self) -> Result<Option<f64>, Error>;
    /// Waits for stream 0 and work lanes, skipping overlap lanes.
    fn finish_work(&self) -> Result<Option<f64>, Error> {
        self.finish()
    }
    /// Issues a non-zero ticket for newly queued async work.
    fn note_queued(&self) -> u64 {
        u64::MAX
    }
    /// Highest ticket guaranteed complete after `finish()`.
    fn finished_ticket(&self) -> u64 {
        0
    }
    /// Highest ticket guaranteed complete on work lanes.
    fn finished_work_ticket(&self) -> u64 {
        self.finished_ticket()
    }
    /// Count of failed stream drains observed on this context.
    fn drain_failures(&self) -> u64 {
        0
    }
    /// True when `finish()` only drains the calling thread's queue.
    fn thread_local_queue(&self) -> bool {
        false
    }
    /// Waits for every launch, then releases the queues.
    fn close(&self) -> Result<(), Error> {
        self.finish().map(drop)
    }
    /// Records a timing stamp. False where the device keeps none.
    fn stamp(&self) -> Result<bool, Error> {
        Ok(false)
    }
    /// Seconds between each pair of stamps. Waits, then frees all.
    fn stamps(&self) -> Result<Vec<f64>, Error> {
        Ok(Vec::new())
    }
    /// Holds queued work until `release`. False where it cannot.
    fn gate(&self) -> Result<bool, Error> {
        Ok(false)
    }
    /// Ends a `gate`.
    fn release(&self) {}
    /// The device address of `kernel`'s global `name`, where kept.
    fn global(&self, _kernel: &Self::Kernel, _name: &str) -> Result<Option<u64>, Error> {
        Ok(None)
    }
    /// Ticks per second of the clock kernels read.
    fn ticks(&self) -> f64 {
        1e9
    }
    /// The bytes at `ptr`, when the host addresses them.
    fn mapped(&self, _ptr: u64, _size: usize) -> Option<NonNull<u8>> {
        None
    }
    /// Pinned host memory: its host and device addresses.
    fn pin(&self, _size: usize) -> Result<(u64, u64), Error> {
        Err(Self::error("this device cannot pin host memory".into()))
    }
    /// Pinned host memory via the legacy host allocator.
    fn pin_fallback(&self, size: usize) -> Result<(u64, u64), Error> {
        self.pin(size)
    }
    fn unpin(&self, _host: u64) {}
    /// Whether pinned host memory serves kernels as device memory does.
    fn unified(&self) -> bool {
        false
    }
    /// The device's NUMA node on multi-node hosts, if known.
    fn numa_node(&self) -> Option<u32> {
        None
    }
    /// Narrows the calling thread to the device's NUMA CPUs.
    fn bind_numa(&self) {}
    /// Maps existing host memory for the device. Returns its address.
    fn register(&self, _host: *mut u8, _size: usize) -> Result<u64, Error> {
        Err(Self::error("this device cannot map host memory".into()))
    }
    fn unregister(&self, _host: *mut u8) {}
    /// Memory sharing with peer GPU processes, where supported.
    fn ipc(&self) -> Option<&dyn Ipc> {
        None
    }
    /// Residency control for mapped peer memory, where supported.
    fn residency(&self) -> Option<&dyn Residency> {
        None
    }
    /// Blocks of `kernel` one unit holds at once.
    fn resident(&self, _kernel: &Self::Kernel, _threads: u32, _shared: u32) -> Result<u32, Error> {
        Err(Self::error("this device has no persistent grids".into()))
    }
    /// Static register and memory counts for `kernel`.
    fn stats(&self, _kernel: &Self::Kernel) -> Option<KernelStats> {
        None
    }
    /// Resource counts and active CTAs/SM for `kernel`.
    fn attrs(&self, kernel: &Self::Kernel, threads: u32, shared: u32) -> Option<KernelAttrs> {
        let s = self.stats(kernel)?;
        let ctas_per_sm = self.resident(kernel, threads, shared).unwrap_or(0);
        Some(KernelAttrs {
            regs: s.regs,
            local_bytes: s.local_bytes,
            shared_bytes: s.shared_bytes.saturating_add(shared),
            ctas_per_sm,
        })
    }
    /// Graph capture and replay, where supported.
    fn graphs(&self) -> Option<&dyn Graphs<Graph = Self::Graph>> {
        None
    }

    /// Launch overlap and L2 settings, where supported.
    fn hints(&self) -> Option<&dyn Hints> {
        None
    }

    /// Concurrent execution lanes, where supported.
    fn lanes(&self) -> Option<&dyn Lanes> {
        None
    }
    /// This thread's lane, or 0 on a device without lanes.
    fn active_lane(&self) -> u8 {
        self.lanes().map_or(0, |l| l.active())
    }
    /// Runs `f` on `lane`, or on lane 0 without lanes.
    fn on_lane<T>(&self, lane: u8, f: impl FnOnce() -> T) -> T {
        let _restore = self.lanes().map(|l| {
            let back = Restore(l, l.active());
            l.select(lane);
            back
        });
        f()
    }
    /// Whether this device supports concurrent encoding with explicit barriers.
    fn has_barriers(&self) -> bool {
        false
    }
    /// Toggles concurrent launch mode on this thread's open encoder.
    fn set_concurrent(&self, _on: bool) {}
    /// Orders prior concurrent launches before subsequent ones.
    fn barrier(&self) -> Result<(), Error> {
        Ok(())
    }
    /// Queues `pinned` on the active lane. It must outlive that.
    fn queue_upload(&self, ptr: u64, pinned: &[u8]) -> Result<(), Error> {
        self.upload(ptr, pinned)
    }
    /// Queues a copy into `pinned` on the active lane.
    fn queue_download(&self, ptr: u64, pinned: &mut [u8]) -> Result<(), Error> {
        self.download(ptr, pinned)
    }
    /// Queues an async zero-fill on the active lane.
    fn queue_zero(&self, ptr: u64, size: usize) -> Result<(), Error> {
        self.zero(ptr, size)
    }
    /// Whether this thread is recording a device graph now.
    fn capturing(&self) -> bool {
        self.graphs().is_some_and(|g| g.recording())
    }
}

type KernelKey = ((usize, usize), (usize, usize), &'static str);
type KernelMap<K> = OnceLock<Mutex<HashMap<KernelKey, K>>>;
/// One backend's context and kernels, made on first use.
pub struct Caches<D: Device> {
    ctx: OnceLock<Result<D, String>>,
    sources: KernelMap<D::Kernel>,
}
impl<D: Device> Caches<D> {
    pub const fn new() -> Self {
        Self {
            ctx: OnceLock::new(),
            sources: OnceLock::new(),
        }
    }
}
impl<D: Device> Default for Caches<D> {
    fn default() -> Self {
        Self::new()
    }
}
/// The process-wide context, opened on first use.
pub fn cached_context<D: Device>() -> Result<&'static D, Error> {
    let ctx = D::caches()
        .ctx
        .get_or_init(|| D::open().map_err(|e| e.to_string()));
    ctx.as_ref().map_err(|msg| D::error(msg.clone()))
}
/// Closes the process-wide context if open, then drops cached kernels.
pub fn close_cached<D: Device>() -> Result<(), Error> {
    let caches = D::caches();
    if let Some(Ok(ctx)) = caches.ctx.get() {
        ctx.close()?;
    }
    if let Some(map) = caches.sources.get() {
        map.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }
    Ok(())
}
/// Keyed by address. Each embedded image builds once.
fn lookup<D: Device>(
    map: &KernelMap<D::Kernel>,
    key: KernelKey,
    build: impl FnOnce(&D) -> Result<D::Kernel, Error>,
) -> Result<D::Kernel, Error> {
    let map = map.get_or_init(Default::default);
    if let Some(existing) = map.lock().unwrap().get(&key) {
        return Ok(existing.clone());
    }
    let kernel = build(cached_context::<D>()?)?;
    map.lock().unwrap().insert(key, kernel.clone());
    Ok(kernel)
}
/// Compile `source` and resolve `entry`, once per process.
pub fn cached_source<D: Device>(
    source: &'static str,
    entry: &'static str,
) -> Result<D::Kernel, Error> {
    cached_prefixed::<D>("", source, entry)
}
fn source_key(prefix: &'static str, source: &'static str, entry: &'static str) -> KernelKey {
    let pkey = match prefix.is_empty() {
        true => (0, 0),
        false => (prefix.as_ptr() as usize, prefix.len()),
    };
    (pkey, (source.as_ptr() as usize, source.len()), entry)
}
/// Compile `prefix` before `source`, once per process.
pub fn cached_prefixed<D: Device>(
    prefix: &'static str,
    source: &'static str,
    entry: &'static str,
) -> Result<D::Kernel, Error> {
    let key = source_key(prefix, source, entry);
    lookup(&D::caches().sources, key, |c: &D| match prefix.is_empty() {
        true => c.compile(source, entry),
        false => c.compile(&format!("{prefix}{source}"), entry),
    })
}
/// Whether `cached_prefixed` would skip the compiler for these inputs.
pub fn source_ready<D: Device>(
    prefix: &'static str,
    source: &'static str,
    entry: &'static str,
) -> bool {
    let key = source_key(prefix, source, entry);
    let map = D::caches().sources.get_or_init(Default::default);
    if map.lock().unwrap().contains_key(&key) {
        return true;
    }
    cached_context::<D>().is_ok_and(|c| c.image_cached(&format!("{prefix}{source}"), entry))
}
/// Monotonic host thread id for thread-confined queues.
fn host_thread_id() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    thread_local! { static ID: u64 = NEXT.fetch_add(1, Ordering::Relaxed); }
    ID.with(|&id| id)
}
#[derive(Default)]
struct FenceState {
    work_need: u64,
    all_need: u64,
    who: u64,
}
impl FenceState {
    /// Fails when another thread's local queue holds pending work.
    fn check_thread<D: Device>(&self) -> Result<(), Error> {
        let pending = self.work_need != 0 || self.all_need != 0;
        if pending && self.who != 0 && self.who != host_thread_id() {
            return Err(D::error(
                "queued device work belongs to another host thread".into(),
            ));
        }
        Ok(())
    }
}
/// Synchronizes host-mapped buffer access after queued device work.
#[derive(Default)]
pub struct QueueFence {
    pending: AtomicU64,
    poisoned: AtomicBool,
    state: Mutex<FenceState>,
}

impl QueueFence {
    pub fn new() -> Self {
        Self::default()
    }
    /// Records a non-zero ticket for newly queued work on `ctx`.
    pub fn mark<D: Device>(&self, ctx: &D, ticket: u64) {
        debug_assert_ne!(ticket, 0);
        let who = if ctx.thread_local_queue() {
            host_thread_id()
        } else {
            0
        };
        let overlap = ctx.active_lane() >= OVERLAP_LANE;
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if self.poisoned.load(Ordering::Acquire) {
            return;
        }
        let has_pending = st.work_need != 0 || st.all_need != 0;
        if who != 0 && has_pending && st.who != 0 && st.who != who {
            self.poison_locked(&mut st);
            return;
        }
        if overlap {
            st.all_need = st.all_need.max(ticket);
        } else {
            st.work_need = st.work_need.max(ticket);
        }
        st.who = who;
        self.pending
            .store(st.work_need.max(st.all_need), Ordering::Release);
    }
    /// Blocks direct buffer access after an incomplete drain.
    pub fn poison(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.poison_locked(&mut st);
    }
    /// True while a prior drain failed.
    pub fn is_poisoned(&self) -> bool {
        self.poisoned.load(Ordering::Acquire)
    }
    /// True while queued work may still be in flight.
    pub fn is_pending(&self) -> bool {
        self.pending.load(Ordering::Acquire) != 0
    }
    /// Fails when a prior drain left detached work running.
    pub fn check_poison<D: Device>(&self, _ctx: &D) -> Result<(), Error> {
        if self.is_poisoned() {
            return Err(D::error(
                "device runner is poisoned after drain failure".into(),
            ));
        }
        Ok(())
    }
    /// Rejects poisoned buffers and foreign-thread local-queue access.
    pub fn check_access<D: Device>(&self, ctx: &D) -> Result<(), Error> {
        self.check_poison(ctx)?;
        if !ctx.thread_local_queue() || self.pending.load(Ordering::Acquire) == 0 {
            return Ok(());
        }
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.check_poison(ctx)?;
        st.check_thread::<D>()
    }
    /// Clears the fence after the runner drained all streams.
    pub fn clear(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.poisoned.store(false, Ordering::Release);
        self.clear_locked(&mut st);
    }
    /// Clears work-lane tickets while keeping overlap tickets and poison.
    pub fn clear_work(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if self.poisoned.load(Ordering::Acquire) {
            return;
        }
        st.work_need = 0;
        if st.all_need == 0 {
            st.who = 0;
        }
        self.pending.store(st.all_need, Ordering::Release);
    }
    fn poison_locked(&self, st: &mut FenceState) {
        *st = FenceState {
            work_need: u64::MAX,
            all_need: u64::MAX,
            who: 0,
        };
        self.poisoned.store(true, Ordering::Release);
        self.pending.store(u64::MAX, Ordering::Release);
    }
    fn clear_locked(&self, st: &mut FenceState) {
        *st = FenceState::default();
        self.pending.store(0, Ordering::Release);
    }
    fn drain_failed<D: Device>(&self, st: &mut FenceState) -> Error {
        self.poison_locked(st);
        D::error("queued device work failed before fence drain".into())
    }
    /// Drains `ctx` when queued work has not finished yet.
    pub fn sync<D: Device>(&self, ctx: &D) -> Result<(), Error> {
        self.check_poison(ctx)?;
        if self.pending.load(Ordering::Acquire) == 0 {
            return Ok(());
        }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.check_poison(ctx)?;
        if st.work_need == 0 && st.all_need == 0 {
            return Ok(());
        }
        st.check_thread::<D>()?;
        if st.all_need != 0 {
            if st.all_need != u64::MAX && ctx.finished_ticket() >= st.all_need {
                st.all_need = 0;
                self.pending.store(st.work_need, Ordering::Release);
            } else {
                ctx.finish()?;
                let all_ok = st.all_need == u64::MAX || ctx.finished_ticket() >= st.all_need;
                let work_ok = st.work_need == 0
                    || st.work_need == u64::MAX
                    || ctx.finished_work_ticket() >= st.work_need;
                if !all_ok || !work_ok {
                    return Err(self.drain_failed::<D>(&mut st));
                }
                self.clear_locked(&mut st);
                return Ok(());
            }
        }
        if st.work_need == 0
            || (st.work_need != u64::MAX && ctx.finished_work_ticket() >= st.work_need)
        {
            self.clear_locked(&mut st);
            return Ok(());
        }
        ctx.finish_work()?;
        if st.work_need != u64::MAX && ctx.finished_work_ticket() < st.work_need {
            return Err(self.drain_failed::<D>(&mut st));
        }
        self.clear_locked(&mut st);
        Ok(())
    }
}
/// A device allocation, freed on drop.
pub struct DeviceBuffer<D: Device> {
    ctx: D,
    ptr: u64,
    size: usize,
    /// The host address, when the memory is pinned.
    host: Option<NonNull<u8>>,
    /// Runner fence synchronized before host-mapped access.
    fence: Option<Arc<QueueFence>>,
    /// Carveout bytes backing this allocation.
    attic: u64,
}
// The host address is plain memory the buffer owns.
unsafe impl<D: Device> Send for DeviceBuffer<D> {}
unsafe impl<D: Device> Sync for DeviceBuffer<D> {}
impl<D: Device> DeviceBuffer<D> {
    fn from_raw(ctx: &D, ptr: u64, size: usize, host: Option<NonNull<u8>>, attic: u64) -> Self {
        Self {
            ctx: ctx.clone(),
            ptr,
            size,
            host,
            fence: None,
            attic,
        }
    }
    /// Allocate one device buffer outside any pool.
    pub fn alloc(ctx: &D, size: usize) -> Result<Self, Error> {
        Ok(Self::from_raw(ctx, ctx.alloc(size)?, size, None, 0))
    }
    /// Allocates one device buffer for kept KV rows.
    pub fn kept(ctx: &D, size: usize) -> Result<Self, Error> {
        let ptr = ctx.alloc_kept(size)?;
        let attic = ctx.attic_bytes(ptr).min(size as u64);
        Ok(Self::from_raw(ctx, ptr, size, None, attic))
    }
    /// Allocates one device buffer for model weights.
    pub fn weight(ctx: &D, size: usize) -> Result<Self, Error> {
        Ok(Self::from_raw(ctx, ctx.alloc_weight(size)?, size, None, 0))
    }
    /// Pinned host memory the device maps.
    pub fn pinned(ctx: &D, size: usize) -> Result<Self, Error> {
        let (host, ptr) = ctx.pin(size)?;
        Ok(Self::from_raw(
            ctx,
            ptr,
            size,
            NonNull::new(host as *mut u8),
            0,
        ))
    }
    /// Carveout bytes backing this buffer.
    pub fn attic_bytes(&self) -> u64 {
        self.attic
    }
    /// Attaches a runner queue fence to this buffer.
    pub fn with_fence(mut self, fence: Arc<QueueFence>) -> Self {
        self.fence = Some(fence);
        self
    }
    fn sync_host(&self) -> Result<(), Error> {
        self.fence.as_ref().map_or(Ok(()), |f| f.sync(&self.ctx))
    }
    fn check_access(&self) -> Result<(), Error> {
        self.fence
            .as_ref()
            .map_or(Ok(()), |f| f.check_access(&self.ctx))
    }
    fn check_sync(&self) -> Result<(), Error> {
        if self.ctx.thread_local_queue() {
            self.sync_host()
        } else {
            self.check_access()
        }
    }
    fn host(&self) -> Option<NonNull<u8>> {
        if D::BACKEND == Backend::Metal && self.ctx.capturing() {
            return None;
        }
        self.check_access().ok()?;
        let ptr = match self.host {
            Some(host) => host,
            None => self.ctx.mapped(self.ptr, self.size)?,
        };
        self.sync_host().ok()?;
        Some(ptr)
    }
    pub fn size(&self) -> usize {
        self.size
    }
    /// Raw device address, for binding as a kernel argument.
    pub fn device_ptr(&self) -> u64 {
        self.ptr
    }
    fn assert_fits(&self, len: usize) {
        assert!(
            len <= self.size,
            "device buffer copy of {len} bytes exceeds allocation of {}",
            self.size
        );
    }
    fn checked_end(&self, at: usize, len: usize) -> usize {
        let end = at
            .checked_add(len)
            .expect("device buffer copy offset overflow");
        self.assert_fits(end);
        end
    }
    /// Host to device. Synchronous.
    pub fn write_bytes(&self, bytes: &[u8]) -> Result<(), Error> {
        self.assert_fits(bytes.len());
        self.check_sync()?;
        self.ctx.upload(self.ptr, bytes)
    }
    /// Device to host. Synchronous.
    pub fn read_bytes(&self, bytes: &mut [u8]) -> Result<(), Error> {
        self.assert_fits(bytes.len());
        self.check_sync()?;
        self.ctx.download(self.ptr, bytes)
    }
    fn host_direct(&self) -> Result<Option<NonNull<u8>>, Error> {
        let Some(host) = self
            .host
            .filter(|_| D::BACKEND != Backend::Metal || !self.ctx.capturing())
        else {
            return Ok(None);
        };
        self.sync_host()?;
        Ok(Some(host))
    }
    fn checked_dev_ptr(&self, at: usize) -> Result<u64, Error> {
        self.check_sync()?;
        Ok(self
            .ptr
            .checked_add(at as u64)
            .expect("device buffer address overflow"))
    }
    /// Zero the whole allocation.
    pub fn zero(&self) -> Result<(), Error> {
        self.check_sync()?;
        self.ctx.zero(self.ptr, self.size)
    }
}

#[cfg(any(
    feature = "cuda",
    feature = "rocm",
    feature = "intel",
    feature = "ax8860"
))]
impl<D: Device> DeviceBuffer<D> {
    pub fn write_f32(&self, data: &[f32]) -> Result<(), Error> {
        // The byte view is exact: f32 is plain data.
        let bytes =
            unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), data.len() * 4) };
        self.write_bytes(bytes)
    }
    pub fn read_f32(&self, out: &mut [f32]) -> Result<(), Error> {
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), out.len() * 4) };
        self.read_bytes(bytes)
    }
}
/// Host access, direct when the memory is mapped.
impl<D: Device> DeviceBuffer<D> {
    pub fn mapped(&self) -> Option<&[u8]> {
        let at = self.host()?;
        // The mapping lives as long as the allocation.
        Some(unsafe { std::slice::from_raw_parts(at.as_ptr(), self.size) })
    }
    pub fn mapped_mut(&mut self) -> Option<&mut [u8]> {
        let at = self.host()?;
        Some(unsafe { std::slice::from_raw_parts_mut(at.as_ptr(), self.size) })
    }
    pub fn queue_safe(&self) -> bool {
        self.host.is_none() || self.fence.is_some()
    }
    pub fn upload(&mut self, at: usize, bytes: &[u8]) -> Result<(), Error> {
        let end = self.checked_end(at, bytes.len());
        if let Some(host) = self.host_direct()? {
            // SAFETY: `host` covers `self.size` bytes, checked by `assert_fits`.
            let dst = unsafe { std::slice::from_raw_parts_mut(host.as_ptr(), self.size) };
            dst[at..end].copy_from_slice(bytes);
            return Ok(());
        }
        self.ctx.upload(self.checked_dev_ptr(at)?, bytes)
    }
    pub fn download(&self, at: usize, out: &mut [u8]) -> Result<(), Error> {
        let end = self.checked_end(at, out.len());
        if let Some(host) = self.host_direct()? {
            // SAFETY: `host` covers `self.size` bytes, checked by `assert_fits`.
            let src = unsafe { std::slice::from_raw_parts(host.as_ptr(), self.size) };
            out.copy_from_slice(&src[at..end]);
            return Ok(());
        }
        self.ctx.download(self.checked_dev_ptr(at)?, out)
    }
    pub fn copy_from(
        &mut self,
        dst_at: usize,
        src: &Self,
        src_at: usize,
        len: usize,
    ) -> Result<(), Error> {
        let _ = (self.checked_end(dst_at, len), src.checked_end(src_at, len));
        if len == 0 {
            return Ok(());
        }
        let dst = self.ptr.checked_add(dst_at as u64).expect("dst overflow");
        let src_ptr = src.ptr.checked_add(src_at as u64).expect("src overflow");
        self.check_sync()?;
        src.check_sync()?;
        self.ctx.finish()?;
        self.ctx.copy_d2d(dst, src_ptr, len)?;
        self.ctx.finish().map(drop)
    }
}

impl<D: Device> Drop for DeviceBuffer<D> {
    fn drop(&mut self) {
        match self.host {
            Some(host) => self.ctx.unpin(host.as_ptr() as u64),
            None => self.ctx.free(self.ptr),
        }
    }
}
/// Reusable device buffers. `allocate` zeroes each one it returns.
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub use crate::cache::BufferPool;
/// A backend module's buffer types and cached entry points.
#[cfg(any(feature = "cuda", feature = "rocm"))]
macro_rules! backend_api {
    ($ctx:ty) => {
        pub type BufferPool = $crate::device::BufferPool<$ctx>;
    };
}
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) use backend_api;
