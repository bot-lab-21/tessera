//! A Metal device on the shared device traits.

use super::lock;
use crate::backend::Backend;
use crate::cache::{self, DiskCache};
use crate::device::{Caches, CaptureOpts, Device, Graphs, Launches};
use crate::launch::{KernelArgs, Launch};
use crate::metal::expand::expand;
use crate::metal::graph::{Buf, Graph, Grid, KeptRef, Op, Recording, encode_eager, mtl_size};
use crate::metal::pipeline_cache::{self as disk, Pipelines};
use crate::pending::{Pending, PendingCmd, PendingEnc, PendingOps};
use crate::platform::{Asked, Platform};
use crate::{Error, Limits};
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::{NSObjectProtocol, ProtocolObject};
use objc2::{msg_send, sel};
use objc2_foundation::{NSError, NSRange, NSString};
use objc2_metal::{
    MTLBarrierScope, MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandEncoder,
    MTLCommandQueue, MTLComputeCommandEncoder, MTLComputePipelineState,
    MTLCreateSystemDefaultDevice, MTLDevice, MTLDispatchType, MTLLibrary, MTLResidencySet,
    MTLResidencySetDescriptor, MTLResourceOptions, MTLResourceUsage,
};
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::collections::hash_map::DefaultHasher;
use std::ffi::{c_int, c_void};
use std::hash::{Hash, Hasher};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

unsafe extern "C" {
    fn getpagesize() -> c_int;
}
fn page_size() -> usize {
    usize::try_from(unsafe { getpagesize() }).expect("positive page size")
}
/// Marks `bufs` resident for indirect GPU-address reads and writes.
fn use_buffers(enc: &ProtocolObject<dyn MTLComputeCommandEncoder>, bufs: &[Buf]) {
    let usage = MTLResourceUsage::Read | MTLResourceUsage::Write;
    for buf in bufs {
        enc.useResource_usage(ProtocolObject::from_ref(&**buf), usage);
    }
}
/// Monotonic context identifier that never recycles across drops.
static NEXT_CONTEXT_ID: AtomicU64 = AtomicU64::new(1);
/// Queue command buffer capacity for chunked graph replays.
const MAX_COMMAND_BUFFERS: usize = 256;
/// Dispatches before the first barrier flush wakes the GPU.
const FIRST_CHUNK: usize = 64;
/// Dispatches per subsequent barrier-aligned chunk during graph replay.
const NEXT_CHUNK: usize = 512;
/// Shorter than the one-second residency timeout of macOS.
const RENEWAL: Duration = Duration::from_millis(500);

/// Wired buffer set, or nothing before macOS 15.
#[derive(Default)]
struct Wired(Option<Retained<ProtocolObject<dyn MTLResidencySet>>>);

impl Wired {
    fn new(device: &ProtocolObject<dyn MTLDevice>) -> Self {
        let ok = device.respondsToSelector(sel!(newResidencySetWithDescriptor:error:));
        let set = ok.then(|| {
            device
                .newResidencySetWithDescriptor_error(&MTLResidencySetDescriptor::new())
                .ok()
        });
        Self(set.flatten())
    }
    fn is_some(&self) -> bool {
        self.0.is_some()
    }
    fn add(&self, buffer: &Buf) {
        if let Some(set) = &self.0 {
            set.addAllocation(ProtocolObject::from_ref(&**buffer));
            set.commit();
            set.requestResidency();
        }
    }
    fn remove(&self, buffer: &Buf) {
        if let Some(set) = &self.0
            && set.containsAllocation(ProtocolObject::from_ref(&**buffer))
        {
            set.removeAllocation(ProtocolObject::from_ref(&**buffer));
            set.commit();
        }
    }
    fn renew(&self) {
        if let Some(set) = &self.0 {
            set.requestResidency();
        }
    }
    #[cfg(test)]
    fn count(&self) -> Option<usize> {
        self.0.as_ref().map(|set| set.allocationCount())
    }
}
/// Calls `renew` on a background thread until `ctx` drops.
fn keep_wired<T: Send + Sync + 'static>(ctx: &Arc<T>, renew: fn(&T)) -> Result<(), Error> {
    let ctx = Arc::downgrade(ctx);
    std::thread::Builder::new()
        .name("metal-residency".into())
        .spawn(move || {
            while let Some(ctx) = ctx.upgrade() {
                renew(&ctx);
                drop(ctx);
                std::thread::sleep(RENEWAL);
            }
        })
        .map(|_| ())
        .map_err(|e| Error::Metal(format!("residency thread: {e}")))
}
/// Buffers by GPU virtual address, plus host-keyed entries.
#[derive(Default)]
pub(super) struct Allocs {
    entries: Vec<(u64, u64, Buf)>,
    by_host: BTreeMap<u64, u64>,
    host_gen: u64,
    wired: Wired,
}
impl Allocs {
    fn new(device: &ProtocolObject<dyn MTLDevice>) -> Self {
        Self {
            wired: Wired::new(device),
            ..Self::default()
        }
    }
    fn add(&mut self, buffer: Buf) -> Result<u64, Error> {
        let base = buffer.gpuAddress();
        if base == 0 {
            return Err(Error::Gpu("buffer has no GPU address"));
        }
        let entry = (base, base + buffer.length() as u64, buffer);
        let idx = self.entries.partition_point(|e| e.0 < base);
        if self.entries.get(idx).is_some_and(|e| e.0 == base) {
            self.entries[idx] = entry;
        } else {
            self.entries.insert(idx, entry);
        }
        Ok(base)
    }
    fn add_host(&mut self, buffer: Buf, host: u64) -> Result<u64, Error> {
        let base = self.add(buffer)?;
        if let Some(old) = self.by_host.insert(host, base)
            && old != base
        {
            self.remove(old);
        }
        self.host_gen = self.host_gen.wrapping_add(1);
        Ok(base)
    }
    fn remove_host(&mut self, host: u64) {
        if let Some(base) = self.by_host.remove(&host) {
            self.remove(base);
        }
    }
    fn is_host(&self, gpu_addr: u64) -> bool {
        self.by_host.values().any(|&b| b == gpu_addr)
    }
    fn host_buffers(&self) -> Vec<Buf> {
        self.by_host
            .values()
            .filter_map(|base| self.entries.binary_search_by_key(base, |e| e.0).ok())
            .map(|idx| self.entries[idx].2.clone())
            .collect()
    }
    fn use_host(&self, enc: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        let usage = MTLResourceUsage::Read | MTLResourceUsage::Write;
        for base in self.by_host.values() {
            if let Ok(idx) = self.entries.binary_search_by_key(base, |e| e.0) {
                enc.useResource_usage(ProtocolObject::from_ref(&*self.entries[idx].2), usage);
            }
        }
    }
    fn remove(&mut self, ptr: u64) {
        let Ok(idx) = self.entries.binary_search_by_key(&ptr, |e| e.0) else {
            return;
        };
        let (_, _, buffer) = self.entries.remove(idx);
        let before = self.by_host.len();
        self.by_host.retain(|_, &mut base| base != ptr);
        if self.by_host.len() != before {
            self.host_gen = self.host_gen.wrapping_add(1);
        }
        self.wired.remove(&buffer);
    }
    /// The buffer holding `ptr`, and its byte offset.
    #[inline]
    pub(super) fn find(&self, ptr: u64) -> Result<(&Buf, usize), Error> {
        let idx = self.entries.partition_point(|e| e.0 <= ptr);
        if idx > 0 && ptr < self.entries[idx - 1].1 {
            let (base, _, ref buffer) = self.entries[idx - 1];
            return Ok((buffer, (ptr - base) as usize));
        }
        Err(Error::Metal(format!("no buffer at {ptr:#x}")))
    }
    fn find_span(&self, ptr: u64, len: usize) -> Result<(&Buf, usize), Error> {
        let (buf, at) = self.find(ptr)?;
        if at.checked_add(len).is_none_or(|end| end > buf.length()) {
            return Err(Error::Metal(format!("{len} bytes past the buffer")));
        }
        Ok((buf, at))
    }
    /// Validates and locates 12-byte indirect dispatch args at `ptr`.
    pub(super) fn find_indirect(&self, ptr: u64) -> Result<(&Buf, usize), Error> {
        if ptr == 0 {
            return Err(Error::Metal("null indirect dispatch buffer".into()));
        }
        let (buf, off) = self.find(ptr)?;
        if !off.is_multiple_of(4) || off.checked_add(12).is_none_or(|end| end > buf.length()) {
            return Err(Error::Metal(format!("bad indirect dispatch at +{off}")));
        }
        Ok((buf, off))
    }
}

type CmdBuf = Retained<ProtocolObject<dyn MTLCommandBuffer>>;
type CompEnc = Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>;
type MetalPending = Pending<CmdBuf, CompEnc, KeptRef>;

impl PendingCmd for CmdBuf {
    fn commit_open(&self) {
        autoreleasepool(|_| self.commit());
    }
    fn wait_done(&self) {
        autoreleasepool(|_| self.waitUntilCompleted());
    }
}
impl PendingEnc for CompEnc {
    fn end_open(&self) {
        autoreleasepool(|_| self.endEncoding());
    }
}
struct MetalOps<'a> {
    queue: &'a ProtocolObject<dyn MTLCommandQueue>,
}
impl PendingOps for MetalOps<'_> {
    type Cmd = CmdBuf;
    type Enc = CompEnc;
    fn new_cmd(&mut self, unretained: bool) -> Result<CmdBuf, Error> {
        autoreleasepool(|_| {
            match unretained {
                true => self.queue.commandBufferWithUnretainedReferences(),
                false => self.queue.commandBuffer(),
            }
            .ok_or(Error::Gpu("command buffer"))
        })
    }
    fn open_enc(&mut self, cmd: &CmdBuf, concurrent: bool) -> Result<CompEnc, Error> {
        let kind = match concurrent {
            true => MTLDispatchType::Concurrent,
            false => MTLDispatchType::Serial,
        };
        RESIDENT.with(|r| r.set((0, 0)));
        autoreleasepool(|_| {
            cmd.computeCommandEncoderWithDispatchType(kind)
                .ok_or(Error::Gpu("encoder"))
        })
    }
    fn end_enc(&mut self, enc: CompEnc) {
        enc.end_open();
    }
    fn commit(&mut self, cmd: &CmdBuf) {
        autoreleasepool(|_| cmd.commit());
    }
    fn wait(&mut self, cmd: &CmdBuf) -> Result<(f64, f64), Error> {
        autoreleasepool(|_| {
            cmd.waitUntilCompleted();
            super::check_cmd(cmd)?;
            // The GPU's own clock leaves out the scheduling wait.
            let raw = &**cmd;
            Ok(unsafe { (msg_send![raw, GPUStartTime], msg_send![raw, GPUEndTime]) })
        })
    }
}
thread_local! {
    /// This thread's open command buffer. Encoders are not shared.
    static PENDING: RefCell<Option<MetalPending>> = const { RefCell::new(None) };
    /// Whether this thread encodes launches concurrently with explicit barriers.
    static CONCURRENT: Cell<bool> = const { Cell::new(false) };
    /// Active Metal graph recording on this thread, if any.
    static CAPTURING: RefCell<Option<Recording>> = const { RefCell::new(None) };
    /// `(encoder_ptr, host_gen)` last marked resident on this thread.
    static RESIDENT: Cell<(usize, u64)> = const { Cell::new((0, 0)) };
}
struct CaptureGuard;
impl Drop for CaptureGuard {
    fn drop(&mut self) {
        CAPTURING.with(|c| {
            c.borrow_mut().take();
        });
    }
}
struct Inner {
    id: u64,
    drain_failures: Arc<AtomicU64>,
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    arch: String,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pipelines: Arc<Pipelines>,
    allocs: Mutex<Allocs>,
    msl_bfloat: OnceLock<bool>,
    tensor_ops: OnceLock<bool>,
}
impl Drop for Inner {
    fn drop(&mut self) {
        super::forget_drain_failures(self.id);
    }
}
// SAFETY: Metal objects are thread-safe, and the buffers are locked.
unsafe impl Send for Inner {}
unsafe impl Sync for Inner {}
/// A Metal device, command queue and compiled pipelines.
#[derive(Clone)]
pub struct Context(Arc<Inner>);
/// A compiled kernel, bound to a device.
#[derive(Clone)]
pub struct ComputePipeline {
    pub pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}
fn finish_pending(pending: MetalPending, ops: &mut MetalOps<'_>) -> Result<f64, Error> {
    let (owner, target) = (pending.owner, super::target_ticket(pending.owner));
    match pending.finish(ops) {
        Ok(secs) => {
            super::finish_ticket(owner, target);
            Ok(secs)
        }
        Err(e) => {
            super::fail_ticket(owner, target);
            super::note_drain_failure(owner);
            Err(e)
        }
    }
}
fn compile_error(err: Retained<NSError>) -> Error {
    Error::Compile(err.localizedDescription().to_string())
}
pub(super) fn alloc_error(requested: usize, max_buffer: usize) -> Error {
    Error::Metal(format!(
        "buffer allocation failed: requested {requested} bytes, maxBufferLength {max_buffer} bytes"
    ))
}

impl Context {
    /// Opens the default device.
    pub fn new() -> Result<Self, Error> {
        let device = MTLCreateSystemDefaultDevice().ok_or(Error::Gpu("no Metal device"))?;
        let queue = device
            .newCommandQueueWithMaxCommandBufferCount(MAX_COMMAND_BUFFERS)
            .or_else(|| device.newCommandQueue())
            .ok_or(Error::Gpu("failed to create Metal command queue"))?;
        let (id, drain_failures, allocs) = (
            NEXT_CONTEXT_ID.fetch_add(1, Ordering::Relaxed),
            Arc::new(AtomicU64::new(0)),
            Allocs::new(&device),
        );
        super::register_drain_failures(id, Arc::downgrade(&drain_failures));
        let renews = allocs.wired.is_some();
        let inner = Arc::new(Inner {
            id,
            drain_failures,
            arch: super::gpu_arch(&device),
            device,
            queue,
            pipelines: Pipelines::shared(),
            allocs: Mutex::new(allocs),
            msl_bfloat: OnceLock::new(),
            tensor_ops: OnceLock::new(),
        });
        if renews {
            keep_wired(&inner, |ctx| lock(&ctx.allocs).wired.renew())?;
        }
        Ok(Self(inner))
    }
    fn supports(&self, source: &str) -> bool {
        self.compile_library(source)
            .is_ok_and(|lib| disk::builds(&self.0.device, &lib))
    }
    fn supports_msl_bfloat(&self) -> bool {
        *self
            .0
            .msl_bfloat
            .get_or_init(|| self.supports(disk::BFLOAT_PROBE))
    }
    fn supports_tensor_ops(&self) -> bool {
        *self
            .0
            .tensor_ops
            .get_or_init(|| disk::tensor_probe(&self.0.arch).is_some_and(|p| self.supports(p)))
    }
    /// Apple GPUs run 32 lanes together. The rest is asked.
    pub fn limits(&self) -> Limits {
        let d = &self.0.device;
        let max_buf = d.maxBufferLength() as u64;
        Limits {
            lanes: 32,
            group_bytes: d.maxThreadgroupMemoryLength(),
            dynamic_group_bytes: 0,
            group_threads: d.maxThreadsPerThreadgroup().width,
            compiler: true,
            pdl: false,
            msl_bfloat: self.supports_msl_bfloat(),
            tensor_ops: self.supports_tensor_ops(),
            max_buffer_bytes: (max_buf > 0).then_some(max_buf),
        }
    }
    /// Compile a source string (quoted includes expanded) to a library.
    pub fn compile_library(
        &self,
        source: &str,
    ) -> Result<Retained<ProtocolObject<dyn MTLLibrary>>, Error> {
        self.expanded_library(expand(source, &[]))
    }
    fn expanded_library(
        &self,
        expanded: String,
    ) -> Result<Retained<ProtocolObject<dyn MTLLibrary>>, Error> {
        if let Some(lib) = self.0.pipelines.get_library(&expanded) {
            return Ok(lib);
        }
        let opts = disk::options(&expanded);
        let src = NSString::from_str(&expanded);
        let lib = self
            .0
            .device
            .newLibraryWithSource_options_error(&src, opts.as_deref())
            .map_err(compile_error)?;
        self.0.pipelines.insert_library(expanded, lib.clone());
        Ok(lib)
    }
    /// Compile one kernel, cached by entry and text.
    pub fn compile_kernel(&self, source: &str, entry: &str) -> Result<ComputePipeline, Error> {
        self.compile_cached(&cache::current(), source, entry)
    }
    pub(super) fn compile_cached(
        &self,
        disk: &DiskCache,
        source: &str,
        entry: &str,
    ) -> Result<ComputePipeline, Error> {
        let mut h = DefaultHasher::new();
        source.hash(&mut h);
        let label = format!("{entry}#{:016x}", h.finish());
        if let Some(pipeline) = self.0.pipelines.get(&label) {
            return Ok(ComputePipeline { pipeline });
        }
        let expanded = expand(source, &[]);
        let path = disk.path(disk::key(&self.0.arch, &expanded, entry), "metallib");
        if let Some(at) = &path
            && let Some(lib) = disk::load(&self.0.device, at)
            && let Ok(pipe) = self.pipeline(&lib, entry, &label)
        {
            return Ok(pipe);
        }
        let lib = self.expanded_library(expanded)?;
        let pipe = self.pipeline(&lib, entry, &label)?;
        if let Some(at) = &path {
            disk::store(&self.0.device, &lib, entry, at);
        }
        Ok(pipe)
    }
    /// `entry` in `library`, cached under `label`.
    pub(super) fn pipeline(
        &self,
        library: &ProtocolObject<dyn MTLLibrary>,
        entry: &str,
        label: &str,
    ) -> Result<ComputePipeline, Error> {
        let func = library
            .newFunctionWithName(&NSString::from_str(entry))
            .ok_or(Error::Gpu("Metal kernel entry not found"))?;
        let pipeline = self
            .0
            .pipelines
            .compile_compute(&self.0.device, &func, label)?;
        Ok(ComputePipeline { pipeline })
    }
    /// Bytes `at` in the buffer holding `ptr`, `len` long.
    fn span(&self, ptr: u64, len: usize) -> Result<NonNull<u8>, Error> {
        let allocs = lock(&self.0.allocs);
        let (buffer, at) = allocs.find_span(ptr, len)?;
        Ok(unsafe { buffer.contents().cast::<u8>().add(at) })
    }
    /// Encodes a copy or zero blit on open buffer.
    fn blit_pending(&self, dst: u64, src: Option<u64>, size: usize) -> Result<bool, Error> {
        PENDING.with(|cell| {
            let mut slot = cell.borrow_mut();
            let Some(p) = slot
                .as_mut()
                .filter(|p| p.owner == self.id() && p.cmd.is_some())
            else {
                return Ok(false);
            };
            let allocs = lock(&self.0.allocs);
            let (db, doff) = allocs.find_span(dst, size)?;
            let sr = if let Some(addr) = src {
                let (sb, soff) = allocs.find_span(addr, size)?;
                let same = std::ptr::eq(Retained::as_ptr(sb), Retained::as_ptr(db));
                if same && soff < doff + size && doff < soff + size {
                    return Ok(false);
                }
                Some((sb, soff, same))
            } else if allocs.is_host(db.gpuAddress()) {
                // Direct host writes do not wait for this queue.
                return Ok(false);
            } else {
                None
            };
            if let Some(enc) = p.enc.take() {
                enc.end_open();
            }
            if p.unretained {
                p.keep.push(KeptRef::Buf(db.clone()));
                if let Some((sb, _, false)) = sr {
                    p.keep.push(KeptRef::Buf(sb.clone()));
                }
            }
            autoreleasepool(|_| -> Result<(), Error> {
                let cmd = p.cmd.as_ref().ok_or(Error::Gpu("command buffer"))?;
                let blit = cmd.blitCommandEncoder().ok_or(Error::Gpu("blit encoder"))?;
                match sr {
                    Some((sb, soff, _)) => unsafe {
                        blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                            sb, soff, db, doff, size,
                        );
                    },
                    None => blit.fillBuffer_range_value(db, NSRange::new(doff, size), 0),
                }
                blit.endEncoding();
                Ok(())
            })?;
            p.dispatches += 1;
            p.dirty = false;
            Ok(true)
        })
    }
    /// Allocates a wired Metal buffer with `options` without zeroing.
    fn make_raw_buffer(&self, size: usize, options: MTLResourceOptions) -> Result<Buf, Error> {
        let (req, dev) = (size.max(4), &self.0.device);
        let buffer = dev
            .newBufferWithLength_options(req, options)
            .ok_or_else(|| alloc_error(req, dev.maxBufferLength()))?;
        lock(&self.0.allocs).wired.add(&buffer);
        Ok(buffer)
    }
    /// Allocates a wired and zeroed shared Metal buffer.
    fn make_buffer(&self, size: usize) -> Result<Buf, Error> {
        let buffer = self.make_raw_buffer(size, MTLResourceOptions::StorageModeShared)?;
        unsafe {
            std::ptr::write_bytes(buffer.contents().as_ptr().cast::<u8>(), 0, buffer.length())
        };
        Ok(buffer)
    }
    pub(super) fn id(&self) -> u64 {
        self.0.id
    }
    #[cfg(test)]
    pub(super) fn wired_count(&self) -> Option<usize> {
        lock(&self.0.allocs).wired.count()
    }
    fn ops(&self) -> MetalOps<'_> {
        MetalOps {
            queue: &self.0.queue,
        }
    }
    fn reject_capture(&self, what: &str) -> Result<(), Error> {
        match self.capturing() {
            true => Err(Error::Metal(format!(
                "cannot {what} during Metal graph capture"
            ))),
            false => Ok(()),
        }
    }
    fn drain_other(
        &self,
        pending: &mut Option<MetalPending>,
        ops: &mut MetalOps<'_>,
    ) -> Result<(), Error> {
        if let Some(other) = pending.take_if(|p| p.owner != self.id()) {
            finish_pending(other, ops)?;
        }
        Ok(())
    }
    fn with_recording(&self, f: impl FnOnce(&mut Recording)) -> bool {
        CAPTURING.with(|slot| {
            let mut slot = slot.borrow_mut();
            let Some(rec) = slot.as_mut().filter(|r| r.owner() == self.id()) else {
                return false;
            };
            f(rec);
            true
        })
    }
    /// This thread's open encoder, or a new command buffer's.
    fn encoder(&self, pending: &mut Option<MetalPending>) -> Result<CompEnc, Error> {
        let mut ops = self.ops();
        self.drain_other(pending, &mut ops)?;
        Pending::acquire(pending, self.id(), CONCURRENT.with(Cell::get), &mut ops)
    }
    fn fence_concurrent(&self) {
        PENDING.with(|p| {
            if let Some(pending) = p.borrow_mut().as_mut()
                && pending.owner == self.id()
            {
                pending.fence(|enc| enc.memoryBarrierWithScope(MTLBarrierScope::Buffers));
            }
        });
    }
    fn replay_graph(&self, graph: &Graph, chunks: (usize, usize)) -> Result<(), Error> {
        let (first_chunk, next_chunk) = (chunks.0.clamp(8, 256), chunks.1.clamp(32, 2048));
        let data = &graph.0;
        if data.owner != self.id() {
            return Err(Error::Metal(
                "graph belongs to another Metal context".into(),
            ));
        }
        self.reject_capture("replay a graph")?;
        let mut ops = self.ops();
        autoreleasepool(|_| {
            PENDING.with(|slot| {
                let mut pending = slot.borrow_mut();
                self.drain_other(&mut pending, &mut ops)?;
                let (mut want, mut attached) = (data.initial_concurrent, false);
                let (mut last_pipe, mut resident_enc) = (0usize, 0usize);
                let mut chunk_limit = match &*pending {
                    Some(p) if !p.flushed.is_empty() || p.dispatches >= first_chunk => next_chunk,
                    _ => first_chunk,
                };
                for (idx, op) in data.ops.iter().enumerate() {
                    match op {
                        Op::Concurrent(on) => want = *on,
                        Op::Barrier => {
                            if let Some(p) = &mut *pending
                                && want
                                && p.dispatches > 0
                            {
                                if p.dispatches >= chunk_limit
                                    && data.last_dispatch.is_some_and(|last| idx < last)
                                    && p.flushed.len() + 2 < MAX_COMMAND_BUFFERS
                                {
                                    p.rotate(want, true, &mut ops)?;
                                    (last_pipe, resident_enc, chunk_limit) = (0, 0, next_chunk);
                                } else {
                                    p.fence(|enc| {
                                        enc.memoryBarrierWithScope(MTLBarrierScope::Buffers)
                                    });
                                }
                            }
                        }
                        Op::Dispatch { .. } => {
                            let p = match &mut *pending {
                                Some(p) => p,
                                None => {
                                    pending.insert(Pending::open(self.id(), want, true, &mut ops)?)
                                }
                            };
                            if !attached {
                                p.keep.push(KeptRef::Graph(Arc::clone(data)));
                                attached = true;
                            }
                            if p.dispatches >= chunk_limit * 2
                                && p.flushed.len() + 2 < MAX_COMMAND_BUFFERS
                            {
                                p.rotate(want, true, &mut ops)?;
                                (last_pipe, resident_enc, chunk_limit) = (0, 0, next_chunk);
                            } else if p.cmd.is_none() || p.concurrent != want || p.enc.is_none() {
                                let _ = p.ensure_mode(want, true, &mut ops)?;
                                (last_pipe, resident_enc) = (0, 0);
                            }
                            let enc = p.enc.as_ref().expect("opened encoder");
                            let enc_ptr = Retained::as_ptr(enc) as usize;
                            if !data.host_bufs.is_empty() && resident_enc != enc_ptr {
                                use_buffers(enc, &data.host_bufs);
                                resident_enc = enc_ptr;
                            }
                            data.encode_dispatch(enc, &mut last_pipe, op);
                            p.mark_dispatch();
                        }
                    }
                }
                Ok(())
            })
        })
    }
    fn encode_launch(
        &self,
        kernel: &ComputePipeline,
        grid: Result<(u32, u32, u32), u64>,
        block: (u32, u32, u32),
        shared_bytes: u32,
        args: &mut KernelArgs,
    ) -> Result<(), Error> {
        let recorded = CAPTURING.with(|slot| {
            let mut slot = slot.borrow_mut();
            let rec = slot.as_mut().filter(|r| r.owner() == self.id())?;
            let allocs = lock(&self.0.allocs);
            let grid = match grid {
                Ok(g) => Grid::Direct(mtl_size(g)),
                Err(ptr) => match allocs.find_indirect(ptr) {
                    Ok((buf, off)) => Grid::Indirect(buf.clone(), off),
                    Err(e) => return Some(Err(e)),
                },
            };
            let resolve = |ptr| match ptr {
                0 => Ok((None, 0)),
                _ => allocs.find(ptr).map(|(b, off)| (Some(b.clone()), off)),
            };
            Some(rec.dispatch(
                kernel.pipeline.clone(),
                grid,
                mtl_size(block),
                shared_bytes,
                args,
                resolve,
            ))
        });
        if let Some(res) = recorded {
            return res;
        }
        let enc = PENDING.with(|p| self.encoder(&mut p.borrow_mut()))?;
        enc.setComputePipelineState(&kernel.pipeline);
        let allocs = lock(&self.0.allocs);
        let enc_ptr = Retained::as_ptr(&enc) as usize;
        if allocs.host_gen != 0 && RESIDENT.with(Cell::get) != (enc_ptr, allocs.host_gen) {
            allocs.use_host(&enc);
            RESIDENT.with(|r| r.set((enc_ptr, allocs.host_gen)));
        }
        encode_eager(&enc, &allocs, grid, block, shared_bytes, args)?;
        PENDING.with(|p| {
            if let Some(p) = p.borrow_mut().as_mut().filter(|p| p.owner == self.id()) {
                p.mark_dispatch();
            }
        });
        Ok(())
    }
}

impl Launch for Context {
    type Kernel = ComputePipeline;
    fn launch(
        &self,
        kernel: &ComputePipeline,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared: u32,
        args: &mut KernelArgs,
    ) -> Result<(), Error> {
        self.encode_launch(kernel, Ok(grid), block, shared, args)
    }
    fn launch_indirect(
        &self,
        kernel: &ComputePipeline,
        indirect_ptr: u64,
        block: (u32, u32, u32),
        shared: u32,
        args: &mut KernelArgs,
    ) -> Result<(), Error> {
        self.encode_launch(kernel, Err(indirect_ptr), block, shared, args)
    }
}

impl Device for Context {
    type Kernel = ComputePipeline;
    type Graph = Graph;
    const BACKEND: Backend = Backend::Metal;
    fn open() -> Result<Self, Error> {
        Self::new()
    }
    fn error(msg: String) -> Error {
        Error::Metal(msg)
    }
    fn caches() -> &'static Caches<Self> {
        static CACHES: Caches<Context> = Caches::new();
        &CACHES
    }
    fn name(&self) -> String {
        self.0.device.name().to_string()
    }
    fn platform(&self) -> Platform {
        let (device, arch, name) = (&self.0.device, self.0.arch.clone(), self.name());
        let (units, bandwidth) = super::apple_specs(&arch, &name);
        Platform::new(Asked {
            backend: crate::backend::Backend::Metal.name(),
            arch,
            name,
            driver: disk::os_version(),
            limits: self.limits(),
            units,
            bandwidth,
            integrated: device.hasUnifiedMemory(),
            memory: device.recommendedMaxWorkingSetSize(),
        })
    }
    /// Shared storage, zeroed, at least four bytes long.
    fn alloc(&self, size: usize) -> Result<u64, Error> {
        let buffer = self.make_buffer(size)?;
        lock(&self.0.allocs).add(buffer)
    }
    /// Shared weight storage without redundant zero-fill.
    fn alloc_weight(&self, size: usize) -> Result<u64, Error> {
        let buf = self.make_raw_buffer(size, MTLResourceOptions::StorageModeShared)?;
        let host = buf.contents().as_ptr() as u64;
        lock(&self.0.allocs).add_host(buf, host)
    }
    fn free(&self, ptr: u64) {
        lock(&self.0.allocs).remove(ptr);
    }
    fn pin(&self, size: usize) -> Result<(u64, u64), Error> {
        let buffer = self.make_buffer(size)?;
        let host = buffer.contents().as_ptr() as u64;
        Ok((host, lock(&self.0.allocs).add_host(buffer, host)?))
    }
    fn unpin(&self, host: u64) {
        lock(&self.0.allocs).remove_host(host);
    }
    fn unified(&self) -> bool {
        self.0.device.hasUnifiedMemory()
    }
    /// Maps existing host memory through covering OS pages.
    fn register(&self, host: *mut u8, size: usize) -> Result<u64, Error> {
        if host.is_null() || size == 0 {
            return Err(Error::Metal("cannot register empty host memory".into()));
        }
        let (page, raw) = (page_size(), host as usize);
        let start = raw & !(page - 1);
        let end = raw
            .checked_add(size)
            .ok_or_else(|| Error::Metal("host range overflows address space".into()))?
            .next_multiple_of(page);
        let ptr = NonNull::new(start as *mut c_void)
            .ok_or_else(|| Error::Metal("null host page".into()))?;
        let buffer = unsafe {
            let opt = MTLResourceOptions::StorageModeShared;
            self.0
                .device
                .newBufferWithBytesNoCopy_length_options_deallocator(ptr, end - start, opt, None)
        }
        .ok_or(Error::Gpu("host memory registration"))?;
        Ok(lock(&self.0.allocs).add_host(buffer, raw as u64)? + (raw - start) as u64)
    }
    fn unregister(&self, host: *mut u8) {
        lock(&self.0.allocs).remove_host(host as u64);
    }
    fn free_memory(&self) -> Option<u64> {
        let d = &self.0.device;
        Some(
            d.recommendedMaxWorkingSetSize()
                .saturating_sub(d.currentAllocatedSize() as u64),
        )
    }
    /// Host to device.
    fn upload(&self, ptr: u64, bytes: &[u8]) -> Result<(), Error> {
        self.reject_capture("upload")?;
        self.finish()?;
        let at = self.span(ptr, bytes.len())?;
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), at.as_ptr(), bytes.len()) };
        Ok(())
    }
    fn download(&self, ptr: u64, bytes: &mut [u8]) -> Result<(), Error> {
        self.reject_capture("download")?;
        self.finish()?;
        let at = self.span(ptr, bytes.len())?;
        unsafe { std::ptr::copy_nonoverlapping(at.as_ptr(), bytes.as_mut_ptr(), bytes.len()) };
        Ok(())
    }
    fn copy_d2d(&self, dst: u64, src: u64, size: usize) -> Result<(), Error> {
        self.reject_capture("copy_d2d")?;
        if size == 0 || dst == src || self.blit_pending(dst, Some(src), size)? {
            return Ok(());
        }
        self.finish()?;
        let (from, to) = (self.span(src, size)?, self.span(dst, size)?);
        unsafe { std::ptr::copy(from.as_ptr(), to.as_ptr(), size) };
        Ok(())
    }
    fn zero(&self, ptr: u64, size: usize) -> Result<(), Error> {
        self.reject_capture("zero")?;
        if size == 0 || self.blit_pending(ptr, None, size)? {
            return Ok(());
        }
        self.finish()?;
        let at = self.span(ptr, size)?;
        unsafe { std::ptr::write_bytes(at.as_ptr(), 0, size) };
        Ok(())
    }
    fn compile(&self, source: &str, entry: &str) -> Result<ComputePipeline, Error> {
        self.compile_kernel(source, entry)
    }
    fn image_cached(&self, source: &str, entry: &str) -> bool {
        let src = expand(source, &[]);
        cache::current().has(disk::key(&self.0.arch, &src, entry), "metallib")
    }
    /// Shared storage, once this thread's launches finish.
    fn mapped(&self, ptr: u64, size: usize) -> Option<NonNull<u8>> {
        if self.capturing() {
            return None;
        }
        self.finish().ok()?;
        self.span(ptr, size).ok()
    }
    /// Commits this thread's command buffer. Returns its GPU seconds.
    fn finish(&self) -> Result<Option<f64>, Error> {
        self.reject_capture("finish")?;
        let taken = PENDING.with(|p| p.borrow_mut().take_if(|q| q.owner == self.id()));
        match taken {
            Some(p) => finish_pending(p, &mut self.ops()).map(Some),
            None => {
                super::finish_ticket(self.id(), super::target_ticket(self.id()));
                Ok(None)
            }
        }
    }
    fn drain_failures(&self) -> u64 {
        self.0.drain_failures.load(Ordering::Relaxed)
    }
    fn note_queued(&self) -> u64 {
        super::note_ticket(self.id())
    }
    fn finished_ticket(&self) -> u64 {
        super::read_ticket(self.id())
    }
    fn thread_local_queue(&self) -> bool {
        true
    }
    fn has_barriers(&self) -> bool {
        true
    }
    fn set_concurrent(&self, on: bool) {
        if !self.with_recording(|rec| rec.set_concurrent(on)) {
            if !on {
                self.fence_concurrent();
            }
            CONCURRENT.with(|c| c.set(on));
        }
    }
    fn barrier(&self) -> Result<(), Error> {
        if !self.with_recording(Recording::barrier) {
            self.fence_concurrent();
        }
        Ok(())
    }
    fn graphs(&self) -> Option<&dyn Graphs<Graph = Graph>> {
        Some(self)
    }
}

impl Graphs for Context {
    type Graph = Graph;
    fn recording(&self) -> bool {
        CAPTURING.with(|s| s.borrow().as_ref().is_some_and(|r| r.owner() == self.id()))
    }
    fn capture(&self, _: CaptureOpts<'_>, run: Launches<'_>) -> Result<Graph, Error> {
        if CAPTURING.with(|slot| slot.borrow().is_some()) {
            return Err(Error::Metal("nested Metal graph capture".into()));
        }
        let init = Recording::new(self.id(), CONCURRENT.with(Cell::get));
        CAPTURING.with(|s| *s.borrow_mut() = Some(init));
        let _guard = CaptureGuard;
        run()?;
        let rec = CAPTURING
            .with(|slot| slot.borrow_mut().take())
            .ok_or_else(|| Error::Metal("Metal graph capture lost".into()))?;
        Ok(rec.finish(lock(&self.0.allocs).host_buffers()))
    }
    fn replay(&self, graph: &Self::Graph) -> Result<(), Error> {
        self.replay_graph(graph, (FIRST_CHUNK, NEXT_CHUNK))
    }
    fn replay_chunks(&self, graph: &Self::Graph, chunks: (usize, usize)) -> Result<(), Error> {
        self.replay_graph(graph, chunks)
    }
}
