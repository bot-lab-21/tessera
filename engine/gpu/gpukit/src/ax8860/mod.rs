//! AX8860P async NPU backend adapter over `tessera-ax8860-rt`.

use crate::backend::Backend;
use crate::cache::{self, CacheKey};
use crate::device::{Caches, CaptureOpts, Device, Graphs, Launches};
use crate::launch::{Bound, KernelArgs, Launch};
use crate::{Error, Limits, Platform, platform::Asked};
use std::ptr::NonNull;
use std::sync::Arc;
use tessera_ax8860_rt::driver::Driver;
pub use tessera_ax8860_rt::driver::{IoSpec, KernelHandle as Kernel};
use tessera_ax8860_rt::graph::{Graph, Recording};
use tessera_ax8860_rt::session::Stay;
use tessera_ax8860_rt::{COMPILER, compile_cached};

/// Hardware limits reported for one AX8860P Neutron v7 cluster.
pub(super) const LIMITS: Limits = Limits {
    lanes: 16,
    group_bytes: 0,
    group_threads: 1,
    ..Limits::assumed()
};

type Dim = (u32, u32, u32);
type PtrPair = (Vec<u64>, Vec<u64>);

fn err(msg: impl Into<String>) -> Error {
    Error::Ax8860(msg.into())
}

struct State {
    drv: Driver,
    platform: Platform,
}

/// Handle to the AX8860P async NPU runtime and CMM allocator.
#[derive(Clone)]
pub struct Context(Arc<State>);

impl Context {
    pub fn new(ordinal: usize) -> Result<Self, Error> {
        let drv = Driver::open(ordinal).map_err(err)?;
        let platform = Platform::new(Asked {
            backend: Backend::Ax8860.name(),
            arch: "neutron-v7".into(),
            name: "AX8860P".into(),
            driver: "ax_interpreter".into(),
            limits: LIMITS,
            units: 4,
            bandwidth: tessera_platform::chips::chip("ax8860", "neutron-v7", "AX8860P")
                .map_or(0.0, |c| c.bandwidth),
            integrated: true,
            memory: crate::platform::host_memory(),
        });
        Ok(Self(Arc::new(State { drv, platform })))
    }

    /// Underlying runtime driver handle.
    pub fn driver(&self) -> &Driver {
        &self.0.drv
    }
    pub fn alloc_cached(&self, size: usize) -> Result<u64, Error> {
        self.0.drv.alloc_cmm(size, true).map_err(err)
    }
    pub fn flush_cache(&self, vir: u64, size: usize) -> Result<(), Error> {
        self.0.drv.cache_op(vir, size, true, false).map_err(err)
    }
    pub fn invalidate_cache(&self, vir: u64, size: usize) -> Result<(), Error> {
        self.0.drv.cache_op(vir, size, false, false).map_err(err)
    }
    /// Physical address of a buffer from `Device::alloc`.
    pub fn phys_addr(&self, vir: u64) -> Result<u64, Error> {
        self.0.drv.phys_addr(vir).map_err(err)
    }

    /// Asynchronously enqueues `kernel` on the default stream.
    pub fn enqueue(&self, k: &Kernel, ins: &[u64], outs: &[u64]) -> Result<(), Error> {
        if !Recording::add(k, ins, outs) {
            self.0.drv.enqueue(k, ins, outs).map_err(err)?;
        }
        Ok(())
    }

    /// Enqueues `kernel` and waits until completion.
    pub fn run_sync(&self, k: &Kernel, ins: &[u64], outs: &[u64]) -> Result<(), Error> {
        self.enqueue(k, ins, outs)?;
        if !self.capturing() {
            self.0.drv.drain(false).map_err(err)?;
        }
        Ok(())
    }

    fn cache_path(&self, source: &str) -> Option<std::path::PathBuf> {
        let key = CacheKey {
            backend: Backend::Ax8860.name(),
            compiler: COMPILER,
            arch: &self.0.platform.arch,
            unit: "axk",
            base: &[],
            source,
        };
        cache::current().without_flags().path(key, "axmodel")
    }
}

/// The process-wide context, opened on first use.
pub fn cached_context() -> Result<&'static Context, Error> {
    crate::device::cached_context()
}

fn split_launch_ptrs(a: &KernelArgs, ni: usize, no: usize) -> Result<PtrPair, Error> {
    let mut ptrs = Vec::with_capacity(ni + no);
    for arg in a.bound() {
        if let Bound::Pointer(p) = arg {
            ptrs.push(p);
        }
    }
    if ptrs.len() != ni + no {
        return Err(err("launch pointer count mismatch"));
    }
    let outs = ptrs.split_off(ni);
    Ok((ptrs, outs))
}

impl Launch for Context {
    type Kernel = Kernel;
    fn launch(&self, k: &Kernel, _: Dim, _: Dim, _: u32, a: &mut KernelArgs) -> Result<(), Error> {
        let (ins, outs) = split_launch_ptrs(a, k.inputs().len(), k.outputs().len())?;
        self.enqueue(k, &ins, &outs)
    }
}

impl Device for Context {
    crate::device_platform_methods!(
        Backend::Ax8860,
        Error::Ax8860,
        Self::new(crate::device::ordinal())
    );

    fn alloc(&self, size: usize) -> Result<u64, Error> {
        self.0.drv.alloc_cmm(size, false).map_err(err)
    }
    fn free(&self, ptr: u64) {
        self.0.drv.free_cmm(ptr);
    }
    fn mapped(&self, ptr: u64, size: usize) -> Option<NonNull<u8>> {
        self.0.drv.is_host_mapped().then_some(())?;
        self.0.drv.resolve_span(ptr, size).ok()?;
        NonNull::new(ptr as *mut u8)
    }
    fn upload(&self, ptr: u64, b: &[u8]) -> Result<(), Error> {
        self.0.drv.upload(ptr, b).map_err(err)
    }
    fn download(&self, ptr: u64, b: &mut [u8]) -> Result<(), Error> {
        self.0.drv.download(ptr, b).map_err(err)
    }
    fn zero(&self, ptr: u64, size: usize) -> Result<(), Error> {
        self.0.drv.zero(ptr, size).map_err(err)
    }
    fn copy_d2d(&self, dst: u64, src: u64, n: usize) -> Result<(), Error> {
        self.0.drv.copy_d2d(dst, src, n).map_err(err)
    }
    fn image_cached(&self, source: &str, _entry: &str) -> bool {
        self.cache_path(source)
            .is_some_and(|p| cache::non_empty(&p))
    }
    fn compile(&self, source: &str, _entry: &str) -> Result<Self::Kernel, Error> {
        let at = self.cache_path(source);
        compile_cached(&self.0.drv, source, at.as_deref(), cache::write_atomic).map_err(err)
    }
    fn finish(&self) -> Result<Option<f64>, Error> {
        self.0.drv.drain(false).map(|()| None).map_err(err)
    }
    fn drain_failures(&self) -> u64 {
        self.0.drv.drain_failures()
    }
    fn close(&self) -> Result<(), Error> {
        self.0.drv.drain(true).map_err(err)
    }
    fn graphs(&self) -> Option<&dyn Graphs<Graph = Graph>> {
        Some(self)
    }
}

impl Graphs for Context {
    type Graph = Graph;

    fn recording(&self) -> bool {
        Recording::is_on()
    }

    fn capture(&self, _: CaptureOpts<'_>, run: Launches<'_>) -> Result<Graph, Error> {
        let recording = Recording::start().map_err(err)?;
        run()?;
        let graph = self.0.drv.graph(recording.end()).map_err(err)?;
        if let Some(reason) = graph.separate_reason() {
            eprintln!("warning: NPU graph replays separately: {reason}");
        } else if let Some(reason) = graph.split_reason() {
            eprintln!(
                "warning: NPU graph split into {} chunks: {reason}",
                graph.resident_chunks()
            );
        }
        Ok(graph)
    }

    fn replay(&self, graph: &Graph) -> Result<(), Error> {
        self.0.drv.replay(graph).map_err(err)
    }

    fn set_stay(&self, p: [u64; 4]) -> Result<(), Error> {
        let stay = Stay::from_ms(p[0], p[1], p[2], p[3]).map_err(err)?;
        self.0.drv.set_stay(stay).map_err(err)
    }
}
