//! Capture-time pinned host mapping guards across backends.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use tessera_gpukit::backend::Backend;
use tessera_gpukit::device::{Caches, Device, DeviceBuffer};
use tessera_gpukit::{Error, Platform};

macro_rules! mock_device {
    ($name:ident, $backend:expr) => {
        #[derive(Clone, Default)]
        struct $name(Arc<AtomicBool>);

        impl Device for $name {
            type Kernel = ();
            type Graph = ();
            const BACKEND: Backend = $backend;

            fn open() -> Result<Self, Error> {
                Ok(Self::default())
            }
            fn error(_: String) -> Error {
                Error::Gpu("mock")
            }
            fn caches() -> &'static Caches<Self> {
                unimplemented!()
            }
            fn name(&self) -> String {
                stringify!($name).into()
            }
            fn platform(&self) -> Platform {
                unimplemented!()
            }
            fn alloc(&self, _: usize) -> Result<u64, Error> {
                Ok(4096)
            }
            fn free(&self, _: u64) {}
            fn pin(&self, size: usize) -> Result<(u64, u64), Error> {
                assert_eq!(size, 16);
                let ptr = Box::into_raw(Box::new([0u8; 16])) as u64;
                Ok((ptr, ptr))
            }
            fn unpin(&self, host: u64) {
                unsafe { drop(Box::from_raw(host as *mut [u8; 16])) };
            }
            fn upload(&self, _: u64, _: &[u8]) -> Result<(), Error> {
                Err(Error::Gpu("blocked during capture"))
            }
            fn download(&self, _: u64, _: &mut [u8]) -> Result<(), Error> {
                Err(Error::Gpu("blocked during capture"))
            }
            fn zero(&self, _: u64, _: usize) -> Result<(), Error> {
                Ok(())
            }
            fn compile(&self, _: &str, _: &str) -> Result<(), Error> {
                Ok(())
            }
            fn finish(&self) -> Result<Option<f64>, Error> {
                Ok(None)
            }
            fn capturing(&self) -> bool {
                self.0.load(Ordering::SeqCst)
            }
        }
    };
}

mock_device!(CudaMock, Backend::Cuda);
mock_device!(MetalMock, Backend::Metal);

/// Pinned buffer use before, during and after a capture.
fn capture_scope<D: Device>(name: &str, ctx: &D, flag: &AtomicBool, expect_mapped: bool) {
    let mut pin = DeviceBuffer::pinned(ctx, 16).unwrap();
    pin.upload(0, &[5u8; 4]).expect(name);
    assert!(pin.mapped().is_some(), "{name}: mapped before capture");
    flag.store(true, Ordering::SeqCst);
    let mut out = [0u8; 4];
    if expect_mapped {
        assert!(pin.mapped().is_some(), "{name}: mapped during capture");
        assert!(pin.mapped_mut().is_some(), "{name}: mapped_mut");
        pin.upload(0, &[9u8; 4]).expect(name);
        pin.download(0, &mut out).expect(name);
        assert_eq!(out, [9u8; 4], "{name}: pinned write/read");
    } else {
        assert!(pin.mapped().is_none(), "{name}: blocked during capture");
        assert!(pin.mapped_mut().is_none(), "{name}: mapped_mut blocked");
        assert!(pin.upload(0, &[9u8; 4]).is_err(), "{name}: upload err");
        assert!(pin.download(0, &mut out).is_err(), "{name}: download err");
    }
    flag.store(false, Ordering::SeqCst);
    assert!(pin.mapped().is_some(), "{name}: mapped after capture");
    pin.download(0, &mut out).expect(name);
    let want = if expect_mapped { [9u8; 4] } else { [5u8; 4] };
    assert_eq!(out, want, "{name}: post-capture bytes");
}

/// CUDA and ROCm keep pinned mappings while Metal blocks them.
#[test]
fn pinned_capture_scope() {
    let cuda = CudaMock::default();
    capture_scope("cuda", &cuda, &cuda.0, true);
    let metal = MetalMock::default();
    capture_scope("metal", &metal, &metal.0, false);
}

/// The picked GPU opens and agrees with its preset.
#[test]
fn live_preset_agrees() {
    struct Check;
    impl tessera_gpukit::backend::OnGpu for Check {
        type Out = ();

        fn on<D: Device + tessera_gpukit::launch::Launch<Kernel = <D as Device>::Kernel>>(self) {
            let live = D::open().expect("the picked GPU opens").platform().lower();
            let Some(preset) = Platform::preset(&live.backend, &live.arch) else {
                return;
            };
            let want = preset.lower();
            assert_eq!(want.backend, live.backend);
            assert_eq!(want.arch, live.arch);
            assert_eq!(want.row, live.row);
            assert_eq!(want.limits.lanes, live.limits.lanes);
            assert_eq!(want.limits.group_bytes, live.limits.group_bytes);
            assert_eq!(
                want.limits.dynamic_group_bytes,
                live.limits.dynamic_group_bytes
            );
            assert_eq!(want.limits.group_threads, live.limits.group_threads);
            assert_eq!(want.limits.compiler, live.limits.compiler);
            assert_eq!(want.limits.pdl, live.limits.pdl);
        }
    }
    let _ = tessera_gpukit::backend::dispatch(tessera_gpukit::backend::picked(), Check);
}

#[cfg(feature = "intel")]
mod intel {
    use super::{Device, Error};
    use tessera_gpukit::launch::launch_1d;
    use tessera_gpukit::{device::DeviceBuffer, intel, launch::KernelArgs, testing};

    const SOURCE: &str = "
kernel void add(global uint *out, uint value) {
    out[get_global_id(0)] += value;
}
";

    #[test]
    fn ordered_launches() -> Result<(), Error> {
        if !testing::intel_requested() {
            return Ok(());
        }
        testing::require_gpu();
        let ctx = intel::cached_context()?;
        let src = DeviceBuffer::alloc(ctx, 16)?;
        let dst = DeviceBuffer::alloc(ctx, 16)?;
        ctx.upload(src.device_ptr(), &[0xff; 16])?;
        ctx.zero(src.device_ptr(), 16)?;
        let k = ctx.compile(SOURCE, "add")?;
        for value in [2, 3] {
            let mut args = KernelArgs::new();
            args.device_ptr(src.device_ptr()).u32(value);
            launch_1d(ctx, &k, 4, &mut args)?;
        }
        drop(k);
        ctx.copy_d2d(dst.device_ptr(), src.device_ptr(), 16)?;
        let mut bytes = [0u8; 16];
        ctx.download(dst.device_ptr(), &mut bytes)?;
        assert_eq!(bytes, [5u32.to_ne_bytes(); 4].concat().as_slice());

        let k = ctx.compile(SOURCE, "add")?;
        assert!(ctx.stats(&k).is_some());
        ctx.zero(src.device_ptr(), 16)?;
        let graph = ctx.capture(|| -> Result<(), Error> {
            for value in [2, 3] {
                let mut args = KernelArgs::new();
                args.device_ptr(src.device_ptr()).u32(value);
                launch_1d(ctx, &k, 4, &mut args)?;
            }
            Ok(())
        })?;
        assert!(ctx.stamp()?);
        ctx.replay(&graph)?;
        ctx.replay(&graph)?;
        assert!(ctx.stamp()?);
        let gaps = ctx.stamps()?;
        assert_eq!(gaps.len(), 1);
        assert!(gaps[0] > 0.0);
        ctx.download(src.device_ptr(), &mut bytes)?;
        assert_eq!(bytes, [10u32.to_ne_bytes(); 4].concat().as_slice());
        let pinned = DeviceBuffer::pinned(ctx, 16)?;
        pinned.write_bytes(&bytes)?;
        let mut back = [0u8; 16];
        pinned.read_bytes(&mut back)?;
        assert_eq!(back, bytes);

        if let Ok(peer) = intel::Context::new(1) {
            let handle = ctx.ipc().unwrap().export(src.device_ptr())?;
            let remote = peer.ipc().unwrap().import(handle)?;
            let kp = peer.compile(SOURCE, "add")?;
            let mut args = KernelArgs::new();
            args.device_ptr(remote).u32(7);
            launch_1d(&peer, &kp, 4, &mut args)?;
            peer.finish()?;
            peer.ipc().unwrap().unmap(remote);
            ctx.download(src.device_ptr(), &mut bytes)?;
            assert_eq!(bytes, [17u32.to_ne_bytes(); 4].concat().as_slice());
        }
        Ok(())
    }

    /// Fills page tables as faulty kernels do, up to 2^64.
    #[test]
    fn shared_pages_show() {
        let shared = |first: usize, pages: usize, part: usize| {
            let mut mapped = std::collections::HashSet::new();
            (first..first + pages).any(|entry| {
                let from = first.max(entry / 512 * 512);
                // A table covered whole is written at once.
                let whole = from.is_multiple_of(512) && from + 512 + part <= first + pages;
                !mapped.insert(from + (entry - from) % if whole { 512 } else { 510 })
            })
        };
        for (first, pages) in (0..512).flat_map(|f| [511, 512, 1023, 1537].map(|n| (f, n))) {
            // A last page used in part can have its entry.
            let part = shared(first, pages, 1) || shared(first, pages - 1, 0);
            let (size, whole) = (pages << 21, shared(first, pages, 0));
            for (size, bad) in [(size, whole), (size - 4096, part)] {
                assert_eq!(intel::shares_page((first as u64 | !2047) << 21, size), bad);
                assert!(!intel::shares_page(1 << 30, intel::unshared_size(size)));
            }
        }
    }
}

/// An Intel-only build offers Intel, not None.
#[test]
#[cfg(all(
    not(target_os = "macos"),
    feature = "intel",
    not(feature = "cuda"),
    not(feature = "rocm")
))]
fn intel_build_offers_intel() {
    assert_eq!(tessera_gpukit::backend::available(), Some(Backend::Intel));
}

#[test]
fn alloc_oom_matches() {
    // Level Zero, CUDA, ROCm, Metal and generic allocator text.
    for msg in [
        "ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY",
        "ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY",
        "zeMemAllocDevice returned 0x70000003",
        "zeCommandListCreate returned 0x70000002",
        "cuda: CUDA driver error 2: out of memory",
        "cuda: cuMemAllocAsync returned CU_ERROR_OUT_OF_MEMORY",
        "hip runtime: hipErrorOutOfMemory while binding step 3",
        "metal: kMTLCommandBufferErrorOutOfMemory on commit",
        "gpu error: buffer allocation exceeded the device limit",
        "OUT_OF_MEMORY staging taps for slot 7",
    ] {
        assert!(tessera_gpukit::is_oom_message(msg), "{msg}");
    }
    let driver = tessera_gpukit::Error::Cuda("cuMemAllocAsync: out of memory".into());
    assert!(tessera_gpukit::is_oom_message(&driver.to_string()));
    // DEVICE_LOST and other faults must not retry.
    for msg in [
        "zeCommandListCreate returned 0x70000001",
        "cuda: invalid device function",
        "cuda: an illegal memory access was encountered",
        "gpu error: buffer too small for kernel args",
        "hip runtime: hipErrorInvalidValue",
        "metal: command buffer was cancelled",
        "out of bounds index in slot 4",
        "ZE_RESULT_ERROR_INVALID_NATIVE_BINARY",
    ] {
        assert!(!tessera_gpukit::is_oom_message(msg), "{msg}");
    }
}

#[test]
fn fence_lane_split() {
    use std::sync::Mutex;
    use tessera_gpukit::device::{COPY_LANE, Lanes, OVERLAP_LANE, QueueFence};
    #[derive(Default)]
    struct St(u8, u64, u64, u64, usize, usize, bool);
    #[derive(Clone, Default)]
    struct Dev(Arc<Mutex<St>>);
    macro_rules! dev_stubs {
        ($(fn $n:ident($($a:tt)*) $(-> $r:ty)? = $b:expr;)*) => { $(fn $n($($a)*) $(-> $r)? { $b })* };
    }
    impl Lanes for Dev {
        dev_stubs! {
            fn select(&self, lane: u8) = { self.0.lock().unwrap().0 = lane; }; fn active(&self) -> u8 = self.0.lock().unwrap().0;
            fn record(&self, _: u8, _: usize) -> Result<(), Error> = unimplemented!(); fn wait(&self, _: u8, _: usize) -> Result<(), Error> = unimplemented!();
        }
    }
    impl Device for Dev {
        type Kernel = ();
        type Graph = ();
        const BACKEND: Backend = Backend::Cuda;
        dev_stubs! {
            fn open() -> Result<Self, Error> = Ok(Self::default()); fn error(_: String) -> Error = Error::Gpu("fence"); fn caches() -> &'static Caches<Self> = unimplemented!();
            fn name(&self) -> String = "fence".into(); fn platform(&self) -> Platform = unimplemented!(); fn alloc(&self, _: usize) -> Result<u64, Error> = Ok(0); fn free(&self, _: u64) = ();
            fn upload(&self, _: u64, _: &[u8]) -> Result<(), Error> = Ok(()); fn download(&self, _: u64, _: &mut [u8]) -> Result<(), Error> = Ok(()); fn zero(&self, _: u64, _: usize) -> Result<(), Error> = Ok(());
            fn compile(&self, _: &str, _: &str) -> Result<(), Error> = Ok(()); fn lanes(&self) -> Option<&dyn Lanes> = Some(self);
            fn note_queued(&self) -> u64 = { let mut s = self.0.lock().unwrap(); s.1 += 1; s.1 }; fn finished_ticket(&self) -> u64 = self.0.lock().unwrap().2; fn finished_work_ticket(&self) -> u64 = self.0.lock().unwrap().3;
            fn finish(&self) -> Result<Option<f64>, Error> = { let mut s = self.0.lock().unwrap(); s.4 += 1; if !s.6 { (s.2, s.3) = (s.1, s.1); } Ok(None) };
            fn finish_work(&self) -> Result<Option<f64>, Error> = { let mut s = self.0.lock().unwrap(); s.5 += 1; if !s.6 { s.3 = s.1; } Ok(None) };
        }
    }
    let (d, f) = (Dev::default(), QueueFence::new());
    let cnt = || {
        let s = d.0.lock().unwrap();
        (s.4, s.5)
    };
    let mark = |l| d.on_lane(l, || f.mark(&d, d.note_queued()));
    assert!(!f.is_pending());
    for lane in [0, 1, COPY_LANE, OVERLAP_LANE - 1] {
        mark(lane);
        assert!(f.is_pending());
        f.sync(&d).unwrap();
    }
    assert_eq!(cnt(), (0, 4));
    mark(0);
    d.finish_work().unwrap();
    f.sync(&d).unwrap();
    assert!(cnt() == (0, 5) && !f.is_pending());
    mark(OVERLAP_LANE);
    d.finish_work().unwrap();
    f.clear_work();
    assert!(f.is_pending());
    f.sync(&d).unwrap();
    assert!(cnt() == (1, 6) && !f.is_pending());
    mark(0);
    mark(OVERLAP_LANE);
    f.clear_work();
    assert!(f.is_pending());
    f.sync(&d).unwrap();
    assert_eq!(cnt(), (2, 6));
    mark(OVERLAP_LANE);
    d.finish().unwrap();
    mark(0);
    f.sync(&d).unwrap();
    assert_eq!(cnt(), (3, 7));
    for lane in [0, OVERLAP_LANE] {
        d.0.lock().unwrap().6 = true;
        mark(lane);
        assert!(f.sync(&d).is_err() && f.is_poisoned());
        f.clear_work();
        assert!(f.is_poisoned() && f.check_access(&d).is_err() && f.sync(&d).is_err());
        d.0.lock().unwrap().6 = false;
        f.clear();
        assert!(!f.is_poisoned() && f.check_access(&d).is_ok());
    }
}

/// Metal weight buffers zero and transfer cleanly.
#[test]
#[cfg(target_os = "macos")]
fn metal_weight_round_trip() -> Result<(), Error> {
    let Ok(ctx) = tessera_gpukit::metal::Context::new() else {
        return Ok(());
    };
    let (a, b) = (
        DeviceBuffer::weight(&ctx, 64)?,
        DeviceBuffer::weight(&ctx, 64)?,
    );
    let (payload, mut out, mut copied) = (
        (0..64u8)
            .map(|i| i.wrapping_mul(3).wrapping_add(1))
            .collect::<Vec<_>>(),
        [0u8; 64],
        [0u8; 64],
    );
    a.zero()?;
    b.zero()?;
    a.write_bytes(&payload)?;
    a.read_bytes(&mut out)?;
    ctx.copy_d2d(b.device_ptr(), a.device_ptr(), 64)?;
    b.read_bytes(&mut copied)?;
    assert!(
        out == payload.as_slice()
            && copied == payload.as_slice()
            && ctx.mapped(a.device_ptr(), 64).is_some()
    );
    Ok(())
}
