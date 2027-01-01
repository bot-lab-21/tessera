//! Runtime compile, launch and readback. Skips without a device.

#![cfg(any(feature = "cuda", feature = "rocm"))]

const SMOKE_CU: &str = include_str!("smoke.cu");

macro_rules! smoke {
    ($bk:ident) => {
        mod $bk {
            use tessera_gpukit::$bk::{BufferPool, Context, ContextConfig, KernelArgs, launch_1d};

            #[test]
            fn launches_kernel() {
                let Ok(ctx) = Context::new(ContextConfig::default()) else {
                    return;
                };
                let dir = tessera_testkit::Scratch::new("gpukit-smoke");
                tessera_gpukit::configure(tessera_gpukit::Config {
                    cache: Some(dir.to_path_buf()),
                    ..Default::default()
                });
                let compile = || ctx.compile_kernel(super::SMOKE_CU, "saxpy");
                compile().expect("compile");
                for file in std::fs::read_dir(&*dir).unwrap().flatten() {
                    let size = file.metadata().unwrap().len() as usize;
                    std::fs::write(file.path(), vec![0u8; size]).unwrap();
                }
                let kernel = compile().expect("rebuild");
                let (n, mut pool) = (1024usize, BufferPool::new());
                let x: Vec<f32> = (0..n).map(|i| i as f32 * 0.5).collect();
                let (dx, dy) = (
                    pool.allocate(&ctx, n * 4).expect("alloc x"),
                    pool.allocate(&ctx, n * 4).expect("alloc y"),
                );
                dx.write_f32(&x).expect("upload x");
                dy.write_f32(&vec![1.0f32; n]).expect("upload y");
                let mut args = KernelArgs::new();
                args.device_ptr(dy.device_ptr()).device_ptr(dx.device_ptr());
                args.f32(2.0).u32(n as u32);
                launch_1d(&ctx, &kernel, n, &mut args).expect("launch saxpy");
                ctx.synchronize().expect("synchronize");
                let mut got = vec![0.0f32; n];
                dy.read_f32(&mut got).expect("download y");
                for (i, v) in got.iter().enumerate() {
                    let want = 2.0 * x[i] + 1.0;
                    assert!((v - want).abs() < 1e-6, "saxpy[{i}] = {v}, want {want}");
                }
                pool.release(dx);
                pool.release(dy);
            }
        }
    };
}

#[cfg(feature = "cuda")]
smoke!(cuda);

#[cfg(feature = "cuda")]
mod cu {
    use super::SMOKE_CU;
    pub use tessera_gpukit::{
        Error,
        cuda::{BufferPool, Context, ContextConfig, Kernel, KernelArgs, launch_1d},
        device::{CaptureOpts, Device, DeviceBuffer, Graphs, OVERLAP_LANE},
    };
    pub type Buf = DeviceBuffer<Context>;
    pub const N: usize = 1024;
    pub fn check_shared(entry: &str, shared: u32, check_res: bool, want: f32) {
        use tessera_gpukit::launch::Launch;
        let Ok(ctx) = Context::new(ContextConfig::default()) else {
            return;
        };
        let (k, mut pool, mut got) = (
            ctx.compile_kernel(SMOKE_CU, entry).expect(entry),
            BufferPool::new(),
            [0.0f32],
        );
        assert!(!check_res || ctx.resident(&k, 128, shared).expect("resident") >= 1);
        let out = pool.allocate(&ctx, 4).expect("alloc out");
        let mut args = KernelArgs::new();
        args.device_ptr(out.device_ptr()).u32(shared / 4 - 1);
        ctx.launch(&k, (1, 1, 1), (128, 1, 1), shared, &mut args)
            .expect(entry);
        ctx.synchronize().expect("synchronize");
        out.read_f32(&mut got).expect("download out");
        assert_eq!(got[0], want);
        pool.release(out);
    }
    pub fn saxpy(c: &Context, k: &Kernel, d: &Buf, x: &Buf, a: f32) -> Result<(), Error> {
        let mut args = KernelArgs::new();
        args.device_ptr(d.device_ptr()).device_ptr(x.device_ptr());
        args.f32(a).u32(N as u32);
        launch_1d(c, k, N, &mut args)
    }
    pub fn alloc<const M: usize>(c: &Context, p: &mut BufferPool, init: [f32; M]) -> [Buf; M] {
        init.map(|v| {
            let b = p.allocate(c, N * 4).expect("alloc");
            b.write_f32(&vec![v; N]).expect("upload");
            b
        })
    }
    pub fn check(buf: &Buf, want: f32) {
        let mut got = vec![0.0f32; N];
        buf.read_f32(&mut got).expect("read");
        assert!(got.iter().all(|&v| (v - want).abs() < 1e-6), "{}", got[0]);
    }
    pub fn open_saxpy() -> Option<(Context, Kernel, BufferPool)> {
        let ctx = Context::new(ContextConfig::default()).ok()?;
        let k = ctx.compile_kernel(SMOKE_CU, "saxpy").expect("compile");
        Some((ctx, k, BufferPool::new()))
    }
    pub fn replay_fork(
        ctx: &Context,
        k: &Kernel,
        lane: u8,
        (dx, da, side): (&Buf, &Buf, &Buf),
        mid: Option<(&Buf, f32)>,
    ) {
        let lanes = ctx.lanes().expect("lanes");
        let g = ctx
            .capture(CaptureOpts::default(), &mut || {
                saxpy(ctx, k, da, dx, 2.0)?;
                lanes.record(0, 0)?;
                lanes.wait(lane, 0)?;
                ctx.on_lane(lane, || {
                    saxpy(ctx, k, side, dx, 3.0)?;
                    lanes.record(lane, 1)
                })?;
                if let Some((b, a)) = mid {
                    saxpy(ctx, k, b, dx, a)?;
                }
                lanes.wait(0, 1)?;
                saxpy(ctx, k, da, dx, 4.0)
            })
            .expect("capture graph");
        ctx.replay(&g).expect("replay");
    }
    pub fn free(pool: &mut BufferPool, bufs: impl IntoIterator<Item = Buf>) {
        bufs.into_iter().for_each(|b| pool.release(b));
    }
}

#[cfg(feature = "cuda")]
#[test]
fn dynamic_shared() {
    cu::check_shared("high_shared", 64 * 1024, true, 42.0);
}

#[cfg(feature = "cuda")]
#[test]
fn static_and_dynamic_shared() {
    cu::check_shared("static_shared", 24_640, false, 43.0);
}

#[cfg(feature = "cuda")]
#[test]
fn multi_lane_graph() {
    let Some((ctx, k, mut pool)) = cu::open_saxpy() else {
        return;
    };
    let [dx, da, db] = cu::alloc(&ctx, &mut pool, [1.0, 0.0, 0.0]);
    // Fork lane 0 to 1, overlap work, then join.
    cu::replay_fork(&ctx, &k, 1, (&dx, &da, &da), Some((&db, 7.0)));
    ctx.synchronize().expect("sync");
    cu::check(&da, 9.0);
    cu::check(&db, 7.0);
    cu::free(&mut pool, [dx, da, db]);
}

#[cfg(feature = "cuda")]
#[test]
fn overlap_lane_work_sync() {
    use tessera_gpukit::device::Device;
    assert_eq!(cu::OVERLAP_LANE, 4);
    let Some((ctx, k, mut pool)) = cu::open_saxpy() else {
        return;
    };
    let work = cu::OVERLAP_LANE - 1;
    let [dx, da, db, do_buf] = cu::alloc(&ctx, &mut pool, [1.0, 0.0, 0.0, 0.0]);
    ctx.synchronize().expect("sync init");
    ctx.on_lane(cu::OVERLAP_LANE, || cu::saxpy(&ctx, &k, &do_buf, &dx, 5.0))
        .expect("overlap");
    cu::replay_fork(&ctx, &k, work, (&dx, &da, &db), None);
    ctx.lanes().expect("lanes").record(0, 2).expect("record 0");
    ctx.lanes()
        .expect("lanes")
        .wait(work, 2)
        .expect("wait work");
    ctx.on_lane(work, || cu::saxpy(&ctx, &k, &db, &dx, 1.0))
        .expect("work");
    ctx.synchronize_work().expect("sync work");
    cu::check(&da, 6.0);
    cu::check(&db, 4.0);
    ctx.synchronize().expect("sync all");
    cu::check(&do_buf, 5.0);
    cu::free(&mut pool, [dx, da, db, do_buf]);
}

#[cfg(feature = "rocm")]
smoke!(rocm);
