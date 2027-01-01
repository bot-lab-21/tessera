use super::Context;
use super::context::ComputePipeline;
use crate::device::{CaptureOpts, Device, DeviceBuffer, Graphs, QueueFence};
use crate::launch::{KernelArgs, Launch};

const SRC: &str = "#include <metal_stdlib>\nusing namespace metal;
kernel void pc_k0(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i] = 0.0f; }
kernel void pc_k1(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i] = 1.0f; }
kernel void pc_k2(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i] = 2.0f; }
kernel void pc_k3(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i] = 3.0f; }\n";
const CHAIN_SRC: &str = "#include <metal_stdlib>\nusing namespace metal;
kernel void add_one(device float* x [[buffer(0)]], constant float& step [[buffer(1)]],
    uint i [[thread_position_in_grid]]) { if (i == 0u) x[0] += step; }
kernel void inc(constant ulong& d [[buffer(0)]], device const float* a [[buffer(1)]],
    uint i [[thread_position_in_grid]]) { reinterpret_cast<device float*>(d)[i] += a[i]; }\n";

fn with_metal(f: impl FnOnce(Context)) {
    if let Ok(ctx) = Context::new() {
        f(ctx);
    }
}
fn add_step(ctx: &Context, k: &ComputePipeline, ptr: u64, step: f32) -> Result<(), crate::Error> {
    let mut args = KernelArgs::new();
    args.device_ptr(ptr).bytes(&step.to_le_bytes());
    ctx.launch(k, (1, 1, 1), (1, 1, 1), 0, &mut args)
}
fn put_f32(ctx: &Context, ptr: u64, val: f32) {
    ctx.upload(ptr, &val.to_le_bytes()).unwrap();
}
fn read_f32(ctx: &Context, ptr: u64) -> f32 {
    let mut raw = [0u8; 4];
    ctx.download(ptr, &mut raw).unwrap();
    f32::from_le_bytes(raw)
}
fn f32x4(v: [f32; 4]) -> [[u8; 4]; 4] {
    v.map(f32::to_le_bytes)
}
fn capture_chain(ctx: &Context, ptr: u64, steps: usize) -> super::Graph {
    let kernel = ctx.compile_kernel(CHAIN_SRC, "add_one").unwrap();
    let graph = ctx
        .capture(CaptureOpts::default(), &mut || {
            assert!(ctx.capturing());
            ctx.set_concurrent(true);
            for _ in 0..steps {
                add_step(ctx, &kernel, ptr, 1.0)?;
                ctx.barrier()?;
            }
            ctx.set_concurrent(false);
            Ok(())
        })
        .unwrap();
    assert!(!ctx.capturing());
    graph
}

/// Pinned and registered host memory work via GPU addresses.
#[test]
fn pin_round_trip() {
    with_metal(|ctx| {
        let mut buf = DeviceBuffer::pinned(&ctx, 16).unwrap();
        assert_ne!(buf.device_ptr(), 0);
        let init = f32x4([0.0, 1.0, 2.0, 3.0]);
        buf.mapped_mut()
            .unwrap()
            .copy_from_slice(init.as_flattened());
        let mut host = [1.0f32, 2.0, 3.0, 4.0];
        let reg = ctx.register(host.as_mut_ptr().cast(), 16).unwrap();
        let k = ctx.compile_kernel(CHAIN_SRC, "inc").unwrap();
        let mut run = || {
            let mut a = KernelArgs::new();
            a.u64(buf.device_ptr()).device_ptr(reg);
            ctx.launch(&k, (1, 1, 1), (4, 1, 1), 0, &mut a)
        };
        run().unwrap();
        let g = ctx.capture(CaptureOpts::default(), &mut run).unwrap();
        ctx.replay(&g).unwrap();
        ctx.finish().unwrap();
        let mut bytes = [0u8; 16];
        buf.read_bytes(&mut bytes).unwrap();
        assert_eq!(bytes.as_chunks::<4>().0, f32x4([2.0, 5.0, 8.0, 11.0]));
        ctx.unregister(host.as_mut_ptr().cast());
    });
}
/// Concurrent compiles share one set of pipelines.
#[test]
fn compile_race_free() {
    with_metal(|ctx| {
        let a = ctx.compile_library(SRC).unwrap();
        let b = ctx.compile_library(SRC).unwrap();
        assert!(std::ptr::eq(
            objc2::rc::Retained::as_ptr(&a),
            objc2::rc::Retained::as_ptr(&b)
        ));
        let hs: Vec<_> = (0..8)
            .map(|_| {
                std::thread::spawn(|| {
                    let ctx = Context::new().unwrap();
                    for _ in 0..4 {
                        for e in ["pc_k0", "pc_k1", "pc_k2", "pc_k3"] {
                            ctx.compile_kernel(SRC, e).unwrap();
                        }
                    }
                })
            })
            .collect();
        for h in hs {
            h.join().expect("worker panicked: a pipeline race?");
        }
    });
}
/// Captured graphs replay across chunked buffers with barriers.
#[test]
fn graph_replay_chunked() {
    with_metal(|ctx| {
        let (ptr, steps) = (ctx.alloc(16).unwrap(), 700usize);
        let graph = capture_chain(&ctx, ptr, steps);
        for round in 1..=3 {
            let init = (round as f32) * 10.0;
            put_f32(&ctx, ptr, init);
            ctx.replay(&graph).unwrap();
            ctx.finish().unwrap();
            assert_eq!(read_f32(&ctx, ptr), init + steps as f32);
        }
        put_f32(&ctx, ptr, 0.0);
        let (wc, wg) = (ctx.clone(), graph.clone());
        std::thread::spawn(move || wc.replay(&wg).unwrap())
            .join()
            .unwrap();
        assert_eq!(read_f32(&ctx, ptr), steps as f32);
        let (src, dst) = (ctx.alloc(16).unwrap(), ctx.alloc(16).unwrap());
        put_f32(&ctx, src, 42.5);
        ctx.replay(&graph).unwrap();
        ctx.copy_d2d(dst, src, 4).unwrap();
        ctx.free(src);
        ctx.finish().unwrap();
        assert_eq!(read_f32(&ctx, dst), 42.5);
        ctx.free(dst);
        ctx.free(ptr);
    });
}
/// Capture guards, mode flips, and mixed replay paths work.
#[test]
fn graph_capture_guards() {
    let Ok(ctx) = Context::new() else { return };
    let k = ctx.compile_kernel(CHAIN_SRC, "add_one").unwrap();
    let ptr = ctx.alloc(16).unwrap();
    let mut pinned = DeviceBuffer::pinned(&ctx, 16).unwrap();
    pinned.upload(0, &[7u8; 4]).unwrap();
    let empty = ctx.capture(CaptureOpts::default(), &mut || Ok(())).unwrap();
    ctx.replay(&empty).unwrap();
    ctx.finish().unwrap();
    let g1 = ctx
        .capture(CaptureOpts::default(), &mut || {
            let mut raw = [0u8; 4];
            assert!(
                ctx.capture(CaptureOpts::default(), &mut || Ok(())).is_err()
                    && ctx.replay(&empty).is_err()
                    && ctx.finish().is_err()
                    && ctx.upload(ptr, &[0; 4]).is_err()
                    && ctx.download(ptr, &mut raw).is_err()
                    && ctx.zero(ptr, 4).is_err()
                    && ctx.copy_d2d(ptr, ptr, 4).is_err()
                    && ctx.mapped(ptr, 4).is_none()
                    && pinned.mapped().is_none()
                    && pinned.mapped_mut().is_none()
                    && pinned.upload(0, &[9; 4]).is_err()
                    && pinned.download(0, &mut raw).is_err()
            );
            for step in [2.0, 3.0] {
                ctx.set_concurrent(true);
                add_step(&ctx, &k, ptr, step)?;
                ctx.set_concurrent(false);
            }
            Ok(())
        })
        .unwrap();
    let mut check = [0u8; 4];
    pinned.download(0, &mut check).unwrap();
    assert_eq!(check, [7u8; 4]);
    put_f32(&ctx, ptr, 10.0);
    add_step(&ctx, &k, ptr, 1.0).unwrap();
    ctx.replay(&g1).unwrap();
    ctx.replay(&g1).unwrap();
    add_step(&ctx, &k, ptr, 1.0).unwrap();
    ctx.finish().unwrap();
    assert_eq!(read_f32(&ctx, ptr), 22.0);
    ctx.free(ptr);
    drop((pinned, ctx));
    for _ in 0..8 {
        assert!(Context::new().unwrap().replay(&g1).is_err());
    }
}
/// A stored kernel loads and runs without its source.
#[test]
fn disk_cache_round_trip() {
    let Ok(ctx) = Context::new() else { return };
    let dir = tessera_testkit::Scratch::new("metal-disk");
    let disk = crate::cache::DiskCache::new(Some(dir.to_path_buf()), Vec::new());
    let src = CHAIN_SRC.replace("add_one", "disk_add_one");
    ctx.compile_cached(&disk, &src, "disk_add_one").unwrap();
    let stored: Vec<_> = std::fs::read_dir(&*dir)
        .into_iter()
        .flatten()
        .map(|e| e.unwrap().path())
        .collect();
    if stored.is_empty() && ctx.name().contains("Paravirtual") {
        return;
    }
    assert_eq!(stored.len(), 1);
    let dev = objc2_metal::MTLCreateSystemDefaultDevice().unwrap();
    let lib = super::pipeline_cache::load(&dev, &stored[0]).unwrap();
    let k = ctx.pipeline(&lib, "disk_add_one", "disk#s").unwrap();
    let ptr = ctx.alloc(16).unwrap();
    add_step(&ctx, &k, ptr, 2.0).unwrap();
    ctx.finish().unwrap();
    assert_eq!(read_f32(&ctx, ptr), 2.0);
    ctx.free(ptr);
}
/// Tuned chunks honor barriers without exhausting the command queue.
#[test]
fn graph_replay_tuned_chunks() {
    with_metal(|ctx| {
        let ptr = ctx.alloc(16).unwrap();
        for (steps, chunks) in [(700, (8, 32)), (700, (256, 2048)), (9000, (8, 32))] {
            let g = capture_chain(&ctx, ptr, steps);
            put_f32(&ctx, ptr, 0.0);
            ctx.replay_chunks(&g, chunks).unwrap();
            ctx.finish().unwrap();
            assert_eq!(read_f32(&ctx, ptr), steps as f32);
        }
        ctx.free(ptr);
    });
}
#[test]
fn metal_queue_fence() {
    use objc2_metal::{MTLCommandQueue, MTLCreateSystemDefaultDevice, MTLDevice};
    use std::sync::Arc;
    let Ok(ctx) = Context::new() else { return };
    let f = Arc::new(QueueFence::new());
    let pin = DeviceBuffer::pinned(&ctx, 16)
        .unwrap()
        .with_fence(f.clone());
    let dev = DeviceBuffer::alloc(&ctx, 16).unwrap().with_fence(f.clone());
    let t = ctx.note_queued();
    f.mark(&ctx, t);
    let err = std::thread::spawn(move || {
        pin.download(0, &mut [0; 4]).is_err()
            && dev.download(0, &mut [0; 4]).is_err()
            && dev.read_bytes(&mut [0; 4]).is_err()
    });
    assert!(err.join().unwrap());
    ctx.finish().unwrap();
    assert!(ctx.finished_ticket() >= t && f.sync(&ctx).is_ok());
    f.mark(&ctx, ctx.note_queued());
    let (f2, c2) = (f.clone(), ctx.clone());
    std::thread::spawn(move || f2.mark(&c2, c2.note_queued()))
        .join()
        .unwrap();
    assert!(f.is_poisoned() && f.check_access(&ctx).is_err() && f.sync(&ctx).is_err());
    let d = MTLCreateSystemDefaultDevice().unwrap();
    let cmd = d.newCommandQueue().unwrap().commandBuffer().unwrap();
    assert!(super::check_cmd(&cmd).is_err());
    f.clear();
    let dev = DeviceBuffer::alloc(&ctx, 16).unwrap().with_fence(f.clone());
    let tf = ctx.note_queued();
    f.mark(&ctx, tf);
    super::fail_ticket(ctx.id(), tf);
    ctx.finish().unwrap();
    assert!(ctx.finished_ticket() < tf && dev.read_bytes(&mut [0; 4]).is_err() && f.is_poisoned());
}
#[test]
fn max_buffer_error() {
    let err = super::context::alloc_error(41_887_454_464, 41_750_000_000);
    let msg = err.to_string();
    assert!(msg.contains("41887454464") && msg.contains("41750000000") && err.is_oom());
    with_metal(|ctx| assert!(ctx.limits().max_buffer_bytes.is_some_and(|n| n > 0)));
}
/// Owned buffers stay wired from allocation until they are freed.
#[test]
fn buffers_wire_until_free() {
    with_metal(|ctx| {
        let Some(before) = ctx.wired_count() else {
            return;
        };
        let ptr = ctx.alloc(1 << 20).unwrap();
        assert_eq!(ctx.wired_count(), Some(before + 1));
        let (host, _) = ctx.pin(1 << 20).unwrap();
        assert_eq!(ctx.wired_count(), Some(before + 2));
        ctx.free(ptr);
        ctx.unpin(host);
        assert_eq!(ctx.wired_count(), Some(before));
    });
}
/// In-stream blit zero preserves ordering without draining.
#[test]
fn async_zero_ordering() {
    with_metal(|ctx| {
        let k = ctx.compile_kernel(CHAIN_SRC, "add_one").unwrap();
        let (p, mut out) = (ctx.alloc(32).unwrap(), [0u8; 32]);
        ctx.upload(p, &[0xABu8; 32]).unwrap();
        ctx.zero(p + 3, 7).unwrap();
        assert!(ctx.finish().unwrap().is_none());
        ctx.download(p, &mut out).unwrap();
        assert!(out[..3] == [0xAB; 3] && out[3..10] == [0; 7] && out[10..] == [0xAB; 22]);
        put_f32(&ctx, p, 10.0);
        add_step(&ctx, &k, p, 5.0).unwrap();
        assert!(ctx.zero(p, 4).is_ok() && ctx.zero(p, 0).is_ok() && ctx.zero(p, 64).is_err());
        add_step(&ctx, &k, p, 3.0).unwrap();
        assert!(ctx.finish().unwrap().is_some() && read_f32(&ctx, p) == 3.0);
        add_step(&ctx, &k, p, 1.0).unwrap();
        ctx.zero(p, 4).unwrap();
        assert!(ctx.finish().unwrap().is_some() && read_f32(&ctx, p) == 0.0);
        ctx.upload(p, &[0xCDu8; 32]).unwrap();
        ctx.set_concurrent(true);
        add_step(&ctx, &k, p, 2.0).unwrap();
        assert!(ctx.zero(p, 4).is_ok() && ctx.zero(p + 5, 9).is_ok());
        add_step(&ctx, &k, p, 4.5).unwrap();
        ctx.set_concurrent(false);
        assert!(ctx.finish().unwrap().is_some());
        ctx.download(p, &mut out).unwrap();
        assert!(
            f32::from_le_bytes(out[0..4].try_into().unwrap()) == 4.5
                && out[4] == 0xCD
                && out[5..14] == [0; 9]
                && out[14..] == [0xCD; 18]
        );
        let (g, tmp) = (capture_chain(&ctx, p, 4), ctx.alloc(16).unwrap());
        ctx.upload(tmp, &[0xEFu8; 16]).unwrap();
        assert!(ctx.replay(&g).is_ok() && ctx.zero(tmp, 16).is_ok());
        ctx.free(tmp);
        assert!(ctx.finish().unwrap().is_some());
        let (mut pin, mut got) = (DeviceBuffer::pinned(&ctx, 4).unwrap(), [0u8; 4]);
        add_step(&ctx, &k, p, 1.0).unwrap();
        pin.zero().unwrap();
        pin.upload(0, &[7; 4]).unwrap();
        ctx.finish().unwrap();
        pin.download(0, &mut got).unwrap();
        assert_eq!(got, [7; 4]);
        ctx.free(p);
    });
}
/// Indirect dispatch runs eager/captured grids and validates offsets.
#[test]
fn indirect_dispatch() {
    with_metal(|ctx| {
        let (k, x, grid) = (
            ctx.compile_kernel(CHAIN_SRC, "add_one").unwrap(),
            ctx.alloc(4).unwrap(),
            ctx.alloc(16).unwrap(),
        );
        let put = |g: [u32; 3]| {
            ctx.upload(grid, g.map(u32::to_le_bytes).as_flattened())
                .unwrap()
        };
        let run = |ptr| {
            let mut a = KernelArgs::new();
            a.device_ptr(x).bytes(&1.0f32.to_le_bytes());
            ctx.launch_indirect(&k, ptr, (1, 1, 1), 0, &mut a)
        };
        assert!(run(0).is_err() && run(grid + 2).is_err() && run(grid + 8).is_err());
        put([1, 1, 1]);
        run(grid).unwrap();
        let g = ctx
            .capture(CaptureOpts::default(), &mut || run(grid))
            .unwrap();
        ctx.replay(&g).unwrap();
        assert!(ctx.finish().is_ok() && read_f32(&ctx, x) == 2.0);
        put([0, 1, 1]);
        ctx.replay(&g).unwrap();
        assert!(ctx.finish().is_ok() && read_f32(&ctx, x) == 2.0);
        ctx.free(grid);
        ctx.free(x);
    });
}
