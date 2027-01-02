//! Lossless direct copy-engine gather-rows CUDA parity tests.

#![cfg(feature = "cuda")]

use tessera_gpukit::cuda::Context;
use tessera_gpukit::device::{CaptureOpts, Device, DeviceBuffer, cached_context, capture, graphs};
use tessera_mem::DType;
use tessera_p2p_ce::{CeConfig, P2pCe};

fn encode_elem(x: f32, bf16: bool) -> Vec<u8> {
    if bf16 {
        let b = x.to_bits();
        let h = ((b.wrapping_add(0x7FFF + ((b >> 16) & 1))) >> 16) as u16;
        h.to_ne_bytes().to_vec()
    } else {
        x.to_ne_bytes().to_vec()
    }
}

struct Group {
    _inboxes: Vec<DeviceBuffer<Context>>,
    _areas: DeviceBuffer<Context>,
    _seq: DeviceBuffer<Context>,
    fault: DeviceBuffer<Context>,
    ce: Vec<P2pCe<Context>>,
}

fn open_group(
    ctx: &Context,
    nr: usize,
    slot_bytes: usize,
    grid: u32,
    (prefer_i8, ring_mode, ring_min_bytes, shm): (bool, bool, usize, bool),
) -> Group {
    let alloc = |bytes| {
        let buf = DeviceBuffer::alloc(ctx, bytes).unwrap();
        buf.zero().unwrap();
        buf
    };
    let seq = alloc(8);
    seq.write_bytes(&1u64.to_ne_bytes()).unwrap();
    let fault = alloc(4);
    let ack_off = (nr * 2 * slot_bytes) as u64;
    let inboxes: Vec<_> = (0..nr).map(|_| alloc(ack_off as usize + 2048)).collect();
    let mut table = [0u64; 8];
    for (r, b) in inboxes.iter().enumerate() {
        table[r] = b.device_ptr();
    }
    let areas = alloc(64);
    areas
        .write_bytes(&table.map(u64::to_ne_bytes).concat())
        .unwrap();
    let base = CeConfig {
        rank: 0,
        ranks: nr as u32,
        grid,
        min_bytes: 0,
        prefer_i8,
        wire_fp4: 0,
        ring_mode,
        ring_min_bytes,
        shm,
        max_bytes: slot_bytes,
        slot_bytes,
        ack_off,
        base_seq: 0,
        p2p_seq: seq.device_ptr(),
        areas: areas.device_ptr(),
        table,
    };
    let ce: Vec<_> = (0..nr as u32)
        .map(|rank| {
            P2pCe::open(ctx, CeConfig { rank, ..base })
                .unwrap()
                .unwrap()
        })
        .collect();
    Group {
        _inboxes: inboxes,
        _areas: areas,
        _seq: seq,
        fault,
        ce,
    }
}

fn check_exact_gather(nr: usize, slice: usize, ring_mode: bool, shm: bool) {
    let ctx = cached_context::<Context>().unwrap();
    let alloc = |bytes| {
        let buf = DeviceBuffer::alloc(ctx, bytes).unwrap();
        buf.zero().unwrap();
        buf
    };
    let grp = open_group(ctx, nr, 1024, 1, (false, ring_mode, 0, shm));
    let timeout = (5.0 * ctx.ticks()) as u64;
    let f = grp.fault.device_ptr();
    for (wire, bf16) in [(DType::F32, false), (DType::Bf16, true)] {
        let elem_b = if bf16 { 2usize } else { 4 };
        let (slice_b, total_b) = (slice * elem_b, nr * slice * elem_b);
        let raw: Vec<Vec<u8>> = (0..nr)
            .map(|r| {
                (0..slice)
                    .flat_map(|i| encode_elem((i + 1 + r * 53) as f32 / 19.0, bf16))
                    .collect()
            })
            .collect();
        let want: Vec<u8> = raw.iter().flat_map(|v| v.iter().copied()).collect();
        let srcs: Vec<_> = raw
            .iter()
            .map(|bytes| {
                let b = alloc(slice_b);
                b.write_bytes(bytes).unwrap();
                b
            })
            .collect();
        for in_place in [false, true] {
            let dst: Vec<_> = (0..nr).map(|_| alloc(total_b)).collect();
            if in_place {
                for r in 0..nr {
                    ctx.copy_d2d(
                        dst[r].device_ptr() + (r * slice_b) as u64,
                        srcs[r].device_ptr(),
                        slice_b,
                    )
                    .unwrap();
                }
            }
            ctx.finish().unwrap();
            for r in 0..nr {
                ctx.lanes().unwrap().select(1 + r as u8);
                let g_from = if in_place {
                    dst[r].device_ptr() + (r * slice_b) as u64
                } else {
                    srcs[r].device_ptr()
                };
                assert!(
                    grp.ce[r]
                        .try_gather_rows(
                            ctx,
                            g_from,
                            dst[r].device_ptr(),
                            (slice * r, slice, nr * slice),
                            wire,
                            bf16,
                            f,
                            timeout,
                        )
                        .unwrap()
                );
                grp.ce[r].drain_war(ctx, f, timeout).unwrap();
            }
            ctx.lanes().unwrap().select(0);
            ctx.synchronize().unwrap();
            let mut status = [0u8; 4];
            grp.fault.read_bytes(&mut status).unwrap();
            assert_eq!(status, [0; 4]);
            for buf in &dst {
                let mut got = vec![0u8; total_b];
                buf.read_bytes(&mut got).unwrap();
                assert_eq!(
                    got, want,
                    "nr={nr} ring={ring_mode} shm={shm} bf16={bf16} ip={in_place}"
                );
            }
        }
    }
}

#[test]
#[ignore = "requires a CUDA device with multiple execution lanes"]
fn exact_gather_parity() {
    check_exact_gather(2, 128, false, true);
    check_exact_gather(2, 128, false, false);
    check_exact_gather(3, 320, true, false);
}

#[test]
#[ignore = "requires a CUDA device with multiple execution lanes"]
fn pipe_graph_parity() {
    let ctx = cached_context::<Context>().unwrap();
    let alloc = |bytes| {
        let buf = DeviceBuffer::alloc(ctx, bytes).unwrap();
        buf.zero().unwrap();
        buf
    };
    let (nr, slice) = (4usize, 6_291_456usize);
    let total = nr * slice;
    let slot_bytes = 8 << 20;
    let timeout = (5.0 * ctx.ticks()) as u64;
    let val = |r: usize, i: usize| ((i % 97) as f32 - 48.0) * 0.02 + (r as f32 + 1.0) * 0.15;
    let raw_full: Vec<Vec<u8>> = (0..nr)
        .map(|r| {
            (0..total)
                .flat_map(|i| encode_elem(val(r, i), true))
                .collect()
        })
        .collect();
    let full_bufs: Vec<_> = raw_full
        .iter()
        .map(|v| {
            let b = alloc(v.len());
            b.write_bytes(v).unwrap();
            b
        })
        .collect();
    let from_bf16 = |b: &[u8], i: usize| {
        f32::from_bits(u32::from(u16::from_ne_bytes([b[2 * i], b[2 * i + 1]])) << 16)
    };
    for (ring_mode, ring_min_bytes) in [(true, 0usize), (false, 0), (true, 16 << 20)] {
        let grp = open_group(
            ctx,
            nr,
            slot_bytes,
            2,
            (true, ring_mode, ring_min_bytes, false),
        );
        let rs_out: Vec<_> = (0..nr).map(|_| alloc(slice * 2)).collect();
        let gr_out: Vec<_> = (0..nr).map(|_| alloc(total * 2)).collect();
        let f = grp.fault.device_ptr();
        let run_step = |c: &Context| -> Result<(), tessera_gpukit::Error> {
            for r in 0..nr {
                c.lanes().unwrap().select(1 + r as u8);
                assert!(
                    grp.ce[r]
                        .try_reduce_scatter(
                            c,
                            full_bufs[r].device_ptr(),
                            rs_out[r].device_ptr(),
                            (r * slice, slice, total),
                            DType::Fp8,
                            true,
                            f,
                            timeout,
                        )
                        .unwrap()
                );
                assert!(
                    grp.ce[r]
                        .try_gather_rows(
                            c,
                            rs_out[r].device_ptr(),
                            gr_out[r].device_ptr(),
                            (r * slice, slice, total),
                            DType::Fp8,
                            true,
                            f,
                            timeout,
                        )
                        .unwrap()
                );
                grp.ce[r].drain_war(c, f, timeout).unwrap();
            }
            c.lanes().unwrap().select(0);
            Ok(())
        };
        run_step(ctx).unwrap();
        ctx.synchronize().unwrap();
        let mut status = [0u8; 4];
        grp.fault.read_bytes(&mut status).unwrap();
        assert_eq!(status, [0u8; 4], "fault ring={ring_mode}");
        let mut got_gr = vec![0u8; total * 2];
        gr_out[0].read_bytes(&mut got_gr).unwrap();
        for (r, buf) in gr_out.iter().enumerate().skip(1) {
            let mut peer = vec![0u8; total * 2];
            buf.read_bytes(&mut peer).unwrap();
            assert_eq!(peer, got_gr, "rank {r} mismatch ring={ring_mode}");
        }
        for i in (0..total).step_by(4099) {
            let want: f32 = (0..nr).map(|r| val(r, i)).sum();
            let got = from_bf16(&got_gr, i);
            assert!((got - want).abs() <= 0.15, "i={i} got={got} want={want}");
        }
        if ring_mode && ring_min_bytes == 0 {
            let lanes = ctx.lanes().unwrap();
            let ev_start = lanes.new_event().unwrap();
            let ev_end: Vec<_> = (0..nr).map(|_| lanes.new_event().unwrap()).collect();
            for buf in &gr_out {
                buf.zero().unwrap();
            }
            ctx.synchronize().unwrap();
            let graph = capture(
                ctx,
                CaptureOpts::default(),
                || -> Result<(), tessera_gpukit::Error> {
                    lanes.sync_event(0, ev_start, false)?;
                    for r in 0..nr {
                        lanes.sync_event(1 + r as u8, ev_start, true)?;
                    }
                    run_step(ctx)?;
                    for (r, &ev) in ev_end.iter().enumerate() {
                        lanes.sync_event(1 + r as u8, ev, false)?;
                        lanes.sync_event(0, ev, true)?;
                    }
                    Ok(())
                },
            )
            .unwrap();
            for _ in 0..2 {
                graphs(ctx).unwrap().replay(&graph).unwrap();
            }
            ctx.synchronize().unwrap();
            grp.fault.read_bytes(&mut status).unwrap();
            assert_eq!(status, [0u8; 4], "graph fault");
            let mut graph_gr = vec![0u8; total * 2];
            gr_out[0].read_bytes(&mut graph_gr).unwrap();
            assert_eq!(graph_gr, got_gr, "graph replay mismatch");
            lanes.drop_event(ev_start);
            for ev in ev_end {
                lanes.drop_event(ev);
            }
        }
    }
}
