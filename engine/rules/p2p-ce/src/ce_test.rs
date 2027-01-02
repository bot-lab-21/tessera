use crate::DEFAULT_MIN_BYTES;
use crate::ce::{eligible, source};
use crate::wire::{I8_GROUP, WireCodec};
use tessera_device::{Backend, Options, flatten};
use tessera_mem::DType;

const MAX_BYTES: usize = 16 << 20;

#[test]
fn p2p_ce_flatten() {
    for codec in WireCodec::ALL {
        let max_e = codec.max_ring_elems(MAX_BYTES);
        assert!(max_e > 0 && max_e.is_multiple_of(codec.align()));
        assert!(codec.ring_bytes(max_e) <= MAX_BYTES);
    }
    assert_eq!(
        WireCodec::from_dtype(DType::Fp8, true, 0),
        Some(WireCodec::I8)
    );
    assert_eq!(
        WireCodec::from_dtype(DType::Fp8, false, 0),
        Some(WireCodec::Fp8)
    );
    assert_eq!(
        WireCodec::from_dtype(DType::Fp8, true, 1),
        Some(WireCodec::Fp4)
    );
    assert_eq!(
        WireCodec::from_dtype(DType::Fp8, false, 2),
        Some(WireCodec::Rfp4)
    );
    assert_eq!(WireCodec::I8.ring_bytes(I8_GROUP * 8), 1024 + 16);
    assert_eq!(WireCodec::Rfp4.ring_bytes(128), 64 + 16);
    assert_eq!(
        eligible(
            5,
            5 * 512 * 128,
            2,
            DType::Fp8,
            (true, 0),
            DEFAULT_MIN_BYTES
        ),
        Some((WireCodec::I8, 512 * 128))
    );
    assert_eq!(
        eligible(
            2,
            2 * 512 * 128,
            2,
            DType::Fp8,
            (false, 2),
            DEFAULT_MIN_BYTES
        ),
        Some((WireCodec::Rfp4, 512 * 128))
    );
    assert_eq!(
        eligible(5, 5 * 128, 2, DType::Fp8, (true, 0), DEFAULT_MIN_BYTES),
        None
    );
    for backend in [Backend::Cuda, Backend::Rocm] {
        let opts = Options::plain(backend);
        let flat = flatten("p2p_ce.kernel", source(), &|_| None, &opts).unwrap();
        for sym in [
            "tessera_p2p_ce_begin",
            "tessera_p2p_ce_sync",
            "tessera_p2p_ce_ack",
            "tessera_p2p_ce_drain",
            "tessera_p2p_ce_sig",
            "tessera_p2p_ce_wait",
            "tessera_p2p_ce_unpack_cols_",
            "P2P_CE_KERNELS(F32, f32)",
            "P2P_CE_KERNELS(Bf16, bf16)",
            "P2P_CE_KERNELS(F16, f16)",
            "P2P_CE_KERNELS(Fp8, fp8)",
            "P2P_CE_KERNELS(I8, i8)",
            "P2P_CE_KERNELS(Fp4, fp4)",
            "P2P_CE_KERNELS(Rfp4, rfp4)",
            "warp_bcast0",
            "__shfl(v, 0, 32)",
        ] {
            assert!(flat.text.contains(sym), "missing {sym}");
        }
        let flat_sm = flatten("sm_i8.kernel", crate::sm_i8::SOURCE, &|_| None, &opts).unwrap();
        for sym in [
            "tessera_p2p_i8_rs",
            "tessera_p2p_i8_gr",
            "warp_bcast0",
            "__shfl(v, 0, 32)",
        ] {
            assert!(flat_sm.text.contains(sym), "missing {sym}");
        }
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device with two execution lanes"]
fn lossy_rank_parity() {
    use crate::{CeConfig, P2pCe};
    use tessera_gpukit::cuda::Context;
    use tessera_gpukit::device::{Device, DeviceBuffer, cached_context};

    let ctx = cached_context::<Context>().unwrap();
    let alloc = |bytes| {
        let buf = DeviceBuffer::alloc(ctx, bytes).unwrap();
        buf.zero().unwrap();
        buf
    };
    let seq = alloc(8);
    seq.write_bytes(&1u64.to_ne_bytes()).unwrap();
    let fault = alloc(4);
    let input = |r: usize, i: usize| (i + 1 + r * 41) as f32 / 37.0;
    let src = [0, 1].map(|r| {
        let buf = alloc(1024);
        let data: Vec<_> = (0..256).flat_map(|i| input(r, i).to_ne_bytes()).collect();
        buf.write_bytes(&data).unwrap();
        buf
    });
    let to_bf16 = |x: f32| {
        let b = x.to_bits();
        ((b.wrapping_add(0x7FFF + ((b >> 16) & 1))) >> 16) as u16
    };
    let from_bf16 = |h: u16| f32::from_bits(u32::from(h) << 16);
    let make_bf16 = |pad: u64| {
        [0, 1].map(|r| {
            let buf = alloc(520);
            let data: Vec<_> = (0..256)
                .flat_map(|i| to_bf16(input(r, i)).to_ne_bytes())
                .collect();
            ctx.upload(buf.device_ptr() + pad, &data).unwrap();
            buf
        })
    };
    let (src_bf16, src_bf16_pad) = (make_bf16(0), make_bf16(8));
    let timeout = (5.0 * ctx.ticks()) as u64;
    for (prefer_i8, wire_fp4, shm) in [
        (false, 0u8, true),
        (true, 0, true),
        (false, 1, true),
        (false, 2, true),
        (false, 2, false),
    ] {
        let inbox = [alloc(6144), alloc(6144)];
        let mut table = [0; 8];
        table[..2].copy_from_slice(&[inbox[0].device_ptr(), inbox[1].device_ptr()]);
        let areas = alloc(64);
        areas
            .write_bytes(&table.map(u64::to_ne_bytes).concat())
            .unwrap();
        let ce = [0, 1].map(|rank| {
            let cfg = CeConfig {
                table,
                areas: areas.device_ptr(),
                p2p_seq: seq.device_ptr(),
                base_seq: 0,
                max_bytes: 1024,
                slot_bytes: 1024,
                ack_off: 4096,
                rank,
                ranks: 2,
                grid: 1,
                min_bytes: 0,
                prefer_i8,
                wire_fp4,
                ring_mode: false,
                ring_min_bytes: 0,
                shm,
            };
            P2pCe::open(ctx, cfg).unwrap().unwrap()
        });
        for (bf16, byte_pad) in [(false, 0u64), (true, 0), (true, 8)] {
            let (elem_b, total_b) = if bf16 { (2usize, 512usize) } else { (4, 1024) };
            let mut decoded = vec![0u8; total_b];
            for (gather, scatter) in [(false, false), (true, false), (false, true)] {
                let dst = [
                    alloc(total_b + byte_pad as usize),
                    alloc(total_b + byte_pad as usize),
                ];
                ctx.finish().unwrap();
                for r in 0..2 {
                    ctx.lanes().unwrap().select(1 + r as u8);
                    let s_ptr = match (bf16, byte_pad) {
                        (false, _) => src[r].device_ptr(),
                        (true, 0) => src_bf16[r].device_ptr(),
                        (true, p) => src_bf16_pad[r].device_ptr() + p,
                    };
                    let (from, to, f) = (s_ptr, dst[r].device_ptr() + byte_pad, fault.device_ptr());
                    let s = (128 * r, 128, 256);
                    let hit = if scatter {
                        ce[r].try_reduce_scatter(ctx, from, to, s, DType::Fp8, bf16, f, timeout)
                    } else if gather {
                        let g_from = from + (1 - r as u64) * (128 * elem_b as u64);
                        ce[r].try_gather_rows(ctx, g_from, to, s, DType::Fp8, bf16, f, timeout)
                    } else {
                        ce[r].try_all_reduce(ctx, from, to, 256, DType::Fp8, bf16, f, timeout)
                    };
                    assert!(hit.unwrap());
                    ce[r].drain_war(ctx, f, timeout).unwrap();
                }
                ctx.lanes().unwrap().select(0);
                ctx.synchronize().unwrap();
                let mut status = [0; 4];
                fault.read_bytes(&mut status).unwrap();
                assert_eq!(status, [0; 4]);
                let [a, b] = dst.map(|buf| {
                    let mut bytes = vec![0u8; total_b + byte_pad as usize];
                    buf.read_bytes(&mut bytes).unwrap();
                    bytes[byte_pad as usize..].to_vec()
                });
                assert!(a.iter().any(|&x| x != 0));
                if scatter {
                    for (r, out) in [a, b].iter().enumerate() {
                        for i in 0..128 {
                            let j = (1 - r) * 128 * elem_b + i * elem_b;
                            if bf16 {
                                let p = from_bf16(u16::from_ne_bytes(
                                    decoded[j..j + 2].try_into().unwrap(),
                                ));
                                let want = to_bf16(from_bf16(to_bf16(input(r, r * 128 + i))) + p);
                                let got =
                                    u16::from_ne_bytes(out[i * 2..i * 2 + 2].try_into().unwrap());
                                assert!(
                                    got.abs_diff(want) <= 1,
                                    "r={r} i={i} got={got:#x} want={want:#x}"
                                );
                            } else {
                                let p = f32::from_ne_bytes(decoded[j..j + 4].try_into().unwrap());
                                assert_eq!(
                                    &out[i * 4..i * 4 + 4],
                                    &(input(r, r * 128 + i) + p).to_ne_bytes()
                                );
                            }
                        }
                    }
                } else {
                    assert_eq!(
                        a, b,
                        "g={gather} bf16={bf16} pad={byte_pad} shm={shm} fp4={wire_fp4}"
                    );
                    if gather {
                        decoded = a;
                    }
                }
            }
        }
        if prefer_i8 && wire_fp4 == 0 && shm {
            let f = fault.device_ptr();
            let (wf, ft) = ((DType::Fp8, true), (f, timeout));
            let (ua, ud) = (alloc(1288), alloc(2576));
            let p0 = (ua.device_ptr(), ud.device_ptr());
            assert!(
                !ce[0]
                    .try_all_gather(ctx, p0, (644, 1288, 2), wf, ft)
                    .unwrap()
            );
            ctx.finish().unwrap();
            for (ag_rows, lw, exact) in
                [(2usize, 320usize, false), (2, 256, false), (32, 324, true)]
            {
                let (part, total) = (ag_rows * lw, ag_rows * 2 * lw);
                let ag_in = [0, 1].map(|r| {
                    let b: Vec<_> = (0..part)
                        .flat_map(|i| to_bf16(input(r, i)).to_ne_bytes())
                        .collect();
                    let buf = alloc(part * 2);
                    buf.write_bytes(&b).unwrap();
                    buf
                });
                let dst = [alloc(total * 2), alloc(total * 2)];
                for r in 0..2 {
                    ctx.lanes().unwrap().select(1 + r as u8);
                    let p = (ag_in[r].device_ptr(), dst[r].device_ptr());
                    assert!(
                        ce[r]
                            .try_all_gather(ctx, p, (part, total, ag_rows), wf, ft)
                            .unwrap()
                    );
                    ce[r].drain_war(ctx, f, timeout).unwrap();
                }
                ctx.lanes().unwrap().select(0);
                ctx.synchronize().unwrap();
                let [ga, gb] = dst.map(|b| {
                    let mut v = vec![0u8; total * 2];
                    b.read_bytes(&mut v).unwrap();
                    v
                });
                assert_eq!(ga, gb);
                let mut saw_diff = false;
                for (row, r, c) in (0..ag_rows)
                    .flat_map(|row| (0..2).flat_map(move |r| (0..lw).map(move |c| (row, r, c))))
                {
                    let i = (row * 2 * lw + r * lw + c) * 2;
                    let (gb, wb) = (
                        u16::from_ne_bytes([ga[i], ga[i + 1]]),
                        to_bf16(input(r, row * lw + c)),
                    );
                    if exact {
                        assert_eq!(gb, wb);
                    } else {
                        saw_diff |= gb != wb;
                        let (g, w) = (from_bf16(gb), from_bf16(wb));
                        assert!((g - w).abs() <= 0.25 + 0.07 * w.abs());
                    }
                }
                assert_eq!(saw_diff, !exact, "rows={ag_rows} lw={lw}");
            }
        }
    }
}
