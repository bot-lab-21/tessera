use crate::p2p_mhc::{
    DEFAULT_MHC_ONE_MAX, P2P_MHC_SOURCE, P2pMhcCfg, comm_grid, format_unit, mhc_spec, rs_step,
};
use tessera_device::{Backend, Options, flatten};
use tessera_mem::DType;
use tessera_run::fuse::MhcKind;

fn bf16(x: f32) -> u16 {
    let b = x.to_bits();
    ((b.wrapping_add(0x7FFF + ((b >> 16) & 1))) >> 16) as u16
}

fn unbf16(h: u16) -> f32 {
    f32::from_bits(u32::from(h) << 16)
}

fn base_cfg() -> P2pMhcCfg {
    P2pMhcCfg {
        enable: true,
        rank: 0,
        ranks: 4,
        units: 188,
        large_grid: 16,
        collect_grid: 64,
        cross: [24 << 10, 256 << 10],
        one_max_bytes: DEFAULT_MHC_ONE_MAX,
        max_bytes: 16 << 20,
        shm: false,
        wire_fp4: 0,
        wire_i8: false,
        ce: None,
    }
}

#[test]
fn specs_and_sizing() {
    let mut count = 0u32;
    for bit in 0..45u32 {
        match mhc_spec(bit) {
            Some((e, call, need_sc)) => {
                count += 1;
                assert!(format_unit("", "BODY", &e, &call).contains(&e));
                assert_eq!(need_sc, !e.contains("_post_"));
            }
            None => assert!((15..30).contains(&bit)),
        }
    }
    assert_eq!((count, mhc_spec(45).is_none()), (30, true));
    // 512 owned rows x 5120 fit one chunk.
    for w in [DType::Fp8, DType::Bf16, DType::F32] {
        assert_eq!(rs_step(512, 5120, w, true), Some(512));
    }
    assert_eq!(rs_step(1024, 5120, DType::F32, true), Some(512));
    assert_eq!(rs_step(1000, 5120, DType::F32, true), Some(512));
    assert_eq!(rs_step(1000, 5120, DType::F32, false), Some(500));
    assert_eq!(rs_step(0, 5120, DType::Bf16, true), None);
    assert_eq!(rs_step(16, 5112, DType::Bf16, true), None);
    // Comm CTA sizing scales from 1 to collect_grid.
    assert_eq!(comm_grid(5760, 24 << 10, 16, 64, 40), 1);
    assert_eq!(comm_grid(40 << 10, 24 << 10, 16, 64, 40), 16);
    assert_eq!(comm_grid(40 << 10, 24 << 10, 16, 64, 12), 12);
    assert_eq!(comm_grid(2 << 20, 24 << 10, 16, 64, 160), 64);
    assert_eq!(comm_grid(2 << 20, 24 << 10, 16, 64, 32), 32);
}

#[test]
fn ce_wire_gates() {
    let mut cfg = base_cfg();
    for m in [1, 4, 16, 48, 80] {
        assert!(cfg.one_ok(m, 5120, DType::Fp8, MhcKind::PostRmsPre));
    }
    assert!(cfg.one_ok(48, 5120, DType::Bf16, MhcKind::PostRmsPre));
    assert!(!cfg.one_ok(80, 5120, DType::Bf16, MhcKind::PostRmsPre));
    assert!(!cfg.one_ok(1, 64, DType::Bf16, MhcKind::PostRms));
    assert!(cfg.one_ok(1, 64, DType::Bf16, MhcKind::PostMix));
    assert!(cfg.rs_ok(512, 5120, DType::Fp8) && cfg.rs_ok(512, 5120, DType::Bf16));
    // With p2p_ce=1, small decode fuses while large yields.
    cfg.ce = Some((256 << 10, true));
    assert!(cfg.one_ok(16, 5120, DType::Fp8, MhcKind::PostRmsPre));
    assert!(!cfg.one_ok(32, 5120, DType::Fp8, MhcKind::PostRmsPre));
    assert!(!cfg.rs_ok(512, 5120, DType::Fp8) && cfg.rs_ok(4, 5120, DType::Fp8));
    // Explicit wire_fp4 and wire_i8 defer RS cleanly.
    cfg.ce = None;
    cfg.wire_fp4 = 2;
    assert!(cfg.one_ok(16, 5120, DType::Fp8, MhcKind::PostRmsPre));
    assert!(!cfg.one_ok(48, 5120, DType::Fp8, MhcKind::PostRmsPre));
    assert!(!cfg.rs_ok(512, 5120, DType::Fp8) && cfg.rs_ok(512, 5120, DType::Bf16));
    (cfg.wire_fp4, cfg.wire_i8) = (0, true);
    assert!(!cfg.rs_ok(512, 5120, DType::Fp8));
    assert!(cfg.one_ok(16, 5120, DType::Fp8, MhcKind::PostRmsPre));
    cfg.enable = false;
    assert!(!cfg.one_ok(1, 5120, DType::Bf16, MhcKind::PostMix));
    assert!(!cfg.rs_ok(16, 5120, DType::Bf16));
}

#[test]
fn flattens_and_parity() {
    let opt = Options::plain(Backend::Cuda);
    let inc = |name: &str| match name {
        "mhc_common.cuh" => Some(String::new()),
        "arx_mhc_epilogue.cuh" => Some(crate::arx_mhc::MHC_EPILOGUE.to_string()),
        _ => None,
    };
    let flat = flatten("p2p_mhc.cu", P2P_MHC_SOURCE, &inc, &opt)
        .unwrap()
        .text;
    for sym in [
        "arx::am_rms_piece",
        "arx::am_post_piece",
        "arx::am_fp8_pair",
        "tessera_p2p_mhc_one_post",
        "tessera_p2p_mhc_rs_post",
    ] {
        assert!(flat.contains(sym), "missing {sym}");
    }
    for b in [
        "atomicAdd_system",
        "atomicCAS_system",
        "atom.sys",
        "red.sys",
    ] {
        assert!(!P2P_MHC_SOURCE.contains(b) && !crate::arx_mhc::MHC_EPILOGUE.contains(b));
    }
    let (ranks, rows, dim) = (4usize, 2usize, 16usize);
    let ins: Vec<Vec<u16>> = (0..ranks)
        .map(|r| {
            (0..rows * dim)
                .map(|i| bf16(((i + r * 7) % 19) as f32 * 0.05 - 0.4))
                .collect()
        })
        .collect();
    let hyp: Vec<u16> = (0..rows * 4 * dim)
        .map(|i| bf16((i % 23) as f32 * 0.03 - 0.3))
        .collect();
    let sc = [
        0.5f32, 0.2, 0.2, 0.1, 0.1, 0.5, 0.2, 0.2, 0.2, 0.1, 0.5, 0.2, 0.2, 0.2, 0.1, 0.5,
    ];
    let sp = [1.1f32, 0.9, 1.05, 0.95];
    let y: Vec<u16> = (0..rows * dim)
        .map(|i| bf16((0..ranks).fold(0.0f32, |a, r| a + unbf16(ins[r][i]))))
        .collect();
    for row in 0..rows {
        for c in 0..dim {
            let yv = unbf16(y[row * dim + c]);
            let hs = [0, 1, 2, 3].map(|s| unbf16(hyp[(row * 4 + s) * dim + c]));
            for s in 0..4 {
                let mut o = sc[s * 4 + 3] * hs[3];
                for j in (0..3).rev() {
                    o = sc[s * 4 + j].mul_add(hs[j], o);
                }
                let unfused = bf16(sp[s].mul_add(yv, o));
                let fused = bf16(sp[s].mul_add(
                    unbf16(bf16(
                        (0..ranks).fold(0.0f32, |a, r| a + unbf16(ins[r][row * dim + c])),
                    )),
                    o,
                ));
                assert_eq!(fused, unfused);
            }
        }
    }
}
