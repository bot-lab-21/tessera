use super::shard::scatter_packed_shards;
use crate::ple_test::row;
use crate::{PleConfig, PleRowFormat, PleStore, Row};
use tessera_graph::{Bf16, E4M3};
use tessera_mem::{form::Form, ple::FP8_ROW96_BF16};
use tessera_testkit::Scratch;
fn make_table(
    path: std::path::PathBuf,
    fmt: PleRowFormat,
    (h, ph, dim, cache, t): (usize, usize, usize, usize, usize),
    scale_off: Option<u64>,
) -> crate::PleTable {
    let dt = t as i64 * 2;
    let mut tbl = PleConfig::direct(path.clone(), 0, fmt, h * ph, dim, cache)
        .tables
        .pop()
        .unwrap();
    if let Some(off) = scale_off {
        tbl.shards = vec![crate::PleShard::new(path, 0, (h * ph) as u64).with_scale_offset(off)];
    }
    tbl.multipliers = vec![101 + dt, 211 + dt, 307 + dt];
    tbl.offsets = (0..h as i64).map(|k| k * ph as i64).collect();
    tbl.vocab_sizes = vec![ph as i64; h];
    tbl
}
fn open(c: &PleConfig) -> PleStore {
    PleStore::open(c.clone()).unwrap()
}
fn mk_rows(k: u32) -> Vec<Row> {
    (0..k).map(|i| row(0, (i * 7 + 3) % 64, i)).collect()
}
fn check_shard(cfg: &PleConfig, r7: &[Row], w: usize, want: &[f32], form: &dyn Form) {
    let parts: Vec<_> = (0..w)
        .map(|rk| {
            let mut r = open(cfg);
            r.set_rank_shard(rk, w);
            r.fill_packed_shard(r7, 7, rk, w).unwrap()
        })
        .collect();
    let ps = open(cfg);
    let (meta, rb) = ps.packed_layout();
    assert_eq!(
        form.unpack_all(&scatter_packed_shards(meta, &parts, (7, 8), rb, w).unwrap()),
        want
    );
}
type Case<'a> = (u32, usize, Option<(usize, usize)>, Option<&'a [u32]>);
fn check_cases(cfg: &PleConfig, rb: usize, form: &dyn Form, extra: &[Case<'_>], recycle: bool) {
    let rev: &[u32] = &[7, 6, 5, 4, 3, 2, 1, 0];
    let base = [
        (1, 1, None, None),
        (7, 8, None, None),
        (8, 8, None, Some(rev)),
        (64, 64, Some((32, 64)), None),
        (3, 8, Some((4, 8)), None),
    ];
    let (mut rs, mut ps, mut par_ptr) = (open(cfg), open(cfg), 0usize);
    ps.set_packed_prefetch(true);
    for (ci, &(k, filled, own, inv)) in base.iter().chain(extra).enumerate() {
        let rows = mk_rows(k);
        if k == 64 {
            ps.set_hint(rows.clone());
            ps.start_hint_owned(|x| x, |_| own);
        }
        let want = rs.fill_owned_inv(&rows, filled, own, inv).unwrap();
        let mut raw = ps.fill_packed(&rows, filled, own, inv).unwrap();
        assert_eq!(raw.len(), own.map_or(filled, |(a, b)| b - a) * rb);
        let ptr = raw.as_ptr() as usize;
        if recycle && ci == 5 {
            par_ptr = ptr;
        }
        assert!(!recycle || ((ci != 6 || ptr != par_ptr) && (ci != 7 || ptr == par_ptr)));
        let (got, wf) = (form.unpack_all(&raw), want.floats().unwrap());
        assert!(got.iter().zip(wf).all(|(a, b)| a.to_bits() == b.to_bits()));
        if recycle {
            raw.fill(0xFF);
            ps.recycle_packed(raw);
        }
    }
}
#[test]
fn fp8_row_packed_parity() {
    let (dir, h, dim, stride, n) = (Scratch::new("ple-fp8-packed"), 16, 96, 128, 80);
    let fmt = PleRowFormat::Fp8RowScale { stride };
    let mut cfg = PleConfig::direct(dir.join("l0.bin"), 0, fmt, n, dim, 32);
    cfg.tables.clear();
    for t in 0..4usize {
        let (path, mut raw) = (dir.join(format!("l{t}.bin")), vec![0u8; n * stride]);
        for r in 0..n {
            let (o, b) = (
                r * stride,
                ((r % 7) as f32 - 3.0) * 0.05 + 0.02 * (t + 1) as f32,
            );
            for d in 0..dim {
                raw[o + d] = E4M3::from((((r * 17 + d * 7 + t * 5) % 31) as f32 - 15.0) * 0.25).0;
            }
            let s = if r % 9 == 0 { 0.0 } else { b };
            raw[o + dim..o + dim + 2].copy_from_slice(&Bf16::from(s).0.to_le_bytes());
        }
        std::fs::write(&path, &raw).unwrap();
        cfg.tables
            .push(make_table(path, fmt, (h, 5, dim, 32, t), None));
    }
    let ps = open(&cfg);
    assert!(cfg.packed_form() == Some("fp8_row96_bf16") && ps.packed_row_bytes() == 6272);
    check_cases(
        &cfg,
        6272,
        &FP8_ROW96_BF16,
        &[(4096, 4096, None, None)],
        false,
    );
    let r7 = mk_rows(7);
    let w8 = open(&cfg).fill(&r7, 8).unwrap();
    check_shard(&cfg, &r7, 2, w8.floats().unwrap(), &FP8_ROW96_BF16);
    let base_b = cfg.host_bytes();
    cfg.set_cache_rows(0);
    assert_eq!(cfg.host_bytes(), base_b);
    cfg.set_cache_rows(1024);
    assert!(cfg.tables.iter().all(|t| t.cache_rows == Some(128)));
    cfg.set_cache_mib(1);
    assert!(cfg.host_bytes() <= (1 << 20));
}
#[test]
fn e8m0_bf16_packed() {
    let bf16 = tessera_mem::form::named("bf16").unwrap();
    let (dir, h, dim, ph) = (Scratch::new("ple-e8m0-bf16"), 8usize, 64usize, 11usize);
    let (tot, dl, sl, rb) = (h * ph, h * ph * dim, h * ph * (dim / 32), 2 * h * dim * 2);
    let (fmt, fp4) = (PleRowFormat::Fp8E8m0Group32, PleRowFormat::Fp4E8m0Group32);
    let mut cfg = PleConfig::direct(dir.join("e0.bin"), 0, fmt, tot, dim, 16);
    cfg.tables.clear();
    for t in 0..2usize {
        let mut raw: Vec<u8> = (0..dl)
            .map(|i| ((i * 37 + t * 19 + 13) % 120) as u8)
            .collect();
        raw.extend((0..sl).map(|i| if i.is_multiple_of(29) { i % 10 } else { 118 + i % 17 } as u8));
        let p = dir.join(format!("e{t}.bin"));
        std::fs::write(&p, &raw).unwrap();
        cfg.tables
            .push(make_table(p, fmt, (h, ph, dim, 16, t), Some(dl as u64)));
    }
    let ps = open(&cfg);
    assert!(cfg.packed_form() == Some("bf16") && ps.packed_row_bytes() == rb);
    assert_eq!(ps.packed_layout().0, &[(h, dim * 2), (h, dim * 2)]);
    let pinv: &[u32] = &[5, 1, 7, 3, 0];
    let extra = [
        (1024, 1024, None, None),
        (8, 8, None, None),
        (1024, 1024, None, None),
        (5, 8, None, Some(pinv)),
    ];
    check_cases(&cfg, rb, bf16, &extra, true);
    let (r7, w8) = (mk_rows(7), open(&cfg).fill(&mk_rows(7), 8).unwrap());
    for w in [2usize, 4] {
        check_shard(&cfg, &r7, w, w8.floats().unwrap(), bf16);
    }
    // Fp4E8m0Group32 stays unpacked with f32 recycle isolation.
    let (fp4_p, fp4_dl) = (dir.join("fp4.bin"), tot * (dim / 2));
    let mut fraw: Vec<u8> = (0..fp4_dl).map(|i| (i * 29 + 11) as u8).collect();
    fraw.extend((0..sl).map(|i| (120 + i % 15) as u8));
    std::fs::write(&fp4_p, &fraw).unwrap();
    let ftbl = make_table(fp4_p, fp4, (h, ph, dim, 16, 0), Some(fp4_dl as u64));
    let fcfg = PleConfig::single(ftbl, 0, dim, 16);
    let (mut fref, mut fst, big, sm) = (open(&fcfg), open(&fcfg), mk_rows(256), mk_rows(4));
    let wb = fref.fill(&big, 256).unwrap();
    let f0 = fst.fill_owned_inv(&big, 256, None, None).unwrap();
    assert!(fcfg.packed_form().is_none() && f0.floats().unwrap() == wb.floats().unwrap());
    let fptr = f0.floats().unwrap().as_ptr() as usize;
    fst.recycle_f32(f0.into_f32().unwrap());
    let fsm = fst.fill_owned_inv(&sm, 4, None, None).unwrap();
    let f1 = fst.fill_owned_inv(&big, 256, None, None).unwrap();
    assert!(fsm.floats().unwrap().as_ptr() as usize != fptr);
    assert!(
        f1.floats().unwrap().as_ptr() as usize == fptr
            && f1.floats().unwrap() == wb.floats().unwrap()
    );
}
