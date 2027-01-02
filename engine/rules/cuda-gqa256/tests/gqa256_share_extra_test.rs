//! Shared-KV FP8 GQA-256 NaN-isolation and split-K tests.

mod common;

use common::qsa::{
    QsaSpec, ShareRun, base_fp8_dev, has_fp8_mma, ones_idx, pack_qsa_feeds, qsa_gqa256_graph,
    share_dev, share_dev_splits, unit_kn,
};
use common::{SKIP, assert_close, snap_fp8};
use std::collections::BTreeMap;
use tessera_attention as _;
use tessera_cuda_attention as _;
use tessera_cuda_gqa256 as _;
use tessera_cuda_rocm_qsa as _;
use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, U32_FORM};
use tessera_lower::{Compute, Output, Pins, Plan, kept, lower};
use tessera_rule_cases::testing::cuda::{cuda_dev, cuda_runs, find_step, with_knobs};
use tessera_run::open;
use tessera_testkit::{Noise, fill};

#[test]
fn gqa256_share_nan_isolation() {
    // E4M3 NaN must not leak across rows, slots, or tiles.
    let (rows, heads) = (8usize, 16usize);
    let sizes = [(Seqs, 3), (Context, 128), (Rows, rows as u64)];
    let g = qsa_gqa256_graph(QsaSpec::basic(3, 128, rows as u64, heads as u64, 128));
    let kn = unit_kn();
    let (pos_nan, neg_nan) = (f32::from_bits(0x7FC0_0000), f32::from_bits(0xFFC0_0000));
    let nan_dims = [0usize, 1, 7, 17, 128, 255];
    let mut noise = Noise(0x9A9_1501);
    let mut make_step =
        |slot_ids: Vec<u32>, pos_ids: Vec<u32>, v_nan: &[(usize, f32)], k_nan: &[(usize, f32)]| {
            let mut draw =
                |i: usize| fill(&g, &g.entries[0].inputs[i].ty, &sizes, &mut noise).unwrap();
            let q = draw(0);
            let mut kv = [
                snap_fp8(draw(1)).floats().unwrap().to_vec(),
                snap_fp8(draw(2)).floats().unwrap().to_vec(),
            ];
            for (buf, spec) in kv.iter_mut().zip([k_nan, v_nan]) {
                for &(r, val) in spec {
                    for kh in 0..2usize {
                        for &d in &nan_dims {
                            buf[(r * 2 + kh) * 256 + d] = val;
                        }
                    }
                }
            }
            let (iq, ik) = ones_idx(rows);
            pack_qsa_feeds(
                [
                    q,
                    Tensor::f32(vec![rows, 2, 256], std::mem::take(&mut kv[0])),
                    Tensor::f32(vec![rows, 2, 256], std::mem::take(&mut kv[1])),
                    iq,
                    ik,
                ],
                slot_ids,
                pos_ids,
            )
        };

    let mut runs = Vec::new();
    // Slot 0: +NaN V at 4..8, clean tile 1.
    runs.push(make_step(
        vec![0; rows],
        (0..8).collect(),
        &[(4, pos_nan), (5, pos_nan), (6, pos_nan), (7, pos_nan)],
        &[],
    ));
    for (slot, cs) in [(0u32, 1u32..6), (1, 0..6), (2, 0..5)] {
        for c in cs {
            runs.push(make_step(
                vec![slot; rows],
                (c * 8..(c + 1) * 8).collect(),
                &[],
                &[],
            ));
        }
    }
    // Slot 2: -NaN V at 40..44, +NaN K at 44..48.
    runs.push(make_step(
        vec![2; rows],
        (40..48).collect(),
        &[(0, neg_nan), (1, neg_nan), (2, neg_nan), (3, neg_nan)],
        &[(4, pos_nan), (5, pos_nan), (6, pos_nan), (7, pos_nan)],
    ));
    // Mixed query batch: even rows clean, odd rows poisoned.
    runs.push(make_step(
        vec![0, 0, 1, 2, 1, 2, 2, 2],
        vec![3, 47, 39, 43, 47, 47, 38, 42],
        &[],
        &[],
    ));
    let refs: Vec<&[Tensor]> = runs.iter().map(|r| r.as_slice()).collect();
    let row_elems = heads * 256;
    let pins = Pins::default().kept(FP8_FORM).outputs(F32_FORM);

    for settings in cuda_runs().into_iter().filter(has_fp8_mma) {
        let ctx_run = ShareRun {
            graph: &g,
            sizes: &sizes,
            settings: &settings,
            kn: &kn,
        };
        let base_dev = base_fp8_dev(&settings, pins.clone());
        let want = ctx_run.run(&base_dev, false, &refs, "tessera_gqa256_attend_fp8");
        let want_f32 = want[0].floats().unwrap();
        for sr in [2usize, 4, 8] {
            for splits in [1usize, 2] {
                let dev = share_dev_splits(&settings, pins.clone(), sr, splits);
                let entry = format!("tessera_gqa256_attend_fp8_share{sr}");
                let got = ctx_run.run(&dev, false, &refs, &entry);
                let got_f32 = got[0].floats().unwrap();
                for r in [0usize, 2, 4, 6] {
                    let g_row = &got_f32[r * row_elems..(r + 1) * row_elems];
                    let tag = format!("nan share{sr} s={splits} r={r}");
                    assert!(g_row.iter().all(|v| v.is_finite()), "{tag}: NaN leak");
                    let w_row = &want_f32[r * row_elems..(r + 1) * row_elems];
                    assert_close(&tag, g_row, w_row, 3.5e-2);
                }
                for r in [1usize, 3, 5, 7] {
                    let g_row = &got_f32[r * row_elems..(r + 1) * row_elems];
                    for &d in &nan_dims {
                        assert!(
                            g_row[d].is_nan(),
                            "share{sr} s={splits} r={r} d={d}: expected NaN"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn gqa256_share_splitk() {
    // Split-K parity: ring wraparound, empty splits, F32/BF16, dense/paged16.
    let (ctx, rows, heads, budget) = (800usize, 16usize, 16usize, 800u32);
    let sizes = [(Seqs, 1), (Context, ctx as u64), (Rows, rows as u64)];
    let spec = QsaSpec::basic(1, ctx as u64, rows as u64, heads as u64, budget);
    let (g, kn) = (qsa_gqa256_graph(spec), unit_kn());
    let mut noise = Noise(0x5B17_C0DE);
    let runs: Vec<[Tensor; 7]> = (0..ctx / rows)
        .map(|c| {
            let mut draw =
                |i: usize| fill(&g, &g.entries[0].inputs[i].ty, &sizes, &mut noise).unwrap();
            let [q, k, v] = [draw(0), snap_fp8(draw(1)), snap_fp8(draw(2))];
            let (iq, ik) = ones_idx(rows);
            let pos = ((c * rows) as u32..((c + 1) * rows) as u32).collect();
            pack_qsa_feeds([q, k, v, iq, ik], vec![0; rows], pos)
        })
        .collect();
    let full: Vec<&[Tensor]> = runs.iter().map(|r| r.as_slice()).collect();
    let short = [runs[0].as_slice()];
    let pins_f32 = Pins::default().kept(FP8_FORM).outputs(F32_FORM);
    let pins_bf16 = Pins::default().kept(FP8_FORM).outputs(BF16_FORM);

    for settings in cuda_runs().into_iter().filter(has_fp8_mma) {
        let ctx_run = ShareRun {
            graph: &g,
            sizes: &sizes,
            settings: &settings,
            kn: &kn,
        };
        let base_dev = base_fp8_dev(&settings, pins_f32.clone());
        let want_full = ctx_run.run(&base_dev, false, &full, "tessera_gqa256_attend_fp8");
        let want_short = ctx_run.run(&base_dev, false, &short, "tessera_gqa256_attend_fp8");
        for sr in [2usize, 4, 8] {
            let entry = format!("tessera_gqa256_attend_fp8_share{sr}");
            for (splits, pins, tag, layout) in [
                (2usize, pins_f32.clone(), "dense_f32", kept::DENSE),
                (3usize, pins_bf16.clone(), "paged16_bf16", &kept::PAGED16),
                (4usize, pins_bf16.clone(), "dense_bf16", kept::DENSE),
            ] {
                let mut dev = share_dev_splits(&settings, pins, sr, splits);
                dev.kept = layout;
                let got = ctx_run.run(&dev, tag.starts_with("paged16"), &full, &entry);
                let label = format!("splitk share{sr} s={splits} {tag}");
                let out = got[0].view().to_f32().unwrap();
                assert_close(&label, &out, want_full[0].floats().unwrap(), 3.5e-2);
            }
            let dev_empty = share_dev_splits(&settings, pins_bf16.clone(), sr, 8);
            let got = ctx_run.run(&dev_empty, false, &short, &entry);
            let out = got[0].view().to_f32().unwrap();
            let want = want_short[0].floats().unwrap();
            assert_close(&format!("splitk_empty share{sr}"), &out, want, 3.5e-2);
        }
    }
}

fn prep_ref(ins: [&[u32]; 3], p: usize, keys: u32, r: usize) -> Vec<Vec<(u32, u32)>> {
    let ([ids, sl, pos], sh, mut out) = (ins, if r <= 4 { 30u32 } else { 29u32 }, Vec::new());
    for g in 0..sl.len().div_ceil(r) {
        let (mut ls, mut m) = (Vec::new(), BTreeMap::<(u32, u32), u32>::new());
        for ri in 0..r {
            let row = g * r + ri;
            let Some(&s) = sl.get(row) else { break };
            if !ls.contains(&s) {
                ls.push(s);
            }
            let li = ls.iter().position(|&x| x == s).unwrap() as u32;
            let lim = pos[row].saturating_add(1).min(keys);
            for &c in &ids[row * p..(row + 1) * p] {
                if c < lim {
                    *m.entry((li, c >> 2)).or_insert(0) |= 1u32 << (ri * 4 + (c & 3) as usize);
                }
            }
        }
        let grp = m.into_iter().map(|((l, b), v)| ((l << sh) | b, v));
        out.push(grp.collect());
    }
    out
}

fn isolate_prep(plan: &Plan) -> (Plan, usize, usize) {
    let mut st = find_step(plan, "fast_gqa256_share_prep").clone();
    let sz = st.kernel.sizes();
    let (off, cap, mut bufs) = (sz[0].div_ceil(sz[2]).next_multiple_of(4), sz[3], Vec::new());
    for (i, s) in st.reads.iter_mut().chain(Some(&mut st.write)).enumerate() {
        (s.buffer, s.offset, s.form) = (i as u32, 0, U32_FORM);
        bufs.push(s.bytes());
    }
    let (slot, shape, mut iso) = (st.write, vec![st.write.len], Plan::default());
    (iso.id, iso.buffers, iso.inputs) = (Plan::fresh(), bufs, st.reads.clone());
    (iso.outputs, iso.steps) = (vec![Output { slot, shape }], vec![st]);
    (iso, off, cap)
}

#[test]
fn gqa256_share_256k_prep() {
    // Multi-window 256K and >1M prep parity with edge cases.
    let (rows, budget, picks) = (11usize, 128u32, 131usize);
    let slots = vec![0u32, 0, 1, 0, 1, 0, 0, 0, 1, 1, 0];
    let pins = Pins::default().kept(FP8_FORM).outputs(BF16_FORM);
    for ctx in [270_000u32, 1_200_000u32] {
        let mut pos = vec![ctx - 1; rows];
        (pos[1], pos[3], pos[4], pos[5]) = (ctx - 5, 0, 10, ctx - 9);
        let mut ids = vec![SKIP; rows * picks];
        (ids[3 * picks], ids[4 * picks], ids[4 * picks + 1]) = (0, 0x8000_0000, 11);
        for r in [0usize, 1, 2, 5, 6, 7, 8, 9, 10] {
            let row = &mut ids[r * picks..(r + 1) * picks];
            for w in 0..20u32 {
                let (b, at) = (((19 - w) * ((ctx - 32) / 20)) & !3u32, (w as usize) * 4);
                row[at..at + 4].copy_from_slice(&[b, b + 1, b + 2, b + 3]);
            }
            let (d0, d1, hi) = (row[0], row[4], (ctx - 12) & !3);
            row[80..86].copy_from_slice(&[d0, d1, 0x8000_0000, ctx + 17, pos[r] + 1, hi]);
        }
        let g = qsa_gqa256_graph(QsaSpec::basic(2, ctx as u64, rows as u64, 16, budget));
        let sz = [(Seqs, 2), (Context, ctx as u64), (Rows, rows as u64)];
        let (t0, t1, t2) = (
            Tensor::u32(vec![rows, picks], ids.clone()),
            Tensor::u32(vec![rows], slots.clone()),
            Tensor::u32(vec![rows], pos.clone()),
        );
        let vs = [t0.view(), t1.view(), t2.view()];
        for (sr, mode) in [(2usize, 1), (4, 2), (8, 3)] {
            let want = prep_ref([&ids, &slots, &pos], picks, ctx, sr);
            let k = ["splits=1", &format!("share_mode={mode}")];
            let d = cuda_dev("sm_121", Compute::Bf16).pinned(pins.clone());
            let p = lower(&g, 0, &sz, &with_knobs(d, "fast_gqa256_attend", &k)).unwrap();
            assert!(want[0].len() >= 20 && isolate_prep(&p).0.steps.len() == 1);
            for s in cuda_runs().into_iter().filter(has_fp8_mma) {
                let p = lower(&g, 0, &sz, &share_dev(&s, pins.clone(), sr)).unwrap();
                let (iso, off, cap) = isolate_prep(&p);
                let out = open(iso, &s).unwrap().run(&vs).unwrap();
                let raw = out[0].indices().unwrap();
                for (grp, exp) in want.iter().enumerate() {
                    let sl = &raw[off + grp * cap * 2..];
                    let ok = exp
                        .iter()
                        .enumerate()
                        .all(|(i, &(k, m))| (sl[i * 2] as u32, sl[i * 2 + 1] as u32) == (k, m));
                    assert!(raw[grp] == exp.len() && ok, "ctx={ctx} sr={sr} g={grp}");
                }
            }
        }
    }
}
