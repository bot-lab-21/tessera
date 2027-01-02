use crate::ple_test::{fill_r, ngram_tbl, ple_table, row as r};
use crate::{PleRowFormat, PleShard};
use tessera_testkit::Scratch;
#[test]
fn warm_cache_hits() {
    let (_dir, mut cfg) = ple_table("ple-warm");
    cfg.stop_at_eos = false;
    cfg.cache_rows = 256;
    // Simulate rejected drafts at pos 2, 3 left in history.
    let prev = [r(0, 10, 0), r(0, 20, 1), r(0, 30, 2), r(0, 40, 3)];
    let wrong = [r(0, 99, 2), r(0, 88, 3)];
    let actual = [r(0, 55, 2), r(0, 66, 3), r(0, 77, 4)];
    let mut clean = crate::PleStore::open(cfg.clone()).unwrap();
    clean.fill(&prev, 4).unwrap();
    let want = fill_r(&mut clean, &actual, 3);
    // Warm wrong speculative rows first without polluting history.
    let mut warmed = crate::PleStore::open(cfg).unwrap();
    warmed.fill(&prev, 4).unwrap();
    warmed.warm_cache(wrong.to_vec());
    warmed.warm_cache(actual[..1].to_vec());
    warmed.warm_cache(actual[..2].to_vec());
    warmed.warm_cache(actual.to_vec());
    assert_eq!(fill_r(&mut warmed, &actual, 3), want);
    // All `actual` rows were warmed, so `fill` reads nothing.
    assert_eq!(warmed.table_stats(0).1, 0);
}
#[test]
fn warm_stream_parity() {
    let (_dir, mut cfg) = ple_table("ple-multistream");
    cfg.stop_at_eos = false;
    for (cache_rows, check_hits) in [(512usize, true), (16usize, false)] {
        cfg.cache_rows = cache_rows;
        for streams in [1u32, 4, 16] {
            let mut base = crate::PleStore::open(cfg.clone()).unwrap();
            let mut opt = crate::PleStore::open(cfg.clone()).unwrap();
            for s in 0..streams {
                let p0 = vec![r(s, (s * 7 + 1) % 15, 0), r(s, (s * 7 + 2) % 15, 1)];
                let p1 = vec![r(s, (s * 7 + 3) % 15, 2), r(s, (s * 7 + 4) % 15, 3)];
                let w0 = fill_r(&mut base, &p0, 2);
                opt.set_hint(p1.clone());
                let g0 = fill_r(&mut opt, &p0, 2);
                opt.start_hint(|n| n);
                assert_eq!(g0, w0);
                assert_eq!(fill_r(&mut base, &p1, 2), fill_r(&mut opt, &p1, 2));
            }
            for step in 4u32..12 {
                let rows: Vec<crate::Row> = (0..streams)
                    .map(|s| r(s, (s * 5 + step * 3) % 15, step))
                    .collect();
                opt.warm_cache(rows.clone());
                let want = base.fill(&rows, streams as usize).unwrap();
                let got = opt.fill(&rows, streams as usize).unwrap();
                let wb: Vec<u32> = want.floats().unwrap().iter().map(|v| v.to_bits()).collect();
                let gb: Vec<u32> = got.floats().unwrap().iter().map(|v| v.to_bits()).collect();
                assert_eq!(gb, wb, "cache={cache_rows} streams={streams} step={step}");
                if check_hits {
                    assert_eq!(opt.table_stats(0).1, 0, "warmed rows must hit cache");
                }
            }
        }
    }
}
#[test]
fn clock_scan_resistant() {
    let dir = Scratch::new("ple-clock");
    let path = dir.join("direct.bin");
    let vocab = 128u32;
    crate::ple_test::write_f32_table(&path, vocab, 1, |i, _| (i + 1) as f32);
    // Single 4-way set holds all rows.
    let cfg = crate::PleConfig::direct(path, 0, crate::PleRowFormat::F32, vocab as usize, 1, 4);
    let mut store = crate::PleStore::open(cfg).unwrap();
    // Warm two hot rows and set their ref bits.
    let hot = [r(0, 1, 0), r(0, 2, 1)];
    store.fill(&hot, 2).unwrap();
    store.fill(&hot, 2).unwrap();
    assert_eq!(store.table_stats(0).1, 0);
    // Stream ten cold rows via warm_cache then fill.
    for tok in 10u32..20 {
        let cold = [r(0, tok, tok)];
        store.warm_cache(cold.to_vec());
        store.warm_rows(&cold);
        assert_eq!(fill_r(&mut store, &cold, 1), [(tok + 1) as f32]);
        assert_eq!(store.table_stats(0).1, 0);
    }
    // Hot rows survive warmed cold scan without disk reads.
    assert_eq!(fill_r(&mut store, &hot, 2), [2.0, 3.0]);
    assert_eq!(store.table_stats(0).1, 0);
}
#[test]
fn fill_owned_matches_full() {
    let (_dir, mut cfg) = ple_table("ple-owned-slice");
    (cfg.stop_at_eos, cfg.cache_rows) = (false, 256);
    let mut full = crate::PleStore::open(cfg.clone()).unwrap();
    let mut ranks: Vec<_> = (0..4)
        .map(|_| crate::PleStore::open(cfg.clone()).unwrap())
        .collect();
    // Covers full, straddling, pure-tail, and repeat rows.
    let l0 = [
        (0, 1, 0),
        (0, 2, 1),
        (0, 3, 2),
        (0, 3, 2),
        (0, 4, 3),
        (1, 5, 0),
        (1, 6, 1),
    ];
    let launches = [
        (l0.into_iter().map(|(s, t, p)| r(s, t, p)).collect(), 12),
        (vec![r(0, 7, 4), r(0, 8, 5), r(1, 9, 2)], 16),
        (
            (0..8u32).map(|i| r(0, (i * 3 + 1) % 15, 6 + i)).collect(),
            8,
        ),
    ];
    for (idx, (rows, filled)) in launches.iter().enumerate() {
        let want = full.fill(rows, *filled).unwrap();
        let (w, wf, each) = (want.shape[1], want.floats().unwrap(), filled / 4);
        for (rk, store) in ranks.iter_mut().enumerate() {
            let (lo, hi) = (rk * each, (rk + 1) * each);
            if idx == 0 {
                store.warm_rows_owned(rows, Some((lo, hi)));
            }
            let got = store.fill_owned(rows, *filled, Some((lo, hi))).unwrap();
            assert_eq!(
                (got.shape.as_slice(), got.floats().unwrap()),
                (&[hi - lo, w][..], &wf[lo * w..hi * w])
            );
            if let Some((nr, nf)) = launches.get(idx + 1) {
                let ne = nf / 4;
                store.set_hint(nr.clone());
                store.start_hint_owned(|_| *nf, |_| Some((rk * ne, (rk + 1) * ne)));
            }
        }
    }
}
#[test]
fn shard_prefetch_and_pad() {
    use super::{f32_ne_bytes, scatter_head_shards};
    let (_dir, mut cfg) = ple_table("ple-shard-pref");
    (cfg.stop_at_eos, cfg.cache_rows) = (false, 256);
    let mut full = crate::PleStore::open(cfg.clone()).unwrap();
    let p0 = [r(0, 1, 0), r(0, 2, 1), r(0, 3, 2), r(0, 4, 3), r(1, 5, 0)];
    let wrong = vec![r(0, 9, 2), r(0, 10, 3), r(1, 11, 1)];
    let actual = vec![r(0, 12, 2), r(0, 13, 3), r(0, 14, 4), r(1, 8, 1)];
    full.fill(&p0, 8).unwrap();
    let mut layout = None;
    let parts: Vec<_> = (0..4)
        .map(|rk| {
            let mut s = crate::PleStore::open(cfg.clone()).unwrap();
            s.set_rank_shard(rk, 4);
            s.fill_head_shard(&p0, p0.len(), rk, 4).unwrap();
            s.prefetch_head_shard(wrong.clone(), rk, 4);
            s.prefetch_head_shard(actual.clone(), rk, 4);
            assert!(s.is_busy());
            let v = s.fill_head_shard(&actual, actual.len(), rk, 4).unwrap();
            let (m, d) = s.shard_layout();
            layout = Some((m.to_vec(), d));
            f32_ne_bytes(&v).to_vec()
        })
        .collect();
    let (meta, edim) = layout.unwrap();
    let got = scatter_head_shards(&meta, &parts, (actual.len(), 8), edim, 4).unwrap();
    assert_eq!(got.floats().unwrap(), fill_r(&mut full, &actual, 8));
    let mut seen = Vec::new();
    for m in 0..3 {
        match m {
            0 => full.set_hint(actual.clone()),
            1 => full.set_hint_linear(actual.clone()),
            _ => full.set_hint_discard(actual.clone()),
        }
        full.start_hint_plan(
            |n| n,
            |_, _, a, f| {
                seen.push((a, f));
                (None, None)
            },
        );
    }
    assert_eq!(seen, [(true, false), (false, false), (true, true)]);
}
#[test]
fn synced_owned_peer_scales() {
    use std::sync::{Arc, Barrier, Mutex};
    let (dir, dim, heads, per_h) = (Scratch::new("ple-peer-scales"), 64usize, 8usize, 11usize);
    let (tot, dl, sl) = (
        heads * per_h,
        heads * per_h * dim,
        heads * per_h * (dim / 32),
    );
    let mut raw: Vec<u8> = (0..dl).map(|i| ((i * 37 + 13) % 120) as u8).collect();
    raw.extend((0..sl).map(|i| 120 + (i % 15) as u8));
    let path = dir.join("e8m0.bin");
    std::fs::write(&path, &raw).unwrap();
    let offs = (0..heads as i64).map(|h| h * per_h as i64).collect();
    let hash = [vec![101, 211, 307], offs, vec![per_h as i64; heads]];
    let shard = PleShard::new(path, 0, tot as u64).with_scale_offset(dl as u64);
    let cfg = crate::PleConfig::single(
        ngram_tbl(vec![shard], PleRowFormat::Fp8E8m0Group32, hash),
        0,
        dim,
        8,
    );
    let rows: Vec<_> = (0..16u32).map(|p| r(0, (p * 5 + 3) % 31, p)).collect();
    let rows2: Vec<_> = (16..28u32).map(|p| r(0, (p * 7 + 1) % 31, p)).collect();
    let mut ref_store = crate::PleStore::open(cfg.clone()).unwrap();
    let (want1, want2) = (
        ref_store.fill(&rows, 16).unwrap(),
        ref_store.fill(&rows2, 16).unwrap(),
    );
    let (w, w1, w2) = (
        want1.shape[1],
        want1.floats().unwrap(),
        want2.floats().unwrap(),
    );
    let (b1, b2) = (Arc::new(Barrier::new(4)), Arc::new(Barrier::new(4)));
    let slots = Arc::new(Mutex::new(vec![Vec::<u8>::new(); 4]));
    let xchg = |rk: usize, b1: &Barrier, b2: &Barrier, slots: &Mutex<Vec<Vec<u8>>>, m: &[u8]| {
        slots.lock().unwrap()[rk] = m.to_vec();
        b1.wait();
        let out = slots.lock().unwrap().clone();
        b2.wait();
        Ok::<_, std::io::Error>(out)
    };
    std::thread::scope(|sc| {
        for rk in 0..4usize {
            let (cfg, rows, rows2) = (cfg.clone(), &rows, &rows2);
            let (b1, b2, slots) = (Arc::clone(&b1), Arc::clone(&b2), Arc::clone(&slots));
            sc.spawn(move || {
                let mut st = crate::PleStore::open(cfg.clone()).unwrap();
                st.set_rank_shard(rk, 4);
                let own = (rk * 4, (rk + 1) * 4);
                let ex = |m: &[u8]| xchg(rk, &b1, &b2, &slots, m);
                let got1 = st
                    .fill_owned_synced(rows, 16, Some(own), None, (rk, 4), ex)
                    .unwrap();
                assert_eq!(got1.floats().unwrap(), &w1[own.0 * w..own.1 * w]);
                assert!(st.remote_scale_counts().0 > 0 && st.remote_scale_counts().1 == 0);
                if rk == 0 {
                    st.set_hint(rows2.clone());
                    st.start_hint_owned(|_| 16, |_| Some(own));
                }
                let _ = (rk == 3).then(|| st.drop_scale_caches());
                let got2 = st
                    .fill_owned_synced(rows2, 16, Some(own), None, (rk, 4), ex)
                    .unwrap();
                assert_eq!(got2.floats().unwrap(), &w2[own.0 * w..own.1 * w]);
                // Packed BF16 synced path shares peer scales cleanly.
                let mut pst = crate::PleStore::open(cfg).unwrap();
                pst.set_rank_shard(rk, 4);
                pst.set_packed_prefetch(true);
                let pk = pst
                    .fill_packed_synced(rows, 16, Some(own), None, (rk, 4), ex)
                    .unwrap();
                let bf = tessera_mem::form::named("bf16").unwrap();
                let (rem, disk) = pst.remote_scale_counts();
                assert!(bf.unpack_all(&pk) == w1[own.0 * w..own.1 * w] && rem > 0 && disk == 0);
            });
        }
    });
}
#[test]
fn direct_keepalive_touch_lifecycle() {
    let (dir, hot) = (Scratch::new("ple-direct-ka"), [r(0, 2, 0), r(0, 5, 1)]);
    let p = dir.join("direct.bin");
    crate::ple_test::write_f32_table(&p, 16, 4, |i, j| (i * 4 + j) as f32);
    let cfg = crate::PleConfig::direct(p, 0, crate::PleRowFormat::F32, 16, 4, 64);
    let mut s = crate::PleStore::open(cfg).unwrap();
    let a = fill_r(&mut s, &hot, 2);
    s.warm_rows(&hot);
    s.warm_rows(&hot);
    assert!(!s.is_busy() && s.table_stats(0).1 == 0 && a == fill_r(&mut s, &hot, 2));
}
