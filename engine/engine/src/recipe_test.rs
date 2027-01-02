use crate::reserve::{DraftAllowance, check_draft_peak, drafter_allowance};
use crate::reserve::{open_target_with_reserve, target_settings};
use crate::testing::{host_settings, knob_recipe, open_toy, req};
use crate::{Batch, Engine, Memory, Norm, Recipe, Row, Settings};
use std::cell::Cell;
use std::sync::{Arc, Mutex};
use tessera_engine_batch::{Policy, Seq};
use tessera_models::shared::Swiglu;
use tessera_models::{decoder::Config, decoder::stepper};

#[test]
fn reserve_settings_reconcile() {
    let base = host_settings();
    for memory in [Memory::Bytes(22500 << 20), Memory::Device, Memory::Off] {
        let mut s = base.clone();
        s.memory = memory;
        let t = target_settings(&s, 1900 << 20, 0, 0);
        assert_eq!((t.memory, t.memory_reserve), (memory, 1900 << 20));
    }
    let mut s = base;
    s.memory = Memory::Bytes(1 << 30);
    s.memory_reserve = 100 << 20;
    s.memory_held = 80 << 20;
    s.memory_reserve_attic = 70 << 20;
    let tr = |r, h, a| {
        let t = target_settings(&s, r, h, a);
        (t.memory_reserve, t.memory_held, t.memory_reserve_attic)
    };
    let m = 1 << 20;
    assert_eq!(tr(40 * m, 0, 0), (100 * m, 80 * m, 60 * m));
    assert_eq!(tr(200 * m, 300 * m, 250 * m), (200 * m, 200 * m, 170 * m));
    assert_eq!(tr(100 * m, 0, 10 * m), (100 * m, 80 * m, 10 * m));
    assert_eq!(tr(50 * m, 0, 10 * m), (100 * m, 80 * m, 60 * m));
    let mut dev = s.clone();
    dev.memory = Memory::Device;
    let t = target_settings(&dev, 50 * m, 30 * m, 10 * m);
    let allow = crate::reserve::draft_allowance_of(&t);
    assert_eq!((allow.peak, allow.charge), (100 * m, 40 * m));
    assert!(check_draft_peak(&dev, Some(16), allow, 10 * m, |_| 50 * m).is_ok());
    assert_eq!(s.memory_reserve, 100 * m);
}

#[test]
fn draft_peak_skips() {
    let (mut off, mut bytes, mut dev) = (host_settings(), host_settings(), host_settings());
    (off.memory, bytes.memory, dev.memory) = (Memory::Off, Memory::Bytes(64 << 20), Memory::Device);
    let calls = Cell::new(0);
    let probe = |v: u64| (calls.replace(calls.get() + 1), v).1;
    let allow = |s, p| drafter_allowance(s, Some(16), |_| probe(p));
    assert_eq!((allow(&off, 99), calls.get()), (0, 0));
    assert_eq!((allow(&bytes, 42), calls.get()), (42, 1));
    let got = drafter_allowance(&bytes, None, |p| p.expect("rows") as u64);
    assert_eq!(got, tessera_engine_settings::FAST_MAX_ROWS as u64);
    let da = |peak, charge| DraftAllowance { peak, charge };
    let check = |s, a, at, p| check_draft_peak(s, Some(16), a, at, |_| probe(p));
    let counted = |s, a, at, p| {
        calls.set(0);
        (check(s, a, at, p), calls.get())
    };
    assert_eq!(counted(&off, da(0, 0), 0, 99), (Ok(da(0, 0)), 0));
    assert_eq!(counted(&bytes, da(100, 100), 0, 100), (Ok(da(100, 100)), 1));
    let (err, n) = counted(&bytes, da(100, 100), 0, 101);
    assert!(err.is_err_and(|e| e.contains("101") && e.contains("100")) && n == 1);
    let (g1, g2) = (1u64 << 30, 2u64 << 30);
    let (_, dev_allow) = open_target_with_reserve(&dev, None, |_| g2, 0, g1, |_| Ok(())).unwrap();
    assert_eq!(dev_allow, da(g2, g1));
    assert!(check(&dev, dev_allow, g1, g2).is_ok());
    assert!(check(&dev, dev_allow, 0, g2).is_err_and(|e| e.contains("ordinary memory")));
    assert!(check(&dev, dev_allow, g2, g2 + 1).is_err_and(|e| e.contains("peak")));
    calls.set(0);
    let got = open_target_with_reserve(&off, None, |_| probe(99), 0, 0, |t| Ok(t.memory));
    assert_eq!((got.unwrap(), calls.get()), ((Memory::Off, da(0, 0)), 0));
    let g = stepper::<Norm, Swiglu>(&Config::toy(1, 16));
    let mut base = host_settings();
    base.memory = Memory::Bytes(256 << 20);
    let (peak, raw) = (2u64 << 20, 256u64 << 20);
    let cur = Recipe::default();
    let open = |t: &Settings| Engine::open(g.clone(), 16, &cur, t).map_err(|e| e.to_string());
    // Live co-resident drafter on shared Settings::ledger must not double-charge.
    let _draft = Engine::open(g.clone(), 16, &cur, &base).unwrap();
    let got = open_target_with_reserve(&base, None, |_| peak, 1 << 20, 0, open).unwrap();
    assert_eq!(got.1, da(peak, peak));
    let (res, bud) = (got.0.memory_reserve(), got.0.memory_budget());
    assert_eq!((res, bud), (peak, Some(raw - peak)));
}

#[test]
fn ledger_reserve_floor() {
    use tessera_gpukit::Platform;
    use tessera_lower::Plan;
    use tessera_run::{Base, run::reserve_charge as rc};
    let (mem, r, mib, gib) = (16u64 << 30, 2u64 << 30, 1u64 << 20, 1u64 << 30);
    let mut p = Platform::host(tessera_gpukit::Limits::host(1));
    (p.memory, p.integrated) = (mem, false);
    let db = |bud, avail, memory, peak, leased| {
        let mut s = host_settings();
        (s.memory, s.memory_reserve, s.memory_reserve_attic) = (memory, peak, leased);
        let mut b = Base::new(memory, &p);
        b.budget = bud;
        b.set_device_reserve(&s, avail);
        b.avail_budget()
    };
    let raw = Base::new(Memory::Device, &p).budget.unwrap();
    assert_eq!(
        db(Some(8 * gib), gib, Memory::Bytes(1), r, mib),
        Some(6 * gib)
    );
    assert_eq!(db(None, gib, Memory::Off, r, mib), None);
    assert_eq!(db(Some(100), 0, Memory::Bytes(1), r, 1000), Some(0));
    assert_eq!(
        (rc(Memory::Bytes(1), r, mib), rc(Memory::Device, r, mib)),
        (r, r - mib)
    );
    assert_eq!(
        db(Some(raw), gib, Memory::Device, r, 0),
        Some(raw + gib - r)
    );
    for (l, w) in [(0, 1100), (100, 1200), (200, 1300), (500, 1300)] {
        assert_eq!(db(Some(1000), 300, Memory::Device, 200, l), Some(w));
    }
    assert_eq!(db(Some(8 * gib), 0, Memory::Device, r, gib), Some(7 * gib));
    let mut h = Base::new(Memory::Bytes(1000), &p);
    h.record_reserve(200, 300, 500, 50);
    assert!((h.reserve, h.reserve_held, h.reserve_attic) == (200, 200, 200));
    assert_eq!((h.reserve_charged, h.avail_budget()), (50, Some(950)));
    let pl = |n| Plan {
        buffers: vec![n],
        ..Plan::default()
    };
    let mut sh = host_settings();
    sh.memory = Memory::Bytes(12288);
    let mut ts = sh.clone();
    ts.memory_reserve = 9216;
    let mut dr = Base::for_settings(&sh, &Platform::default());
    dr.adopt(&pl(8192));
    dr.sync_ledger(0);
    let mut tg = Base::for_settings(&ts, &Platform::default());
    tg.set_device_reserve(&ts, 0);
    assert_eq!(tg.avail_budget(), Some(3072));
    assert!(tg.try_reserve(3072).is_ok() && tg.try_reserve(3073).is_err());
    assert!(dr.try_reserve(9216).is_ok() && dr.try_reserve(9217).is_err());
    drop(dr);
    assert_eq!(tg.avail_budget(), Some(3072));
    drop(tg);
    let mut dp = Platform::preset("cuda", "sm_80").unwrap();
    dp.memory = 10_000;
    let mut ds = host_settings();
    ds.memory = Memory::Device;
    let mut dd = Base::for_settings(&ds, &dp);
    dd.set_device_reserve(&ds, 4_000);
    dd.adopt(&pl(1_500));
    dd.sync_ledger_net(0, 1_000);
    let mut dts = ds.clone();
    (dts.memory_reserve, dts.memory_reserve_attic) = (1_900, 1_000);
    let mut dt = Base::for_settings(&dts, &dp);
    dt.set_device_reserve(&dts, 3_000);
    assert_eq!(
        (dd.reserved_bytes(), dt.avail_budget()),
        (500, Some(11_600))
    );
    assert!(dt.try_reserve(11_600).is_ok() && dt.try_reserve(11_601).is_err());
    dt.adopt(&pl(11_600));
    dt.sync_ledger_net(0, 3_000);
    assert_eq!(dd.avail_budget(), Some(1_900));
    assert!(dd.try_reserve(1_900).is_ok() && dd.try_reserve(1_901).is_err());
    assert_eq!(
        (dd.reserved_bytes(), dt.avail_budget()),
        (900, Some(11_600))
    );
    assert!(dt.try_reserve(11_600).is_ok() && dt.try_reserve(11_601).is_err());
    drop(dd);
    let mut dd2 = Base::for_settings(&ds, &dp);
    dd2.set_device_reserve(&ds, 1_000);
    assert_eq!(dd2.avail_budget(), Some(1_900));
    assert!(dd2.try_reserve(1_900).is_ok() && dd2.try_reserve(1_901).is_err());
    let (m, _g) = (1u64 << 20, tessera_run::sizer::sizing());
    let (sp, mut ss) = (pl(m as usize), host_settings());
    for mem in [Memory::Device, Memory::Bytes(8 << 20), Memory::Off] {
        (ss.memory, ss.memory_reserve, ss.memory_held) = (mem, 0, 0);
        ss.memory_reserve_attic = 0;
        let _d = tessera_run::open(sp.clone(), &ss).unwrap();
        let raw = Base::new(mem, &tessera_run::sizer::platform(&ss)).budget;
        for (r, h, l) in [(m / 2, 0, 0), (2 * m, m, 0), (2 * m, 3 * m, m)] {
            let la = if mem == Memory::Device { l } else { 0 };
            (ss.memory_reserve, ss.memory_held, ss.memory_reserve_attic) = (r, h, la);
            let t = tessera_run::open(sp.clone(), &ss).unwrap();
            let (b, ch, wb) = (t.base(), r - la, raw.map(|x| x.saturating_sub(r - la)));
            assert!(b.reserve == r && b.reserve_held == h.min(r) && b.reserve_attic == la);
            assert!(b.reserve_charged == ch && b.live == m && b.avail_budget() == wb);
        }
    }
}

struct FoldSpy(Arc<Mutex<Option<usize>>>);
impl Policy for FoldSpy {
    fn pick(&mut self, _: &[&Seq], budget: usize) -> Vec<Row> {
        *self.0.lock().unwrap() = Some(budget);
        Vec::new()
    }
}
fn folded(eng: &mut Engine, n: usize) -> usize {
    let seen = Arc::new(Mutex::new(None));
    let mut b = Batch::new(eng, Box::new(FoldSpy(seen.clone())));
    let toks: Vec<u32> = (0..n).map(|i| (i % 31 + 1) as u32).collect();
    b.submit(req(&toks, 1), Box::new(|_| true));
    assert!(!b.step().unwrap());
    seen.lock().unwrap().expect("policy picked")
}
fn plain_launches(eng: &mut Engine, n: usize) -> Vec<usize> {
    let (mut left, mut out) = (n, Vec::new());
    while left > 0 {
        let take = folded(eng, left).min(left);
        out.push(take);
        left -= take;
    }
    out
}
#[test]
fn fold_pad_cut() {
    let prompts = [2100, 2500, 3000, 3300, 3700, 4096, 4112, 5000, 8187];
    let table = "\
2048 0=2048 52;2048 452;2048 952;2048 1252;2048 1652;2048 2048;2048 2048 16;2048 2048 904;2048 2048 2048 2043|\
2048 1=2048 52;2048 452;2048 952;2048 1252;2048 1652;2048 2048;2048 2048 16;2048 2048 904;2048 2048 2048 2043|\
4096 0=2100;2500;3000;3300;3700;4096;4096 16;4096 904;4096 4091|\
4096 1=2048 52;2500;3000;3072 228;3584 116;4096;4096 16;4096 904;4096 4091|\
8192 0=2100;2500;3000;3300;3700;4096;4112;5000;8187|\
8192 1=2048 52;2500;3000;3072 228;3584 116;4096;4096 16;4096 904;8187";
    for row in table.split('|') {
        let (key, wants) = row.split_once('=').unwrap();
        let (rows, on) = key.split_once(' ').unwrap();
        let flags = [format!("batch:rows={rows}"), format!("batch:pad_cut={on}")];
        let recipe = knob_recipe(&flags.each_ref().map(String::as_str));
        let mut eng = open_toy(1, 8192, false, &recipe);
        for (&n, want) in prompts.iter().zip(wants.split(';')) {
            let want: Vec<usize> = want.split(' ').map(|x| x.parse().unwrap()).collect();
            assert_eq!(
                plain_launches(&mut eng, n),
                want,
                "rows={rows} on={on} n={n}"
            );
        }
    }
}

#[test]
fn key_share_align() {
    use std::collections::BTreeMap;
    use tessera_engine_forward::recipe_key::recipe_words;
    let with_align = |items: &[(&str, [usize; 2])]| {
        let mut recipe = Recipe::default();
        let map: BTreeMap<String, [usize; 2]> = items
            .iter()
            .map(|(path, align)| ((*path).to_string(), *align))
            .collect();
        recipe.pins.share_align = Arc::new(map);
        recipe_words(&recipe, &tessera_graph::Graph::new(vec![])).unwrap()
    };
    let empty = with_align(&[]);
    let one = with_align(&[("w", [16, 128])]);
    assert_ne!(empty, one);
    assert_eq!(one, with_align(&[("w", [16, 128])]));
    assert_ne!(one, with_align(&[("w", [32, 128])]));
    assert_ne!(one, with_align(&[("w", [16, 64])]));
    assert_ne!(one, with_align(&[("x", [16, 128])]));
}
#[test]
fn solo_pool_grow() {
    let mk = |f: &[&str]| {
        let mut shape = tessera_lower::Knobs::default();
        f.iter().for_each(|x| shape.parse(x).unwrap());
        let kept = &tessera_lower::kept::PAGED16;
        Recipe {
            kept,
            kept_rows: Some(256),
            shape,
            ..Recipe::default()
        }
    };
    let g = stepper::<Norm, Swiglu>(&Config::toy(1, 256));
    for (flags, want) in [(&["kv:grow_percent=150"][..], 6), (&[][..], 8)] {
        let mut e = Engine::open(g.clone(), 256, &mk(flags), &host_settings()).unwrap();
        let page = e.lanes.as_ref().unwrap().page;
        (e.min_pool_pages, e.max_pool_pages) = (4, 16);
        assert_eq!(e.sync_kv_pool(4).unwrap(), 4);
        assert!(e.kv_resize_message(4, 8, 16).is_some() && e.kv_resize_message(8, 8, 16).is_none());
        e.grow_solo_pool(&[crate::testing::row(0, 1, (4 * page) as u32)])
            .unwrap();
        assert_eq!(e.lanes.as_ref().unwrap().pages(), want);
    }
    // Multi-rank KV pool resize logs only on rank 0.
    use crate::testing::{float_weights as fw, loopback_links, two_place};
    let (r, [[s0, s1], [c0, c1]]) = (mk(&[]), loopback_links());
    let resize = |g: tessera_graph::Graph, r: Recipe, s, c| {
        let mut e = Engine::open_ranked(
            g.clone(),
            256,
            (&r, &host_settings()),
            two_place(false),
            s,
            Box::new(c),
        )
        .unwrap();
        e.load(&fw(&g, 31)).unwrap();
        (e.min_pool_pages, e.max_pool_pages) = (4, 16);
        let msg = e.kv_resize_message(4, 8, 16);
        (
            msg,
            tessera_engine_hooks::Hooks::resize_kv_pool(&mut e, 8).unwrap(),
        )
    };
    let (g1, r1) = (g.clone(), r.clone());
    let t = std::thread::spawn(move || resize(g1, r1, s1, c1));
    let (m0, got0) = resize(g, r, s0, c0);
    assert!(m0.as_deref() == Some("tessera: resized paged KV pool 64 -> 128 rows"));
    assert_eq!((got0, t.join().unwrap()), (8, (None, 8)));
}
#[test]
fn w5a_admit_and_warm() {
    let e1 = crate::testing::toy_knobs(2, &["batch:admit_wait_ms=0", "kv:exact_tail_split=0"]);
    let a = |e: &Engine| (e.knob("batch", "admit_wait_ms", 0), e.admit_wait_ms());
    assert!(a(&crate::testing::toy_knobs(2, &[])) == (None, 2) && a(&e1) == (Some(0), 0));
    assert_eq!(e1.knob("kv", "exact_tail_split", 0), Some(0));
    let mut e = open_toy(8, 16384, false, &Recipe::default());
    let mut o = open_toy(8, 16384, false, &knob_recipe(&["kv:exact_tail_split=0"]));
    (e.stateful, o.stateful) = (true, true);
    let (c, m) = (e.warm_contexts(64, true, 64), e.multi_prefill_all(512, 512));
    assert!(c.contains(&4096) && c.contains(&16384) && o.warm_contexts(64, true, 64) == [64]);
    assert!([(4, 4), (4, 1), (8, 8), (8, 1)].map(|(a, b)| m.contains(&(512, a, b))) == [true; 4]);
    let (mut cfg, h) = (Config::toy(4, 131_072), tessera_run::testing::host());
    cfg.stack.taps = vec![1];
    let g = stepper::<Norm, Swiglu>(&cfg);
    let f = [1, 4096, 8192, 16384, 32768, 65536, 131_072];
    let w = |ks: &[&str]| Engine::open(g.clone(), 131_072, &knob_recipe(ks), &h).unwrap();
    let (ed, ec, s) = (w(&[]), w(&["warm:per_slot_cap=8"]), [1, 8192, 32768, 65536]);
    let wc = |x: &Engine, r, c| x.warm_contexts(r, false, c);
    assert!([2, 4, 7, 9, 16, 24, 32].map(|r| wc(&ed, r, 1) == f) == [true; 7]);
    assert!(wc(&ed, 40, 1) == s && wc(&ed, 4, 8192) == [8192]);
    assert!(wc(&ec, 8, 1) == f && wc(&ec, 12, 1) == s && wc(&w(&["spec:suffix_min=0"]), 4, 1) == f);
}
