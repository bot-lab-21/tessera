use super::prep_fuse::{resolve_tile, rocm_pre_ks, rocm_pre_tile};
use super::rocm_mma::{Tune as RocmTune, dtr_ks_for};
use super::{cuda_pre_ks, dtr_ks, dtr_tile, dtr_tile_for, moe, plan_target, tune::PickedTune};
use crate::{prefill_source, trellis_source};
use tessera_graph::{Dim, DimName::Rows, Graph};
use tessera_lower::form::named;
use tessera_lower::kept::Dense;
use tessera_lower::{Compute, Knobs, Pins, T, Tree};
use tessera_rule_cases::testing::trellis::{
    assert_declined, assert_entries, cuda_texts, gb10, gpu_platform, grid, has_def, low, pinned,
    sm120,
};
use tessera_testkit::graphs::{TurnPost, TurnedLinear, linear, picked_trellis, turned_linear};

fn base_graph() -> Graph {
    linear(&[Dim::bounded(Rows, 64)], 128, 128)
}

/// A turned linear graph with a signs post stage.
fn signs(k: u64, n: u64, max_rows: u64) -> Graph {
    turned_linear(&TurnedLinear {
        k,
        n,
        max_rows,
        post: TurnPost::Signs,
    })
}

/// A tree with `kernel` knobs set from `name=val` pairs.
fn tree_with<'a>(g: &'a Graph, kernel: &str, pairs: &str) -> Tree<'a> {
    let specs: Vec<_> = pairs
        .split_whitespace()
        .map(|kv| format!("{kernel}:{kv}"))
        .collect();
    scoped_tree(g, 64, "", &specs)
}

#[test]
fn t7_tile_knobs() {
    let g = base_graph();
    let tile = |t: &Tree, m, n| resolve_tile(t, "trellis_turned", m, n);
    let base = tree_with(&g, "trellis_turned", "");
    for (m, n, want) in [
        (24, 1024, 32),
        (80, 2048, 128),
        (80, 1024, 64),
        (256, 3072, 128),
    ] {
        assert_eq!(tile(&base, m, n), Ok(want));
    }
    // T7 regression: default thresholds preserve tile-32 and wide-N.
    let same = "prefill_min_groups=48 prefill_large_rows=128";
    let same = tree_with(&g, "trellis_turned", same);
    for (m, n, want) in [(24, 1024, 32), (80, 2048, 128), (80, 1024, 64)] {
        assert_eq!(tile(&same, m, n), Ok(want));
    }
    let forced = tree_with(&g, "trellis_turned", "prefill_tile=64");
    assert_eq!(tile(&forced, 24, 1024), Ok(64));
    let forced96 = tree_with(&g, "trellis_turned", "prefill_tile=96");
    assert_eq!(tile(&forced96, 24, 1024), Ok(96));
    let bad = tree_with(&g, "trellis_turned", "prefill_tile=80");
    assert!(tile(&bad, 24, 1024).is_err());
    let custom = "prefill_tile32_max_rows=64 prefill_wide_rows=128 prefill_wide_cols=4096";
    let custom = tree_with(&g, "trellis_turned", custom);
    for (m, n, want) in [(48, 2048, 32), (96, 2048, 64), (129, 4096, 128)] {
        assert_eq!(tile(&custom, m, n), Ok(want));
    }
}

#[test]
fn decode_schedule_knobs() {
    let g = base_graph();
    let ks = |t: &Tree, m| dtr_ks(m, 1024, 4096, t, "trellis_turned").unwrap();
    let base = tree_with(&g, "trellis_turned", "");
    for (m, want) in [(2, 16), (4, 16), (20, 8)] {
        assert_eq!(ks(&base, m), want);
    }
    let only_large = tree_with(&g, "trellis_turned", "target_large=16");
    assert_eq!((ks(&only_large, 4), ks(&only_large, 20)), (16, 2));
    let tuned = "small_rows=4 mid_rows=8 target_mid=32 split_cap_mid=4 split_cap_large=2";
    let tuned = tree_with(&g, "trellis_turned", tuned);
    for (m, want) in [(4, 4), (6, 4), (12, 2)] {
        assert_eq!(ks(&tuned, m), want);
    }
    for (m, want) in [(8, 8), (9, 16), (16, 16), (17, 32)] {
        assert_eq!(dtr_tile(&base, "trellis_mma", m), want);
    }
    let custom = "tile8_max_rows=4 tile16_max_rows=24 tile8_min_groups=64";
    let custom = tree_with(&g, "trellis_mma", custom);
    for (m, want) in [(4, 8), (5, 16), (24, 16), (25, 32)] {
        assert_eq!(dtr_tile(&custom, "trellis_mma", m), want);
    }
    assert_eq!(dtr_tile_for(&custom, "trellis_mma", 16, 64), 8);
    assert_eq!(dtr_tile_for(&custom, "trellis_mma", 16, 65), 16);
}

#[test]
fn prefill_moe_knobs() {
    let g = base_graph();
    let pks = |t: &Tree, m, n, tile| cuda_pre_ks(t, "trellis_turned", m, n, 4096, tile).unwrap();
    let base = tree_with(&g, "trellis_pre_sk", "");
    assert_eq!(pks(&base, 64, 1024, 64), 8);
    let hi = tree_with(&g, "trellis_pre_sk", "min_ibs=64");
    let lo = tree_with(&g, "trellis_pre_sk", "max_base=8");
    assert_eq!((pks(&hi, 64, 1024, 64), pks(&lo, 64, 1024, 64)), (1, 1));
    let capped = "cap_small=4 cap_t128=2 cap=4 target=128";
    let capped = tree_with(&g, "trellis_pre_sk", capped);
    assert_eq!(pks(&capped, 64, 1024, 64), 4);
    assert_eq!(pks(&capped, 128, 3072, 128), 2);
    let shifted = tree_with(&g, "trellis_pre_sk", "mid_base=4 cap=4");
    assert_eq!(pks(&shifted, 64, 1024, 64), 4);
    assert_eq!(moe::prefill_min_rows(&base, 64, 8), 192);
    assert_eq!(moe::prefill_bm(&base, 767, 8, true), Ok(64));
    assert_eq!(moe::prefill_bm(&base, 768, 8, true), Ok(128));
    for (rows, want) in [(31, 8), (32, 16), (96, 32)] {
        assert_eq!(moe::group_bm(&base, rows, 8), want);
    }
    let ratios = "pre_min_rows_per_expert=16 pre_bm_rows_per_expert=32 \
        group_bm32_per_expert=8 group_bm16_per_expert=2";
    let ratios = tree_with(&g, "picked_trellis", ratios);
    assert_eq!(moe::prefill_min_rows(&ratios, 64, 8), 128);
    assert_eq!(moe::prefill_bm(&ratios, 256, 8, true), Ok(128));
    assert_eq!(moe::group_bm(&ratios, 16, 8), 16);
    assert_eq!(moe::group_bm(&ratios, 64, 8), 32);
    let overrides = "pre_min_rows_per_expert=16 pre_min_rows=512 \
        pre_bm_rows_per_expert=32 pre_bm=64";
    let overrides = tree_with(&g, "picked_trellis", overrides);
    assert_eq!(moe::prefill_min_rows(&overrides, 64, 8), 512);
    assert_eq!(moe::prefill_bm(&overrides, 512, 8, true), Ok(64));
}

fn scoped_tree<'a>(g: &'a Graph, rows: u64, chip: &str, specs: &[impl AsRef<str>]) -> Tree<'a> {
    let mut knobs = Knobs::default();
    for spec in specs {
        knobs.parse(spec.as_ref()).unwrap();
    }
    let mut tree = Tree::new(g, 0, &[(Rows, rows)], &Pins::default(), &Dense).unwrap();
    tree.knobs = knobs;
    tree.chip = chip.into();
    tree
}

#[test]
fn scoped_trellis_knobs() {
    let g = base_graph();
    // Plan Rows=16 drives scoping even when op rows differ.
    let pairs = [
        ("trellis_turned:splits=2", 4),
        ("trellis_mma:tile8_max_rows=2", 4),
        ("trellis_turned:prefill_tile=64", 24),
        ("trellis_pre_sk:splits=2", 64),
        ("picked_trellis:pre_min_rows=512", 64),
        ("picked_trellis:pre_bm=128", 64),
        ("picked_trellis:group_bm32_per_expert=2", 32),
    ];
    let hit_s: Vec<_> = pairs
        .iter()
        .map(|(k, _)| format!("{k},rows=16..16,chip=sm_120"))
        .collect();
    let miss_s: Vec<_> = pairs
        .iter()
        .map(|(k, r)| format!("{k},rows={r}..{r},chip=sm_120"))
        .collect();
    let hit = scoped_tree(&g, 16, "sm_120", &hit_s);
    let miss_rows = scoped_tree(&g, 16, "sm_120", &miss_s);
    let miss_chip = scoped_tree(&g, 16, "sm_90", &hit_s);
    let eval = |t: &Tree| {
        (
            dtr_ks(4, 1024, 4096, t, "trellis_turned").unwrap(),
            dtr_tile(t, "trellis_mma", 4),
            resolve_tile(t, "trellis_turned", 24, 1024),
            cuda_pre_ks(t, "trellis_turned", 64, 1024, 4096, 64).unwrap(),
            moe::prefill_min_rows(t, 64, 8),
            moe::prefill_bm(t, 64, 8, true).unwrap(),
            moe::group_bm(t, 32, 8),
        )
    };
    let miss_want = (16, 8, Ok(32), 8, 192, 64, 16);
    assert_eq!(eval(&hit), (2, 16, Ok(64), 2, 512, 128, 32));
    assert_eq!(eval(&miss_rows), miss_want);
    assert_eq!(eval(&miss_chip), miss_want);
    let gm = |t: &Tree| PickedTune::at(&t.knobs, plan_target(t, 512)).group_min_rows();
    for (chip, sm, md, qa, o, dks, gmr) in [
        ("sm_120", 128, 128, 8, 4, (8, 16), 32),
        ("sm_121", 64, 128, 1, 1, (1, 8), 12),
        ("sm_90", 64, 64, 1, 1, (8, 16), 32),
    ] {
        let t = scoped_tree(&g, 512, chip, &[] as &[&str]);
        let tile = |n| resolve_tile(&t, "trellis_turned", 512, n);
        let sk = |n, k| cuda_pre_ks(&t, "trellis_turned", 512, n, k, 128).unwrap();
        assert_eq!(
            (tile(128), tile(512), sk(2048, 6144), sk(6144, 4096)),
            (Ok(sm), Ok(md), qa, o)
        );
        assert_eq!(
            (
                dtr_ks(1, 6144, 4096, &t, "trellis_turned").unwrap(),
                dtr_ks(4, 1536, 6144, &t, "trellis_turned").unwrap(),
                gm(&t),
            ),
            (dks.0, dks.1, gmr)
        );
        if chip == "sm_121" {
            let ks = |m, n, k| dtr_ks(m, n, k, &t, "trellis_turned").unwrap();
            let s121_got = (
                ks(8, 6144, 4096),
                ks(1, 4096, 2048),
                ks(16, 4096, 512),
                ks(16, 3072, 1536),
                ks(16, 6144, 2048),
                ks(12, 7168, 1536),
                ks(12, 7168, 512),
                ks(16, 128, 512),
            );
            assert_eq!(s121_got, (2, 4, 1, 2, 1, 2, 1, 4));
        }
    }
    let lo = scoped_tree(&g, 16, "sm_120", &["picked_trellis:group_min_rows=8"]);
    assert_eq!(gm(&lo), 8);
    let s121 = scoped_tree(&g, 256, "sm_121", &[] as &[&str]);
    let tail0 = ["trellis_turned:prefill_t128_tail_min=0"];
    let s121_off = scoped_tree(&g, 256, "sm_121", &tail0);
    for (m, n, k, want_tile, want_sk) in [
        (192, 4096, 2048, 64, 1),
        (256, 4096, 2048, 96, 1),
        (512, 2048, 6144, 96, 1),
        (2048, 512, 512, 96, 1),
        (192, 6144, 4096, 64, 1),
        (384, 3072, 6144, 96, 1),
        (256, 5120, 4096, 128, 1),
        (128, 6144, 4096, 128, 1),
        (64, 6144, 4096, 64, 1),
        (256, 2048, 6144, 128, 3),
    ] {
        let tile = resolve_tile(&s121, "trellis_turned", m, n).unwrap();
        let sk = cuda_pre_ks(&s121, "trellis_turned", m, n, k, tile).unwrap();
        assert_eq!((tile, sk), (want_tile, want_sk), "m={m} n={n} k={k}");
    }
    let off = resolve_tile(&s121_off, "trellis_turned", 256, 4096);
    assert_eq!(off, Ok(128));
}

#[test]
fn trellis_entries() {
    let pre = "dtr_prep( dtr_reduce_epi( PTR_M1(k2,|4u) PTR_M1(k3,|6u) PTR_M1(k4,|8u) \
        DTR_PRE_DEF(dtr_pre_k4_t4, DTR_PRE_DEF(dtr_pre_k4_t4s, DTR_PRE_DEF(dtr_pre_k4_t4r, \
        DTR_PRE_DEF(dtr_pre_k4_t8, DTR_PRE_DEF(dtr_pre_k4_t8s, DTR_PRE_DEF(dtr_pre_k4_t8r, \
        DTR_PRE_DEF(dtr_pre_k4_t12, DTR_PRE_DEF(dtr_pre_k4_t12s, DTR_PRE_DEF(dtr_pre_k4_t12r, \
        DTR_PRE_DEF(dtr_pre_k4_t16, DTR_PRE_DEF(dtr_pre_k4_t16s, DTR_PRE_DEF(dtr_pre_k4_t16r,";
    for entry in pre.split_whitespace() {
        let e = entry.replace('|', " ");
        assert!(prefill_source().contains(&e), "missing {e}");
    }
    let tr = "DTR_K4_SET(dtr_k4_pmcgx, DTR_K4_PAIR(dtr_k4_t4, DTR_K4_SET(dtr_k4_mul1, \
        DTR_GEN_DEF(dtr_gen4, PTR_PMCGX_DEF(ptr_k3_pmcgx_t, PTR_PMCGX_DEF(ptr_k4_pmcgx_t, \
        PTR_BOOK_DEF(ptr_k2_mul1_t, PTR_BOOK_DEF(ptr_k4_mul1_t, PTR_KERNEL(ptr_pmcgx_t, \
        PTR_KERNEL(ptr_gen,";
    for entry in tr.split_whitespace() {
        assert!(trellis_source().contains(entry), "missing {entry}");
    }
}

/// Why `picked_trellis` declines a `form` site of `g` under `specs`.
fn picked_why(g: &Graph, form: &str, rows: u64, specs: &[&str]) -> Vec<String> {
    let pins = Pins::default().pin("w", named(form).unwrap());
    let mut tree = Tree::new(g, 0, &[(Rows, rows)], &pins, &Dense).unwrap();
    tree.chip = "sm_120".into();
    for spec in specs {
        tree.knobs.parse(&format!("picked_trellis:{spec}")).unwrap();
    }
    let rules = tessera_lower::rules();
    let rule = rules.iter().find(|r| r.name == "picked_trellis").unwrap();
    let mut out = Vec::new();
    for i in 0..tree.len() as u32 {
        out.extend(rule.propose.why_not(&tree, T(i)));
    }
    out
}

#[test]
fn knob_errors() {
    let g = base_graph();
    let t = |spec: &str| scoped_tree(&g, 64, "", &[spec]);
    let splits = t("trellis_turned:splits=7");
    assert!(dtr_ks(4, 1024, 4096, &splits, "trellis_turned").is_err());
    let pre_sk = t("trellis_pre_sk:splits=3");
    assert!(cuda_pre_ks(&pre_sk, "trellis_turned", 64, 1024, 4096, 64).is_err());
    assert!(moe::prefill_bm(&t("picked_trellis:pre_bm=100"), 64, 8, true).is_err());
    let small = picked_trellis([8, 4, 256, 256], true, true, 0);
    let wide = picked_trellis([128, 8, 2304, 1152], true, true, 0);
    let (k3, mx) = ("trellis_k3_pmcgx", "trellis_mix_pmcgx");
    for (g, form, rows, specs, want) in [
        (&small, k3, 1, &["split_k=4"][..], "split_k=4"),
        (&wide, k3, 1, &["split_k=2", "min_blocks=8"], "min_blocks=8"),
        (&wide, mx, 64, &["pf_min_blocks=4"], "pf_min_blocks=4"),
    ] {
        let why = picked_why(g, form, rows, specs);
        let hit = why.iter().any(|w| w.starts_with(want));
        assert!(hit, "{specs:?}: {why:?}");
    }
}

#[test]
fn rocm_prefill_knobs() {
    let g = base_graph();
    let tune = |spec: &str| {
        let t = scoped_tree(&g, 64, "", &[format!("rocm_trellis_mma:{spec}")]);
        let at = |m| RocmTune::at(&t.knobs, plan_target(&t, m));
        (
            rocm_pre_tile(at(256), 256, 5120),
            rocm_pre_ks(at(128), 128, 1024, 4096),
        )
    };
    assert_eq!(tune("pre_sk_mid_base=32"), (256, 4));
    assert_eq!(tune("pre_t256_min_groups=41"), (128, 4));
    assert_eq!(tune("pre_full_grid=16"), (256, 1));
}

#[test]
fn k6_decode_schedule() {
    let gpu = sm120("cuda sm_120", 170, 1502e9);
    let form = "trellis_k6_mul1_f16";
    let entry = "dtr_m1f1_db";
    let name = "trellis_turned_trellis_k6_mul1_f16";
    for (k, n, ks) in [(3072, 4096, 12), (4096, 3072, 16)] {
        let graph = signs(k, n, 2048);
        for (plat, splits) in [(&gpu, ks), (&gb10(), ks / 4)] {
            let mut dev = pinned(plat, Compute::Bf16, form);
            assert_entries(form, &low(&graph, 1, &dev), &[entry]);
            for kv in ["dec_tma=0", "m1f_db=1", "min_blocks=4"] {
                dev.knobs.parse(&format!("trellis_turned:{kv}")).unwrap();
            }
            for m in 1..=4 {
                let plan = low(&graph, m, &dev);
                assert!(has_def(&plan, entry, "#define MMA_M1F_DB 1\n"));
                assert!(has_def(&plan, entry, "#define DTR_T1_BLK 4\n"));
                assert_eq!(grid(&plan, name).1, n as usize / 128 * splits);
                let step = plan.steps.iter().find(|s| s.kernel.name() == name).unwrap();
                assert_eq!(step.kernel.needs().group_bytes, 32768);
            }
        }
        let mut dev = pinned(&gpu, Compute::Bf16, form);
        dev.knobs.parse("trellis_turned:m1f_db=1").unwrap();
        dev.knobs
            .parse(&format!("trellis_turned:splits={},rows=1..4", ks / 2))
            .unwrap();
        let half = low(&graph, 4, &dev);
        assert_entries(form, &half, &[entry]);
        assert_eq!(grid(&half, name).1, n as usize / 128 * (ks / 2));
        for (m, nt) in [(64, 8), (2048, 16)] {
            dev.knobs
                .parse(&format!("trellis_turned:t{nt}_min_blocks=1"))
                .unwrap();
            let plan = low(&graph, m, &dev);
            if m == 2048 {
                let pre = "trellis_turned_f16_trellis_k6_mul1_f16";
                assert_eq!(grid(&plan, pre).1, if k == 3072 { 32 } else { 48 });
            }
            let prefix = format!("dtr_pre_m1f_{nt}");
            let key = format!("#define DTR_GEN{nt}_BLK 1\n");
            let hit = |(_, e, t): &(_, &str, String)| e.starts_with(&prefix) && t.contains(&key);
            assert!(cuda_texts(&plan).iter().any(hit));
        }
        let exact = dev.with_compute(Compute::Exact);
        assert_declined(form, &low(&graph, 1, &exact), &["trellis_mma"], "dtr_");
    }
    for (bits, tile, want) in [
        (6, 16, "dtr_m1f2_db"),
        (6, 32, "dtr_m1f4"),
        (5, 8, "dtr_m1f1_db"),
    ] {
        let mut dev = pinned(&gpu, Compute::Bf16, &format!("trellis_k{bits}_mul1_f16"));
        dev.knobs.parse("trellis_mma:m1f_db=1").unwrap();
        let tile = format!("trellis_mma:tile_rows={tile}");
        dev.knobs.parse(&tile).unwrap();
        assert_entries(form, &low(&base_graph(), 1, &dev), &[want]);
    }
}

#[test]
fn rocm_small_m_schedule() {
    let g = base_graph();
    let ks = |chip: &str, specs: &[&str], m, n, k| {
        let t = scoped_tree(&g, m as u64, chip, specs);
        dtr_ks_for(RocmTune::at(&t.knobs, plan_target(&t, m)), m, n, k)
    };
    for (m, n, k, want) in [
        (16, 6656, 19968, 3),
        (16, 8192, 8192, 2),
        (16, 4096, 14336, 4),
        (16, 14336, 4096, 1),
        (16, 19968, 6656, 1),
        (1, 6656, 19968, 2),
        (16, 512, 512, 4),
        (16, 3072, 768, 3),
        (16, 2048, 512, 4),
    ] {
        assert_eq!(ks("gfx1151", &[], m, n, k), want, "m={m} n={n} k={k}");
    }
    assert_eq!(ks("", &[], 16, 6656, 19968), 2);
    for (kv, n, k, want) in [
        ("target_large=64", 6656, 19968, 2),
        ("split_min_blk=1", 3072, 768, 5),
        ("split_min_ob=0", 512, 512, 2),
    ] {
        let spec = format!("rocm_trellis_mma:{kv}");
        assert_eq!(ks("gfx1151", &[spec.as_str()], 16, n, k), want, "{kv}");
    }
    let ids = ["rocm", "gfx1151", "gfx1151"];
    let plat = gpu_platform(ids, 40, 256e9, [64 << 10; 2], false);
    let graph = signs(19968, 6656, 32);
    let form = "trellis_k4_pmul1x_f16";
    let name = "rocm_trellis_turned_trellis_k4_pmul1x_f16";
    let mut dev = pinned(&plat, Compute::Bf16, form);
    let sx = "#define DTR_SINGLE_X 1\n";
    for (m, entry, blocks) in [
        (1, "rocm_dtr_pmul_k8_v1s", 104),
        (4, "rocm_dtr_pmul_k8_n1s", 104),
        (8, "rocm_dtr_pmul_k8_n2s", 156),
        (16, "rocm_dtr_pmul_k8_t1s", 156),
    ] {
        let plan = low(&graph, m, &dev);
        assert_entries(form, &plan, &[entry]);
        assert_eq!(grid(&plan, name).1, blocks);
        assert!(has_def(&plan, entry, sx), "m={m} missing DTR_SINGLE_X");
        let step = plan.steps.iter().find(|s| s.kernel.name() == name).unwrap();
        assert_eq!(step.kernel.needs().group_bytes, 12 * 1024);
    }
    dev.knobs.parse("rocm_trellis_mma:bf16_single_x=0").unwrap();
    assert!(!has_def(&low(&graph, 16, &dev), "rocm_dtr_pmul_k8_t1s", sx));
    let exact = pinned(&plat, Compute::Exact, "trellis_k4");
    let plan = low(&graph, 16, &exact);
    assert_entries("trellis_k4", &plan, &["rocm_dtr_k4_t1s"]);
    assert!(!has_def(&plan, "rocm_dtr_k4_t1s", sx));
}

#[test]
fn k4p5_tma_knobs() {
    assert!(Knobs::default().parse("trellis_turned:k4p5_tma=3").is_err());
    assert!(Knobs::default().parse("trellis_mma:k4p5_tma=3").is_err());
    let (plat, k4p5, k4) = (gb10(), "trellis_k4p5_pmul1x_f16", "trellis_k4_pmul1x_f16");
    let tg = signs(1024, 6144, 32);
    let pg = linear(&[Dim::bounded(Rows, 32)], 1024, 6144);
    let base = "TRELLIS_K4P5 1;MMA_K2_BOOK 3;MMA_K2_BITS 9";
    let t16 = "tile_rows=16,t16_min_blocks=3,splits=2";
    let cases = [
        "t||dtr_k4p5_gen1|TRELLIS_K4P5 1|MMA_K2_BITS ;TMA|17408",
        "t|k4p5_tma=1,t8_min_blocks=3|dtr_k4p5_gen1|BASE;TN1;S0;DTR_T1_BLK 3|TMA|26624",
        "t|k4p5_tma=1,T16|dtr_k4p5_gen2|BASE;TN1;S1;DTR_T2_BLK 3|TMA|26628",
        "t|k4p5_tma=2,min_blocks=4|dtr_k4p5_gen1|BASE;TN1;S0;TMA;DTR_T1_BLK 4||26752",
        "t|k4p5_tma=2,T16|dtr_k4p5_gen2|BASE;TN1;S1;TMA;DTR_T2_BLK 3||26756",
        "t|k4p5_tma=2,tile_rows=32|dtr_k4p5_gen4|MMA_K2_BITS 9|TMA|17408",
        "p|k4p5_tma=2,t8_min_blocks=3|dtr_k4p5_gen1|BASE;TN0;TMA;DTR_T1_BLK 3||26752",
        "k|dec_tma=0,k4p5_tma=2|dtr_k2_gen1||TMA;DEC|24576",
        "k||dtr_k2_gen1|DEC|TMA|24704",
        "5|tile_rows=16|dtr_m1f2_db|MMA_M1F_DB 1;DEC|TMA|28800",
        "6||dtr_m1f1_db|MMA_M1F_DB 1;DEC|TMA|32896",
        "6|m1f_db=0|dtr_m1f1||DEC|20480",
    ];
    for row in cases {
        let p: Vec<_> = row.split('|').collect();
        let (g, rows, form, rule) = match p[0] {
            "p" => (&pg, 8, k4p5, "trellis_mma"),
            "k" => (&tg, 16, k4, "trellis_turned"),
            "5" => (&tg, 16, "trellis_k5_mul1_f16", "trellis_turned"),
            "6" => (&tg, 16, "trellis_k6_mul1_f16", "trellis_turned"),
            _ => (&tg, 16, k4p5, "trellis_turned"),
        };
        let mut dev = pinned(&plat, Compute::Bf16, form);
        let kvs = p[1].replace("T16", t16);
        for kv in kvs.split(',').filter(|s| !s.is_empty()) {
            dev.knobs.parse(&format!("{rule}:{kv}")).unwrap();
        }
        let plan = low(g, rows, &dev);
        assert_entries(form, &plan, &[p[2]]);
        for (i, want) in [(3, true), (4, false)] {
            let ex = p[i]
                .replace("BASE", base)
                .replace("TN1", "MMA_K2_TURNED 1")
                .replace("TN0", "MMA_K2_TURNED 0")
                .replace("S0", "MMA_K2_SPLIT 0")
                .replace("S1", "MMA_K2_SPLIT 1")
                .replace("TMA", "DTR_K4P5_TMA 1")
                .replace("DEC", "DTR_DEC_TMA 1");
            let nl = if want { "\n" } else { "" };
            for d in ex.split(';').filter(|s| !s.is_empty()) {
                let pat = format!("#define {d}{nl}");
                assert_eq!(has_def(&plan, p[2], &pat), want, "{d}");
            }
        }
        let (name, smem): (_, usize) = (format!("{rule}_{form}"), p[5].parse().unwrap());
        let step = plan.steps.iter().find(|s| s.kernel.name() == name).unwrap();
        assert_eq!(step.kernel.needs().group_bytes, smem);
    }
}

#[test]
fn k6_tma_and_knobs() {
    for bad in "pre_tma=2 dec_evict=2 t4_min_blocks=0 t12_min_blocks=17".split(' ') {
        let r = Knobs::default().parse(&format!("trellis_turned:{bad}"));
        assert!(r.is_err(), "{bad}");
    }
    let (form, pre_name, dec_name) = (
        "trellis_k6_mul1_f16",
        "trellis_turned_f16_trellis_k6_mul1_f16",
        "trellis_turned_trellis_k6_mul1_f16",
    );
    let g = signs(2048, 4096, 2048);
    let (s121, s120) = (gb10(), sm120("cuda sm_120", 170, 1502e9));
    let tma = "#define DTR_PRE_TMA 1\n";
    let run = |r, d: &_, pfx: &str, pat: &str| {
        let p = low(&g, r, d);
        let pre = p.steps.iter().find(|s| s.kernel.name() == pre_name);
        let bytes = pre.unwrap().kernel.needs().group_bytes;
        let hit = cuda_texts(&p)
            .iter()
            .any(|(_, e, t)| e.starts_with(pfx) && t.contains(pat));
        (bytes, hit)
    };
    for (rows, nt, on_b, off_b, blk) in [
        (24u64, 4, 24_576usize, 40_960usize, 4),
        (64, 8, 28_800, 28_672, 3),
        (256, 12, 36_992, 36_864, 3),
        (2048, 16, 45_184, 45_056, 2),
    ] {
        let pfx = format!("dtr_pre_m1f_{nt}");
        let def = format!("#define DTR_GEN{nt}_BLK {blk}\n");
        let mut d121 = pinned(&s121, Compute::Bf16, form);
        assert_eq!(run(rows, &d121, &pfx, tma), (on_b, true), "on r={rows}");
        let min_blk = format!("trellis_turned:t{nt}_min_blocks={blk}");
        d121.knobs.parse(&min_blk).unwrap();
        assert!(run(rows, &d121, &pfx, &def).1, "blk r={rows}");
        d121.knobs.parse("trellis_turned:pre_tma=0").unwrap();
        assert_eq!(run(rows, &d121, &pfx, tma), (off_b, false), "off r={rows}");
    }
    let mut d120 = pinned(&s120, Compute::Bf16, form);
    assert!(!run(24, &d120, "", tma).1);
    d120.knobs.parse("trellis_turned:pre_tma=1").unwrap();
    assert_eq!(run(24, &d120, "", tma), (24_576, true));
    let entry = "dtr_m1f1_db";
    for plat in [&s121, &s120] {
        let mut d = pinned(plat, Compute::Bf16, form);
        let ev0 = "#define DTR_DEC_EVICT 0\n";
        assert!(!has_def(&low(&g, 1, &d), entry, ev0));
        d.knobs.parse("trellis_turned:dec_evict=0").unwrap();
        assert!(has_def(&low(&g, 1, &d), entry, ev0));
        for (tile, kv, def) in [
            (8, "t8_min_blocks=3", "#define DTR_T1_BLK 3\n"),
            (16, "t16_min_blocks=3", "#define DTR_T2_BLK 3\n"),
            (32, "t4_min_blocks=2", "#define DTR_T4_BLK 2\n"),
        ] {
            let mut dt = pinned(plat, Compute::Bf16, form);
            for kv in [format!("tile_rows={tile}").as_str(), kv] {
                dt.knobs.parse(&format!("trellis_turned:{kv}")).unwrap();
            }
            let p = low(&g, 1, &dt);
            assert!(p.steps.iter().any(|s| s.kernel.name() == dec_name));
            let hit = cuda_texts(&p).iter().any(|(_, _, t)| t.contains(def));
            assert!(hit, "{kv}");
        }
    }
}

#[test]
fn k3_small_m_knobs() {
    use tessera_lower::Compute::Bf16;
    use tessera_rule_cases::testing::trellis::{
        assert_entries, cuda_texts, gb10, has_def, low, pinned, sm120,
    };
    use tessera_testkit::graphs::{TurnPost, TurnedLinear, turned_linear};
    let (gb, dn) = (base_graph(), "trellis_turned_trellis_k3_pmul1x_f16");
    let t = scoped_tree(&gb, 64, "sm_121", &[] as &[&str]);
    let ks = [
        (24, 6656, 19968, 3),
        (32, 6656, 19968, 3),
        (24, 256, 6656, 13),
        (32, 256, 6656, 13),
        (32, 19968, 6656, 1),
        (16, 6656, 19968, 2),
    ];
    for (m, k, n, w) in ks {
        assert_eq!(dtr_ks(m, k, n, &t, "trellis_turned").unwrap(), w);
    }
    let g = turned_linear(&TurnedLinear {
        k: 2048,
        n: 16384,
        max_rows: 64,
        post: TurnPost::Signs,
    });
    for plat in [&gb10(), &sm120("cuda sm_120", 170, 1502e9)] {
        let mut d = pinned(plat, Bf16, "trellis_k3_pmul1x_f16");
        d.knobs.parse("trellis_turned:prefill_min_rows=33").unwrap();
        d.knobs.parse("trellis_turned:splits=1").unwrap();
        let chk = |dev: &tessera_lower::Device, r, ent, tma, bytes| {
            let p = low(&g, r, dev);
            assert_entries(ent, &p, &[ent]);
            assert_eq!(has_def(&p, ent, "#define DTR_DEC_TMA 1"), tma);
            let s = p.steps.iter().find(|s| s.kernel.name() == dn).unwrap();
            assert_eq!(s.kernel.needs().group_bytes, bytes, "r={r}");
        };
        chk(&d, 8, "dtr_k2_gen1", false, 20_480);
        chk(&d, 16, "dtr_k2_gen2", false, 20_480);
        let mut d0 = d.clone();
        d0.knobs.parse("trellis_turned:dec_tma=0").unwrap();
        for r in [24, 32] {
            chk(&d, r, "dtr_k2_gen4", true, 20_608);
            chk(&d0, r, "dtr_k2_gen4", false, 20_480);
        }
        d.knobs.parse("trellis_turned:t4_min_blocks=2").unwrap();
        let ok = cuda_texts(&low(&g, 32, &d))
            .iter()
            .any(|(_, e, s)| *e == "dtr_k2_gen4" && s.contains("#define DTR_T4_BLK 2\n"));
        assert!(ok);
    }
}

#[test]
fn sm89_knobs() {
    let g = base_graph();
    let t = scoped_tree(&g, 512, "sm_89", &[] as &[&str]);
    let sk = |m, n, k| cuda_pre_ks(&t, "trellis_turned", m, n, k, 128).unwrap();
    assert_eq!(
        (
            sk(128, 4096, 4096),
            sk(512, 1536, 6144),
            sk(512, 6144, 4096),
            sk(512, 7168, 4096),
        ),
        (8, 6, 2, 1)
    );
    let dtr = super::tune::DtrTune::at(&t.knobs, plan_target(&t, 512), "trellis_turned");
    assert_eq!(
        (
            dtr.prep_rms(),
            dtr.prep_norm_min_rows(),
            dtr.out_stream_mb(),
            dtr.dec_tma(),
            dtr.pre_tma(),
            dtr.t16_min_blocks(),
        ),
        (1, 4096, 64, 0, 0, None)
    );
    let pt = PickedTune::at(&t.knobs, plan_target(&t, 8192));
    assert_eq!(pt.group_par_min_rows(), 8192);
    assert_eq!(super::tune::group_par_blocks(pt, 4096, 128), 1);
    assert_eq!(super::tune::group_par_blocks(pt, 8192, 128), 2);
}

#[test]
fn pmcgx_sm121_tile16_lowering() {
    use tessera_lower::Compute::Bf16;
    use tessera_rule_cases::testing::trellis::{assert_entries, gb10, low, pinned};
    use tessera_testkit::graphs::{TurnPost, TurnedLinear, turned_linear};
    let mk = |k, n| {
        turned_linear(&TurnedLinear {
            k,
            n,
            max_rows: 32,
            post: TurnPost::Signs,
        })
    };
    let dev = pinned(&gb10(), Bf16, "trellis_k4_pmcgx");
    assert_entries(
        "gdp_wo",
        &low(&mk(1536, 3072), 16, &dev),
        &["dtr_k4_pmcgx_t2s"],
    );
    assert_entries(
        "moe_up",
        &low(&mk(768, 3072), 16, &dev),
        &["dtr_k4_pmcgx_t2"],
    );
    assert_entries("tiny", &low(&mk(512, 512), 16, &dev), &["dtr_k4_pmcgx_t1s"]);
    let mut ovr = dev.clone();
    ovr.knobs
        .parse("trellis_turned:tile8_min_groups=64")
        .unwrap();
    assert_entries(
        "ovr",
        &low(&mk(1536, 3072), 16, &ovr),
        &["dtr_k4_pmcgx_t1s"],
    );
}
