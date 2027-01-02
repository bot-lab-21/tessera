//! Tests for fused CUDA decode ReLU^2 MoE.

mod common;
mod decode;

use common::{
    R2Cfg, cuda_runner, defines, entry_of, ergo_moe_graph, l2, r2_device, r2_knobs, rel_l2, shard4,
    with_direct_mix,
};
use decode::{DN, GRP, PF_UP, R2_DEC, R2_PF, UP, pack_trellis, run_pair, step_flags};
use tessera_cuda_trellis_relu2::RELU2_COMMON;
use tessera_device::{Backend, flatten_local};
use tessera_graph::{Graph, NodeId, Op, Order, Stage};
use tessera_graph_passes::MoeShard;
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, F32_FORM, named};
use tessera_lower::{Compute, Device, Plan, Platform, Weight};
use tessera_rule_cases::testing::cuda::find_step;
use tessera_rule_cases::testing::trellis::{fill_f32, gb10, gpu_platform, layer_scope, low};
use tessera_rule_cases::testing::trellis::{scope_node, sm120};
use tessera_rule_cases::testing::{bits, names, scope};
use tessera_rules as _;
use tessera_run::open;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

const R_SK: &str = "picked_trellis_relu2_decode:up_split_k";
const K2: &str = "trellis_k2_mul1";
const K3: &str = "trellis_k3_mul1";
const GEN_BLK: &str = "R2_DEC_GEN_BLK";
const EVICT: &str = "R2_DEC_EVICT";
const B3_FS: [&str; 2] = ["trellis_k2p5_pmul1x_f16", "trellis_k2_pmul1x_f16"];
const SMEM: [usize; 2] = [48 << 10, 99 << 10];

fn rtx6000() -> Platform {
    sm120("NVIDIA RTX PRO 6000", 188, 1792e9)
}
fn k2_dev(p: &Platform, ranks: usize, rank: u32) -> Device {
    r2_device(p, [K2, K2], true, Compute::Bf16, ranks, rank)
}
fn r2d(p: &Platform, f: [&str; 2], b: bool) -> Device {
    r2_device(p, f, b, Compute::Bf16, 1, 0)
}
fn dev_k(p: &Platform, f: [&str; 2], k: &[(&str, u64)]) -> Device {
    let mut d = r2d(p, f, true);
    d.knobs = r2_knobs(R2_DEC, k);
    d
}
fn assert_dec_k2(plan: &Plan, sk: usize, [up, dn]: [&str; 2], tag: &str) {
    assert_eq!(find_step(plan, UP).kernel.sizes()[3], sk, "{tag}");
    let want = [up, dn].map(|e| format!("r2c_dec_{e}_k2_mul1"));
    assert_eq!([entry_of(plan, UP), entry_of(plan, DN)], want, "{tag}");
}
fn assert_dec_picked(plan: &Plan, grouped: Option<bool>, tag: &str) {
    let ns = names(plan);
    assert!(ns.contains(&UP) && ns.contains(&DN), "{tag}: {ns:?}");
    assert!(grouped.is_none_or(|g| ns.contains(&GRP) == g), "{tag}");
    let pre = |n: &&str| n.starts_with("picked_trellis_mma") || n.starts_with("picked_trellis_pre");
    assert!(!ns.iter().any(pre), "{tag}: {ns:?}");
}
fn assert_no_up(g: &Graph, dev: &Device, rows: &[u64]) {
    for &r in rows {
        assert!(!names(&low(g, r, dev)).contains(&UP));
    }
}
fn assert_entries(plan: &Plan, want: [&str; 2]) {
    assert_eq!([entry_of(plan, UP), entry_of(plan, DN)], want);
}
fn assert_over_prefill(g: &Graph, dev: &Device, rows_list: &[u64], tag: &str) {
    for &r in rows_list {
        let ns = names(&low(g, r, dev));
        assert!(!ns.contains(&UP) && ns.contains(&PF_UP), "{tag}/r={r}");
    }
}

#[test]
fn dec_ergo_shards() {
    let base = ergo_moe_graph(R2Cfg::ergo());
    let (tp, ep) = (shard4(&base, MoeShard::Tp), shard4(&base, MoeShard::Ep));
    let s120 = sm120("NVIDIA sm_120", 170, 1792e9);
    let tp_g: &[(u64, bool)] = &[(1, false), (4, true)];
    let tp_s: &[(u64, bool)] = &[(4, true), (8, true), (32, true), (72, true)];
    let specs = &[
        ("gb10", gb10(), &[289, 290, 512][..], tp_g),
        ("sm120", s120, &[73, 74, 191, 192][..], tp_s),
    ];
    let cases = [
        (1u64, false, 3usize, ["up", "dn1"]),
        (2, true, 3, ["up", "dn1"]),
        (4, true, 3, ["up", "dn1"]),
        (8, true, 3, ["up", "dn1"]),
        (32, true, 1, ["up2", "dn1"]),
        (72, true, 1, ["up2", "dn2"]),
    ];
    for (pn, plat, over, tp_rows) in specs {
        for (sn, rank) in [("ep-r0", 0u32), ("ep-r1", 1)] {
            let dev = k2_dev(plat, 4, rank);
            for (rows, grp, sk, want) in cases {
                let (tag, p) = (format!("{pn}/{sn}/r={rows}"), low(&ep, rows, &dev));
                assert_dec_picked(&p, Some(grp), &tag);
                assert_dec_k2(&p, sk, want, &tag);
                assert!(!matches!(rows, 2 | 4) || find_step(&p, GRP).kernel.sizes()[2] == 4);
                let ev = (rows <= 4).then_some("1");
                let bk = (rows <= 4 && *pn == "gb10").then_some("2");
                for s in [UP, DN] {
                    let defs = prefix_defs(&p, s);
                    assert_eq!(def_val(&defs, EVICT), ev, "{tag}/{s}");
                    assert_eq!(def_val(&defs, "R2_DEC_K2_BLK"), bk, "{tag}/{s}");
                }
            }
            if *pn == "gb10" {
                for r in [128u64, 256, 288] {
                    assert_dec_picked(&low(&ep, r, &dev), Some(true), &format!("{pn}/{sn}/r={r}"));
                }
            }
            assert_over_prefill(&ep, &dev, over, &format!("{pn}/{sn}"));
            let ex = r2_device(plat, [K2, K2], false, Compute::Exact, 4, rank);
            assert_no_up(&ep, &ex, &[1, 72]);
        }
        let tp_dev = k2_dev(plat, 4, 0);
        for &(r, grp) in *tp_rows {
            assert_dec_picked(&low(&tp, r, &tp_dev), Some(grp), &format!("{pn}/tp/{r}"));
        }
        assert_over_prefill(&tp, &tp_dev, over, &format!("{pn}/tp-r0"));
    }
    let k3_dev = r2_device(&gb10(), [K3; 2], true, Compute::Bf16, 4, 0);
    assert_over_prefill(&ep, &k3_dev, &[73, 74], "gb10/k3/ep-r0");
}
#[test]
fn dec_dual_up() {
    let (p, dev) = (gb10(), k2_dev(&gb10(), 1, 0));
    let g12 = ergo_moe_graph(R2Cfg::new(64, 8, 2048, 1536, true, true, false));
    let p12 = low(&g12, 4, &dev_k(&p, [K2; 2], &[("up_split_k", 1)]));
    assert!(names(&p12) == [GRP, UP, DN] && entry_of(&p12, UP) == "r2c_dec_up2_k2_mul1");
    let mut cfg = R2Cfg::small();
    cfg.with_tail = false;
    let g = ergo_moe_graph(cfg);
    let pg = low(&g, 16, &dev);
    assert!(names(&pg) == [GRP, UP, DN] && entry_of(&pg, UP) == "r2c_dec_up_k2_mul1");
    let p_no = low(&g, 16, &dev_k(&p, [K2; 2], &[("group_min_rows", 17)]));
    assert_eq!(names(&p_no), [UP, DN]);
}
#[test]
fn dec_ergo_split_k() {
    let ep = shard4(&ergo_moe_graph(R2Cfg::ergo()), MoeShard::Ep);
    let dev = k2_dev(&gb10(), 4, 0);
    for r in [5u64, 9, 16, 20, 24, 40, 64] {
        let (sk, w) = match r {
            ..40 => (3usize, ["up", "dn1"]),
            40 => (1, ["up2", "dn1"]),
            _ => (1, ["up2", "dn2"]),
        };
        let (p, tag) = (low(&ep, r, &dev), format!("gb10/r={r}"));
        assert_dec_picked(&p, Some(r > 1), &tag);
        assert_dec_k2(&p, sk, w, &tag);
    }
    for (h, f) in [(1024, 4096), (8192, 6144)] {
        let mut c = R2Cfg::ergo();
        (c.hidden, c.ffn) = (h, f);
        let p = low(&shard4(&ergo_moe_graph(c), MoeShard::Ep), 24, &dev);
        assert_eq!(find_step(&p, UP).kernel.sizes()[3], 1);
    }
}
#[test]
fn dec_format_guards() {
    let sm89 = gpu_platform(["cuda", "sm_89", "NVIDIA sm_89"], 128, 1008e9, SMEM, false);
    let plats = [("gb10", gb10()), ("sm89", sm89)];
    let (k4, p3, p4) = ("trellis_k4_mul1", "trellis_k3_pmcgx", "trellis_k4_pmcgx");
    let mut forms: Vec<_> = [K2, K3, k4, p3, p4, "trellis_k1p5_pmcgx"]
        .into_iter()
        .map(|f| (f, f))
        .collect();
    forms.push((K2, p3));
    for (si, so) in [(true, true), (true, false), (false, true), (false, false)] {
        let mut c = R2Cfg::small();
        (c.signs_in, c.signs_out) = (si, so);
        let g = ergo_moe_graph(c);
        for &(uf, df) in &forms {
            for bf16 in [false, true] {
                for &(pn, ref plat) in &plats {
                    let tag = format!("{pn}/{uf}/{df}");
                    assert_dec_picked(&low(&g, 16, &r2d(plat, [uf, df], bf16)), Some(true), &tag);
                }
            }
        }
    }
    let plat = gb10();
    let mut cx = R2Cfg::small();
    cx.extra_relu_reader = true;
    let (gx, dev) = (ergo_moe_graph(cx), k2_dev(&plat, 1, 0));
    assert_no_up(&gx, &dev, &[1, 4, 32]);
    let g = ergo_moe_graph(R2Cfg::small());
    for (f, b) in [(K2, false), (K2, true), ("trellis_k1p5_pmcgx", true)] {
        let ex = r2_device(&plat, [f; 2], b, Compute::Exact, 1, 0);
        assert_no_up(&g, &ex, &[1, 16]);
    }
    let kvs = [
        ("group_min_rows", 2),
        ("dual_ob_min_rows", 2),
        ("dual_up", 1),
        ("up_split_k", 1),
    ];
    let mut kd = dev_k(&plat, [K2; 2], &kvs);
    kd.knobs.set("picked_trellis_decode:max_rows", 1).unwrap();
    let kp = low(&g, 2, &kd);
    assert_dec_picked(&kp, Some(true), "knobs");
    assert_entries(&kp, ["r2c_dec_up2_k2_mul1", "r2c_dec_dn2_k2_mul1"]);
}
/// At 8 rows, only sm_120 hands K2 plain forms over.
#[test]
fn dec_k2_plain_handoff() {
    let g = ergo_moe_graph(R2Cfg::new(64, 2, 256, 256, true, true, true));
    let sm120 = sm120("NVIDIA sm_120", 170, 1792e9);
    for (p, want) in [(sm120, "picked_trellis_decode"), (gb10(), R2_DEC)] {
        let dev = r2d(&p, ["trellis_k1p5_pmcgx"; 2], true);
        assert!(low(&g, 8, &dev).steps.iter().any(|s| s.rule == want));
    }
}
#[test]
fn dec_flatten_symbols() {
    let src = include_str!("../src/trellis_relu2/decode.cu");
    let dispatch = include_str!("../src/trellis_relu2/dispatch.cuh");
    let shared = include_str!("../src/trellis_relu2/shared.cuh");
    let shared = ("shared.cuh", shared);
    let rowset = (
        "rowset.cuh",
        include_str!("../src/trellis_relu2/rowset.cuh"),
    );
    let local = [RELU2_COMMON, ("dispatch.cuh", dispatch), shared, rowset];
    let dec = flatten_local(Backend::Cuda, "moe_relu2.kernel", src, &local);
    assert!(dec.contains("r2c_dec_dn_split_k3"));
    let fs = [
        "k2_mul1", "k3_mul1", "k4_mul1", "k3_pmcgx", "k4_pmcgx", "gen", "k2_gen",
    ];
    for k in ["up", "up2", "dn1", "dn2"] {
        for f in fs {
            assert!(dec.contains(&format!("r2c_dec_{k}_{f}")), "missing {k}_{f}");
        }
    }
}

type ParityCase = (usize, bool, &'static [(&'static str, u64)]);

fn prefix_defs(plan: &Plan, name: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for line in defines(plan, name) {
        let p: Vec<_> = line.split_whitespace().collect();
        assert_eq!(p.len(), 3, "unexpected define: {line}");
        let (k, v) = (p[1].to_string(), p[2].to_string());
        assert!(!out.iter().any(|(ek, _)| ek == &k), "dup {k}: {out:?}");
        out.push((k, v));
    }
    out
}
fn def_val<'a>(defs: &'a [(String, String)], key: &str) -> Option<&'a str> {
    defs.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
}

fn run_dec_parity(form_name: &str, k2: usize, softcap: f32, bf16s: &[bool], cases: &[ParityCase]) {
    let Some((settings, plat)) = cuda_runner(false) else {
        return;
    };
    let mut cfg = R2Cfg::new(4, 2, 256, 256, true, true, false);
    cfg.softcap = softcap;
    let (g, form) = (ergo_moe_graph(cfg), named(form_name).unwrap());
    let (mut rng, e, h, f) = (Noise(23 + k2 as u64), 4usize, 256usize, 256usize);
    let us = if softcap > 0.0 { 1.6 } else { 0.4 };
    let ds = if softcap > 0.0 { 0.025 } else { 0.4 };
    let up_p = pack_trellis(e, h, f, k2, &mut rng);
    let dn_p = pack_trellis(e, f, h, k2, &mut rng);
    let ref_w = vec![
        fill_f32(vec![h], 0.4, &mut rng),
        Tensor::f32(vec![e, f, h], form.unpack_all(&up_p)),
        fill_f32(vec![e, h], 0.4, &mut rng),
        fill_f32(vec![e, f], us, &mut rng),
        Tensor::f32(vec![e, h, f], form.unpack_all(&dn_p)),
        fill_f32(vec![e, f], 0.4, &mut rng),
        fill_f32(vec![e, h], ds, &mut rng),
        fill_f32(vec![h], 0.4, &mut rng),
    ];
    let cm = (7 << 5) | (3 << 9);
    let pk = [(1, form, &up_p[..]), (4, form, &dn_p[..])];
    for &bf16 in bf16s {
        let base_dev = r2d(&plat, [form_name; 2], bf16);
        for &(rows, grp, ovs) in cases {
            let mut dev = base_dev.clone();
            ovs.iter().for_each(|&(k, v)| dev.knobs.set(k, v).unwrap());
            let plan = low(&g, rows as u64, &dev);
            let tag = format!("{form_name}/{bf16}/{rows}");
            assert_dec_picked(&plan, Some(grp), &tag);
            let m = [5 << 5, cm][usize::from(softcap > 0.0)];
            let wf = if bf16 { m } else { 0 };
            assert_eq!(step_flags(&plan, UP) & cm, wf, "{tag}/flags");
            if let Some(&(_, sk)) = ovs.iter().find(|p| p.0 == R_SK) {
                assert_eq!(find_step(&plan, UP).kernel.sizes()[3], sk as usize);
            }
            let iv = (0..rows * 2).map(|i| (i % e) as u32).collect();
            let x = fill_f32(vec![rows, h], 0.4, &mut rng);
            let ins = [x, Tensor::u32(vec![rows, 2], iv)];
            let (gf, wf) = run_pair(plan, &settings, &g, &ref_w, pk, &ins);
            let (cos, err) = (cosine_f32(&gf, &wf), max_abs_diff(&gf, &wf));
            let rl = rel_l2(&gf, &wf);
            let (lim, rlim) = if bf16 { (5e-2, 5e-2) } else { (5e-3, 1e-2) };
            assert!(
                cos > 0.999 && err < lim && l2(&wf) > 0.0 && rl < rlim,
                "{tag} {cos} {err} {rl}"
            );
        }
    }
}

#[test]
fn dec_cuda_parity() {
    const P_MR: &str = "picked_trellis_decode:max_rows";
    const R_GM: &str = "picked_trellis_relu2_decode:group_min_rows";
    const R_DO: &str = "picked_trellis_relu2_decode:dual_ob_min_rows";
    const R_DU: &str = "picked_trellis_relu2_decode:dual_up";
    let ungrp: &[_] = &[(R_GM, 17), (R_DO, 17), (R_SK, 2)];
    let k2_c = [
        (16, false, ungrp),
        (4, true, &[(P_MR, 1), (R_DU, 1)]),
        (16, true, &[]),
    ];
    run_dec_parity(K2, 4, 0.0, &[false, true], &k2_c);
    let p_c: [ParityCase; 3] = [
        (16, false, ungrp),
        (4, true, &[(P_MR, 1), (R_SK, 2), (R_DO, 17)]),
        (16, true, &[(P_MR, 1), (R_SK, 1), (R_DU, 1), (R_DO, 2)]),
    ];
    run_dec_parity("trellis_k2p5_pmul1x_f16", 5, 0.0, &[true], &p_c);
    let cap_c: [ParityCase; 3] = [(1, false, &[]), (4, true, &[]), (8, true, &[])];
    run_dec_parity("trellis_k2p5_pmul1x_f16", 5, 16.0, &[false, true], &cap_c);
    let k3_c: [ParityCase; 4] = [
        (1, false, &[(R_SK, 1)]),
        (1, false, &[(R_SK, 2)]),
        (4, true, &[(R_DU, 0)]),
        (8, true, &[(R_DU, 0)]),
    ];
    for (f, k2) in [(K3_HALF, 6), ("trellis_k2_pmul1x_f16", 4)] {
        run_dec_parity(f, k2, 16.0, &[false, true], &k3_c);
    }
    let dual: &[_] = &[(R_DU, 1), (R_DO, 1)];
    for (f, k2) in [
        ("trellis_k2_mul1_f16", 4),
        ("trellis_k3_mul1_f16", 6),
        ("trellis_k4_mul1_f16", 8),
        ("trellis_k5_mul1_f16", 10),
        ("trellis_k6_mul1_f16", 12),
    ] {
        run_dec_parity(f, k2, 0.0, &[true], &[(16, true, &[]), (16, true, dual)]);
    }
}

#[test]
fn dec_mul1_f16_metadata() {
    let (g, plat) = (ergo_moe_graph(R2Cfg::small()), gb10());
    let sm75 = Platform::preset("cuda", "sm_75").unwrap();
    let dual_k = &[
        ("dual_up", 1),
        ("dual_ob_min_rows", 1),
        ("gen_min_blocks", 3),
    ];
    let chk_smem = |p: &Plan, n: &str, w: usize| {
        let k = &find_step(p, n).kernel;
        assert!(k.needs().group_bytes == w && k.load(0).unwrap().group_bytes == w as f64);
    };
    let blk = |p: &Plan, n: &str| def_val(&prefix_defs(p, n), GEN_BLK).map(str::to_string);
    let specs = [
        ("trellis_k2_mul1_f16", 4u32, 12_288usize, 24_576usize),
        ("trellis_k3_mul1_f16", 6, 16_384, 32_768),
        ("trellis_k4_mul1_f16", 8, 20_480, 20_480),
        ("trellis_k5_mul1_f16", 10, 24_576, 24_576),
        ("trellis_k6_mul1_f16", 12, 28_672, 28_672),
    ];
    for (form, k2, single, dual) in specs {
        let p = low(&g, 16, &r2d(&plat, [form; 2], true));
        assert_dec_picked(&p, Some(true), form);
        assert_entries(&p, ["r2c_dec_up_k2_gen", "r2c_dec_dn1_k2_gen"]);
        let k2s = k2.to_string();
        for (n, kind) in [(UP, "1"), (DN, "2")] {
            let d = prefix_defs(&p, n);
            for (k, v) in [
                ("R2_ONLY_K2", k2s.as_str()),
                ("R2_ONLY_BOOK", "5"),
                ("R2_ONLY_K2_GEN", "1"),
                ("R2_ONLY_KIND", kind),
            ] {
                assert_eq!(def_val(&d, k), Some(v), "{form}/{n}/{k}");
            }
            chk_smem(&p, n, single);
        }
        let p2 = low(&g, 16, &dev_k(&plat, [form; 2], dual_k));
        assert_entries(&p2, ["r2c_dec_up2_k2_gen", "r2c_dec_dn2_k2_gen"]);
        for (n, kind) in [(UP, "4"), (DN, "3")] {
            chk_smem(&p2, n, dual);
            let d = prefix_defs(&p2, n);
            assert!(def_val(&d, GEN_BLK) == Some("3") && def_val(&d, "R2_ONLY_KIND") == Some(kind));
        }
        let ws = if k2 <= 8 { "3" } else { "2" };
        let wd = if k2 == 8 { "3" } else { "2" };
        for (ks, w) in [(&[("gen_min_blocks", 3)][..], ws), (dual_k, wd)] {
            let p = low(&g, 16, &dev_k(&sm75, [form; 2], ks));
            assert!(blk(&p, UP).as_deref() == Some(w) && blk(&p, DN).as_deref() == Some(w));
        }
        if matches!(k2, 4 | 6) {
            let ks = &[("dual_up", 1), ("up_split_k", 2), ("gen_min_blocks", 3)];
            let pu = low(&g, 16, &dev_k(&sm75, [form; 2], ks));
            assert!(entry_of(&pu, UP) == "r2c_dec_up_k2_gen");
            assert_eq!(blk(&pu, UP).as_deref(), Some("3"));
        }
    }
}
#[test]
fn dec_shard_fallback_zeros() {
    let ep = shard4(&ergo_moe_graph(R2Cfg::ergo()), MoeShard::Ep);
    let mut dev = k2_dev(&gb10(), 4, 0);
    dev.knobs.set("rms_gather_mix:min_rows", 128).unwrap();
    dev.knobs.set("rms_scale_mix:max_rows", 1).unwrap();
    let p = low(&ep, 16, &dev);
    assert!(names(&p).contains(&"block_rms") && step_flags(&p, DN) & (1 << 4) == 0);
}
#[test]
fn dec_ergo_knobs() {
    let (g, plat) = (ergo_moe_graph(R2Cfg::small()), gb10());
    let inspect = |form: &str, spec: &str| {
        let mut dev = r2d(&plat, [form; 2], true);
        if !spec.is_empty() {
            dev.knobs.parse(&format!("{R2_DEC}:{spec}")).unwrap();
        }
        let p = low(&g, 16, &dev);
        [UP, DN].map(|n| {
            let k = find_step(&p, n).kernel.load_key().unwrap();
            (prefix_defs(&p, n), k, step_flags(&p, n))
        })
    };
    let def_k2 = inspect(K2, "");
    for (defs, _, _) in &def_k2 {
        for m in [EVICT, "R2_DEC_K2_BLK", "R2_DEC_K3_BLK", GEN_BLK] {
            assert_eq!(def_val(defs, m), None, "{m}");
        }
    }
    let ev0 = inspect(K2, "evict=0");
    let (bm4, bm8) = (inspect(K2, "bm=4"), inspect(K2, "bm=8"));
    assert!(def_val(&ev0[0].0, EVICT) == Some("0") && ev0[0].1 != def_k2[0].1);
    assert!(def_val(&ev0[1].0, EVICT) == Some("0") && ev0[1].1 != def_k2[1].1);
    assert!(bm4[0].2 & (1 << 8) != 0 && bm8[0].2 & (1 << 8) == 0 && bm4[0].1 != bm8[0].1);
    for (f, sp, k, v, both) in [
        (K2, "k2_min_blocks=4", "R2_DEC_K2_BLK", "4", true),
        (K3, "k3_min_blocks=4", "R2_DEC_K3_BLK", "4", false),
        ("trellis_k4_mul1", "gen_min_blocks=3", GEN_BLK, "3", false),
        ("trellis_k1p5_pmcgx", "gen_min_blocks=3", GEN_BLK, "3", true),
    ] {
        let (def, got) = (inspect(f, ""), inspect(f, sp));
        let ok = def_val(&def[0].0, k).is_none() && def_val(&got[0].0, k) == Some(v);
        assert!(ok && got[0].1 != def[0].1 && (!both || def_val(&got[1].0, k) == Some(v)));
    }
    let dev = k2_dev(&plat, 1, 0);
    scope::off(g, 16, 32, &dev, &format!("{R2_DEC}:max_rows=1"), "");
}
#[test]
fn dec_k2_defers_small() {
    let tp = shard4(&ergo_moe_graph(R2Cfg::ergo()), MoeShard::Tp);
    let mut dev = r2_device(&rtx6000(), B3_FS, true, Compute::Bf16, 4, 0);
    for r in [1, 4, 8] {
        let ns = names(&low(&tp, r, &dev));
        assert!(ns.contains(&"picked_trellis_dec_fc1") && ns.contains(&"picked_trellis_dec_down"));
    }
    assert_dec_picked(&low(&tp, 16, &dev), Some(true), "r16");
    dev.knobs.set("picked_trellis_decode:max_rows", 1).unwrap();
    assert_dec_picked(&low(&tp, 4, &dev), Some(true), "ov");
}
#[test]
fn dec_softcap_k2_sm120() {
    let mut cfg = R2Cfg::ergo();
    cfg.softcap = 16.0;
    let tp = shard4(&ergo_moe_graph(cfg), MoeShard::Tp);
    let plain = shard4(&ergo_moe_graph(R2Cfg::ergo()), MoeShard::Tp);
    let dev = r2_device(&rtx6000(), B3_FS, true, Compute::Bf16, 4, 0);
    let cap_s = 16.0f32.to_bits().to_string();
    let check = |plan: &Plan, ev: Option<&str>, blk: &str, tag: &str| {
        for s in [UP, DN] {
            let d = prefix_defs(plan, s);
            let want_c = (s == UP).then_some(cap_s.as_str());
            assert_eq!(def_val(&d, EVICT), ev, "{tag}/{s}: {d:?}");
            assert_eq!(def_val(&d, GEN_BLK), Some(blk), "{tag}/{s}: {d:?}");
            assert_eq!(def_val(&d, "R2_CLAMP_BITS"), want_c, "{tag}/{s}");
        }
    };
    let cm = (7 << 5) | (3 << 9);
    let want = ["r2c_dec_up_k2_gen", "r2c_dec_dn1_k2_gen"];
    let gb_dev = r2_device(&gb10(), [B3_FS[1]; 2], true, Compute::Bf16, 4, 0);
    for r in [1u64, 4, 8] {
        let (plan, tag) = (low(&tp, r, &dev), format!("sm120/cap/r={r}"));
        assert_dec_picked(&plan, Some(r > 1), &tag);
        assert_entries(&plan, want);
        if r <= 4 {
            assert_entries(&low(&tp, r, &gb_dev), want);
        }
        check(&plan, (r <= 4).then_some("1"), "3", &tag);
        assert_eq!(step_flags(&plan, UP) & cm, cm, "{tag}/flags");
    }
    assert_eq!(step_flags(&low(&plain, 16, &dev), UP) & cm, 5 << 5);
    assert_eq!(step_flags(&low(&tp, 512, &dev), PF_UP) & cm, cm);
    for (knobs, ev, blk) in [
        (&[("evict", 0), ("gen_min_blocks", 2)][..], Some("0"), "2"),
        (&[("evict", 0)][..], Some("0"), "3"),
        (&[("gen_min_blocks", 2)][..], Some("1"), "2"),
    ] {
        let mut ov = dev.clone();
        ov.knobs = r2_knobs(R2_DEC, knobs);
        let plan = low(&tp, 4, &ov);
        assert_dec_picked(&plan, Some(true), "sm120/cap/ov");
        check(&plan, ev, blk, "ov");
    }
}
#[test]
fn dec_softcap_bf16_parity() {
    let Some((settings, plat)) = cuda_runner(false) else {
        return;
    };
    let (e, h, f, mut rng) = (4usize, 256usize, 256usize, Noise(91));
    let [uf, df] = B3_FS.map(|n| named(n).unwrap());
    let up_p = pack_trellis(e, h, f, 5, &mut rng);
    let dn_p = pack_trellis(e, f, h, 4, &mut rng);
    let (up_w, dn_w) = (uf.unpack_all(&up_p), df.unpack_all(&dn_p));
    let rbf16 = |x: f32| {
        let b = x.to_bits();
        f32::from_bits(b.wrapping_add(0x7fff + ((b >> 16) & 1)) & 0xffff_0000)
    };
    let wht = |v: &mut [f32]| {
        let inv = (128.0f32).sqrt().recip();
        for blk in v.as_chunks_mut::<128>().0 {
            for s in 0..7 {
                let st = 1usize << s;
                for i in (0..128).filter(|i| i & st == 0) {
                    (blk[i], blk[i + st]) = (blk[i] + blk[i + st], blk[i] - blk[i + st]);
                }
            }
            blk.iter_mut().for_each(|x| *x *= inv);
        }
    };
    let x_v: Vec<f32> = (0..h).map(|_| rbf16(rng.draw() * 0.4)).collect();
    let mut x_rot = x_v.clone();
    wht(&mut x_rot);
    let uvs: Vec<Vec<f32>> = (0..2)
        .map(|ex| {
            let mut uv: Vec<f32> = (0..f)
                .map(|o| (0..h).map(|i| up_w[(ex * f + o) * h + i] * x_rot[i]).sum())
                .collect();
            wht(&mut uv);
            uv
        })
        .collect();
    let mut ref_w = vec![
        Tensor::f32(vec![e, f, h], up_w),
        Tensor::f32(vec![e, h], vec![1.0; e * h]),
        Tensor::f32(vec![e, f], vec![0.0; e * f]),
        Tensor::f32(vec![e, h, f], dn_w),
        Tensor::f32(vec![e, f], vec![1.0; e * f]),
        Tensor::f32(vec![e, h], vec![0.005; e * h]),
    ];
    let pk = [(0, uf, &up_p[..]), (3, df, &dn_p[..])];
    let cm = (7 << 5) | (3 << 9);
    for (cap, up_v, r2) in [
        (16.0f32, 12.625f32, false),
        (12.0, 21.375, true),
        (10.0, 3.0, true),
    ] {
        let mut cfg = R2Cfg::new(4, 2, 256, 256, false, false, false);
        cfg.softcap = cap;
        let (g, mut sv) = (ergo_moe_graph(cfg), vec![0.0f32; e * f]);
        for (ex, uv) in uvs.iter().enumerate() {
            for (o, &v) in uv.iter().enumerate().filter(|(_, v)| v.abs() > 0.2) {
                sv[ex * f + o] = up_v / v;
            }
        }
        ref_w[2] = Tensor::f32(vec![e, f], sv);
        let v0 = rbf16(up_v);
        let sc = rbf16(rbf16(rbf16(v0 * (1.0f32 / cap)).tanh()) * cap).max(0.0);
        let vf = (cap * (v0 * (1.0f32 / cap)).tanh()).max(0.0);
        let (sq_t, sq_f) = (rbf16(sc * sc), vf * vf);
        let sq_b = rbf16(if r2 { rbf16(vf).powi(2) } else { vf * vf });
        assert!((sq_t - sq_b).abs() > 1e-3, "cap={cap}");
        for pf in [false, true] {
            let (rows, mut dev) = (if pf { 64 } else { 1 }, r2d(&plat, B3_FS, true));
            if pf {
                dev = dev.without(UP).without(DN);
            }
            let (plan, step) = (low(&g, rows as u64, &dev), if pf { PF_UP } else { UP });
            if pf {
                assert!(names(&plan).contains(&step), "cap={cap} pf");
            } else {
                assert_dec_picked(&plan, Some(false), "typed_ref");
            }
            assert_eq!(step_flags(&plan, step) & cm, cm);
            let xv = Tensor::f32(vec![rows, h], x_v.repeat(rows));
            let iv = Tensor::u32(vec![rows, 2], [0u32, 1].repeat(rows));
            let (gf, wf) = run_pair(plan, &settings, &g, &ref_w, pk, &[xv, iv]);
            let (st, sb) = (sq_t / sq_f, sq_b / sq_f);
            let (t, b): (Vec<_>, Vec<_>) = wf.iter().map(|&v| (v * st, v * sb)).unzip();
            let (et, eb) = (rel_l2(&gf, &t), rel_l2(&gf, &b));
            assert!(et < 4e-3 && et * 2.0 < eb, "cap={cap} pf={pf} {et} {eb}");
        }
    }
}

#[test]
fn dec_softcap_noncanon_decline() {
    let mut cfg = R2Cfg::new(4, 2, 256, 256, false, false, false);
    cfg.softcap = 9.6;
    let canon = ergo_moe_graph(cfg);
    let mut non = canon.clone();
    let mut hit = 0;
    for n in &mut non.nodes {
        if let Op::Row(r) = &mut n.op {
            for st in &mut r.0 {
                if let Stage::Scale(v) = st
                    && (*v * 9.6 - 1.0).abs() <= 1e-5
                {
                    (*v, hit) = (0.104167, hit + 1);
                }
            }
        }
    }
    assert_eq!(hit, 1);
    for (pf, rows, step) in [(false, 1, UP), (true, 64, PF_UP)] {
        let mut dev = r2d(&rtx6000(), B3_FS, true);
        if pf {
            dev = dev.without(UP).without(DN);
        }
        assert!(names(&low(&canon, rows, &dev)).contains(&step));
        assert!(!names(&low(&non, rows, &dev)).contains(&step));
    }
}

const K3_HALF: &str = "trellis_k3_pmul1x_f16";
const SCALES: [&str; 4] = ["su", "sv", "su.down", "sv.down"];
const MIXED: [&str; 4] = ["f16", "b128_f16", "f32", "f16"];
const PACKED: [&str; 4] = ["b128_f16", "f16", "f16", "b128_f16"];
const SMALL_TILE: &[(&str, u64)] = &[
    ("bm", 32),
    ("prep_warps", 4),
    ("group_warps", 1),
    ("up_min_blocks", 3),
    ("dn_min_blocks", 3),
];
const PF_PREP: &str = "picked_trellis_r2_pf_prep";
const PF_DN: &str = "picked_trellis_r2_pf_down";

fn packed_dev(pl: &Platform, bf16: bool, forms: [&str; 4]) -> Device {
    let mut d = r2d(pl, [K3_HALF; 2], bf16);
    for (n, f) in SCALES.into_iter().zip(forms) {
        d.pins = d.pins.pin(n, named(f).unwrap());
    }
    d
}

fn capped(h: u64, f: u64, experts: u64, top: u64) -> Graph {
    let mut c = R2Cfg::new(experts, top, h, f, true, true, false);
    c.softcap = 16.0;
    ergo_moe_graph(c)
}

#[test]
fn k3_packed_scales() {
    let sm75 = Platform::preset("cuda", "sm_75").unwrap();
    for (h, f) in [(768, 4096), (4096, 768)] {
        let g = capped(h, f, 512, 10);
        for pl in [rtx6000(), gb10(), sm75.clone()] {
            let dev = packed_dev(&pl, true, PACKED);
            for rows in [1, 2, 4, 8, 96, 512, 2048] {
                let p = low(&g, rows, &dev);
                assert!(!names(&p).contains(&"widen"), "{h}/{rows}");
                let pairs: &[(&str, &str)] = if rows <= 8 {
                    &[(UP, "22"), (DN, "2")]
                } else {
                    &[(PF_PREP, "2"), (PF_UP, "5"), (PF_DN, "2")]
                };
                for &(s, code) in pairs {
                    assert_eq!(def_val(&prefix_defs(&p, s), "R2_SCALES"), Some(code));
                    assert!(entry_of(&p, s).starts_with(&format!("r2s{code}_")));
                }
                assert!(rows <= 8 || !find_step(&p, PF_UP).kernel.needs().mxfp8_tile);
            }
        }
    }
}

#[test]
fn k3_decode_split_defaults() {
    let g = capped(768, 4096, 512, 10);
    for (pl, rows, sp) in [(rtx6000(), 1, 8), (gb10(), 1, 1), (rtx6000(), 4, 1)] {
        let p = low(&g, rows, &packed_dev(&pl, false, MIXED));
        let tag = format!("{}/r={rows}", pl.arch);
        assert_dec_picked(&p, Some(rows == 4), &tag);
        assert!(sp != 8 || find_step(&p, UP).kernel.sizes()[3] == 1, "{tag}");
        let dn = find_step(&p, DN);
        assert_eq!(dn.kernel.needs().group_threads, 256 / sp, "{tag}");
        assert_eq!(entry_of(&p, DN).ends_with("dn_split_k3"), sp > 1, "{tag}");
    }
}

#[test]
fn k3_scale_knobs() {
    use tessera_lower::Shape;
    let g = capped(768, 4096, 512, 10);
    let mut d = packed_dev(&rtx6000(), false, MIXED);
    for (r, n, max) in [
        (R2_DEC, "group_warps", 32),
        (R2_DEC, "k2_gen_min_blocks", 3),
        (R2_PF, "group_warps", 32),
        (R2_PF, "prep_warps", 8),
    ] {
        let k = format!("{r}:{n}");
        assert!(d.knobs.set(&k, 0).is_err() && d.knobs.set(&k, max + 1).is_err());
    }
    for log in 0..=3 {
        d.knobs = r2_knobs(R2_DEC, &[("dn_split_n_log2", log)]);
        let p = low(&g, 1, &d);
        let (dn, th) = (find_step(&p, DN), 256 >> log);
        assert_eq!(find_step(&p, UP).kernel.sizes()[3], 1);
        assert_eq!(dn.launches()[0].shape, Shape::grid((6 << log, 10), th));
        assert_eq!(dn.kernel.needs().group_threads, th);
        assert_eq!(dn.kernel.load(0).unwrap().group, th);
        let lens: Vec<_> = dn.also.iter().map(|a| a.len).collect();
        assert_eq!(lens, if log == 0 { vec![] } else { vec![7680, 60] });
        assert_eq!(entry_of(&p, DN).ends_with("dn_split_k3"), log != 0);
    }
    d.knobs = r2_knobs(R2_DEC, &[("up_split_k", 2)]);
    assert_eq!(find_step(&low(&g, 1, &d), UP).kernel.sizes()[3], 2);
    let dk = [
        ("group_warps", 17),
        ("group_min_blocks", 8),
        ("k2_gen_min_blocks", 2),
        ("dn_split_n_log2", 2),
    ];
    d.knobs = r2_knobs(R2_DEC, &dk);
    let p = low(&g, 4, &d);
    let dv =
        |pl: &tessera_lower::Plan, s, k, w| assert_eq!(def_val(&prefix_defs(pl, s), k), Some(w));
    assert_eq!(entry_of(&p, GRP), "t544_r2_pf_group");
    dv(&p, GRP, "R2_PF_GROUP_BLK", "2");
    assert!(entry_of(&p, DN).ends_with("dn1_k2_gen"));
    dv(&p, UP, GEN_BLK, "2");
    dv(&p, UP, "R2_SCALES", "9");
    d.knobs = r2_knobs(R2_PF, &[("up_min_blocks", 3), ("dn_min_blocks", 3)]);
    let big = low(&g, 96, &d);
    d.knobs = r2_knobs(R2_PF, SMALL_TILE);
    let p = low(&g, 96, &d);
    for (s, k) in [(PF_UP, "R2_PF_UP_BLK"), (PF_DN, "R2_PF_DN_BLK")] {
        dv(&p, s, k, "3");
        dv(&big, s, k, "2");
    }
    for (s, th, bytes) in [
        (GRP, 32, 8200),
        (PF_PREP, 128, 8704),
        (PF_UP, 256, 28672),
        (PF_DN, 256, 28672),
    ] {
        let st = find_step(&p, s);
        let nd = st.kernel.needs();
        assert_eq!((nd.group_threads, nd.group_bytes), (th, bytes));
        assert_eq!(st.kernel.load(0).unwrap().group, th);
        assert!(matches!(st.launches()[0].shape, Shape::Grid { threads, .. } if threads == th));
    }
    assert!(entry_of(&p, PF_UP) == "r2s2_r2_pf32_up_k2_f16" && !names(&p).contains(&"widen"));
}

#[test]
fn k3_exact_matmul_declines() {
    let dev = packed_dev(&rtx6000(), false, PACKED);
    let (base, mut rec) = (capped(256, 256, 4, 2), dev.recipe());
    rec.scoped.push(layer_scope(Compute::Exact));
    let exact = dev.with(&rec);
    for (i, n) in base.nodes.iter().enumerate() {
        if n.op != Op::Matmul {
            continue;
        }
        let mut g = base.clone();
        scope_node(&mut g, NodeId(i as u32));
        for rows in [4, 96] {
            let ns = names(&low(&g, rows, &exact));
            assert!(!ns.contains(&UP) && !ns.contains(&PF_UP), "{ns:?}");
        }
    }
}

#[test]
fn cuda_k3_packed_exact() {
    let Some((settings, plat)) = cuda_runner(false) else {
        return;
    };
    let (e, h, f, mut rng) = (4, 256, 384, Noise(179));
    let g = capped(h as u64, f as u64, e as u64, 2);
    let up = pack_trellis(e, h, f, 6, &mut rng);
    let dn = pack_trellis(e, f, h, 6, &mut rng);
    let signs = Tensor::f32(vec![h], [1.0, -1.0].repeat(h / 2));
    let k3f = named(K3_HALF).unwrap();
    for lay in [PACKED, MIXED] {
        let mut sc = Vec::new();
        for (nm, w) in lay.into_iter().zip([h, f, f, h]) {
            let fm = named(nm).unwrap();
            let vals: Vec<_> = (0..e * w).map(|_| 0.04 + rng.draw() * 0.01).collect();
            let bs = fm.pack(&vals);
            let t = Tensor::f32(vec![e, w], fm.unpack_all(&bs));
            sc.push((t, Weight::Packed(fm, bs)));
        }
        for (rows, bf16) in [(1, false), (1, true), (4, true), (97, false), (131, true)] {
            let x = rng.scaled(&[rows, h], false, 0.5);
            let iv: Vec<_> = (0..2 * rows).map(|i| (i % e) as u32).collect();
            let ids = Tensor::u32(vec![rows, 2], iv);
            let eval = |packed, sp| {
                let mut d = r2d(&plat, [K3_HALF; 2], bf16);
                if packed {
                    d = packed_dev(&plat, bf16, lay);
                    d.knobs = r2_knobs(R2_PF, SMALL_TILE);
                }
                if rows == 1 {
                    d.knobs = r2_knobs(R2_DEC, &[("up_split_k", 1), ("dn_split_n_log2", sp)]);
                }
                let p = low(&g, rows as u64, &d);
                assert!(sp == 0 || entry_of(&p, DN).ends_with("dn_split_k3"));
                let hit = if rows < 8 { UP } else { PF_UP };
                assert!(names(&p).contains(&hit) && !names(&p).contains(&"widen"));
                let mut r = open(p, &settings).unwrap();
                for i in [0, 7] {
                    r.load(i, signs.view()).unwrap();
                }
                for (i, b) in [(1, &up), (4, &dn)] {
                    r.load_weight(i, &Weight::Packed(k3f, b.clone())).unwrap();
                }
                for (i, (v, w)) in [2, 3, 5, 6].into_iter().zip(&sc) {
                    let res = if packed {
                        r.load_weight(i, w)
                    } else {
                        r.load(i, v.view())
                    };
                    res.unwrap();
                }
                let ins = [x.view(), ids.view()];
                if sp > 0 {
                    r.run(&ins).unwrap();
                }
                r.run(&ins).unwrap()[0].floats().unwrap().to_vec()
            };
            let want = eval(false, 0);
            assert!(want.len() == rows * 2 * h && l2(&want) > 0.0);
            assert!(want.iter().all(|v| v.is_finite()));
            for sp in 0..=if rows == 1 { 3 } else { 0 } {
                let got = eval(true, sp);
                assert!(bits(&got) == bits(&want), "{lay:?}/{rows}/{bf16}/{sp}");
            }
        }
    }
}

#[test]
fn sm120_k3_cutoff() {
    let g = capped(768, 4096, 512, 10);
    let dev = packed_dev(&rtx6000(), true, PACKED);
    assert!(names(&low(&g, 32, &dev)).contains(&UP));
    assert!(names(&low(&g, 48, &dev)).contains(&PF_UP));
    assert!(names(&low(&g, 64, &dev)).contains(&PF_UP));
}

fn mix_dev(pl: &Platform, form: &str, dts: u8, sc: [&str; 4]) -> Device {
    let mut d = r2d(pl, [form; 2], false);
    let dt = |b| if dts & b != 0 { BF16_FORM } else { F32_FORM };
    (d.pins.activations, d.pins.outputs) = (dt(1), dt(4));
    let it = SCALES.into_iter().zip(sc);
    d.pins = it.fold(d.pins, |p, (n, f)| p.pin(n, named(f).unwrap()));
    d
}

#[test]
fn dec_mix_fuse_plan() {
    let (gb, k3m) = (gb10(), "trellis_k3_mul1_f16");
    let g_fw = with_direct_mix(capped(5632, 768, 512, 10), false);
    let g_bw = with_direct_mix(capped(5632, 768, 512, 10), true);
    let (d_fl, d_bf) = (mix_dev(&gb, k3m, 4, PACKED), mix_dev(&gb, k3m, 7, PACKED));
    let also = |p: &Plan| [find_step(p, DN).also[0].len, find_step(p, DN).also[1].len];
    let hm = |p: &Plan| names(p).contains(&"mix");
    for r in [1u64, 2, 4, 8, 16, 32] {
        let (p, pb, u) = (low(&g_fw, r, &d_fl), low(&g_bw, r, &d_bf), r as usize);
        let dn = find_step(&p, DN);
        assert!(!hm(&p) && p.order() == Order::PerConfig && dn.launches().len() == 1);
        assert!(entry_of(&p, DN) == "r2s2_m_r2c_dec_dn1_k2_gen" && also(&p) == [u * 56320, u * 44]);
        assert!(defines(&p, DN).contains(&"#define R2_DEC_MIX 1") && dn.kernel.emits(BF16_FORM));
        assert!(dn.kernel.accepts(dn.reads.len() - 1, F32_FORM) && also(&pb)[0] == u * 28160);
        assert!(step_flags(&pb, DN) & 0xC8 == 0xC8);
    }
    #[rustfmt::skip]
    let forms = ["trellis_k2_mul1_f16", k3m, "trellis_k4_mul1_f16", "trellis_k5_mul1_f16",
        "trellis_k6_mul1_f16", "trellis_k2_pmul1x_f16", K3_HALF, K2];
    for f in forms {
        for sc in [["f32"; 4], PACKED, MIXED] {
            let mut d = mix_dev(&gb, f, 7, sc);
            assert!(!hm(&low(&g_fw, 4, &d)), "{f}");
            d.knobs = r2_knobs(R2_DEC, &[("dual_ob_min_rows", 1)]);
            assert!(entry_of(&low(&g_fw, 4, &d), DN).contains("m_r2c_dec_dn2_"));
        }
    }
    let mut ds = r2_device(&gb, [k3m; 2], true, Compute::Bf16, 4, 0);
    ds.pins = d_bf.pins.clone();
    let sh = |m| !hm(&low(&shard4(&g_fw, m), 4, &ds));
    assert!(sh(MoeShard::Ep) && sh(MoeShard::Tp));
    let g_nano = with_direct_mix(capped(768, 4096, 512, 10), false);
    let p_sp = low(&g_nano, 1, &mix_dev(&rtx6000(), K3_HALF, 4, PACKED));
    assert!(!hm(&p_sp) && entry_of(&p_sp, DN) == "r2s2_m_r2c_dec_dn_split_k3");
    assert_eq!(also(&p_sp), [7680, 66]);
    let mut off = d_fl.clone();
    off.knobs = r2_knobs(R2_DEC, &[("fuse_mix", 0)]);
    let p0 = low(&g_fw, 4, &off);
    assert!(hm(&p0) && !defines(&p0, DN).contains(&"#define R2_DEC_MIX 1"));
    let g1 = with_direct_mix(capped(256, 256, 8, 1), false);
    let mut g2 = g_fw.clone();
    let mut out = g2.entries[0].outputs[0].clone();
    out.node = g2.nodes[out.node.0 as usize].args[0];
    g2.entries[0].outputs.push(out);
    assert!(hm(&low(&g1, 4, &d_fl)) && hm(&low(&g2, 4, &d_fl)));
}

#[test]
fn dec_mix_cuda_parity() {
    let Some((set, pl)) = cuda_runner(false) else {
        return;
    };
    let (k3m, f32s) = ("trellis_k3_mul1_f16", ["f32"; 4]);
    let (all, fl): (&[usize], &[usize]) = (&[1, 2, 4, 8, 16, 32], &[1, 2, 4, 8, 16]);
    #[rustfmt::skip]
    let ovs: [&[(&str, u64)]; 4] = [&[], &[("group_min_rows", 16)], &[("dual_ob_min_rows", 1)], &[("dn_split_n_log2", 3)]];
    #[rustfmt::skip]
    type MixCase = (&'static str, [&'static str; 4], [usize; 5], u8, &'static [usize], usize, &'static [u8]);
    #[rustfmt::skip]
    let cases: &[MixCase] = &[
        ("trellis_k2_mul1_f16", f32s, [4, 8, 4, 256, 256], 0, all, 0, &[0]),
        (k3m, PACKED, [6, 16, 8, 256, 256], 4, all, 0, &[0]),
        ("trellis_k4_mul1_f16", MIXED, [8, 16, 10, 256, 256], 5, all, 0, &[0]),
        ("trellis_k5_mul1_f16", PACKED, [10, 16, 10, 256, 256], 7, all, 0, &[0]),
        ("trellis_k6_mul1_f16", f32s, [12, 8, 4, 256, 256], 3, all, 0, &[0]),
        ("trellis_k2_pmul1x_f16", PACKED, [4, 8, 4, 256, 256], 4, all, 0, &[0]),
        (K3_HALF, MIXED, [6, 16, 10, 256, 256], 7, all, 0, &[0]),
        (k3m, PACKED, [6, 8, 4, 256, 256], 7, &[4], 1, &[0]),
        (k3m, PACKED, [6, 8, 4, 256, 256], 4, &[1, 4], 2, &[0]),
        (K3_HALF, PACKED, [6, 8, 4, 256, 256], 4, &[1], 3, &[0, 2]),
        (K3_HALF, PACKED, [6, 8, 4, 256, 256], 7, &[1], 3, &[1, 2]),
        (k3m, PACKED, [6, 8, 1, 256, 256], 4, &[2], 0, &[0]),
        (k3m, PACKED, [6, 8, 6, 256, 256], 4, &[1, 4], 0, &[1, 2, 3]),
        (k3m, PACKED, [6, 8, 6, 256, 256], 7, &[4], 2, &[1, 2, 3]),
        (k3m, PACKED, [6, 48, 10, 5632, 768], 4, fl, 0, &[0]),
        (k3m, PACKED, [6, 48, 10, 5632, 768], 7, fl, 0, &[0]),
    ];
    for &(form, sc, [k2, e, tk, h, f], dts, rs, ov, modes) in cases {
        let mut rng = Noise(0xDEC1_0000 + k2 as u64 * 97 + h as u64 + dts as u64);
        let base = capped(h as u64, f as u64, e as u64, tk as u64);
        let g = with_direct_mix(base, dts & 2 != 0);
        let wf = named(form).unwrap();
        let signs = Tensor::f32(vec![h], [1.0, -1.0].repeat(h / 2));
        let pack = |r, c, rng: &mut Noise| Weight::Packed(wf, pack_trellis(e, r, c, k2, rng));
        let mut pk = vec![(1u32, pack(h, f, &mut rng)), (4, pack(f, h, &mut rng))];
        for (i, nm, w) in [(2, sc[0], h), (3, sc[1], f), (5, sc[2], f), (6, sc[3], h)] {
            let fm = named(nm).unwrap();
            let vs: Vec<f32> = (0..e * w).map(|_| 0.04 + rng.draw() * 0.01).collect();
            pk.push((i, Weight::Packed(fm, fm.pack(&vs))));
        }
        let mut d_on = mix_dev(&pl, form, dts, sc);
        d_on.knobs = r2_knobs(R2_DEC, ovs[ov]);
        let mut d_off = d_on.clone();
        d_off.knobs.set(&format!("{R2_DEC}:fuse_mix"), 0).unwrap();
        let grid = modes.iter().flat_map(|&m| rs.iter().map(move |&r| (m, r)));
        for (mode, rows) in grid {
            let id = |i: usize| match mode {
                1 => e as u32 + 5,
                2 if i.is_multiple_of(3) => e as u32 + 3,
                2 => (i % e) as u32,
                3 => 0,
                _ => ((i * 7 + i / tk) % e) as u32,
            };
            let iv = Tensor::u32(vec![rows, tk], (0..rows * tk).map(id).collect());
            let x = rng.scaled(&[rows, h], false, 0.5);
            let ins = [x, iv, rng.scaled(&[rows, tk], false, 0.5)];
            let eval = |p: Plan| {
                let mut r = open(p, &set).unwrap();
                let _ = [0, 7].map(|i| r.load(i, signs.view()).unwrap());
                pk.iter().for_each(|(i, w)| r.load_weight(*i, w).unwrap());
                let vs: Vec<_> = ins.iter().map(Tensor::view).collect();
                let a = r.run(&vs).unwrap()[0].floats().unwrap().to_vec();
                assert_eq!(bits(&a), bits(r.run(&vs).unwrap()[0].floats().unwrap()));
                a
            };
            let (p_on, p_off) = (low(&g, rows as u64, &d_on), low(&g, rows as u64, &d_off));
            assert!((tk == 1) == names(&p_on).contains(&"mix") && names(&p_off).contains(&"mix"));
            let (got, want) = (eval(p_on), eval(p_off));
            let z = mode == 1 && got.iter().all(|&v| v == 0.0);
            let d = mode != 1 && max_abs_diff(&got, &want) <= 1e-3 && rel_l2(&got, &want) < 1e-3;
            let ok = z || (d && cosine_f32(&got, &want) > 0.9999 && l2(&want) > 0.0);
            assert!(got.iter().all(|v| v.is_finite()) && ok);
        }
    }
}
