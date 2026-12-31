//! Lowering and Metal parity tests for split-NR k3 decode.

use tessera_codegen::trellis::INPUT_SIDE;
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear::trellis_form::meta_len;
use tessera_lower::{Backend, Compute, Device, Plan, Platform, Settings, Shape};
use tessera_metal_trellis as _;
use tessera_metal_trellis_pg as _;
use tessera_rule_cases::testing::trellis::{
    MoeFix, MoeSpec, entries, low, moe_dev, moe_graph, moe_pins, set_knobs,
};
use tessera_rule_cases::testing::{assert_cos, gpu_runs, mock_platform, run_on, tuned};
use tessera_testkit::Noise;

const RULE: &str = "picked_trellis_pg";
const KNOB: &str = "picked_trellis_metal";
const K3: &str = "trellis_k3_pmul1x_f16";

fn slot_offset(rows: usize, count: usize, bm: usize, slot: usize) -> usize {
    (meta_len(rows, count, bm) + slot * 3) * 4
}

fn g17d_plat() -> Platform {
    let mut p = mock_platform("metal", "applegpu_g17d", "Apple M5 Ultra");
    (p.units, p.bandwidth, p.limits.tensor_ops) = (80, 1228e9, true);
    p
}

fn ds_spec() -> MoeSpec {
    #[rustfmt::skip]
    return MoeSpec { experts: 384, top_k: 6, hidden: 5120, ffn: 2304, out_dim: 5120, clamp: Some(10.0), ..Default::default() };
}

fn metal() -> Option<(Settings, Device)> {
    let s = gpu_runs(Backend::Metal)?;
    let d = Device::guess(&s);
    d.platform.limits.tensor_ops.then_some((s, d))
}

fn tune_pg(dev: &Device, ks: &[&str]) -> Device {
    let v: Vec<_> = ks.iter().map(|s| format!("{KNOB}:{s}")).collect();
    tuned(dev, &v)
}

fn rule_steps<'a>(p: &'a Plan, r: &str) -> Vec<&'a tessera_lower::Step> {
    p.steps.iter().filter(|s| s.rule == r).collect()
}

fn step_th(s: &tessera_lower::Step) -> usize {
    match s.kernel.launches(s)[0].shape {
        Shape::Grid { threads, .. } | Shape::Indirect { threads, .. } => threads,
        other => panic!("unexpected shape {other:?}"),
    }
}

#[test]
fn pg_split_nr_lowering() {
    let (plat, spec) = (g17d_plat(), ds_spec());
    let dev = moe_dev(&plat, Compute::Exact, K3, false);
    let g = moe_graph(spec, None);
    let tk = |ks: &[&str]| tune_pg(&dev, ks);
    let shape_of = |s: &tessera_lower::Step| s.kernel.launches(s)[0].shape;

    // Opt-in pg_split_nr=1 emits pure-NAX and scalar PSO pairs.
    let sn_dev = tk(&["pg_split_nr=1"]);
    for (m, nax_sfx, nax_smem) in [(5u64, "w40", 20_480usize), (40, "s16", 16_384)] {
        let p = low(&g, m, &sn_dev);
        let es = entries(&p, |r| r == RULE);
        let rows = (m as usize) * spec.top_k;
        let sk_nax = format!("tm_pg32sksg_{nax_sfx}_nax_k3_t");
        let dn_nax = format!("tm_pg32txsg_{nax_sfx}_nax_k3_t");
        assert!(es.contains(&"tm_pick_group_isn"), "m={m}");
        assert!(es.contains(&sk_nax.as_str()) && es.contains(&"tm_pg32sksg_swiz_k3_t"));
        assert!(es.contains(&dn_nax.as_str()) && es.contains(&"tm_pg32txsg_swiz_k3_t"));
        let ps = rule_steps(&p, RULE);
        let g_step = ps[0];
        assert_eq!(g_step.write.len, meta_len(rows, spec.experts, 32) + 15);
        let sk_nax_step = ps
            .iter()
            .find(|s| s.kernel.source().entry() == sk_nax.as_str())
            .unwrap();
        let sw_sk = ps
            .iter()
            .find(|s| {
                s.kernel.source().entry() == "tm_pg32sksg_swiz_k3_t"
                    && s.reads[0] == sk_nax_step.write
            })
            .unwrap();
        assert_eq!(
            (
                sk_nax_step.kernel.needs().group_bytes,
                sw_sk.kernel.needs().group_bytes
            ),
            (nax_smem, 0)
        );
        assert!(sk_nax_step.kernel.needs().tensor_ops && !sw_sk.kernel.needs().tensor_ops);
        assert!(
            sw_sk.kernel.overwrites()
                && sw_sk.reads[0] == sk_nax_step.write
                && sw_sk.write == sk_nax_step.write
        );
        assert_eq!(
            shape_of(sw_sk),
            Shape::Indirect {
                buffer: g_step.write.buffer,
                offset: g_step.write.start() + slot_offset(rows, spec.experts, 32, 4),
                threads: 256,
            }
        );
        let dn_nax_step = ps
            .iter()
            .find(|s| s.kernel.source().entry() == dn_nax.as_str())
            .unwrap();
        let sw_dn = ps
            .iter()
            .find(|s| {
                s.kernel.source().entry() == "tm_pg32txsg_swiz_k3_t"
                    && s.reads[0] == dn_nax_step.write
            })
            .unwrap();
        assert_eq!(
            (
                dn_nax_step.kernel.needs().group_bytes,
                sw_dn.kernel.needs().group_bytes
            ),
            (nax_smem, 1_536)
        );
        assert!(
            sw_dn.kernel.overwrites()
                && sw_dn.reads[0] == dn_nax_step.write
                && sw_dn.write == dn_nax_step.write
        );
    }

    // BN64 + SG4 (ws32=7) uses 128-thread 0B/1536B scalar PSOs.
    let p_w7 = low(&g, 20, &tk(&["pg_split_nr=1", "pg_ws32=7"]));
    let es_w7 = entries(&p_w7, |r| r == RULE);
    assert!(
        es_w7.contains(&"tm_pg32sksg_bn64p_nax_k3_t")
            && es_w7.contains(&"tm_pg32sksg_swiz_bn64_k3_t")
    );
    assert!(
        es_w7.contains(&"tm_pg32txsg_sg4w40_nax_k3_t")
            && es_w7.contains(&"tm_pg32txsg_swiz_sg4_k3_t")
    );
    for e in ["tm_pg32sksg_swiz_bn64_k3_t", "tm_pg32txsg_swiz_sg4_k3_t"] {
        let st = rule_steps(&p_w7, RULE)
            .into_iter()
            .find(|s| s.kernel.source().entry() == e)
            .unwrap();
        assert_eq!(step_th(st), 128);
    }

    // Verify ws32=9/10/11 across BM=16/32/64 stay <= 10 KB SMEM where expected.
    for bm in [16usize, 32, 64] {
        let bs = format!("pg_tx_bm={bm}");
        let p9 = low(&g, 40, &tk(&[&bs, "pg_ws32=9", "pg_split_nr=1"]));
        let e9 = entries(&p9, |r| r == RULE);
        assert!(e9.contains(&format!("tm_pg{bm}sksg_bn64p_nax_k3_t").as_str()));
        assert!(e9.contains(&format!("tm_pg{bm}txsg_w40p_nax_k3_t").as_str()));
        let p10 = low(&g, 40, &tk(&[&bs, "pg_ws32=10", "pg_split_nr=1"]));
        let s10_sk = rule_steps(&p10, RULE)
            .into_iter()
            .find(|s| s.kernel.source().entry() == format!("tm_pg{bm}sksg_s10p_nax_k3_t").as_str())
            .unwrap();
        assert_eq!(
            (s10_sk.kernel.needs().group_bytes, step_th(s10_sk)),
            (10_240, 256)
        );
    }

    // Direct mode, lpt=3, and pg_swiz4 guardrails.
    let p_dir = low(&g, 20, &tk(&["pg_split_nr=1", "indirect_dispatch=0"]));
    let pd = rule_steps(&p_dir, RULE);
    assert_eq!(pd[0].kernel.source().entry(), "tm_pick_group_sn");
    assert_eq!(pd[0].write.len, meta_len(20 * 6, spec.experts, 32) + 2);
    let p_l3 = low(&g, 20, &tk(&["pg_split_nr=1", "pg_lpt=3"]));
    assert!(entries(&p_l3, |r| r == RULE).contains(&"tm_pick_group_isns"));
    let p_sw4 = low(&g, 20, &tk(&["pg_split_nr=1", "pg_ws32=5", "pg_swiz4=1"]));
    let e_sw4 = entries(&p_sw4, |r| r == RULE);
    assert!(e_sw4.contains(&"tm_pg32sksg_s16p4_k3_t") && !e_sw4.contains(&"tm_pg32sksg_swiz_k3_t"));
}

#[test]
fn pg_split_nr_parity() {
    let Some((settings, dev0)) = metal() else {
        return;
    };
    let counts = [1usize, 2, 3, 4, 5, 8, 16, 24, 37];
    let experts = counts.len();
    let ids: Vec<u32> = counts
        .iter()
        .enumerate()
        .flat_map(|(e, &c)| std::iter::repeat_n(e as u32, c))
        .chain([experts as u32, experts as u32 + 1])
        .collect();
    let (m_rows, mut rng) = (ids.len() / 2, Noise(0x7a1c_9001));
    let base = dev0
        .with_compute(Compute::Exact)
        .pinned(moe_pins(K3, false));
    #[rustfmt::skip]
    let spec = MoeSpec { experts, top_k: 2, hidden: 512, ffn: 256, out_dim: 512, clamp: Some(10.0), bf16_io: false, bf16_w: false, mix_axis: None, ..Default::default() };
    let g = moe_graph(spec, None);
    let fix = MoeFix::make(spec, K3, INPUT_SIDE, false, [0.5; 3], &mut rng);
    let ins = [
        rng.tensor(vec![m_rows, 512]),
        Tensor::u32(vec![m_rows, 2], ids),
    ];
    let want = run(&g, &fix.ref_w, 0, &ins).unwrap().remove(0);
    #[rustfmt::skip]
    let cfgs: &[[usize; 6]] = &[
        [32, 4, 1, 1, 1, 0], [32, 5, 2, 1, 1, 0], [32, 7, 2, 1, 1, 0],
        [32, 9, 2, 1, 1, 0], [32, 10, 2, 0, 1, 0], [16, 9, 2, 1, 1, 0],
        [64, 9, 2, 1, 1, 0], [32, 6, 2, 0, 0, 1],
    ];
    for &[bm, ws32, ks, ind, snr, sw4] in cfgs {
        let mut dev = base.clone();
        let ks_v = [
            "pf_min_rows=2048".into(),
            format!("pg_tx_bm={bm}"),
            "pg_tx_s10=5".into(),
            format!("pg_ws32={ws32}"),
            format!("pg_swiz4={sw4}"),
            format!("pg_split_nr={snr}"),
            "grp_split_min_k=256".into(),
            "grp_split_max_n=512".into(),
            format!("grp_splits={ks}"),
            format!("indirect_dispatch={ind}"),
        ];
        set_knobs(&mut dev, KNOB, ks_v.iter().map(String::as_str));
        let got = run_on(low(&g, m_rows as u64, &dev), &settings, &fix.loads, &ins);
        let tag = format!("pg_split_nr bm={bm} w={ws32} ks={ks} ind={ind} snr={snr} sw4={sw4}");
        assert_cos(got.floats().unwrap(), want.floats().unwrap(), 0.9999, &tag);
    }
}
