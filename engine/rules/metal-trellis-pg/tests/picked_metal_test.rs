//! CPU lowering and Metal parity tests for picked-group decode.

use tessera_codegen::trellis::{INPUT_SIDE, packed};
use tessera_graph::DimName::Rows;
use tessera_graph::Graph;
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_lower::form::named;
use tessera_lower::{Backend, Device, Pins, Plan, Settings, Shape, Weight, lower};
use tessera_mem::trellis::{Q7X_BOOK, parse_form_any};
use tessera_metal_trellis as _;
use tessera_metal_trellis_pg as _;
use tessera_rule_cases::testing::trellis::entries as rule_entries;
use tessera_rule_cases::testing::{assert_cos, codes, gpu_runs, m5_max, run_on, tuned};
use tessera_run_device::testing::host;
use tessera_testkit::Noise;
use tessera_testkit::graphs::{PickPost, TrellisPick, trellis_pick};

const RULE: &str = "picked_trellis_pg";
const KNOB: &str = "picked_trellis_metal";
const RED: &str = "tm_pick_reduce";

fn metal() -> Option<(Settings, Device)> {
    let s = gpu_runs(Backend::Metal)?;
    let d = Device::guess(&s);
    d.platform.limits.tensor_ops.then_some((s, d))
}

fn picked_graph_sized(io: [usize; 2], c: usize, turned: bool, post: PickPost, r: usize) -> Graph {
    let [k, n, experts, top_k] = [io[0], io[1], c, r].map(|v| v as u64);
    trellis_pick(&TrellisPick {
        experts,
        top_k,
        k,
        n,
        max_rows: 1024,
        turned,
        post,
    })
}

fn entries(plan: &Plan) -> Vec<&'static str> {
    rule_entries(plan, |r| r == RULE)
}

#[test]
fn pg_indirect_dispatch_lowering() {
    let mut g17d = m5_max();
    g17d.arch = "applegpu_g17d".into();
    let k3 = named("trellis_k3_pmul1x_f16").unwrap();
    let dev = Device::guess(&host())
        .on(g17d)
        .pinned(Pins::default().pin("codes", k3));
    let low_p = |g: &Graph, r: u64, d: &Device| lower(g, 0, &[(Rows, r)], d).unwrap();
    fn step_at(p: &Plan, i: usize) -> &tessera_lower::Step {
        p.steps.iter().filter(|s| s.rule == RULE).nth(i).unwrap()
    }
    let shape_at = |p: &Plan, i: usize| step_at(p, i).kernel.launches(step_at(p, i))[0].shape;
    let is_ind =
        |p: &Plan, i: usize| matches!(shape_at(p, i), Shape::Indirect { threads: 256, .. });
    let (ihf, tpg) = ("tm_pick_group_ilpt", "tm_pick_turn_pg");
    let (db_tx, db_sk) = ("tm_pg32tx_db_k3_t", "tm_pg32sk_db_k3_t");
    let (sg_tx, sg_sk) = ("tm_pg32txsg_s16_k3_t", "tm_pg32sksg_s16_k3_t");
    let w40_sk = "tm_pg32sksg_w40_k3_t";
    let g_of = |io, c, r| picked_graph_sized(io, c, true, PickPost::Plain, r);
    let ks_of = |p: &Plan| step_at(p, 2).kernel.sizes()[3];
    let tk = |d: &Device, s: &str| tuned(d, &[format!("{KNOB}:{s}")]);
    let smem_of = |p: &Plan| {
        let i = usize::from(entries(p).get(1) == Some(&tpg)) + 1;
        step_at(p, i).kernel.needs().group_bytes
    };
    // Default g17d uses row-aware w40 (<240) / s16 (>=240) and splits.
    let sk_g = g_of([4096, 2048], 128, 8);
    let p_sk = low_p(&sk_g, 8, &dev);
    assert_eq!(entries(&p_sk), [ihf, tpg, w40_sk, RED]);
    assert_eq!(ks_of(&p_sk), 4);
    assert!(matches!(shape_at(&p_sk, 1), Shape::Indirect { threads: 128, .. }) && is_ind(&p_sk, 2));
    assert_eq!(ks_of(&low_p(&g_of([4096, 2048], 256, 8), 48, &dev)), 2);
    assert_eq!(
        entries(&low_p(&g_of([2304, 5120], 256, 8), 48, &dev)),
        [ihf, tpg, sg_tx]
    );
    let p_gu48 = low_p(&g_of([5120, 2304], 256, 8), 48, &dev);
    assert_eq!(
        (entries(&p_gu48), ks_of(&p_gu48)),
        (vec![ihf, tpg, sg_sk, RED], 2)
    );
    let gu = g_of([5120, 2304], 384, 6);
    for (m, ks, w) in [
        (5, 4, &[ihf, tpg, w40_sk, RED][..]),
        (20, 2, &[ihf, tpg, w40_sk, RED]),
        (40, 2, &[ihf, tpg, sg_sk, RED]),
        (72, 1, &[ihf, tpg, sg_tx]),
    ] {
        let p = low_p(&gu, m, &dev);
        assert_eq!(entries(&p), w);
        assert_eq!(if ks > 1 { ks_of(&p) } else { 1 }, ks);
    }
    assert_eq!(ks_of(&low_p(&gu, 72, &tk(&dev, "grp_splits=4"))), 4);
    let off = tk(&dev, "indirect_dispatch=0");
    let p_off = low_p(&sk_g, 8, &off);
    assert_eq!(entries(&p_off), ["tm_pick_group_lpt", tpg, w40_sk, RED]);
    assert!(matches!(
        shape_at(&p_off, 2),
        Shape::Grid { threads: 256, .. }
    ));
    // Verify k3 and k4 `(bm, s10)` entries and SMEM.
    let (down, up) = (g_of([2048, 7168], 384, 6), g_of([7168, 2048], 384, 6));
    let check_pg =
        |d: &Device, m: u64, (bm, s10, tx_e, sk_e, smem): (usize, u8, &str, &str, usize)| {
            let td = tuned(
                d,
                &[
                    format!("{KNOB}:pg_tx_bm={bm}"),
                    format!("{KNOB}:pg_tx_s10={s10}"),
                ],
            );
            let (p_tx, p_sk) = (low_p(&down, m, &td), low_p(&up, m, &td));
            let (w_tx, w_sk) = if tx_e == sg_tx {
                (vec![ihf, tpg, tx_e], vec![ihf, tpg, sk_e, RED])
            } else {
                (vec![ihf, tx_e], vec![ihf, sk_e, RED])
            };
            assert_eq!((entries(&p_tx), smem_of(&p_tx)), (w_tx, smem));
            assert_eq!((entries(&p_sk), smem_of(&p_sk)), (w_sk, smem));
        };
    let modes = [
        (32usize, 0u8, "tm_pg32tx_k3_t", "tm_pg32sk_k3_t", 16384usize),
        (32, 1, "tm_pg32tx10_k3_t", "tm_pg32sk10_k3_t", 10240),
        (32, 4, db_tx, db_sk, 20480),
        (32, 5, sg_tx, sg_sk, 16384),
        (16, 0, "tm_pg16tx_k3_t", "tm_pg16sk_k3_t", 12288),
        (16, 1, "tm_pg16tx10_k3_t", "tm_pg16sk10_k3_t", 9216),
        (8, 0, "tm_pg8tx10_k3_t", "tm_pg8sk10_k3_t", 8704),
        (8, 1, "tm_pg8tx10_k3_t", "tm_pg8sk10_k3_t", 8704),
        (8, 2, "tm_pg8tx10_m2_k3_t", "tm_pg8sk10_m2_k3_t", 8704),
        (8, 3, "tm_pg8tx10_m2p4_k3_t", "tm_pg8sk10_m2p4_k3_t", 8704),
        (8, 4, "tm_pg8tx10_k3_t", "tm_pg8sk10_k3_t", 8704),
        (16, 4, "tm_pg16tx10_k3_t", "tm_pg16sk10_k3_t", 9216),
    ];
    for &mode in &modes {
        check_pg(&dev, 48, mode);
    }
    // Disabling pg_tx_bm=0 falls back cleanly to picked_trellis_metal.
    let pd0 = low_p(&down, 48, &tk(&dev, "pg_tx_bm=0"));
    assert!(entries(&pd0).is_empty());
    assert!(pd0.steps.iter().any(|s| s.rule == KNOB));
    let k4 = named("trellis_k4_pmul1x_f16").unwrap();
    let dev_k4 = dev.clone().pinned(Pins::default().pin("codes", k4));
    for mode in [
        (8usize, 1u8, "tm_pg8tx10_k4_t", "tm_pg8sk10_k4_t", 8704usize),
        (8, 2, "tm_pg8tx10_m2_k4_t", "tm_pg8sk10_m2_k4_t", 8704),
        (8, 3, "tm_pg8tx10_m2_k4_t", "tm_pg8sk10_m2_k4_t", 8704),
        (16, 2, "tm_pg16tx10_k4_t", "tm_pg16sk10_k4_t", 9216),
        (32, 5, "tm_pg32tx10_k4_t", "tm_pg32sk10_k4_t", 10240),
    ] {
        check_pg(&dev_k4, 48, mode);
    }
    // Verify pg_ws32_hi and pg_bm64_min_rows promotion on standalone graphs.
    let d_bm = tuned(
        &dev,
        &[
            format!("{KNOB}:pg_ws32_hi=9"),
            format!("{KNOB}:pg_bm64_min_rows=288"),
        ],
    );
    assert_eq!(entries(&low_p(&gu, 40, &d_bm))[2], "tm_pg32sksg_bn64p_k3_t");
    assert_eq!(entries(&low_p(&gu, 48, &d_bm))[2], "tm_pg64sksg_bn64p_k3_t");
    assert_eq!(
        entries(&low_p(&down, 48, &d_bm))[2],
        "tm_pg64txsg_w40p_k3_t"
    );
}

#[test]
fn pg32_db_parity() {
    let Some((settings, base_dev)) = metal() else {
        return;
    };
    let tall: Vec<u32> = [1usize, 2, 3, 4, 5, 16, 17, 32, 37, 18]
        .into_iter()
        .enumerate()
        .flat_map(|(e, rows)| std::iter::repeat_n(e as u32, rows))
        .collect();
    let ids: Vec<u32> = (0..135).map(|i| tall[i * 7 % 135]).collect();
    let (k, n, c, top_k, rows) = (1408usize, 512usize, 9usize, 3usize, 45usize);
    let mut rng = Noise(0x9f16_3204);
    let form_name = "trellis_k3_pmul1x_f16";
    let (width, book) = parse_form_any(form_name).unwrap();
    let per_byte = if book == Q7X_BOOK { 32 } else { 16 };
    let code_bytes = packed(
        k,
        n,
        INPUT_SIDE,
        &codes(c * n * k * width as usize / per_byte, &mut rng),
    );
    let form = named(form_name).unwrap();
    let mut ref_w = vec![Tensor::f32(vec![c, n, k], form.unpack_all(&code_bytes))];
    let mut loads = vec![Weight::Packed(form, code_bytes)];
    for shape in [vec![c, k], vec![c, n], vec![n]] {
        let len: usize = shape.iter().product();
        let vals: Vec<f32> = (0..len)
            .map(|_| if rng.word() & 1 == 0 { 1.0 } else { -1.0 })
            .collect();
        let t = Tensor::f32(shape, vals);
        loads.push(Weight::Floats(t.clone()));
        ref_w.push(t);
    }
    let ins_base = [
        rng.tensor(vec![rows, k]),
        Tensor::u32(vec![rows, top_k], ids),
    ];
    let dev0 = base_dev.pinned(Pins::default().pin("codes", form));
    for post in [PickPost::Plain, PickPost::Gated] {
        let g = picked_graph_sized([k, n], c, true, post, top_k);
        let mut ins = ins_base.to_vec();
        if matches!(post, PickPost::Gated) {
            ins.push(rng.tensor(vec![rows, top_k, n]));
        }
        let want = run(&g, &ref_w, 0, &ins).unwrap().remove(0);
        for (s10, ws, splits) in [(4u8, 1u8, 1), (4, 1, 2), (5, 1, 1), (5, 4, 4)] {
            let ks = [
                format!("{KNOB}:pf_min_rows=2048"),
                format!("{KNOB}:pg_tx_bm=32"),
                format!("{KNOB}:pg_tx_s10={s10}"),
                format!("{KNOB}:pg_ws32={ws}"),
                format!("{KNOB}:grp_splits={splits}"),
                format!("{KNOB}:grp_split_min_k=256"),
            ];
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &tuned(&dev0, &ks)).unwrap();
            let got = run_on(plan, &settings, &loads, &ins);
            let tag = format!("pg32 post={post:?} s10={s10} ws={ws} splits={splits}");
            assert_cos(got.floats().unwrap(), want.floats().unwrap(), 0.9999, &tag);
        }
    }
}
