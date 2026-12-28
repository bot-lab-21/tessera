//! Tests for the decode ReLU^2 MoE with a row-form down.

mod common;

use common::{R2Cfg, cuda_runner, defines, entry_of, ergo_moe_graph, l2, r2_device, r2_knobs};
use common::{rel_l2, shard4};
use tessera_cuda_relu2 as _;
use tessera_graph::DimName::Rows;
use tessera_graph::Graph;
use tessera_graph_passes::MoeShard;
use tessera_interp::{Tensor, run};
use tessera_lower::form::named;
use tessera_lower::{Arg, Compute, Device, Limits, Plan, Platform, Settings, Weight, lower};
use tessera_mem::trellis;
use tessera_rule_cases::testing::cuda::find_step;
use tessera_rule_cases::testing::names;
use tessera_rules as _;
use tessera_run::open;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

const R2_DEC: &str = "picked_trellis_relu2_decode";
const R2_PF: &str = "picked_trellis_relu2_prefill";
const GRP: &str = "picked_trellis_r2_pf_group";
const UP: &str = "picked_trellis_r2_dec_up";
const DN: &str = "picked_trellis_r2_dec_down";
const K4: &str = "trellis_k4_mul1";
const ROWS: &str = "trellis_rows_mul1";
const PLAIN: &str = "picked_trellis_rows_mul1";
const PF_UP: &str = "picked_trellis_r2_pf_up";
const PF_DN: &str = "picked_trellis_r2_pf_rows";
const GROUPED: u32 = 1;
const ROW_IN: u32 = 1 << 11;
const ROW_DOWN: u32 = 1 << 11;
const ROW_ALL: u32 = 1 << 12;

fn gb10() -> Platform {
    let lim = Limits {
        group_bytes: 48 << 10,
        dynamic_group_bytes: 99 << 10,
        ..Limits::assumed()
    };
    let mut p = Platform::host(lim);
    (p.backend, p.arch, p.name, p.units, p.bandwidth) = (
        "cuda".into(),
        "sm_121".into(),
        "NVIDIA GB10".into(),
        48,
        273e9,
    );
    p.row.as_mut().unwrap().mxfp8_tile = Some([16, 8, 32]);
    p
}

/// `base` with a row-form down and no tail.
fn row_cfg(base: R2Cfg) -> R2Cfg {
    R2Cfg {
        with_tail: false,
        row_down: true,
        ..base
    }
}

fn low(g: &Graph, rows: u64, dev: &Device) -> Plan {
    lower(g, 0, &[(Rows, rows)], dev).unwrap()
}

fn flags_of(plan: &Plan, name: &str) -> u32 {
    match find_step(plan, name).launches()[0].args.last() {
        Some(Arg::Value(raw)) => u32::from_le_bytes(raw.as_slice().try_into().unwrap()),
        _ => panic!("no flags on {name}"),
    }
}

fn up_flags(plan: &Plan) -> u32 {
    flags_of(plan, UP)
}

/// A row chain takes the row kernels.
#[test]
fn rows_lower() {
    let g = ergo_moe_graph(row_cfg(R2Cfg::ergo()));
    let mut dev = r2_device(&gb10(), [K4, ROWS], true, Compute::Bf16, 1, 0);
    for (rows, entry) in [
        (17u64, "r2_pf_dn1_rows_mx8"),
        (4096, "r2_pf16_dn1_rows_mx8"),
    ] {
        let plan = low(&g, rows, &dev);
        assert_eq!(entry_of(&plan, PF_DN), entry, "{rows}");
        assert_eq!(find_step(&plan, PF_DN).kernel.sizes()[1..3], [8192, 4096]);
        assert_eq!(flags_of(&plan, PF_UP) & ROW_IN, ROW_IN, "{rows}");
        assert!(defines(&plan, PF_DN).contains(&"#define R2_ROW_SKIP_TI 4"));
    }
    dev.knobs = r2_knobs(R2_DEC, &[("row_max_rows", 512)]);
    for rows in [1u64, 15, 16, 512] {
        let plan = low(&g, rows, &dev);
        // Picks of one matrix share its up read.
        let steps: &[&str] = if rows > 1 { &[GRP, UP, DN] } else { &[UP, DN] };
        assert_eq!(names(&plan), steps, "{rows}");
        assert_eq!(entry_of(&plan, DN), "r2c_row_dn", "{rows}");
        assert_eq!(find_step(&plan, DN).kernel.sizes()[1..], [8192, 4096]);
        assert_eq!(up_flags(&plan) & (ROW_DOWN | ROW_ALL), ROW_DOWN | ROW_ALL);
        assert_eq!(up_flags(&plan) & GROUPED, u32::from(rows > 1), "{rows}");
        assert_eq!(flags_of(&plan, DN) & GROUPED, 0, "{rows}");
    }
    let mut flat = dev.clone();
    flat.knobs = r2_knobs(R2_DEC, &[("row_group", 0)]);
    assert_eq!(names(&low(&g, 15, &flat)), [UP, DN]);
    let mut skips = dev.clone();
    skips.knobs = r2_knobs(R2_DEC, &[("live_max_rows", 15), ("row_max_rows", 16)]);
    for (rows, all) in [(15u64, 0), (16, ROW_ALL)] {
        let flags = up_flags(&low(&g, rows, &skips));
        assert_eq!(flags & (ROW_DOWN | ROW_ALL), ROW_DOWN | all, "{rows}");
    }
    // The width split finds the chain under the tail.
    let mut tail = row_cfg(R2Cfg::ergo());
    tail.with_tail = true;
    let tp = shard4(&ergo_moe_graph(tail), MoeShard::Tp);
    for rank in [0u32, 3] {
        let dev = r2_device(&gb10(), [K4, ROWS], true, Compute::Bf16, 4, rank);
        let plan = low(&tp, 4, &dev);
        assert_eq!(entry_of(&plan, DN), "r2c_row_dn", "rank {rank}");
        assert_eq!(find_step(&plan, DN).kernel.sizes()[1..], [8192, 1024]);
    }
}

/// A rotated down keeps its kernels.
#[test]
fn rows_leave_rotated() {
    let g = ergo_moe_graph(R2Cfg::ergo());
    let dev = r2_device(&gb10(), [K4, K4], true, Compute::Bf16, 1, 0);
    let plan = low(&g, 1, &dev);
    assert_eq!(entry_of(&plan, DN), "r2c_dec_dn1_k4_mul1");
    assert_eq!(up_flags(&plan) & (ROW_DOWN | ROW_ALL), 0);
    assert_eq!(flags_of(&low(&g, 4096, &dev), PF_UP) & ROW_IN, 0);
}

/// Random row sets. `cooked`: plain tile order, width runs.
fn row_set(
    cooked: bool,
    e: usize,
    [inp, out]: [usize; 2],
    exact: &[u32],
    r: &mut Noise,
) -> Vec<u8> {
    let map = if out.is_multiple_of(2048) && !cooked {
        trellis::ROW_MAP
    } else {
        0
    };
    let widths: Vec<u32> = (0..e * 128)
        .map(|i| match i as u32 % 128 {
            _ if !cooked => 2 + (i as u32 / 4 + i as u32 / 128) % 5,
            0..4 => 6,
            4..16 => 5,
            16..108 => 4,
            _ => 3,
        })
        .collect();
    let (mut bytes, parts) =
        trellis::alloc_rows([inp, out], trellis::ROW_SIDE | map, &widths, exact);
    bytes[parts.matrices[0]..].fill_with(|| r.word() as u8);
    // Halves that are exact in f16.
    let halves = [0x3000u16, 0xB000, 0x2C00, 0xAC00, 0];
    let mut x = 0;
    for n in exact {
        for i in 0..*n as usize {
            // Spread over the rows.
            let id = (i * inp / *n as usize + 3).min(inp - *n as usize + i) as u32;
            bytes[parts.ids + 4 * x..][..4].copy_from_slice(&id.to_le_bytes());
            for c in 0..out {
                let half = halves[r.word() as usize % halves.len()];
                let at = parts.residual + 2 * (x * out + c);
                bytes[at..at + 2].copy_from_slice(&half.to_le_bytes());
            }
            x += 1;
        }
    }
    bytes
}

/// The device's output and the interpreter's, on unpacked weights.
fn run_rows(
    plan: Plan,
    settings: &Settings,
    g: &Graph,
    w: &[Tensor],
    packed: [&[u8]; 2],
    ins: &[Tensor],
) -> [Vec<f32>; 2] {
    let mut runner = open(plan, settings).unwrap();
    for (i, t) in w.iter().enumerate() {
        match i {
            1 => runner.load_weight(1, &Weight::Packed(named(K4).unwrap(), packed[0].to_vec())),
            4 => runner.load_weight(4, &Weight::Packed(named(ROWS).unwrap(), packed[1].to_vec())),
            _ => runner.load(i as u32, t.view()),
        }
        .unwrap();
    }
    let views: Vec<_> = ins.iter().map(Tensor::view).collect();
    let (got, want) = (runner.run(&views).unwrap(), run(g, w, 0, ins).unwrap());
    [got, want].map(|v| v[0].floats().unwrap().to_vec())
}

fn row_parity(dims: [usize; 2], exact: &[u32], sizes: &[usize]) {
    row_parity_of([false, false], dims, exact, sizes);
}

fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// `dead`: runs of up rows have a zero output scale.
fn row_parity_of([cooked, dead]: [bool; 2], [h, f]: [usize; 2], exact: &[u32], sizes: &[usize]) {
    let Some((settings, mut plat)) = cuda_runner(false) else {
        return;
    };
    // A chip without a table row still multiplies f16 tiles.
    if sizes[0] > 16 && plat.fp16_tile().is_none() {
        let mut row = Platform::preset("cuda", "sm_121").unwrap().row.unwrap();
        row.mxfp8_tile = None;
        plat.row = Some(row);
    }
    let e = 4usize;
    let g = ergo_moe_graph(row_cfg(R2Cfg {
        experts: e as u64,
        hidden: h as u64,
        ffn: f as u64,
        ..R2Cfg::small()
    }));
    let mut rng = Noise(41 + h as u64 + exact.len() as u64);
    let rand = |sh: Vec<usize>, sc: f32, r: &mut Noise| {
        let v = (0..sh.iter().product()).map(|_| r.draw() * sc).collect();
        Tensor::f32(sh, v)
    };
    let raw: Vec<u8> = (0..e * f * h / 2).map(|_| rng.word() as u8).collect();
    let up_p = trellis::packed(h, f, 0, &raw);
    let dn_p = row_set(cooked, e, [f, h], exact, &mut rng);
    let unpack = |form: &str, bytes: &[u8]| named(form).unwrap().unpack_all(bytes);
    let mut w = vec![
        rand(vec![h], 0.4, &mut rng),
        Tensor::f32(vec![e, f, h], unpack(K4, &up_p)),
        rand(vec![e, h], 0.4, &mut rng),
        rand(vec![e, f], 0.4, &mut rng),
        Tensor::f32(vec![e, h, f], unpack(ROWS, &dn_p)),
        rand(vec![e, f], 0.4, &mut rng),
        rand(vec![e, h], 0.4, &mut rng),
        rand(vec![h], 0.4, &mut rng),
    ];
    if dead {
        // Longer runs in each expert.
        let mut sv = w[3].floats().unwrap().to_vec();
        for (i, v) in sv.iter_mut().enumerate() {
            if i % f / (1 + 37 * (i / f)) % 2 == 1 {
                *v = 0.0;
            }
        }
        w[3] = Tensor::f32(vec![e, f], sv);
    }
    let fused = plat.mxfp8_tile().is_some();
    for bf16 in [false, true] {
        let dev = r2_device(&plat, [K4, ROWS], bf16, Compute::Bf16, 1, 0);
        let (mut skips, mut flat, mut quad) = (dev.clone(), dev.clone(), dev.clone());
        let mut whole = dev.clone();
        whole.knobs = r2_knobs(R2_PF, &[("row_skip_tiles", 0)]);
        let wide = [0, 4].map(|skip| {
            let mut d = dev.clone();
            d.knobs = r2_knobs(R2_PF, &[("bm", 128), ("row_skip_tiles", skip)]);
            d
        });
        skips.knobs = r2_knobs(R2_DEC, &[("live_max_rows", 256)]);
        flat.knobs = r2_knobs(R2_DEC, &[("row_group", 0), ("row_parts", 1)]);
        quad.knobs = r2_knobs(R2_DEC, &[("row_parts", 4)]);
        for &rows in sizes {
            let tag = format!("{h}x{f}/x={}/{bf16}/{rows}", exact.len());
            let ids = (0..rows * 2).map(|i| (i % e) as u32).collect();
            let ins = [
                rand(vec![rows, h], 0.4, &mut rng),
                Tensor::u32(vec![rows, 2], ids),
            ];
            let plan = low(&g, rows as u64, &dev);
            let dense = rows > 16;
            // Without FP8 tiles the plain row-set kernel reads the down.
            if dense {
                assert!(names(&plan).contains(&PF_DN), "{tag} {:?}", names(&plan));
                let entry = [
                    "r2_pf_dn1_rows_f16",
                    "r2_pf_dn1_rows_mx8",
                    "r2_pf16_dn1_rows_mx8",
                ][usize::from(fused) * (1 + usize::from(rows >= 128))];
                assert_eq!(entry_of(&plan, PF_DN), entry, "{tag}");
            } else if !fused {
                assert!(names(&plan).contains(&PLAIN), "{tag}");
            } else {
                let steps: &[&str] = if rows > 1 { &[GRP, UP, DN] } else { &[UP, DN] };
                assert_eq!(names(&plan), steps, "{tag}");
                assert_eq!(entry_of(&plan, DN), "r2c_row_dn", "{tag}");
            }
            let [all, want] = run_rows(plan, &settings, &g, &w, [&up_p, &dn_p], &ins);
            let (cos, err, rel) = (
                cosine_f32(&all, &want),
                max_abs_diff(&all, &want),
                rel_l2(&all, &want),
            );
            // 8-bit activation tiles: the bound of the rotated prefill.
            let (lim, rlim, clim) = match (dense && fused, bf16) {
                (true, _) => (5e-2, 1e-1, 0.995),
                (_, true) => (5e-2, 5e-2, 0.999),
                _ => (5e-3, 1e-2, 0.999),
            };
            assert!(
                cos > clim && err < lim && l2(&want) > 0.0 && rel < rlim,
                "{tag} {cos} {err} {rel}"
            );
            if dense && dead {
                // The knob at 0 reads every row.
                let plan = low(&g, rows as u64, &whole);
                let [off, _] = run_rows(plan, &settings, &g, &w, [&up_p, &dn_p], &ins);
                assert!(same_bits(&all, &off), "{tag}: the row skip");
            }
            if dense && dead && fused {
                // The sixteen-tile kernel takes small slots too.
                let [off, on] = wide.each_ref().map(|d| {
                    let plan = low(&g, rows as u64, d);
                    assert_eq!(entry_of(&plan, PF_DN), "r2_pf16_dn1_rows_mx8", "{tag}");
                    let [got, _] = run_rows(plan, &settings, &g, &w, [&up_p, &dn_p], &ins);
                    got
                });
                assert!(same_bits(&on, &off), "{tag}: the wide row skip");
            }
            if dense {
                continue;
            }
            // One read per pick gives the same rows.
            let plan = low(&g, rows as u64, &flat);
            let [one, _] = run_rows(plan, &settings, &g, &w, [&up_p, &dn_p], &ins);
            assert!(rel_l2(&one, &want) < rlim, "{tag}: ungrouped");
            // So do four warps a tile.
            let plan = low(&g, rows as u64, &quad);
            let [four, _] = run_rows(plan, &settings, &g, &w, [&up_p, &dn_p], &ins);
            assert!(rel_l2(&four, &want) < rlim, "{tag}: four warps a tile");
            let plan = low(&g, rows as u64, &skips);
            assert!(!fused || up_flags(&plan) & ROW_ALL == 0, "{tag}");
            let [live, _] = run_rows(plan, &settings, &g, &w, [&up_p, &dn_p], &ins);
            assert!(
                same_bits(&all, &live),
                "{tag}: the live map changes the output"
            );
        }
    }
}

#[test]
fn rows_cuda_parity() {
    let few = [1usize, 2, 4, 15];
    row_parity([256, 256], &[], &few);
    row_parity([256, 256], &[3, 0, 16, 1], &few);
    row_parity([2048, 256], &[], &few);
    row_parity([2048, 256], &[2, 5, 0, 16], &few);
    // The width of one rank of eight: four column spans.
    row_parity([8192, 512], &[1, 0, 16, 2], &few);
}

/// The dense row reader matches the interpreter.
#[test]
fn rows_dense_parity() {
    // 300 rows: one full token tile and a part.
    let many = [17usize, 40, 200, 300];
    row_parity([256, 256], &[], &many);
    row_parity([256, 256], &[3, 0, 16, 1], &many);
    row_parity([2048, 256], &[2, 5, 0, 16], &many);
    row_parity([8192, 512], &[1, 0, 16, 2], &many);
}

/// A matrix whose every row is exact.
#[test]
fn rows_all_exact_parity() {
    row_parity([2048, 256], &[256, 0, 16, 256], &[1usize, 4, 15]);
    row_parity_of(
        [true, false],
        [2048, 256],
        &[256, 0, 16, 256],
        &[40usize, 300],
    );
    row_parity_of(
        [true, false],
        [8192, 512],
        &[512, 0, 16, 2],
        &[17usize, 300],
    );
}

/// The same with plain-order rows in width runs.
#[test]
fn rows_cooked_parity() {
    let many = [17usize, 40, 200, 300];
    row_parity_of([true, false], [2048, 256], &[2, 5, 0, 16], &many);
    row_parity_of([true, false], [8192, 512], &[1, 0, 16, 2], &many);
}

/// Dead rows leave the dense reader's output as it is.
#[test]
fn rows_skip_parity() {
    // Slots of one to five token tiles, then nineteen.
    let sizes = [17usize, 64, 72, 300];
    for cooked in [true, false] {
        row_parity_of([cooked, true], [2048, 256], &[2, 5, 0, 16], &sizes);
    }
}
