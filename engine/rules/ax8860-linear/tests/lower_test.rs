use npu_sim::timing::{Costs, simulate};
use npu_tinyc::asm::write_axmodel;
use npu_tinyc::compile::{Format, MatMul};
use tessera_ax8860::transcode::sqnr_db;
use tessera_ax8860_axk::testutil::{Parity, bf16_pins, device};
use tessera_ax8860_linear::{monokernel::*, pack::*, tiling::*};
use tessera_graph::{
    DimName::{Heads, Hidden, Picks, Rows},
    *,
};
use tessera_lower::{Pins, form::BF16_FORM, form::named, lower};
use tessera_testkit::graphs::{chain, dense, floats, moe_layer};
use tessera_trace::Model;

fn check_knobs(g: &Graph, pins: Pins, m: u64, scale: f32, knobs: &str, rules: &[&str], lim: f64) {
    let mut p = Parity::new(g, pins);
    p.scale_weights(scale);
    for k in knobs.split_whitespace() {
        p.device.knobs.parse(&format!("ax8860_matmul:{k}")).unwrap();
    }
    let x = p.inputs(&[(Rows, m)]);
    assert!(p.step(&[(Rows, m)], &x, rules) < lim);
}

fn check(g: &Graph, pins: Pins, m: u64, scale: f32, rules: &[&str], lim: f64) {
    check_knobs(g, pins, m, scale, "", rules, lim);
}

fn sim_cycles(form: &str, m: u64, k: u64, n: u64, kv: &str) -> f64 {
    let mut dev = device(Pins::all(named(form).unwrap()).activations(BF16_FORM));
    dev.knobs.parse(kv).unwrap();
    let plan = lower(&dense(m.max(64), k, n, 0), 0, &[(Rows, m)], &dev).unwrap();
    plan.steps[0].kernel.load(m as usize).unwrap().trip.float
}

/// Zero is `Rows`. A stored matrix has the shape `flat`.
fn matmul_graph(xs: &[u64], ws: &[u64], flat: Option<&[u64]>) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 64)]);
    let dims = |s: &[u64]| -> Vec<DimExpr> {
        let dim = |&n: &u64| if n == 0 { Rows.into() } else { n.into() };
        s.iter().map(dim).collect()
    };
    let ty = |s: &[u64]| TensorType::new(dims(s), DType::F32);
    let port = |s: &[u64]| Port {
        role: Role::Logits,
        ty: ty(s),
    };
    let out = if let Some(flat) = flat {
        let [x] = m.entry(EntryKind::Forward, [port(xs)]);
        let w = m.weight(&[PathSeg::Field("w".into())], ty(flat));
        x.matmul_rows(&if flat == ws { w } else { w.reshape(dims(ws)) })
    } else {
        let [x, w] = m.entry(EntryKind::Forward, [port(xs), port(ws)]);
        x.matmul_rows(&w)
    };
    m.finish([(Role::Logits, &out)])
}

#[test]
fn bf16_kernels_multiply() {
    for (m, k, n) in [(1, 2048, 1024), (5, 528, 400), (48, 8192, 144)] {
        let g = chain(&[Dim::bounded(Rows, 64)], k, n, 1);
        check(&g, bf16_pins(), m, 1.0, &["ax8860_matmul"; 2], 4e-3);
    }
    for (m, n) in [(1, 4), (9, 8), (5, 12)] {
        let g = dense(64, 256, n, 0);
        check(&g, bf16_pins(), m, 1.0, &["ax8860_matmul"], 4e-3);
    }
    check_knobs(
        &dense(64, 1024, 512, 0),
        bf16_pins(),
        8,
        1.0,
        "most=256 out_ring=2 split_rows=2",
        &["ax8860_matmul"],
        4e-3,
    );
    // An output head with more than 512 MB of weights.
    let head = dense(64, 2560, 151_936, 0);
    assert!(lower(&head, 0, &[(Rows, 1)], &device(bf16_pins())).is_ok());
}

#[test]
fn quant_kernels_multiply() {
    assert!(named("nvfp4p").is_some() && named("w4a8p") == named("w4a8_g128p"));
    let cg = chain(&[Dim::bounded(Rows, 64)], 2048, 512, 1);
    for f in ["mxfp4p", "mxfp8p", "nvfp4p", "w4a8p"] {
        let lim = if f == "w4a8p" { 2.5e-2 } else { 5e-3 };
        let pins = Pins::all(named(f).unwrap()).activations(BF16_FORM);
        for m in [1u64, 9] {
            check(&cg, pins.clone(), m, 1.0, &["ax8860_matmul"; 2], lim);
        }
        let few = [(9, 32, 4), (9, 576, 144), (9, 1600, 128), (9, 512, 400)];
        for (m, k, n) in few {
            let k = if f == "mxfp8p" { k } else { 512 };
            check(
                &dense(64, k, n, 0),
                pins.clone(),
                m,
                1.0,
                &["ax8860_matmul"],
                lim,
            );
        }
    }
    let nv = Pins::all(named("nvfp4p").unwrap()).activations(BF16_FORM);
    for (n, s) in [(4, 0.3318336), (144, 0.3318336), (4, 85.2), (144, 7392.0)] {
        let g = dense(64, 512, n, 0);
        check(&g, nv.clone(), 9, s, &["ax8860_matmul"], 5e-3);
    }
    let bg = matmul_graph(&[3, 0, 256], &[3, 144, 256], Some(&[3, 144, 256]));
    let rg = matmul_graph(&[2, 0, 256], &[2, 128, 256], Some(&[256, 256]));
    let ks = "most=256 joined=2 bf16_buffers=2 bf16_ahead=1 buffers=2 ahead=1 \
              fp4_pass_in=512 fp8_pass_in=512 w4a8_buffers=2 w4a8_ahead=1 w4a8_pass_in=256 \
              out_ring=2 split_rows=2 dual_x=1";
    for form in ["bf16", "mxfp4p", "mxfp8p", "nvfp4p", "w4a8p"] {
        let pins = Pins::all(named(form).unwrap()).activations(BF16_FORM);
        check_knobs(&bg, pins.clone(), 9, 1.0, ks, &["ax8860_matmul"], 2.5e-2);
        if form == "mxfp4p" {
            assert!(lower(&rg, 0, &[(Rows, 4)], &device(pins)).is_err());
        } else {
            check(&rg, pins, 4, 1.0, &["ax8860_matmul"], 2.5e-2);
        }
    }
    let (bg5, kg) = (
        matmul_graph(&[5, 0, 512], &[5, 128, 512], Some(&[5, 128, 512])),
        dense(16, 1536, 512, 0),
    );
    for form in ["bf16", "mxfp4p", "mxfp8p", "nvfp4p"] {
        let mut pins = Pins::all(named(form).unwrap()).activations(BF16_FORM);
        if form != "mxfp4p" {
            check(&bg5, pins.clone(), 3, 1.0, &["ax8860_matmul"], 5e-3);
        }
        if form == "bf16" {
            continue;
        }
        pins.outputs = BF16_FORM;
        for sp in [2, 4] {
            let k =
                format!("k_splits={sp} fp4_pass_in=256 fp8_pass_in=256 out_ring=2 split_rows=2");
            check_knobs(&kg, pins.clone(), 4, 1.0, &k, &["ax8860_matmul"], 5e-3);
        }
    }
    let w4 = Pins::all(named("w4a8p").unwrap()).activations(BF16_FORM);
    check_knobs(
        &dense(64, 512, 512, 0),
        w4,
        36,
        1.0,
        "out_ring=2 split_rows=1",
        &["ax8860_matmul"],
        2.5e-2,
    );
}

#[test]
fn few_row_kernels_multiply() {
    // The last core has one product, the others two.
    let uneven = "fold=4 tails=2 tail_in=128 buffers=2 whole=0";
    for form in ["mxfp4p", "mxfp8p", "nvfp4p"] {
        let wide = Pins::all(named(form).unwrap());
        let pins = wide.clone().activations(BF16_FORM);
        for (pins, m, k, n, kv) in [
            (&pins, 1, 2048, 600, uneven),
            (
                &wide,
                3,
                1024,
                1400,
                "fold=1 buffers=3 pass_shift=3 least_together=0",
            ),
            (&pins, 5, 2048, 60, "fold=8 whole=1"),
            (&wide, 2, 2048, 200, "fold=2 whole=0"),
        ] {
            let g = dense(64, k, n, 0);
            let mut p = Parity::new(&g, pins.clone());
            for k in ["max_rows=3", "folds=2"] {
                let knob = format!("ax8860_matmul:{k}");
                p.device.knobs.parse(&knob).unwrap();
            }
            for k in kv.split_whitespace() {
                let knob = format!("maix2027_matmul_fold:{k}");
                p.device.knobs.parse(&knob).unwrap();
            }
            let x = p.inputs(&[(Rows, m)]);
            assert!(p.step(&[(Rows, m)], &x, &["ax8860_matmul"]) < 5e-3);
        }
    }
}

#[test]
fn tile_kernels_multiply() {
    let dense = chain(&[Dim::bounded(Rows, 16)], 640, 192, 1);
    let batched = matmul_graph(&[3, 0, 640], &[3, 144, 640], Some(&[3, 144, 640]));
    // The last tiles overlap, and the cores repeat their program.
    let uneven = "rows=5 outputs=80 pass_in=256";
    let joined = "rows=6 outputs=144 pass_in=256 joined=2 row_parts=3 x_units=1 out_ring=1";
    let single = "rows=3 outputs=640 buffers=2 row_parts=2 product_shift=3 least_together=0";
    for form in ["bf16", "mxfp4p", "mxfp8p", "nvfp4p"] {
        let pins = Pins::all(named(form).unwrap()).activations(BF16_FORM);
        for (g, steps, kv) in [
            (&dense, 2, uneven),
            (&dense, 2, single),
            (&batched, 1, joined),
        ] {
            if form == "mxfp4p" && steps == 1 {
                continue;
            }
            let mut p = Parity::new(g, pins.clone());
            p.device.knobs.parse("ax8860_matmul:tiles=2").unwrap();
            for k in format!("{kv} least_rows=4 tries=1").split_whitespace() {
                let knob = format!("maix2027_matmul_tiles:{k}");
                p.device.knobs.parse(&knob).unwrap();
            }
            let x = p.inputs(&[(Rows, 12)]);
            let rules = ["ax8860_matmul"; 2];
            assert!(p.step(&[(Rows, 12)], &x, &rules[..steps]) < 5e-3);
        }
    }
}

#[test]
fn quantized_beats_bf16() {
    let auto = "ax8860_matmul:split_rows=0";
    for m in [1u64, 64] {
        let bf = sim_cycles("bf16", m, 4096, 4096, auto);
        for f in ["mxfp8p", "mxfp4p", "nvfp4p", "w4a8p"] {
            assert!(sim_cycles(f, m, 4096, 4096, auto) < bf);
        }
    }
    let fast = sim_cycles("nvfp4p", 512, 5120, 576, auto);
    let slow = sim_cycles("nvfp4p", 512, 5120, 576, "ax8860_matmul:tiles=0");
    assert!(fast * 1.1 < slow, "{fast} {slow}");
}

#[test]
fn stitches_two_stages() {
    let (mut s, mut w) = (3u32, vec![0.0f32; 128]);
    for v in &mut w {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *v = (s >> 8) as f32 / (1 << 23) as f32 - 1.0;
    }
    assert!(sqnr_db(&w, &unpack_w4_s4(&pack_w4_s4(&w, 4, 32).unwrap())) > 18.0);
    let (_, table, _) = pack_code2(&w, 4, 32, [-3, -1, 1, 3]).unwrap();
    let matmul = MatMul {
        cores: 4,
        batch: 64,
        inputs: 2048,
        outputs: 4096,
        format: Format::S8 { scale: 1.0 },
        codes: Some(table),
    };
    let run = |m| simulate(&write_axmodel(m).unwrap(), &Costs::MAIX2027).unwrap();
    let stage = |name: &str| StageSpec {
        name: name.into(),
        input: "x".into(),
        weight: format!("w_{name}"),
        output: format!("y_{name}"),
        matmul,
    };
    let both = stitch_monokernel("gate_up", &["gate", "up"].map(stage)).unwrap();
    assert!(run(&both).total < 2.0 * run(&matmul.module().unwrap()).total - 80_000.0);
    assert_eq!(split_batches(130, 2048, 4096, 1).unwrap().len(), 4);
}

#[test]
fn mixes_rows() {
    let d = [(Heads, 5), (Picks, 4), (Hidden, 300)].map(|(n, v)| Dim::fixed(n, v));
    let m = Model::new([&[Dim::bounded(Rows, 8)], &d[..]].concat());
    let ports = [floats([Rows, Heads, Picks]), floats([Rows, Picks, Hidden])];
    let [a, r] = m.entry(EntryKind::Forward, ports);
    let g = m.finish([(Role::Logits, &a.matmul_rows(&r.permute(&[0, 2, 1])))]);
    for rows in [1, 5] {
        check(&g, Pins::default(), rows, 1.0, &["ax8860_mix_rows"], 5e-5);
        let pins = bf16_pins().outputs(BF16_FORM);
        check(&g, pins, rows, 1.0, &["ax8860_mix_rows"], 1.2e-2);
    }
}

#[test]
fn gemm_multiplies_general() {
    let graphs = [
        dense(64, 21, 1, 0),
        matmul_graph(&[0, 40], &[11, 40], None),
        matmul_graph(&[3, 0, 21], &[3, 11, 21], None),
        matmul_graph(&[0, 21], &[0, 3, 5, 21], None),
        matmul_graph(&[0, 4, 4], &[0, 128, 4], None),
    ];
    let mut bf = bf16_pins();
    bf.outputs = named("bf16").unwrap();
    let run = |g: &Graph, pins, kv: &str, rules: &[&str], lim| {
        let mut p = Parity::new(g, pins);
        for k in kv.split_whitespace() {
            p.device.knobs.parse(&format!("ax8860_gemm:{k}")).unwrap();
        }
        for rows in [1u64, 5, 50] {
            let inp = p.inputs(&[(Rows, rows)]);
            assert!(p.step(&[(Rows, rows)], &inp, rules) < lim);
        }
    };
    for g in &graphs {
        run(
            g,
            Pins::default(),
            "tile_k=16 tile_m=2",
            &["ax8860_gemm"],
            5e-5,
        );
        run(
            g,
            bf.clone(),
            "tile_k=16 tile_m=2",
            &["ax8860_gemm"],
            1.2e-2,
        );
    }
    let sc = matmul_graph(&[0, 64], &[64, 64], None);
    run(
        &sc,
        Pins::default(),
        "fp32_conv_min_mn=64 max_cores=3",
        &["ax8860_gemm"],
        5e-5,
    );
    run(
        &sc,
        Pins::default().activations(BF16_FORM),
        "fp32_conv_min_mn=64 max_cores=2",
        &["ax8860_gemm"],
        5e-5,
    );
    let bm = matmul_graph(&[4, 0, 512], &[4, 128, 512], None);
    run(
        &bm,
        bf.clone(),
        "conv_tile_k=256 kb_rotate=1 double_buf=1",
        &["ax8860_gemm"],
        1.2e-2,
    );
    // Step 2 uses `conv.bf16` for unaligned outputs.
    for out_n in [11, 136] {
        let mut g = chain(&[Dim::bounded(Rows, 64)], out_n, 32, 1);
        let pad = |s: &mut Vec<DimExpr>| drop(s.splice(0..0, [1.into(), 1.into()]));
        pad(&mut g.entries[0].inputs[0].ty.shape.0);
        pad(&mut g.weights[1].ty.shape.0);
        g.nodes[1..=4]
            .iter_mut()
            .for_each(|n| pad(&mut n.ty.shape.0));
        run(&g, bf16_pins(), "tile_k=16", &["ax8860_gemm"; 2], 1.5e-2);
        run(&g, bf.clone(), "tile_k=16", &["ax8860_gemm"; 2], 1.5e-2);
    }
    let huge = matmul_graph(&[1, 4096], &[300_000, 4096], None);
    let mut one_core = device(Pins::default());
    assert!(lower(&huge, 0, &[(Rows, 1)], &one_core).is_err());
    one_core.knobs.parse("ax8860_gemm:max_cores=1").unwrap();
    assert!(lower(&huge, 0, &[(Rows, 1)], &one_core).is_err());
    bf.outputs = named("f16").unwrap();
    assert!(lower(&graphs[1], 0, &[(Rows, 2)], &device(bf)).is_err());
    let mut pg = moe_layer(&[Dim::bounded(Rows, 4)], [4, 2, 32, 32]);
    let pick = |n: &Node| n.op == Op::Matmul && !pg.nodes[n.args[1].0 as usize].args.is_empty();
    pg.entries[0].outputs[0].node = NodeId(pg.nodes.iter().position(pick).unwrap() as u32);
    let err = lower(&pg, 0, &[(Rows, 2)], &device(bf16_pins())).unwrap_err();
    assert!(err.to_string().starts_with("Op(Matmul)"), "{err}");
}
