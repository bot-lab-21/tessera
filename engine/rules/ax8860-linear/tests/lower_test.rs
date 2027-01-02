use npu_sim::timing::{Costs, simulate};
use npu_tinyc::asm::write_axmodel;
use npu_tinyc::compile::{Format, MatMul};
use tessera_ax8860::transcode::sqnr_db;
use tessera_ax8860_axk::testutil::{Parity, bf16_pins, device};
use tessera_ax8860_linear::{monokernel::*, pack::*, tiling::*};
use tessera_graph::{DimName::Rows, *};
use tessera_lower::{Pins, form::BF16_FORM, form::named, lower};
use tessera_testkit::graphs::{chain, dense, moe_layer, push_node};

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

fn matmul_graph(xs: &[u64], ws: &[u64], ys: &[u64], weight: bool) -> Graph {
    let mut g = Graph::new(vec![Dim::bounded(Rows, 16)]);
    let ty = |s: &[u64]| {
        let d = s
            .iter()
            .map(|&n| if n == 0 { Rows.into() } else { n.into() });
        TensorType::new(d.collect::<Vec<DimExpr>>(), DType::F32)
    };
    let (xt, wt, yt, role) = (ty(xs), ty(ws), ty(ys), Role::Logits);
    let port = |ty| Port { role, ty };
    let mut inputs = vec![port(xt.clone())];
    let w_op = if weight {
        let (path, ty) = (vec![PathSeg::Field("w".into())], wt.clone());
        g.weights.push(Weight { path, ty });
        Op::Weight(0)
    } else {
        inputs.push(port(wt.clone()));
        Op::Input { entry: 0, port: 1 }
    };
    let x = push_node(&mut g, Op::Input { entry: 0, port: 0 }, vec![], xt);
    let mut w = push_node(&mut g, w_op, vec![], wt);
    if ws.len() == 2 && xs.len() == 3 {
        let rty = ty(&[xs[0], ys[2], ws[1]]);
        let v = View::Reshape(Shape(rty.shape.0.clone()));
        w = push_node(&mut g, Op::View(v), vec![w], rty);
    }
    let node = push_node(&mut g, Op::Matmul, vec![x, w], yt);
    let (kind, outputs) = (EntryKind::Forward, vec![Output { role, node }]);
    g.entries.push(Entry {
        kind,
        inputs,
        outputs,
    });
    g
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
        for (k, n) in [(32, 4), (576, 144), (1600, 128), (512, 400)] {
            let g = dense(64, if f == "mxfp8p" { k } else { 512 }, n, 0);
            check(&g, pins.clone(), 9, 1.0, &["ax8860_matmul"], lim);
        }
    }
    let nv = Pins::all(named("nvfp4p").unwrap()).activations(BF16_FORM);
    for (n, s) in [(4, 0.3318336), (144, 0.3318336), (4, 85.2), (144, 7392.0)] {
        let g = dense(64, 512, n, 0);
        check(&g, nv.clone(), 9, s, &["ax8860_matmul"], 5e-3);
    }
    let bg = matmul_graph(&[3, 0, 256], &[3, 144, 256], &[3, 0, 144], true);
    let rg = matmul_graph(&[2, 0, 256], &[256, 256], &[2, 0, 128], true);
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
        matmul_graph(&[5, 0, 512], &[5, 128, 512], &[5, 0, 128], true),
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
fn quantized_beats_bf16() {
    let auto = "ax8860_matmul:split_rows=0";
    for m in [1u64, 64] {
        let bf = sim_cycles("bf16", m, 4096, 4096, auto);
        for f in ["mxfp8p", "mxfp4p", "nvfp4p", "w4a8p"] {
            assert!(sim_cycles(f, m, 4096, 4096, auto) < bf);
        }
    }
    let fast = sim_cycles("nvfp4p", 512, 5120, 576, auto);
    assert!(fast * 1.5 < sim_cycles("nvfp4p", 512, 5120, 576, "ax8860_matmul:split_rows=1"));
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
fn gemm_multiplies_general() {
    let graphs = [
        dense(8, 21, 1, 0),
        matmul_graph(&[0, 40], &[11, 40], &[0, 11], false),
        matmul_graph(&[3, 0, 21], &[3, 11, 21], &[3, 0, 11], false),
        matmul_graph(&[0, 21], &[0, 3, 5, 21], &[0, 3, 5], false),
        matmul_graph(&[0, 4, 4], &[0, 128, 4], &[0, 4, 128], false),
    ];
    let mut bf = bf16_pins();
    bf.outputs = named("bf16").unwrap();
    let run = |g: &Graph, pins, kv: &str, rules: &[&str], lim| {
        let mut p = Parity::new(g, pins);
        for k in kv.split_whitespace() {
            p.device.knobs.parse(&format!("ax8860_gemm:{k}")).unwrap();
        }
        for rows in [1u64, 5] {
            let inp = p.inputs(&[(Rows, rows)]);
            assert!(p.step(&[(Rows, rows)], &inp, rules) < lim);
        }
    };
    for g in &graphs {
        run(g, Pins::default(), "tile_k=16", &["ax8860_gemm"], 5e-5);
        run(g, bf.clone(), "tile_k=16", &["ax8860_gemm"], 1.2e-2);
    }
    let sc = matmul_graph(&[0, 64], &[64, 64], &[0, 64], false);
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
    let bm = matmul_graph(&[4, 0, 512], &[4, 128, 512], &[4, 0, 128], false);
    run(
        &bm,
        bf.clone(),
        "conv_tile_k=256 kb_rotate=1 double_buf=1",
        &["ax8860_gemm"],
        1.2e-2,
    );
    // Step 2 uses `conv.bf16` for unaligned outputs.
    for out_n in [11, 136] {
        let mut g = chain(&[Dim::bounded(Rows, 8)], out_n, 32, 1);
        let pad = |s: &mut Vec<DimExpr>| drop(s.splice(0..0, [1.into(), 1.into()]));
        pad(&mut g.entries[0].inputs[0].ty.shape.0);
        pad(&mut g.weights[1].ty.shape.0);
        g.nodes[1..=4]
            .iter_mut()
            .for_each(|n| pad(&mut n.ty.shape.0));
        run(&g, bf16_pins(), "tile_k=16", &["ax8860_gemm"; 2], 1.5e-2);
        run(&g, bf.clone(), "tile_k=16", &["ax8860_gemm"; 2], 1.5e-2);
    }
    bf.outputs = named("f16").unwrap();
    assert!(lower(&graphs[1], 0, &[(Rows, 2)], &device(bf)).is_err());
    let mut pg = moe_layer(&[Dim::bounded(Rows, 4)], [4, 2, 32, 32]);
    let pick = |n: &Node| n.op == Op::Matmul && !pg.nodes[n.args[1].0 as usize].args.is_empty();
    pg.entries[0].outputs[0].node = NodeId(pg.nodes.iter().position(pick).unwrap() as u32);
    let err = lower(&pg, 0, &[(Rows, 2)], &device(bf16_pins())).unwrap_err();
    assert!(err.to_string().starts_with("Op(Matmul)"), "{err}");
}
