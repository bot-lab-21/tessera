//! Lowering and CUDA parity tests for DeepSeek-V4.1 CUDA rules.

use tessera_cuda_ds41 as _;
use tessera_cuda_int8 as _;
use tessera_cuda_mx4 as _;
use tessera_hca as _;
use tessera_kernels as _;
use tessera_linear as _;

use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::{self, Context, HeadDim, Heads, Rows, Seqs};
use tessera_graph::{
    CacheComp, DType, Dim, DimExpr, DualAttend, Entry, EntryKind, Graph, NodeId, Op, Output,
    PoolKv, Port, Role, Row, SparseIndex, Stage, TensorType, View, Weight as GWeight,
};
use tessera_interp::{Store, Tensor, run, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, NVFP4_FORM, Pins, named};
use tessera_lower::{Compute, Device, Plan, lower};
use tessera_rule_cases::testing::cuda::{find_step, gb10_dev, mx_dev, pack_wt, with_cuda};
use tessera_rule_cases::testing::{diff_cos, overlap};
use tessera_testkit::graphs::{push_input, push_node};
use tessera_testkit::{Noise, cosine_f32, fill_bf16, x_pair_of};

struct PipeCfg(u64, u64, u64, u64, u64, u64, u32, u32, u32, u32);

#[rustfmt::skip]
fn push_rope_heads(g: &mut Graph, x: NodeId, cos: NodeId, sin: NodeId, inv: bool) -> NodeId {
    let cat = |t: &[DimExpr]| [Heads.into(), Rows.into()].into_iter().chain(t.iter().cloned()).collect::<Vec<_>>();
    let sl = |axis, s: u64, l: u64| Op::View(View::Slice { axis, start: s.into(), len: l.into() });
    let rsh = |sh: &[DimExpr]| Op::View(View::Reshape(sh.to_vec().into()));
    let mut op = |o, a, s| push_node(g, o, a, TensorType::new(s, DType::F32));
    let perm = Op::View(View::Permute(vec![1, 0, 2]));
    let (h, p, r) = (cat(&[32u64.into(), 1u64.into()]), cat(&[32u64.into(), 2u64.into()]), cat(&[64u64.into()]));
    let xw = op(perm.clone(), vec![x], cat(&[HeadDim.into()]));
    let rsl = op(sl(2, 448, 64), vec![xw], r.clone());
    let pairs = op(rsh(&p), vec![rsl], p.clone());
    let (ev, od) = (op(sl(3, 0, 1), vec![pairs], h.clone()), op(sl(3, 1, 1), vec![pairs], h.clone()));
    let cs = vec![Rows.into(), 32u64.into(), 1u64.into()];
    let (cv, sv) = (op(rsh(&cs), vec![cos], cs.clone()), op(rsh(&cs), vec![sin], cs));
    let sg = if inv { 1.0f32 } else { -1.0f32 };
    let mut rot = |a, b, sc| {
        let p0 = op(Op::Row(Row(vec![Stage::Mul])), vec![a, cv], h.clone());
        let p1 = op(Op::Row(Row(vec![Stage::Mul, Stage::Scale(sc)])), vec![b, sv], h.clone());
        op(Op::Row(Row(vec![Stage::Add])), vec![p0, p1], h.clone())
    };
    let (r0, r1) = (rot(ev, od, sg), rot(od, ev, -sg));
    let rr = op(Op::View(View::Concat), vec![r0, r1], p);
    let nsl = op(sl(2, 0, 448), vec![xw], cat(&[448u64.into()]));
    let rf = op(rsh(&r), vec![rr], r);
    let jn = op(Op::View(View::Concat), vec![nsl, rf], cat(&[HeadDim.into()]));
    op(perm, vec![jn], vec![Rows.into(), Heads.into(), HeadDim.into()])
}

fn ds41_pipeline_graph(cfg: PipeCfg) -> Graph {
    ds41_pipe_graph_opt(cfg, false)
}

#[rustfmt::skip]
fn ds41_pipe_graph_opt(cfg: PipeCfg, with_rope: bool) -> Graph {
    let PipeCfg(seqs, cap, heads, dim, ih, id, window, ratio, topk, ctopk) = cfg;
    let (c, r) = (DimExpr::Const, u64::from(ratio));
    let f32t = |ds: Vec<DimExpr>| TensorType::new(ds, DType::F32);
    let u32t = |ds: Vec<DimExpr>| TensorType::new(ds, DType::U32);
    let (rw, sq, cx) = (|| DimExpr::from(Rows), || DimExpr::from(Seqs), || DimExpr::from(Context));
    let mut g = Graph::new(vec![
        Dim::bounded(Seqs, seqs), Dim::bounded(Rows, 4096), Dim::bounded(Context, cap),
        Dim::fixed(Heads, heads), Dim::fixed(HeadDim, dim),
    ]);
    let mut ins = Vec::new();
    let mut pin = |ty, role| push_input(&mut g, &mut ins, ty, role);
    let q = pin(TensorType::new([Rows, Heads, HeadDim], DType::F32), Role::Tokens);
    let kv = pin(f32t(vec![rw(), c(dim)]), Role::Tokens);
    let gate = pin(f32t(vec![rw(), c(dim)]), Role::Tokens);
    let norm = pin(TensorType::new([HeadDim], DType::F32), Role::Tokens);
    let idx_q = pin(f32t(vec![rw(), c(ih), c(id)]), Role::Tokens);
    let idx_w = pin(f32t(vec![rw(), c(ih)]), Role::Tokens);
    let idx_k = pin(f32t(vec![rw(), c(id)]), Role::Tokens);
    let sinks = pin(TensorType::new([Heads], DType::F32), Role::Tokens);
    let slots = pin(TensorType::new([Rows], DType::U32), Role::Slots);
    let pos = pin(TensorType::new([Rows], DType::U32), Role::FramePositions);
    let cs = with_rope.then(|| {
        let ty = f32t(vec![rw(), c(32)]);
        (pin(ty.clone(), Role::Tokens), pin(ty, Role::Tokens))
    });
    drop(pin);

    // Kept slots: SWA, pool state, comp KV, comp idx_k.
    g.kept = vec![
        f32t(vec![sq(), cx(), c(1), c(dim)]), f32t(vec![sq(), c(r), c(2 * dim)]),
        f32t(vec![sq(), cx(), c(dim / r)]), f32t(vec![sq(), cx(), c(id / r)]),
    ];
    let (k0, k2, k3) = (g.kept[0].clone(), g.kept[2].clone(), g.kept[3].clone());
    let mut op = |o, a, t| push_node(&mut g, o, a, t);
    let d4 = vec![rw(), c(1), c(dim)];
    let kv_4d = op(Op::View(View::Reshape(d4.clone().into())), vec![kv], f32t(d4));
    let swa = op(Op::Append(0), vec![kv_4d, slots, pos], k0);
    let pool_op = Op::PoolKv(PoolKv { ratio, eps: 1e-6, state: Some(1) });
    let pooled = op(pool_op, vec![kv, gate, norm, slots, pos], f32t(vec![rw(), c(dim)]));
    let comp = op(Op::CacheComp(CacheComp { kept: 2, ratio }), vec![pooled, slots, pos], k2);
    let ck = op(Op::CacheComp(CacheComp { kept: 3, ratio }), vec![idx_k, slots, pos], k3);
    let si = |cand_topk, has_cand, cand_off| Op::SparseIndex(SparseIndex {
        ratio, topk, cand_topk, has_cand, cand_off, block_size: 8, ragged: true,
    });
    let idx = op(si(ctopk, false, 0), vec![idx_q, idx_w, ck, slots, pos], u32t(vec![rw(), c(u64::from(topk + ctopk))]));
    drop(op);
    let da = Op::DualAttend(DualAttend { scale: 1.0 / (dim as f32).sqrt(), window, ratio, topk, ragged: true, no_sinks: false });
    let q_in = cs.map_or(q, |(cos, sin)| push_rope_heads(&mut g, q, cos, sin, false));
    let out0 = push_node(&mut g, da, vec![q_in, swa, comp, idx, sinks, slots, pos], TensorType::new([Rows, Heads, HeadDim], DType::F32));
    let out = cs.map_or(out0, |(cos, sin)| push_rope_heads(&mut g, out0, cos, sin, true));
    let mk_o = |role, node| Output { role, node };
    let mut outputs = vec![mk_o(Role::Logits, out), mk_o(Role::Candidates, idx)];
    if ctopk > 0 {
        let idx2 = push_node(&mut g, si(0, true, topk), vec![idx_q, idx_w, ck, idx, slots, pos], u32t(vec![rw(), c(u64::from(topk))]));
        outputs.push(mk_o(Role::Candidates, idx2));
    }
    g.entries.push(Entry { kind: EntryKind::Step, inputs: ins, outputs });
    g
}

fn idx_ov(want: &Tensor, got: &Tensor, off: usize, k: usize) -> f64 {
    let (w, g) = (want.indices().unwrap(), got.indices().unwrap());
    overlap(&w[off..off + k], &g[off..off + k])
}

fn pipe_step(
    [h, d, ih, id]: [usize; 4],
    (norm, sinks): (&Tensor, &Tensor),
    (slots, pos): (Vec<u32>, Vec<u32>),
    rng: &mut Noise,
) -> Vec<Tensor> {
    let r = slots.len();
    vec![
        fill_bf16(vec![r, h, d], rng, 0.25),
        fill_bf16(vec![r, d], rng, 0.25),
        fill_bf16(vec![r, d], rng, 0.25),
        norm.clone(),
        fill_bf16(vec![r, ih, id], rng, 0.3),
        fill_bf16(vec![r, ih], rng, 0.4),
        fill_bf16(vec![r, id], rng, 0.3),
        sinks.clone(),
        Tensor::u32(vec![r], slots),
        Tensor::u32(vec![r], pos),
    ]
}

fn pipe_step_rope(
    dims: [usize; 4],
    ns: (&Tensor, &Tensor),
    sp: (Vec<u32>, Vec<u32>),
    rng: &mut Noise,
) -> Vec<Tensor> {
    let r = sp.0.len();
    let mut v = pipe_step(dims, ns, sp, rng);
    let ang: Vec<f32> = (0..r * 32).map(|_| rng.draw() * 3.0).collect();
    v.push(x_pair_of(vec![r, 32], ang.iter().map(|a| a.cos()).collect(), true).0);
    v.push(x_pair_of(vec![r, 32], ang.iter().map(|a| a.sin()).collect(), true).0);
    v
}

#[test]
#[rustfmt::skip]
fn lowers_sm121() {
    let g = ds41_pipeline_graph(PipeCfg(1, 1_048_576, 16, 512, 32, 128, 128, 2, 512, 2048));
    for kept in [BF16_FORM, FP8_FORM, NVFP4_FORM] {
        for (rows, ctx) in [(1, 8192), (6, 8192), (1024, 1_048_576)] {
            let plan = lower(&g, 0, &[(Rows, rows), (Seqs, 1), (Context, ctx)], &gb10_dev(kept)).unwrap();
            let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
            for step_name in ["fast_ds41_pool", "fast_ds41_cache_comp", "fast_ds41_index", "fast_ds41_dual_attend"] {
                assert!(names.contains(&step_name), "kept={} rows={rows} ctx={ctx}: missing {step_name}; steps={names:?}", kept.name());
            }
            assert!(!names.iter().any(|n| n.contains("widen")), "kept={} rows={rows} ctx={ctx}: widen; steps={names:?}", kept.name());
            let da = find_step(&plan, "fast_ds41_dual_attend");
            let want_e = match kept.name() { "nvfp4" | "nvfp4_g16" => "tessera_ds41_da_mx8n", "fp8" => "tessera_ds41_da_mx8f", _ => "tessera_ds41_da_tc512" };
            assert_eq!(da.kernel.source().entry(), want_e);
        }
    }
    let idx_of = |cfgs: &[&str], sz: &[(DimName, u64)]| {
        let mut d = gb10_dev(NVFP4_FORM);
        for c in cfgs { d.knobs.parse(&format!("fast_ds41_index:{c}")).unwrap(); }
        let p = lower(&g, 0, sz, &d).unwrap();
        let s = find_step(&p, "fast_ds41_index");
        (s.kernel.source().entry().to_string(), s.kernel.needs().dynamic_shared, s.kernel.launches(s).len())
    };
    let (hi, sm) = ([(Rows, 1024), (Seqs, 1), (Context, 131_072)], [(Rows, 16), (Seqs, 1), (Context, 384)]);
    let ((_, sm_u0, n_u0), (_, sm_u, n_u), (_, sm_d, n_d)) = (
        idx_of(&["stream_tile=0", "radix11=0"], &hi),
        idx_of(&["stream_tile=0"], &hi),
        idx_of(&[], &hi),
    );
    assert_eq!((sm_u0, n_u0, sm_u, n_u, idx_of(&["stream_tile=0", "scratch_mb=16"], &hi).2), (0, 8, 24_640, 8, 32));
    assert_eq!((sm_d, n_d, idx_of(&["l2_mb=16"], &hi).2), (24_640, 32, 64));
    let mid = [(Rows, 64), (Seqs, 1), (Context, 24_576)];
    assert_eq!(idx_of(&["stream_tile=8192"], &mid).0, "tessera_dsi_tiled_mx8");
    for dec_r in [1u64, 8, 32, 63] {
        let ds = [(Rows, dec_r), (Seqs, 1), (Context, 1_048_576)];
        assert_eq!(idx_of(&[], &ds), idx_of(&["stream_tile=0"], &ds));
    }
    let one = [(Rows, 1), (Seqs, 1), (Context, 131_072)];
    assert_eq!(idx_of(&["radix11=2"], &one), idx_of(&["radix11=0"], &one));
    let r32 = [(Rows, 32), (Seqs, 1), (Context, 131_072)];
    assert_eq!(idx_of(&["stream_rows=32"], &r32).0, "tessera_dsi_tiled_mx8");
    assert_eq!((idx_of(&["radix11=1"], &hi).1, idx_of(&["radix11=1"], &sm).1), (24_640, 24_640));
    let ((e3, sm3, _), (e2, sm2, _)) = (idx_of(&["mx8=2", "radix11=3"], &hi), idx_of(&["radix11=2"], &hi));
    assert_eq!((e3.as_str(), sm3, e2.as_str(), sm2), ("tessera_dsi_batch_nvf4", 29_248, "tessera_dsi_tiled_mx8", 24_640));
}

#[test]
fn ds41_cuda_parity() {
    let (seqs, ctx, heads, dim, ih, id) = (2u64, 128u64, 16u64, 512u64, 32u64, 128u64);
    let g = ds41_pipeline_graph(PipeCfg(seqs, ctx, heads, dim, ih, id, 16, 2, 16, 4));
    let sizes = |rows: usize| [(Rows, rows as u64), (Seqs, seqs), (Context, ctx)];
    with_cuda(false, |platform, base_dev, launch| {
        if platform.fp16_tile().is_none() {
            return;
        }
        let dims = [heads as usize, dim as usize, ih as usize, id as usize];
        for (kept, max_err, min_cos, min_cos_b48, min_overlap) in [
            (BF16_FORM, 2e-2f32, 0.9999f32, 0.9999f32, 0.95f64),
            (FP8_FORM, 1e-1f32, 0.997f32, 0.975f32, 0.85f64),
            (NVFP4_FORM, 3e-1f32, 0.985f32, 0.94f32, 0.70f64),
        ] {
            let mut pins = Pins::default().kept(kept);
            pins.activations = BF16_FORM;
            let dev = base_dev.clone().pinned(pins);
            let mut rng = Noise(4101);
            let norm = fill_bf16(vec![dim as usize], &mut rng, 0.5);
            let sinks = fill_bf16(vec![heads as usize], &mut rng, 0.25);
            // Case 1: 48-row prefill covering identity and diverse candidates.
            {
                let plan = lower(&g, 0, &sizes(48), &dev).unwrap();
                find_step(&plan, "fast_ds41_dual_attend");
                let (mut run, mut store) = (launch(plan), Store::default());
                for base in [0u32, 48u32] {
                    let inputs = pipe_step(
                        dims,
                        (&norm, &sinks),
                        (vec![0; 48], (base..base + 48).collect()),
                        &mut rng,
                    );
                    let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
                    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
                    let got = run.run(&views).unwrap();
                    let (err, cos) = diff_cos(got[0].floats().unwrap(), want[0].floats().unwrap());
                    let cos_lim = if base == 0 { min_cos } else { min_cos_b48 };
                    assert!(
                        err <= max_err && cos >= cos_lim,
                        "{} tc48 base={base} err={err} cos={cos}",
                        kept.name()
                    );
                    assert!(idx_ov(&want[1], &got[1], 47 * 20, 16) >= min_overlap);
                    assert!(idx_ov(&want[2], &got[2], 47 * 16, 16) >= min_overlap);
                }
            }
            // Case 2: 20-step decode on split-K path.
            {
                let plan = lower(&g, 0, &sizes(1), &dev).unwrap();
                find_step(&plan, "fast_ds41_dual_attend");
                let (mut run, mut store) = (launch(plan), Store::default());
                for step_i in 0..20u32 {
                    let inputs =
                        pipe_step(dims, (&norm, &sinks), (vec![0], vec![step_i]), &mut rng);
                    let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
                    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
                    let got = run.run(&views).unwrap();
                    let (err, cos) = diff_cos(got[0].floats().unwrap(), want[0].floats().unwrap());
                    assert!(
                        err <= max_err && cos >= min_cos,
                        "{} dec step={step_i} err={err} cos={cos}",
                        kept.name()
                    );
                }
            }
        }
    });
}

#[rustfmt::skip]
fn attach_stacked_wo(
    g: &mut Graph, x0: NodeId, [b, n, k]: [u64; 3], dt: DType, wo_b: Option<(u64, bool)>,
) -> (NodeId, Option<NodeId>) {
    let ty = |d, dims: Vec<DimExpr>| TensorType::new(dims, d);
    let push_wt = |g: &mut Graph, r: u64, c: u64| {
        let wty = ty(DType::F32, vec![r.into(), c.into()]);
        let wi = g.weights.len() as u32;
        g.weights.push(GWeight { path: vec![], ty: wty.clone() });
        push_node(g, Op::Weight(wi), vec![], wty)
    };
    let wl = push_wt(g, b * n, k);
    let wb = wo_b.map(|(nb, _)| push_wt(g, nb, b * n));
    let x_sh = vec![Rows.into(), b.into(), k.into()];
    let same = g.nodes[x0.0 as usize].ty.shape.0 == x_sh;
    let mut op = |o, a, t| push_node(g, o, a, t);
    let x_in = if same { x0 } else { op(Op::View(View::Reshape(x_sh.clone().into())), vec![x0], ty(dt, x_sh)) };
    let perm = Op::View(View::Permute(vec![1, 0, 2]));
    let xp = op(perm.clone(), vec![x_in], ty(dt, vec![b.into(), Rows.into(), k.into()]));
    let w3 = vec![b.into(), n.into(), k.into()];
    let wr = op(Op::View(View::Reshape(w3.clone().into())), vec![wl], ty(DType::F32, w3));
    let mm = op(Op::Matmul, vec![xp, wr], ty(DType::F32, vec![b.into(), Rows.into(), n.into()]));
    let out = op(perm, vec![mm], ty(DType::F32, vec![Rows.into(), b.into(), n.into()]));
    match wo_b.zip(wb) {
        Some(((nb, leak), wb)) => {
            let msh = vec![Rows.into(), (b * n).into()];
            let mid = op(Op::View(View::Reshape(msh.clone().into())), vec![out], ty(DType::F32, msh));
            let y = op(Op::Matmul, vec![mid, wb], ty(DType::F32, vec![Rows.into(), nb.into()]));
            (y, leak.then_some(mid))
        }
        None => (out, None),
    }
}

#[rustfmt::skip]
fn stacked_wo_graph(b: u64, n: u64, k: u64, dt: DType, wo_b: Option<(u64, bool)>) -> Graph {
    let mut g = Graph::new(vec![Dim::bounded(Rows, 4096)]);
    let in_ty = TensorType::new(vec![Rows.into(), b.into(), k.into()], dt);
    let x0 = push_node(&mut g, Op::Input { entry: 0, port: 0 }, vec![], in_ty.clone());
    let (node, leak) = attach_stacked_wo(&mut g, x0, [b, n, k], dt, wo_b);
    let mut outputs = vec![Output { role: Role::Tokens, node }];
    if let Some(m) = leak { outputs.push(Output { role: Role::Tokens, node: m }); }
    g.entries.push(Entry { kind: EntryKind::Step, inputs: vec![Port { role: Role::Tokens, ty: in_ty }], outputs });
    g
}

#[rustfmt::skip]
fn da_stacked_wo_h(heads: u64, with_rope: bool, wo_b: Option<u64>, leak_o: bool, n: u64) -> Graph {
    let mut g = ds41_pipe_graph_opt(PipeCfg(1, 256, heads, 512, 32, 128, 32, 2, 64, 0), with_rope);
    let o = g.entries[0].outputs[0].node;
    let (y, _) = attach_stacked_wo(&mut g, o, [heads / 8, n, 4096], DType::F32, wo_b.map(|nb| (nb, false)));
    g.entries[0].outputs[0].node = y;
    if leak_o { g.entries[0].outputs.push(Output { role: Role::Logits, node: o }); }
    g
}

fn da_stacked_wo_graph(with_rope: bool, wo_b: Option<u64>, leak_o: bool, n: u64) -> Graph {
    da_stacked_wo_h(64, with_rope, wo_b, leak_o, n)
}

#[test]
#[rustfmt::skip]
fn ds41_stacked_mx8_lowering() {
    let lo = |gr: &Graph, r, d: &Device| lower(gr, 0, &[(Rows, r)], d).unwrap();
    let has_prep = |p: &Plan| p.steps.iter().any(|s| s.rule == "cuda_stacked_mx8_prep");
    for (fname, pref) in [("mxfp8", "ds41_stacked_mx8_"), ("mxfp8p", "ds41_stacked_mx8p_")] {
        let form = named(fname).unwrap();
        let g = stacked_wo_graph(8, 256, 512, DType::Bf16, None);
        let (bf16, exact) = (mx_dev("sm_121", form, Compute::Bf16), mx_dev("sm_121", form, Compute::Exact));
        for (d, rows, suf) in [
            (&bf16, 1u64, "r1"), (&bf16, 4, "r4"), (&bf16, 5, "tc8"), (&bf16, 16, "tc16"),
            (&bf16, 24, "tc32"), (&bf16, 64, "tc64"), (&bf16, 128, "tc128"), (&bf16, 2048, "tc128"), (&exact, 64, "r8"),
        ] {
            let p = lo(&g, rows, d);
            assert_eq!((p.steps.len(), p.steps[0].rule, p.steps[0].kernel.source().entry()), (1, "cuda_stacked_mx8", format!("{pref}{suf}").as_str()));
        }
        let gp = stacked_wo_graph(8, 1024, 4096, DType::Bf16, Some((5120, false)));
        for arch in ["sm_121", "sm_120"] {
            let dev = mx_dev(arch, form, Compute::Bf16);
            for rows in [128u64, 195, 1536] {
                let p = lo(&gp, rows, &dev);
                assert_eq!((p.steps[0].rule, p.steps[0].kernel.source().entry()), ("cuda_stacked_mx8_prep", format!("{pref}tc128_prep").as_str()));
                assert!(p.steps.iter().all(|s| s.kernel.name() != "cuda_mm_mxfp8_prep"));
            }
            if fname == "mxfp8p" {
                let mut w = dev.clone(); w.knobs.parse("cuda_mm_mxfp8_prefill:ws_stk_x=1").unwrap();
                let es = |p: &Plan| [p.steps[0].kernel.source().entry().to_string(), p.steps[1].kernel.source().entry().to_string()];
                assert_eq!((es(&lo(&g, 256, &w)), es(&lo(&gp, 256, &w))), (["cuda_mxfp8_flat_row_prep".into(), "cuda_mxfp8p_ws128_stk".into()], ["cuda_mxfp8_flat_row_prep".into(), "cuda_mxfp8p_ws128_stk_prep".into()]));
                let odd = stacked_wo_graph(8, 256, 320, DType::Bf16, None);
                assert!(!lower(&odd, 0, &[(Rows, 1)], &bf16).is_ok_and(|p| p.steps.iter().any(|s| s.rule == "cuda_stacked_mx8")));
            }
        }
        let mut off = bf16.clone(); off.knobs.parse("cuda_stacked_mx8:prep=0").unwrap();
        let gl = stacked_wo_graph(4, 128, 256, DType::Bf16, Some((256, true)));
        assert!(!has_prep(&lo(&gp, 1536, &off)) && !has_prep(&lo(&gp, 64, &bf16)) && !has_prep(&lo(&gl, 256, &bf16)));
        let gk = stacked_wo_graph(2, 64, 4096, DType::Bf16, None);
        for (rows, ks, suf, one_ch) in [(6u64, 4u32, "sk8", false), (6, 8, "sk8", true), (12, 4, "sk16", false)] {
            let mut d = bf16.clone(); d.knobs.parse(&format!("cuda_stacked_mx8:tc16_splits={ks}")).unwrap();
            let p = lo(&gk, rows, &d);
            let tessera_lower::Source::Fixed { entry, text, .. } = p.steps[0].kernel.source() else { panic!("fixed") };
            assert_eq!((p.steps[0].rule, entry, text[tessera_device::Backend::Cuda].contains("DS41_SMX8_ONE_CHUNK 1")),
                       ("cuda_stacked_mx8", format!("{pref}{suf}").as_str(), one_ch));
        }
        let (g8, g2) = (stacked_wo_graph(8, 1024, 4096, DType::Bf16, None), stacked_wo_graph(2, 1024, 4096, DType::Bf16, None));
        let (g1k, g2k) = (stacked_wo_graph(2, 1024, 1024, DType::Bf16, None), stacked_wo_graph(2, 1024, 2048, DType::Bf16, None));
        let gsm = stacked_wo_graph(8, 128, 4096, DType::Bf16, None);
        let mut sm120 = mx_dev("sm_120", form, Compute::Bf16); sm120.platform.units = 188;
        let with_kv = |d: &Device, kv: &str| { let mut x = d.clone(); x.knobs.parse(&format!("cuda_stacked_mx8:{kv}")).unwrap(); x };
        let (no32_121, no32_120) = (with_kv(&bf16, "tc32_max_rows=0"), with_kv(&sm120, "tc32_max_rows=0"));
        let (sp1_120, auto1_120) = (with_kv(&sm120, "tc16_splits=1"), with_kv(&sm120, "tc16_auto_splits=1"));
        let e64 = if fname == "mxfp8p" { "tc64" } else { "tc64k" };
        for (gr, d, rows, suf) in [
            (&g8, &bf16, 24u64, "tc32k"), (&g8, &bf16, 64, e64), (&g8, &sm120, 24, "tc32k"), (&g8, &sm120, 64, e64),
            (&g2, &bf16, 24, "tc32k"), (&g2, &bf16, 48, "tc64k"), (&g2, &sm120, 24, "sk32"), (&g2, &sm120, 48, "sk64"),
            (&g1k, &bf16, 24, "tc32"), (&g1k, &bf16, 48, "tc64"), (&g2k, &bf16, 24, "tc32k"), (&g2k, &bf16, 48, "tc64k"),
            (&gsm, &bf16, 24, "sk32"), (&gsm, &bf16, 48, "sk64"),
            (&g2, &no32_121, 12, "tc64"), (&g2, &no32_121, 24, "tc64"), (&g2, &no32_120, 24, "tc64"), (&g8, &no32_121, 24, "tc64"),
            (&g2, &sp1_120, 24, "tc32k"), (&g2, &sp1_120, 48, "tc64k"), (&g2, &auto1_120, 24, "tc32k"), (&g2, &auto1_120, 48, "tc64k"),
            (&g8, &with_kv(&bf16, "tc64k_max_blk=128"), 64, "tc64k"),
        ] { assert_eq!(lo(gr, rows, d).steps[0].kernel.source().entry(), format!("{pref}{suf}").as_str()); }
    }
}

#[test]
#[rustfmt::skip]
fn ds41_stacked_mx8_parity() {
    with_cuda(false, |plat, _, launch| {
        let (mut rng, bf) = (Noise(0x8841_57AC), Compute::Bf16);
        let mut check = |form, [b, n, rows, k]: [u64; 4], bf16, comp, kvs: &[&str], reps, nb: Option<u64>| {
            let g = stacked_wo_graph(b, n, k, DType::F32, nb.map(|v| (v, false)));
            let io = if bf16 { BF16_FORM } else { F32_FORM };
            let mut dev = Device::default().on(plat.clone()).pinned(Pins::all(form).activations(io).outputs(io)).with_compute(comp);
            kvs.iter().for_each(|kv| dev.knobs.parse(kv).unwrap());
            let plan = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
            assert!(plan.steps.iter().any(|s| s.rule == nb.map_or("cuda_stacked_mx8", |_| "cuda_stacked_mx8_prep")));
            if kvs.iter().any(|kv| kv.contains("ws_stk_x=1")) {
                assert!(plan.steps.iter().any(|s| s.kernel.source().entry() == nb.map_or("cuda_mxfp8p_ws128_stk", |_| "cuda_mxfp8p_ws128_stk_prep")));
            } else if nb.is_some() {
                let want_e = if form.name() == "mxfp8p" { "ds41_stacked_mx8p_tc128_prep" } else { "ds41_stacked_mx8_tc128_prep" };
                assert!(plan.steps.iter().any(|s| s.rule == "cuda_stacked_mx8_prep" && s.kernel.source().entry() == want_e));
                if !kvs.is_empty() { assert!(plan.steps.iter().any(|s| s.kernel.source().entry().contains("256x128"))); }
                assert!(plan.steps.iter().all(|s| s.kernel.name() != "cuda_mm_mxfp8_prep"));
            }
            let (wr, w) = pack_wt(form, vec![(b * n) as usize, k as usize], &mut rng);
            let wb = nb.map(|v| pack_wt(form, vec![v as usize, (b * n) as usize], &mut rng));
            let raw: Vec<f32> = (0..(rows * b * k) as usize).map(|_| rng.draw() * 0.5).collect();
            let x_t = Tensor::f32(vec![rows as usize, b as usize, k as usize], if bf16 { BF16_FORM.roundtrip(&raw) } else { raw });
            let ws: Vec<_> = std::iter::once(wr).chain(wb.as_ref().map(|(r, _)| r.clone())).collect();
            let want = run(&g, &ws, 0, std::slice::from_ref(&x_t)).unwrap();
            let (nst, mut exe) = (plan.steps.len(), launch(plan));
            exe.load_weight(0, &w).unwrap();
            if let Some((_, w1)) = &wb { (0..nst).for_each(|i| assert_eq!(exe.step_attrs(i).expect("attrs").local_bytes, 0, "spill {i}")); exe.load_weight(1, w1).unwrap(); }
            let tol = nb.map_or(if comp == bf && rows >= 5 && plat.mxfp8_tile().is_some() { 0.999 } else { 0.9999 }, |_| 0.998);
            for _ in 0..reps { let cos = cosine_f32(exe.run(&[x_t.view()]).unwrap().remove(0).floats().unwrap(), want[0].floats().unwrap()); assert!(cos > tol, "{} r={rows} k={k} nb={nb:?}: {cos}", form.name()); }
        };
        let b256 = ["cuda_mm_mxfp8_prefill:min_rows_256=256", "cuda_mm_mxfp8_prefill:min_groups_256=1", "cuda_mm_mxfp8_prefill:min_rows_128=512", "cuda_mm_mxfp8_prefill:planar_min_rows=512"];
        let base_cases = [
            (1u64, 512u64, true, bf), (1, 96, false, Compute::Exact), (1, 256, false, Compute::Exact), (4, 512, true, bf), (7, 1024, true, bf), (12, 1024, true, bf), (29, 256, false, bf), (24, 2048, true, bf),
            (48, 2048, true, bf), (64, 2048, true, bf), (64, 512, true, bf), (64, 512, false, bf), (75, 256, true, bf), (140, 512, true, bf), (140, 256, false, bf), (140, 768, true, bf),
        ];
        let prep_cases = [(128, true, &[][..]), (195, true, &[]), (195, false, &[]), (256, true, &b256[..])];
        let sk_cases = [(6, 4096, "4", 2), (6, 4096, "8", 2), (12, 4096, "4", 1), (12, 4096, "8", 1), (6, 1536, "2", 1), (6, 1024, "4", 1)];
        for fname in ["mxfp8", "mxfp8p"] {
            let form = named(fname).unwrap();
            for (rows, k, bf16, comp) in base_cases { if (k as usize).is_multiple_of(if fname == "mxfp8p" { 256 } else { form.align() }) { check(form, [8, 128, rows, k], bf16, comp, &[], 1, None); } }
            if plat.mxfp8_tile().is_none() { continue; }
            for (r, is_bf, kvs) in prep_cases { check(form, [2, 128, r, 256], is_bf, bf, kvs, 1, Some(256)); }
            if fname == "mxfp8p" { let wk = ["cuda_mm_mxfp8_prefill:ws_stk_x=1", "cuda_mm_mxfp8_prefill:ws_band=2"]; for nb in [None, Some(256u64)] { check(form, [2, 128, 257, 512], true, bf, &wk, 1, nb); } }
            for (rows, k, ks, reps) in sk_cases { check(form, [2, 64, rows, k], true, bf, &[&format!("cuda_stacked_mx8:tc16_splits={ks}")], reps, None); }
            for rows in [24u64, 48] { for kvs in [&[][..], &["cuda_stacked_mx8:tc16_splits=1"][..]] { check(form, [2, 64, rows, 4096], true, bf, kvs, 2, None); } }
        }
    });
}

#[test]
fn da_hg64_parity() {
    let mk = |heads| PipeCfg(1, 256, heads, 512, 32, 128, 32, 2, 64, 8);
    let (g16, g64) = (ds41_pipeline_graph(mk(16)), ds41_pipeline_graph(mk(64)));
    let (g16r, g32r, g64r) = (
        ds41_pipe_graph_opt(mk(16), true),
        ds41_pipe_graph_opt(mk(32), true),
        ds41_pipe_graph_opt(mk(64), true),
    );
    let sz = |r: u64| [(Rows, r), (Seqs, 1), (Context, 256)];
    let mut d = gb10_dev(NVFP4_FORM);
    d.knobs.parse("fast_ds41_dual_attend:hg64=1").unwrap();
    let p16 = lower(&g16, 0, &sz(128), &d).unwrap();
    let s16 = find_step(&p16, "fast_ds41_dual_attend");
    assert_eq!(s16.kernel.source().entry(), "tessera_ds41_da_mx8n");
    let p64 = lower(&g64, 0, &sz(128), &d).unwrap();
    let s64 = find_step(&p64, "fast_ds41_dual_attend");
    let n64 = s64.kernel.needs();
    assert_eq!((n64.dynamic_shared, n64.group_threads), (71 * 1024, 256));
    assert_eq!(s64.kernel.source().entry(), "tessera_ds41_da_mx8n64");
    let p96 = lower(&g64, 0, &sz(96), &d).unwrap();
    let m96 = find_step(&p96, "fast_ds41_dual_merge").kernel.needs();
    assert_eq!((m96.group_bytes, m96.group_threads), (512, 128));
    d.knobs
        .parse("fast_ds41_dual_attend:hg64_split_wave=48")
        .unwrap();
    let p96w = lower(&g64, 0, &sz(96), &d).unwrap();
    assert!(
        !p96w
            .steps
            .iter()
            .any(|s| s.kernel.name() == "fast_ds41_dual_merge")
    );
    let p16w = lower(&g16, 0, &sz(96), &d).unwrap();
    find_step(&p16w, "fast_ds41_dual_merge");
    let rope_n = |p: &Plan| {
        p.steps
            .iter()
            .filter(|s| s.rule == "fast_ds41_rope_tail")
            .count()
    };
    #[rustfmt::skip]
    let cases: &[(&Graph, &[&str], &str, [usize; 3])] = &[
        (&g64r, &["hg64=1", "splits=1", "fuse_rope=0"], "tessera_ds41_da_mx8n64", [2, 71 * 1024, 256]),
        (&g64r, &["hg64=1", "splits=1"], "tessera_ds41_da_mx8n64", [0, 71 * 1024, 256]),
        (&g64r, &["hg64=1", "splits=2", "fuse_rope=1"], "tessera_ds41_da_mx8n64", [0, 71 * 1024, 256]),
        (&g64r, &["hg64=2", "splits=1", "fuse_rope=0"], "tessera_ds41_da_mx8n64_w16", [2, 92 * 1024, 512]),
        (&g64r, &["splits=1"], "tessera_ds41_da_mx8n64_w16", [0, 92 * 1024, 512]),
        (&g64r, &["hg64=2", "splits=2", "fuse_rope=1"], "tessera_ds41_da_mx8n64_w16", [0, 92 * 1024, 512]),
        (&g64r, &["hg64=0", "splits=1", "fuse_rope=1"], "tessera_ds41_da_mx8n", [2, 0, 256]),
        (&g16r, &["hg64=1", "splits=1", "fuse_rope=1"], "tessera_ds41_da_mx8n", [2, 0, 256]),
        (&g16r, &["hg64=2", "splits=1", "fuse_rope=1"], "tessera_ds41_da_mx8n", [2, 0, 256]),
        (&g32r, &["hg32=1", "splits=1", "fuse_rope=0"], "tessera_ds41_da_mx8n32", [2, 48 * 1024, 256]),
        (&g32r, &["hg32=1", "splits=1", "fuse_rope=1"], "tessera_ds41_da_mx8n32", [0, 48 * 1024, 256]),
        (&g32r, &["hg32=1", "splits=2", "fuse_rope=1"], "tessera_ds41_da_mx8n32", [0, 48 * 1024, 256]),
        (&g32r, &["hg32=2", "splits=1", "fuse_rope=0"], "tessera_ds41_da_mx8n32_w16", [2, 80 * 1024, 512]),
        (&g32r, &["hg32=2", "splits=1", "fuse_rope=1"], "tessera_ds41_da_mx8n32_w16", [0, 80 * 1024, 512]),
        (&g32r, &["hg32=2", "splits=2", "fuse_rope=1"], "tessera_ds41_da_mx8n32_w16", [0, 80 * 1024, 512]),
        (&g32r, &["hg64=2", "hg32=2", "splits=1", "fuse_rope=1"], "tessera_ds41_da_mx8n32_w16", [0, 80 * 1024, 512]),
        (&g16r, &["hg32=2", "splits=1", "fuse_rope=1"], "tessera_ds41_da_mx8n", [2, 0, 256]),
        (&g16r, &["hg16=1", "splits=1", "fuse_rope=0"], "tessera_ds41_da_mx8n16", [2, 43 * 1024, 256]),
        (&g16r, &["hg16=1", "splits=1", "fuse_rope=1"], "tessera_ds41_da_mx8n16", [0, 43 * 1024, 256]),
        (&g16r, &["hg16=1", "splits=2", "fuse_rope=1"], "tessera_ds41_da_mx8n16", [0, 43 * 1024, 256]),
        (&g16r, &["hg16=2", "splits=1", "fuse_rope=0"], "tessera_ds41_da_mx8n16_w16", [2, 68 * 1024, 256]),
        (&g16r, &["hg16=2", "splits=1", "fuse_rope=1"], "tessera_ds41_da_mx8n16_w16", [0, 68 * 1024, 256]),
        (&g16r, &["hg16=2", "splits=2", "fuse_rope=1"], "tessera_ds41_da_mx8n16_w16", [0, 68 * 1024, 256]),
        (&g16r, &["hg64=2", "hg32=2", "hg16=2", "splits=1", "fuse_rope=1"], "tessera_ds41_da_mx8n16_w16", [0, 68 * 1024, 256]),
    ];
    for &(g, cfgs, entry, [want_rope, smem, thr]) in cases {
        let mut dr = gb10_dev(NVFP4_FORM);
        for k in cfgs {
            dr.knobs
                .parse(&format!("fast_ds41_dual_attend:{k}"))
                .unwrap();
        }
        let pr = lower(g, 0, &sz(128), &dr).unwrap();
        let st = find_step(&pr, "fast_ds41_dual_attend");
        let nd = st.kernel.needs();
        assert_eq!(
            (
                st.kernel.source().entry(),
                rope_n(&pr),
                nd.dynamic_shared,
                nd.group_threads
            ),
            (entry, want_rope, smem, thr)
        );
    }
    with_cuda(false, |plat, base_dev, launch| {
        if plat.mxfp8_tile().is_none() || plat.limits.dynamic_group_bytes < 92 * 1024 {
            return;
        }
        let pins = Pins::default().kept(NVFP4_FORM).activations(BF16_FORM);
        let mut rng = Noise(0xF006_4242);
        let norm = fill_bf16(vec![512], &mut rng, 0.5);
        for (h_cnt, h_key, gr) in [
            (64usize, "hg64", &g64r),
            (32, "hg32", &g32r),
            (16, "hg16", &g16r),
        ] {
            let sinks = fill_bf16(vec![h_cnt], &mut rng, 0.25);
            let ins: Vec<_> = [0u32, 96]
                .into_iter()
                .map(|b| {
                    pipe_step_rope(
                        [h_cnt, 512, 32, 128],
                        (&norm, &sinks),
                        (vec![0; 96], (b..b + 96).collect()),
                        &mut rng,
                    )
                })
                .collect();
            let eval = |sp: u32, hv: u32, fr: u32| {
                let mut dev = base_dev.clone().pinned(pins.clone());
                for k in [
                    format!("splits={sp}"),
                    format!("{h_key}={hv}"),
                    format!("fuse_rope={fr}"),
                ] {
                    dev.knobs
                        .parse(&format!("fast_ds41_dual_attend:{k}"))
                        .unwrap();
                }
                let plan = lower(gr, 0, &sz(96), &dev).unwrap();
                if sp > 1 {
                    find_step(&plan, "fast_ds41_dual_merge");
                }
                let nst = plan.steps.len();
                let mut exe = launch(plan);
                if hv > 0 {
                    (0..nst).for_each(|i| assert_eq!(exe.step_attrs(i).unwrap().local_bytes, 0));
                }
                ins.iter()
                    .map(|x| {
                        exe.run(&x.iter().map(Tensor::view).collect::<Vec<_>>())
                            .unwrap()
                            .remove(0)
                    })
                    .collect::<Vec<_>>()
            };
            for sp in [1u32, 2] {
                let want = eval(sp, 0, 0);
                for hg in [1u32, 2] {
                    let unfused = eval(sp, hg, 0);
                    for (i, (w, got)) in want.iter().zip(&unfused).enumerate() {
                        let (wf, gf) = (w.floats().unwrap(), got.floats().unwrap());
                        assert!(gf.iter().all(|v| v.is_finite()), "{h_key}={hg} NaN");
                        let bad = wf.iter().zip(gf).fold(0.0f32, |m, (&a, &b)| {
                            let d = (a - b).abs();
                            if d <= 0.008 * a.abs().max(b.abs()) + 1e-4 {
                                m
                            } else {
                                m.max(d)
                            }
                        });
                        let cos = cosine_f32(gf, wf);
                        assert!(
                            bad == 0.0 && cos >= 0.999999,
                            "{h_key}={hg} sp={sp} step={i} bad={bad} cos={cos}"
                        );
                    }
                    for (i, (w, got)) in unfused.iter().zip(eval(sp, hg, 1)).enumerate() {
                        let cos = cosine_f32(got.floats().unwrap(), w.floats().unwrap());
                        assert!(
                            cos >= 0.9999,
                            "rope {h_key}={hg} sp={sp} step={i} cos={cos}"
                        );
                    }
                }
            }
        }
    });
}

#[test]
#[rustfmt::skip]
fn da_stacked_xmx8_parity() {
    let sz = |r: u64| [(Rows, r), (Seqs, 1), (Context, 256)];
    let (da, sm) = ("fast_ds41_dual_attend", "cuda_stacked_mx8");
    let set_k = |d: &mut Device, p, kvs: &[&str]| {
        kvs.iter().for_each(|kv| d.knobs.parse(&format!("{p}:{kv}")).unwrap());
    };
    let (g_plain, g2) = (da_stacked_wo_graph(false, Some(128), false, 128), da_stacked_wo_graph(true, None, false, 128));
    let (g3, g_leak) = (da_stacked_wo_graph(true, Some(128), false, 128), da_stacked_wo_graph(true, Some(128), true, 128));
    let g256 = da_stacked_wo_graph(true, Some(128), false, 256);
    let has = |p: &Plan, e: &str| p.steps.iter().any(|s| s.kernel.source().entry() == e);
    let lo = |g: &Graph, r, d: &Device| lower(g, 0, &sz(r), d).unwrap();
    let mk_p = |f| Pins::all(named(f).unwrap()).kept(NVFP4_FORM).activations(BF16_FORM).outputs(BF16_FORM);
    for (fname, pref) in [("mxfp8p", "ds41_stacked_mx8p_"), ("mxfp8", "ds41_stacked_mx8_")] {
        let pins = mk_p(fname);
        for (hg, da_e, sp_e) in [
            (1u32, "tessera_ds41_da_mx8n64_mx8", "tessera_ds41_da_mx8n64"),
            (2, "tessera_ds41_da_mx8n64_w16_mx8", "tessera_ds41_da_mx8n64_w16"),
        ] {
            for arch in ["sm_121", "sm_120"] {
                let mut d = Device::default().on(Platform::preset("cuda", arch).unwrap()).pinned(pins.clone()).with_compute(Compute::Bf16);
                set_k(&mut d, da, &["splits=1", &format!("hg64={hg}"), "fuse_rope=1"]);
                let (p2, p3, pp) = (lo(&g2, 195, &d), lo(&g3, 195, &d), lo(&g_plain, 195, &d));
                assert!(has(&p2, da_e) && has(&p2, &format!("{pref}tc128_xmx8")) && has(&p3, da_e) && has(&p3, &format!("{pref}tc128_xmx8_prep")));
                assert!(p3.steps.iter().all(|s| s.kernel.name() != "cuda_mm_mxfp8_prep") && has(&pp, da_e) && has(&pp, &format!("{pref}tc128_xmx8_prep")));
                let e256 = if fname == "mxfp8p" { "ds41_stacked_mx8p_tc256_xmx8_prep" } else { "ds41_stacked_mx8_tc128_xmx8_prep" };
                let mut d130 = d.clone(); set_k(&mut d130, "cuda_mm_mxfp8_prefill", &["inline_max_n=0"]);
                assert!(has(&lo(&g256, 195, &d), e256) && has(&lo(&g256, 130, &d130), e256));
                if fname == "mxfp8p" { assert!(has(&lo(&g2, 256, &d), "cuda_mxfp8p_ws128_stk") && has(&lo(&g256, 256, &d130), "cuda_mxfp8p_ws128_stk_prep")); }
                let mut ds2 = d.clone(); set_k(&mut ds2, da, &["splits=2"]);
                let (s2, s3) = (lo(&g2, 195, &ds2), lo(&g3, 195, &ds2));
                assert!(has(&s2, sp_e) && has(&s2, "tessera_ds41_da_merge_mx8") && has(&s2, &format!("{pref}tc128_xmx8")));
                assert!(has(&s3, sp_e) && has(&s3, "tessera_ds41_da_merge_mx8") && has(&s3, &format!("{pref}tc128_xmx8_prep")));
                assert!(s3.steps.iter().all(|s| s.rule != "fast_ds41_rope_tail" && s.kernel.name() != "cuda_mm_mxfp8_prep"));
                if fname == "mxfp8p" {
                    let mut d2w = d130.clone(); set_k(&mut d2w, da, &["splits=2"]);
                    let sw = lo(&g256, 256, &d2w);
                    assert!(has(&sw, sp_e) && has(&sw, "tessera_ds41_da_merge_mx8") && has(&sw, "cuda_mxfp8p_ws128_stk_prep"));
                }
                if arch == "sm_120" && fname == "mxfp8p" {
                    let (p16, p96) = (lo(&g2, 16, &d), lo(&g3, 96, &d));
                    assert!(has(&p16, da_e) && (has(&p16, "ds41_stacked_mx8p_tc16_xmx8") || has(&p16, "ds41_stacked_mx8p_sk16_xmx8")));
                    assert!(has(&p96, "ds41_stacked_mx8p_tc64") && !has(&p96, "ds41_stacked_mx8p_tc64p_xmx8_prep"));
                    let d32 = d.clone().favoring("cuda_stacked_mx8_prep");
                    let (p32, p48) = (lo(&g3, 32, &d32), lo(&g3, 48, &d32));
                    assert!(has(&p32, da_e) && has(&p32, "ds41_stacked_mx8p_tc32p_xmx8_prep") && p32.steps.iter().all(|s| s.kernel.name() != "cuda_mm_mxfp8_prep"));
                    assert!(has(&p48, da_e) && has(&p48, "ds41_stacked_mx8p_tc64p_xmx8_prep") && p48.steps.iter().all(|s| s.kernel.name() != "cuda_mm_mxfp8_prep"));
                    let p32_bf = lo(&g3, 32, &{ let mut x = d32.clone(); set_k(&mut x, sm, &["x_mx8=0"]); x });
                    assert!(has(&p32_bf, "ds41_stacked_mx8p_tc32p_prep"));
                }
                if arch == "sm_121" {
                    let (mut no_x, mut no_p, mut no_r) = (d.clone(), d.clone(), d.clone());
                    set_k(&mut no_x, sm, &["x_mx8=0"]); set_k(&mut no_p, sm, &["prep=0"]); set_k(&mut no_r, da, &["fuse_rope=0"]);
                    let (px, np) = (lo(&g3, 195, &no_x), lo(&g3, 195, &no_p));
                    assert!(!has(&px, da_e) && has(&px, &format!("{pref}tc128_prep")) && has(&np, da_e) && has(&np, &format!("{pref}tc128_xmx8")));
                    assert!(!has(&lo(&g3, 195, &no_r), da_e) && !has(&lo(&g_leak, 195, &d), da_e) && !has(&lo(&g3, 64, &d), da_e));
                }
            }
        }
    }
    with_cuda(false, |plat, base_dev, launch| {
        if plat.mxfp8_tile().is_none() || plat.limits.dynamic_group_bytes < 92 * 1024 { return; }
        let mut rng = Noise(0xF750_1214);
        let (norm, sinks) = (fill_bf16(vec![512], &mut rng, 0.5), fill_bf16(vec![64], &mut rng, 0.25));
        let mk_in = |r: usize, rng: &mut Noise| pipe_step_rope([64, 512, 32, 128], (&norm, &sinks), (vec![0; r], (0..r as u32).collect()), rng);
        let (ins195, ins130, ins256) = (mk_in(195, &mut rng), mk_in(130, &mut rng), mk_in(256, &mut rng));
        let (ins16, ins32, ins48) = (mk_in(16, &mut rng), mk_in(32, &mut rng), mk_in(48, &mut rng));
        let (vs195, vs130, vs256): (Vec<_>, Vec<_>, Vec<_>) = (ins195.iter().map(Tensor::view).collect(), ins130.iter().map(Tensor::view).collect(), ins256.iter().map(Tensor::view).collect());
        let (vs16, vs32, vs48): (Vec<_>, Vec<_>, Vec<_>) = (ins16.iter().map(Tensor::view).collect(), ins32.iter().map(Tensor::view).collect(), ins48.iter().map(Tensor::view).collect());
        for fname in ["mxfp8p", "mxfp8"] {
            let (wf, pins) = (named(fname).unwrap(), mk_p(fname));
            let ((_, wa), (_, wb)) = (pack_wt(wf, vec![1024, 4096], &mut rng), pack_wt(wf, vec![128, 1024], &mut rng));
            let ((_, wa2), (_, wb2)) = (pack_wt(wf, vec![2048, 4096], &mut rng), pack_wt(wf, vec![128, 2048], &mut rng));
            let cases: Vec<_> = vec![(&g2, false, &wa, &wb, false, 195u64, &vs195), (&g3, true, &wa, &wb, false, 195, &vs195), (&g256, true, &wa2, &wb2, true, 130, &vs130)]
                .into_iter().chain((fname == "mxfp8p").then_some([(&g2, false, &wa, &wb, false, 16, &vs16), (&g3, true, &wa, &wb, false, 32, &vs32), (&g3, true, &wa, &wb, false, 48, &vs48), (&g2, false, &wa, &wb, false, 256, &vs256), (&g256, true, &wa2, &wb2, true, 256, &vs256)]).into_iter().flatten()).collect();
            for (gr, has_wb, w_a, w_b, n256, r, vs) in cases {
                let eval = |sp: u32, hg: u32, xm: u32, pr: u32| {
                    let mut dev = base_dev.clone().pinned(pins.clone()).with_compute(Compute::Bf16);
                    set_k(&mut dev, da, &[&format!("splits={sp}"), &format!("hg64={hg}"), "fuse_rope=1"]);
                    set_k(&mut dev, sm, &[&format!("x_mx8={xm}"), &format!("prep={pr}"), &format!("tc16_x_mx8={xm}"), &format!("prep_min_rows={}", if pr == 1 && r <= 48 { 32 } else { 128 })]);
                    if (r == 32 || r == 48) && pr == 1 { dev = dev.favoring("cuda_stacked_mx8_prep"); }
                    if n256 { set_k(&mut dev, "cuda_mm_mxfp8_prefill", &["inline_max_n=0"]); }
                    let plan = lo(gr, r, &dev);
                    if xm == 1 && sp > 1 { assert!(has(&plan, "tessera_ds41_da_merge_mx8")); }
                    if xm == 1 && r >= 256 && fname == "mxfp8p" {
                        assert!(has(&plan, if has_wb && pr == 1 { "cuda_mxfp8p_ws128_stk_prep" } else { "cuda_mxfp8p_ws128_stk" }));
                    } else if xm == 1 && pr == 1 && has_wb {
                        let e = if r <= 32 { "ds41_stacked_mx8p_tc32p_xmx8_prep" }
                            else if r < 128 { "ds41_stacked_mx8p_tc64p_xmx8_prep" }
                            else if fname == "mxfp8p" && n256 { "ds41_stacked_mx8p_tc256_xmx8_prep" }
                            else if fname == "mxfp8p" { "ds41_stacked_mx8p_tc128_xmx8_prep" }
                            else { "ds41_stacked_mx8_tc128_xmx8_prep" };
                        assert!(has(&plan, e) && plan.steps.iter().all(|s| s.kernel.name() != "cuda_mm_mxfp8_prep"));
                    }
                    let (nst, mut exe) = (plan.steps.len(), launch(plan));
                    (0..nst).for_each(|i| assert_eq!(exe.step_attrs(i).unwrap().local_bytes, 0, "spill {i}"));
                    exe.load_weight(0, w_a).unwrap();
                    if has_wb { exe.load_weight(1, w_b).unwrap(); }
                    exe.run(vs).unwrap().remove(0)
                };
                for sp in [1u32, 2] {
                    for hg in [1u32, 2] {
                        let (want, got) = (eval(sp, hg, 0, 0), eval(sp, hg, 1, u32::from(has_wb)));
                        let cos = cosine_f32(got.floats().unwrap(), want.floats().unwrap());
                        assert!(cos > 0.997, "da_stacked_xmx8 {fname} sp={sp} hg={hg} wb={has_wb} n256={n256} cos={cos}");
                    }
                }
            }
        }
        // Verify hg32 and hg16 out_mx8 fusion and ws128_stk_prep.
        let (wf, pins) = (named("mxfp8p").unwrap(), mk_p("mxfp8p"));
        for (h_cnt, h_key, e1, e2) in [
            (32usize, "hg32", "tessera_ds41_da_mx8n32_mx8", "tessera_ds41_da_mx8n32_w16_mx8"),
            (16usize, "hg16", "tessera_ds41_da_mx8n16_mx8", "tessera_ds41_da_mx8n16_w16_mx8"),
        ] {
            let (gh_3, gh_256) = (da_stacked_wo_h(h_cnt as u64, true, Some(128), false, 128), da_stacked_wo_h(h_cnt as u64, true, Some(128), false, 256));
            let sh = fill_bf16(vec![h_cnt], &mut rng, 0.25);
            let insh = pipe_step_rope([h_cnt, 512, 32, 128], (&norm, &sh), (vec![0; 195], (0..195).collect()), &mut rng);
            let mut insh_256 = pipe_step_rope([h_cnt, 512, 32, 128], (&norm, &sh), (vec![0; 256], (0..256).collect()), &mut rng);
            for (idx, shp) in [(0usize, vec![256, h_cnt, 512]), (1, vec![256, 512])] {
                let mut v = insh_256[idx].floats().unwrap().to_vec();
                let row0 = if idx == 0 { h_cnt * 512 } else { 512 };
                for i in (0..row0).step_by(64) { v[i] *= 16.0; v[i + 63] *= 16.0; }
                insh_256[idx] = x_pair_of(shp, v, true).0;
            }
            let (vsh, vsh_256): (Vec<_>, Vec<_>) = (insh.iter().map(Tensor::view).collect(), insh_256.iter().map(Tensor::view).collect());
            let (n_a, n_a2) = ((h_cnt / 8) * 128, (h_cnt / 8) * 256);
            let ((_, wah), (_, wbh)) = (pack_wt(wf, vec![n_a, 4096], &mut rng), pack_wt(wf, vec![128, n_a], &mut rng));
            let ((_, wah2), (_, wbh2)) = (pack_wt(wf, vec![n_a2, 4096], &mut rng), pack_wt(wf, vec![128, n_a2], &mut rng));
            for (gr, r, vs, wa, wb, n256, stk_e) in [
                (&gh_3, 195u64, &vsh, &wah, &wbh, false, "ds41_stacked_mx8p_tc128_xmx8_prep"),
                (&gh_256, 256, &vsh_256, &wah2, &wbh2, true, "cuda_mxfp8p_ws128_stk_prep"),
            ] {
                let run_h = |mx: u32, hg: u32, fr: u32, xm: u32, pr: u32, da_e: Option<&str>| {
                    let mut dev = base_dev.clone().pinned(pins.clone()).with_compute(Compute::Bf16);
                    set_k(&mut dev, da, &["splits=1", &format!("mx8={mx}"), &format!("{h_key}={hg}"), &format!("fuse_rope={fr}")]);
                    set_k(&mut dev, sm, &[&format!("x_mx8={xm}"), &format!("prep={pr}")]);
                    if n256 { set_k(&mut dev, "cuda_mm_mxfp8_prefill", &["inline_max_n=0"]); }
                    let plan = lo(gr, r, &dev);
                    if let Some(e) = da_e { assert!(has(&plan, e) && has(&plan, stk_e)); }
                    let (nst, mut exe) = (plan.steps.len(), launch(plan));
                    (0..nst).for_each(|i| assert_eq!(exe.step_attrs(i).unwrap().local_bytes, 0, "{h_key} spill {i}"));
                    exe.load_weight(0, wa).unwrap();
                    exe.load_weight(1, wb).unwrap();
                    exe.run(vs).unwrap().remove(0)
                };
                let base = run_h(1, 0, 0, 0, 0, None);
                let exact = n256.then(|| run_h(0, 0, 0, 0, 0, None));
                for (hg, da_e) in [(1u32, e1), (2, e2)] {
                    let (w, g) = (run_h(1, hg, 1, 0, 0, None), run_h(1, hg, 1, 1, 1, Some(da_e)));
                    let (cw, cb) = (cosine_f32(g.floats().unwrap(), w.floats().unwrap()), cosine_f32(g.floats().unwrap(), base.floats().unwrap()));
                    assert!(cw > 0.997 && cb > 0.997, "da_stacked_xmx8 {h_key}={hg} r={r} cw={cw} cb={cb}");
                    if let Some(ref ex) = exact {
                        let ce = cosine_f32(g.floats().unwrap(), ex.floats().unwrap());
                        assert!(ce > 0.995, "da_stacked_xmx8 {h_key}={hg} r={r} vs_bf16={ce}");
                    }
                }
            }
        }
    });
}

#[test]
fn da_merge_parity() {
    let g16 = ds41_pipeline_graph(PipeCfg(1, 256, 16, 512, 32, 128, 32, 2, 64, 8));
    let sz = [(Rows, 4), (Seqs, 1), (Context, 256)];
    let mk_dev = |base: &Device, act, sp: u32| {
        let p = Pins::default()
            .kept(BF16_FORM)
            .activations(act)
            .outputs(act);
        let mut dev = base.clone().pinned(p);
        for k in ["tc_min_rows=256", &format!("splits={sp}")] {
            dev.knobs
                .parse(&format!("fast_ds41_dual_attend:{k}"))
                .unwrap();
        }
        dev
    };
    let check_plan = |plan: &Plan, act_name: &str, sp: u32| {
        let da = find_step(plan, "fast_ds41_dual_attend");
        assert_eq!(da.kernel.source().entry(), "tessera_ds41_da_dec512");
        if sp > 1 {
            let m = find_step(plan, "fast_ds41_dual_merge");
            let mn = m.kernel.needs();
            assert_eq!(
                (mn.group_bytes, mn.group_threads, m.write.form.name()),
                (512, 128, act_name)
            );
        }
    };
    for arch in ["sm_120", "sm_121"] {
        let base = Device::default().on(Platform::preset("cuda", arch).unwrap());
        for act in [BF16_FORM, F32_FORM] {
            for sp in [1u32, 2, 48, 64] {
                let plan = lower(&g16, 0, &sz, &mk_dev(&base, act, sp)).unwrap();
                check_plan(&plan, act.name(), sp);
            }
        }
    }
    with_cuda(false, |_, base_dev, launch| {
        let mut rng = Noise(0xDA73_4242);
        let (norm, sinks) = (
            fill_bf16(vec![512], &mut rng, 0.5),
            fill_bf16(vec![16], &mut rng, 0.25),
        );
        // 160 positions populate 96 live keys across 64 splits.
        let ins: Vec<_> = (0..40u32)
            .map(|k| {
                let b = k * 4;
                pipe_step(
                    [16, 512, 32, 128],
                    (&norm, &sinks),
                    (vec![0; 4], (b..b + 4).collect()),
                    &mut rng,
                )
            })
            .collect();
        let run_sp = |act, sp: u32| {
            let plan = lower(&g16, 0, &sz, &mk_dev(&base_dev, act, sp)).unwrap();
            check_plan(&plan, act.name(), sp);
            let mut exe = launch(plan);
            ins.iter()
                .map(|x| {
                    exe.run(&x.iter().map(Tensor::view).collect::<Vec<_>>())
                        .unwrap()
                        .remove(0)
                })
                .collect::<Vec<_>>()
        };
        for (act, tol) in [(BF16_FORM, 2e-2f32), (F32_FORM, 1e-4f32)] {
            let base = run_sp(act, 1);
            for sp in [2u32, 48, 64] {
                for (i, (w, g)) in base.iter().zip(run_sp(act, sp)).enumerate() {
                    let (err, cos) = diff_cos(g.floats().unwrap(), w.floats().unwrap());
                    assert!(
                        err <= tol && cos >= 0.99999,
                        "merge {} sp={sp} step={i} err={err} cos={cos}",
                        act.name()
                    );
                }
            }
        }
    });
}

#[test]
fn ds41_index_nvf4_parity() {
    let mk_g = |cap, topk, ctopk| {
        ds41_pipeline_graph(PipeCfg(2, cap, 16, 512, 32, 128, 16, 2, topk, ctopk))
    };
    let set_idx = |d: &mut Device, kvs: &[(&str, u32)]| {
        for &(k, v) in kvs {
            d.knobs.parse(&format!("fast_ds41_index:{k}={v}")).unwrap();
        }
    };
    let (g_lo, sz_lo) = (mk_g(384, 32, 8), [(Rows, 96), (Seqs, 2), (Context, 384)]);
    for (r11, tc, want) in [(2, 64, (12, 3)), (3, 64, (12, 3)), (3, 192, (12, 1))] {
        let mut d = gb10_dev(NVFP4_FORM);
        set_idx(&mut d, &[("mx8", 2), ("radix11", r11), ("tile_cols", tc)]);
        let p = lower(&g_lo, 0, &sz_lo, &d).unwrap();
        let st = find_step(&p, "fast_ds41_index");
        assert_eq!(st.kernel.source().entry(), "tessera_dsi_batch_nvf4");
        assert_eq!(
            st.kernel.launches(st)[0].shape,
            tessera_lower::Shape::grid(want, 256)
        );
    }
    // Large klen (2304), >1024-tie refine, ctopk=0/32, mixed slots.
    let sz = [(Rows, 256), (Seqs, 2), (Context, 4608)];
    let g_c = mk_g(4608, 64, 32);
    with_cuda(false, |plat, base_dev, launch| {
        if plat.mxfp8_tile().is_none() || plat.limits.dynamic_group_bytes < 29_248 {
            return;
        }
        let pins = Pins::default().kept(NVFP4_FORM).activations(BF16_FORM);
        let mut rng = Noise(0x41F4_3100);
        let z = [
            fill_bf16(vec![256, 16, 512], &mut rng, 0.2),
            fill_bf16(vec![256, 512], &mut rng, 0.2),
            fill_bf16(vec![512], &mut rng, 0.5),
            fill_bf16(vec![256, 32, 128], &mut rng, 0.3),
            fill_bf16(vec![256, 32], &mut rng, 0.4),
            fill_bf16(vec![16], &mut rng, 0.25),
        ];
        let mk_k = |rng: &mut Noise| {
            let mut v: Vec<f32> = (0..256 * 128).map(|_| rng.draw() * 0.3).collect();
            (0..256).for_each(|r| v[r * 128] = 1.0);
            x_pair_of(vec![256, 128], v, true).0
        };
        #[rustfmt::skip]
        let step_in = |iq, iw, ik, sl, pos| vec![z[0].clone(), z[1].clone(), z[1].clone(), z[2].clone(), iq, iw, ik, z[5].clone(), Tensor::u32(vec![256], sl), Tensor::u32(vec![256], pos)];
        let mut fills: Vec<Vec<Tensor>> = (0..18u32)
            .map(|c| (0u32, c * 256))
            .chain([(1, 0)])
            .map(|(sl, st)| {
                let (s, p) = (vec![sl; 256], (st..st + 256).collect());
                step_in(z[3].clone(), z[4].clone(), mk_k(&mut rng), s, p)
            })
            .collect();
        let mut q_raw: Vec<f32> = (0..256 * 4096).map(|_| rng.draw() * 0.3).collect();
        let mut w_raw: Vec<f32> = (0..256 * 32).map(|_| rng.draw() * 0.4).collect();
        // Row 6 forces all-zero ties and row 7 tight-bin ties.
        q_raw[6 * 4096..7 * 4096].fill(0.0);
        w_raw[6 * 32..7 * 32].fill(0.0);
        for h in 0..32 {
            q_raw[7 * 4096 + h * 128] = 1.1;
            (1..128).for_each(|d| q_raw[7 * 4096 + h * 128 + d] = rng.draw() * 0.08);
            w_raw[7 * 32 + h] = 1.0 / 32.0;
        }
        let (mut qs, mut qp) = (vec![1u32; 256], vec![0u32; 256]);
        for i in 0..16u32 {
            qs[i as usize] = if i < 8 { 0 } else { i & 1 };
            qp[i as usize] = if qs[i as usize] == 0 { 4600 } else { 240 } + (i & 7);
        }
        let qq = x_pair_of(vec![256, 32, 128], q_raw, true).0;
        let qw = x_pair_of(vec![256, 32], w_raw, true).0;
        fills.push(step_in(qq, qw, mk_k(&mut rng), qs, qp));
        for (ctopk, w) in [(32u32, 96usize), (0, 64)] {
            let g2 = if ctopk == 32 {
                g_c.clone()
            } else {
                mk_g(4608, 64, 0)
            };
            let eval = |kvs: &[(&str, u32)]| {
                let mut dev = base_dev.clone().pinned(pins.clone());
                set_idx(&mut dev, &[("scratch_mb", 4)]);
                set_idx(&mut dev, kvs);
                let mut exe = launch(lower(&g2, 0, &sz, &dev).unwrap());
                let (mut f0, mut last) = (Vec::new(), Vec::new());
                for (i, f) in fills.iter().enumerate() {
                    let vs: Vec<_> = f.iter().map(Tensor::view).collect();
                    last = exe.run(&vs).unwrap();
                    if i == 0 {
                        f0 = last[1].indices().unwrap()[..128 * w].to_vec();
                    }
                }
                (f0, last)
            };
            let (f1, r1) = eval(&[("mx8", 1), ("radix11", 0)]);
            let (f2, r2) = eval(&[("mx8", 2), ("radix11", 0)]);
            let i1 = &r1[1].indices().unwrap()[..16 * w];
            let i2 = &r2[1].indices().unwrap()[..16 * w];
            assert_eq!(f2, f1, "c={ctopk} klen<=topk");
            for r11 in [1u32, 2] {
                let g = &eval(&[("mx8", 1), ("radix11", r11)]).1[1];
                assert_eq!(&g.indices().unwrap()[..16 * w], i1, "c={ctopk} m1 r={r11}");
            }
            for (r11, tc) in [(1u32, 0u32), (2, 0), (2, 64), (3, 0), (3, 64)] {
                let mut kvs = vec![("mx8", 2), ("radix11", r11)];
                if tc > 0 {
                    kvs.push(("tile_cols", tc));
                }
                let (fg, go) = eval(&kvs);
                assert_eq!(fg, f1, "c={ctopk} r={r11} tc={tc} klen<=topk");
                let gi = &go[1].indices().unwrap()[..16 * w];
                assert_eq!(gi, i2, "c={ctopk} m2 r={r11} tc={tc}");
            }
            if ctopk == 32 {
                let (a, b) = (r2[0].floats().unwrap(), r1[0].floats().unwrap());
                let cos = cosine_f32(&a[..49_152], &b[..49_152]);
                let ov = idx_ov(&r1[1], &r2[1], 0, 64);
                let cov = idx_ov(&r1[1], &r2[1], 64, 32);
                assert!(cos >= 0.96 && ov >= 0.80 && cov >= 0.80, "{cos} {ov} {cov}");
            }
        }
    });
}
