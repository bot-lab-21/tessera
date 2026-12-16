use super::attend_test::*;
use super::*;
use tessera_graph::DimName::{Context, HeadDim, Heads, KvHeads, Rows, Seqs};
use tessera_graph::{Attend, Dim, Graph, Mask, Op, Role, Select, TensorType, View};
use tessera_lower::form::{BF16_FORM, FP8_FORM, INT4_FORM};
use tessera_lower::{Device, Pins, Tree};

fn indexer_topk_graph(rows_max: u64, ctx: u64, k: u64) -> Graph {
    let mut g = indexer_graph();
    g.dims[1] = Dim::bounded(Rows, rows_max);
    g.dims[2] = Dim::bounded(Context, ctx);
    let causal = g.entries[0].outputs[0].node;
    let out_ty = TensorType::new(vec![Rows.into(), k.into()], DType::U32);
    let topk = push(
        &mut g,
        Op::Select(Select::TopK { k: k.into() }),
        vec![causal],
        out_ty,
    );
    g.entries[0].outputs[0].node = topk;
    g
}

#[test]
fn indexer_dynamic_swap_streaming() {
    let g_idx = indexer_graph();
    let mut g_big = indexer_graph();
    g_big.dims[1] = Dim::bounded(Rows, 64);
    let dev = kept_dev(FP8_FORM);
    // Direct output keeps tail, row_blocks >= 4 swaps grid.
    let t_big = ring_tree(&g_big, &dev, 64);
    let d_big = draft_out(&t_big, check_indexer);
    let txt_big = draft_cuda_text(&d_big[0]);
    assert!(txt_big.contains("#define IDX_SWAP_GRID 1"));
    assert!(!txt_big.contains("#define IDX_SKIP_TAIL 1"));
    let t_sm = ring_tree(&g_idx, &dev, 4);
    let d_sm = draft_out(&t_sm, check_indexer);
    assert!(!draft_cuda_text(&d_sm[0]).contains("#define IDX_SWAP_GRID 1"));

    // Runtime Context enables IDX_SKIP_TAIL and streaming topk.
    let g_tk = indexer_topk_graph(64, 4096, 2048);
    let mut sm121 = kept_dev(FP8_FORM);
    sm121.platform.arch = "sm_121".into();
    let rt_tree = |r: u64| {
        let mut t = Tree::upto(
            &g_tk,
            0,
            tessera_lower::Wants::ALL,
            &[(Rows, r), (Seqs, 2), (Context, 4096)],
            &[Context],
            &sm121.pins,
            sm121.kept,
            &sm121.division(),
            0,
        )
        .unwrap();
        t.knobs = sm121.knobs.clone();
        t.chip.clone_from(&sm121.platform.arch);
        t
    };
    let t_tk4 = rt_tree(4);
    let causal_t = t_tk4.node(t_tk4.outputs[0].0).args[0];
    let d_idx4 = check_indexer(&t_tk4, causal_t).unwrap().unwrap();
    assert!(draft_cuda_text(&d_idx4[0]).contains("#define IDX_SKIP_TAIL 1"));
    assert!(super::indexer_topk::check_indexer_topk(&t_tk4, t_tk4.outputs[0].0).is_none());

    let t_tk32 = rt_tree(32);
    let d_st = super::indexer_topk::check_indexer_topk(&t_tk32, t_tk32.outputs[0].0)
        .unwrap()
        .unwrap();
    assert_eq!(d_st.len(), 1);
    assert_eq!(d_st[0].kernel.source().entry(), "tessera_indexer_topk_mx8");
    assert!(d_st[0].kernel.needs().mxfp8_tile);
    assert_eq!(d_st[0].scratch, 32 * 4 * 2048);

    // fast_indexer:fp8_q=0 disables MXFP8 Q requant in streaming topk.
    let mut t_no_fp8 = rt_tree(32);
    t_no_fp8.knobs.parse("fast_indexer:fp8_q=0").unwrap();
    assert!(super::indexer_topk::check_indexer_topk(&t_no_fp8, t_no_fp8.outputs[0].0).is_none());
    let c32 = t_no_fp8.node(t_no_fp8.outputs[0].0).args[0];
    let d_bf = check_indexer(&t_no_fp8, c32).unwrap().unwrap();
    assert_eq!(d_bf[0].kernel.source().entry(), "tessera_indexer_qt_fp8");
}

#[test]
fn indexer_topk_stream_parity() {
    // Verify reverse-order harmonic merge-path topk against brute-force reference.
    fn float_key(v: f32) -> u32 {
        let b = v.to_bits();
        let mag = b & 0x7fff_ffff;
        let valid = mag <= 0x7f80_0000 && b != 0xff80_0000;
        let ord = if mag == 0 {
            0x8000_0000
        } else if (b & 0x8000_0000) != 0 {
            !b
        } else {
            b ^ 0x8000_0000
        };
        if valid { ord } else { 0 }
    }
    fn pack(ord: u32, idx: u32) -> u64 {
        ((ord as u64) << 32) | ((!idx) as u64)
    }
    fn flush(stg: &mut Vec<u64>, top: &mut Vec<u64>, k: usize) -> u64 {
        if stg.is_empty() {
            return if top.len() == k { top[k - 1] } else { 0 };
        }
        stg.sort_unstable_by(|a, b| b.cmp(a));
        let (na, nb) = (top.len(), stg.len());
        let nt = (na + nb).min(k);
        let mut out = vec![0u64; nt];
        if na == 0 {
            out.copy_from_slice(&stg[..nt]);
        } else {
            // Exact 32-lane merge-path partition mirroring idxtk_flush_stage.
            for lane in 0..32usize {
                let (d0, d1) = ((nt * lane) >> 5, (nt * (lane + 1)) >> 5);
                let (mut lo, mut hi) = (d0.saturating_sub(na), d0.min(nb));
                while lo < hi {
                    let mid = (lo + hi) >> 1;
                    if stg[mid] > top[d0 - mid - 1] {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                let (mut ib, mut ia) = (lo, d0 - lo);
                for slot in &mut out[d0..d1] {
                    let va = if ia < na { top[ia] } else { 0 };
                    let vb = if ib < nb { stg[ib] } else { 0 };
                    if va >= vb {
                        *slot = va;
                        ia += 1;
                    } else {
                        *slot = vb;
                        ib += 1;
                    }
                }
            }
        }
        *top = out;
        stg.clear();
        if top.len() == k { top[k - 1] } else { 0 }
    }
    fn run_stream(scores: &[f32], my_to: usize, k: usize, whole: u32) -> Vec<u32> {
        let (mut stg, mut top, mut thresh) = (Vec::with_capacity(256), Vec::with_capacity(k), 0u64);
        let n_chunks = my_to.div_ceil(64);
        for step in 0..n_chunks {
            let j0 = (n_chunks - 1 - step) * 64;
            for sub in [32usize, 0usize] {
                let jb = j0 + sub;
                if jb >= my_to {
                    continue;
                }
                for (off, &sc) in scores[jb..(jb + 32).min(my_to)].iter().enumerate() {
                    let ord = float_key(sc);
                    if ord != 0 {
                        let pk = pack(ord, (jb + off) as u32);
                        if pk > thresh {
                            stg.push(pk);
                        }
                    }
                }
                if stg.len() >= 224 {
                    thresh = flush(&mut stg, &mut top, k);
                }
            }
        }
        flush(&mut stg, &mut top, k);
        (0..k)
            .map(|i| {
                if i < top.len() {
                    !(top[i] as u32)
                } else {
                    whole
                }
            })
            .collect()
    }
    fn run_ref(scores: &[f32], my_to: usize, k: usize, whole: u32) -> Vec<u32> {
        let mut all: Vec<u64> = (0..my_to)
            .filter_map(|i| {
                let ord = float_key(scores[i]);
                (ord != 0).then(|| pack(ord, i as u32))
            })
            .collect();
        all.sort_unstable_by(|a, b| b.cmp(a));
        (0..k)
            .map(|i| {
                if i < all.len() {
                    !(all[i] as u32)
                } else {
                    whole
                }
            })
            .collect()
    }

    let mut rng = tessera_testkit::Noise(2026);
    let (n, k, whole) = (8192usize, 2048usize, 16_384u32);
    let cases: Vec<(&str, Vec<f32>, usize)> = vec![
        ("random_full", (0..n).map(|_| rng.draw()).collect(), n),
        ("mono_inc", (0..n).map(|i| i as f32 * 0.01).collect(), n),
        (
            "mono_dec",
            (0..n).map(|i| (n - i) as f32 * 0.01).collect(),
            n,
        ),
        ("heavy_ties", (0..n).map(|i| (i % 7) as f32).collect(), n),
        ("all_equal", vec![1.5f32; n], n),
        ("short_row", (0..n).map(|_| rng.draw()).collect(), 513),
        ("empty_row", vec![0.0; n], 0),
        (
            "nans_and_infs",
            (0..n)
                .map(|i| match i % 11 {
                    0 => f32::NEG_INFINITY,
                    1 => f32::NAN,
                    2 => -0.0,
                    3 => 0.0,
                    _ => rng.draw(),
                })
                .collect(),
            4097,
        ),
    ];
    for (name, scores, my_to) in cases {
        assert_eq!(
            run_stream(&scores, my_to, k, whole),
            run_ref(&scores, my_to, k, whole),
            "streaming topk mismatch on {name}"
        );
    }
    // Pairwise (a+b)+(c+d) matches indexer.cu idx_relu_accum on near-ties.
    let pair = |a: f32, b: f32, c: f32, d: f32| (a + b) + (c + d);
    let left = |a: f32, b: f32, c: f32, d: f32| ((a + b) + c) + d;
    let (a, b, c, d) = (1.0f32, 2e-7, 2e-7, 2e-7);
    let fused_s = [pair(a, b, c, d), pair(a, 0.0, 2e-7, 2e-7)];
    let wrong_s = [left(a, b, c, d), left(a, 0.0, 2e-7, 2e-7)];
    assert_ne!(fused_s[0], wrong_s[0]);
    assert_eq!(
        run_stream(&fused_s, 2, 1, whole),
        run_ref(&fused_s, 2, 1, whole)
    );
}

#[test]
fn mla_int4_split_slice() {
    // TP=4 Kimi 24h int4 picks 512-thread lossless kernel.
    let mut g24 = ring_graph(24, 1, MLA_WIDTH as u64, true);
    slice_latent(&mut g24);
    let d24 = draft_out(&ring_tree(&g24, &kept_dev(INT4_FORM), 1), check_mla);
    assert_eq!(
        d24[0].kernel.source().entry(),
        "tessera_mla_attend_32_512_int4"
    );
    assert_eq!(d24[0].kernel.needs().group_threads, 512);
    assert_eq!(d24[0].kernel.needs().group_bytes, 48_144);
    assert!(!d24[0].kernel.needs().mxfp8_tile);

    // Unwrap aligned q_pe slice and retain unaligned start or width.
    let check_slice = |pw: u64, start: u64, expect_peel: bool| {
        let mut g = base_graph(4, 24, 1, MLA_WIDTH as u64);
        let q_nope_ty =
            TensorType::new(vec![Rows.into(), Heads.into(), 512u64.into()], DType::Bf16);
        let q_full_ty = TensorType::new(vec![Rows.into(), Heads.into(), pw.into()], DType::Bf16);
        let q_rope_ty = TensorType::new(vec![Rows.into(), Heads.into(), 64u64.into()], DType::Bf16);
        let q_cat_ty =
            TensorType::new(vec![Rows.into(), Heads.into(), HeadDim.into()], DType::Bf16);
        let kv_ty = TensorType::new(
            vec![Rows.into(), KvHeads.into(), HeadDim.into()],
            DType::Bf16,
        );
        let kept_ty = TensorType::new(
            vec![Seqs.into(), Context.into(), KvHeads.into(), HeadDim.into()],
            DType::Bf16,
        );
        let ids = TensorType::new([Rows], DType::U32);
        let ins = add_inputs(
            &mut g,
            &[
                (Role::Tokens, q_nope_ty),
                (Role::Tokens, q_full_ty),
                (Role::Tokens, kv_ty),
                (Role::Slots, ids.clone()),
                (Role::Positions, ids),
            ],
        );
        let q_pe = push(
            &mut g,
            Op::View(View::Slice {
                axis: 2,
                start: start.into(),
                len: 64u64.into(),
            }),
            vec![ins[1]],
            q_rope_ty,
        );
        let q_cat = push(
            &mut g,
            Op::View(View::Concat),
            vec![ins[0], q_pe],
            q_cat_ty.clone(),
        );
        g.kept.push(kept_ty.clone());
        let k = push(&mut g, Op::Append(0), vec![ins[2], ins[3], ins[4]], kept_ty);
        let att = Attend {
            mask: Mask::Back(511),
            scale: 0.125,
            picked: false,
            ragged: true,
            sinks: false,
            rel_bias: false,
            tree: false,
            slot_bias: false,
        };
        let out = push(
            &mut g,
            Op::Attend(att),
            vec![q_cat, k, k, ins[3], ins[4]],
            q_cat_ty,
        );
        set_out(&mut g, out);
        slice_latent(&mut g);
        let dev = Device::default().pinned(
            Pins::default()
                .kept(INT4_FORM)
                .activations(BF16_FORM)
                .outputs(BF16_FORM),
        );
        let t = ring_tree(&g, &dev, 4);
        let d = draft_out(&t, check_mla);
        let want_read = if expect_peel { ins[1] } else { q_pe };
        assert_eq!(d[0].reads.last(), Some(&Read::Node(T(want_read.0))));
        let step = gqa_step(&d[0]);
        let args = &step.launches()[0].args;
        let (rw, roff) = if expect_peel {
            (pw as usize, start as usize)
        } else {
            (64usize, 0usize)
        };
        let want = [
            Arg::count(24 * 512),
            Arg::count(512),
            Arg::count(24 * rw),
            Arg::count(rw),
            Arg::count(roff),
        ];
        // [q_nope_rs, q_nope_hs, q_rope_rs, q_rope_hs, q_rope_off]
        assert_eq!(&args[args.len() - 5..], &want);
    };
    check_slice(192, 128, true);
    check_slice(192, 1, false);
    check_slice(192, 2, false);
    check_slice(193, 0, false);
}

#[test]
fn int4_prmt_unpack_parity() {
    // Verify prmt+bf16x2 center and f32 scale multiply match exactly.
    fn f16_to_f32(h: u16) -> f32 {
        let (sign, exp, frac) = (
            ((h >> 15) as u32) << 31,
            ((h >> 10) & 0x1f) as u32,
            (h & 0x3ff) as u32,
        );
        if exp == 0 {
            if frac == 0 {
                return f32::from_bits(sign);
            }
            let (mut e, mut m) = (-14i32, frac);
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            return f32::from_bits(sign | (((e + 127) as u32) << 23) | ((m & 0x3ff) << 13));
        }
        if exp == 31 {
            return f32::from_bits(sign | 0x7f80_0000 | (frac << 13));
        }
        f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13))
    }
    fn f32_to_bf16_rn(v: f32) -> u16 {
        let b = v.to_bits();
        if (b & 0x7fff_ffff) > 0x7f80_0000 {
            return ((b >> 16) | 0x40) as u16;
        }
        (b.wrapping_add(0x7fff + ((b >> 16) & 1)) >> 16) as u16
    }
    let bf16_to_f32 = |b: u16| f32::from_bits((b as u32) << 16);
    for h in 0u16..=u16::MAX {
        let sc = f16_to_f32(h);
        if !sc.is_finite() {
            continue;
        }
        for nib in 0u16..16u16 {
            let biased = bf16_to_f32(0x4300u16 + nib);
            let centered = bf16_to_f32(f32_to_bf16_rn(biased - bf16_to_f32(0x4308u16)));
            assert_eq!(centered, (nib as i32 - 8) as f32);
            let got = f32_to_bf16_rn(centered * sc);
            let want = f32_to_bf16_rn((nib as i32 - 8) as f32 * sc);
            assert_eq!(got, want, "h={h:#06x} nib={nib}");
        }
    }
    // Regression check: scale 0x2403, nibble 11 must stay 0x3d41.
    let sc = f16_to_f32(0x2403);
    let c11 = bf16_to_f32(f32_to_bf16_rn(
        bf16_to_f32(0x430bu16) - bf16_to_f32(0x4308u16),
    ));
    let got11 = f32_to_bf16_rn(c11 * sc);
    assert_eq!(got11, 0x3d41u16);
    assert_eq!(bf16_to_f32(got11), 3088.0f32 / 65536.0f32);
}

#[test]
fn indexer_topk_cuda_parity() {
    use tessera_gpukit::backend::picked;
    use tessera_interp::Tensor;
    use tessera_lower::lower;
    use tessera_run::open;
    use tessera_run_device::testing::runs;
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(set) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let (rows, ctx, k) = (32usize, 256usize, 64usize);
    let g = indexer_topk_graph(64, ctx as u64, k as u64);
    let sz = [(Rows, rows as u64), (Seqs, 2), (Context, ctx as u64)];
    let p0 = lower(&g, 0, &sz, &Device::guess(&set)).unwrap();
    let plat = open(p0, &set).unwrap().platform();
    if plat.row.as_ref().and_then(|r| r.mxfp8_tile).is_none() {
        return;
    }
    let dev = Device::default()
        .on(plat)
        .pinned(Pins::default().kept(FP8_FORM));
    let fp = lower(&g, 0, &sz, &dev).unwrap();
    let up = lower(&g, 0, &sz, &dev.without("fast_indexer_topk")).unwrap();
    assert!(fp.steps.iter().any(|s| s.rule == "fast_indexer_topk"));
    assert!(up.steps.iter().any(|s| s.rule == "fast_indexer"));
    let mut rng = tessera_testkit::Noise(0xB8_1D70);
    let mut mk = |sh: Vec<usize>, pos: bool| {
        let n: usize = sh.iter().product();
        let d = (0..n).map(|_| {
            if pos {
                rng.draw().abs() + 0.1
            } else {
                rng.draw() * 0.5
            }
        });
        Tensor::f32(sh, d.collect())
    };
    let (q, kv, w) = (
        mk(vec![rows, 32, 128], false),
        mk(vec![rows, 128], false),
        mk(vec![rows, 1, 32], true),
    );
    let (mut fe, mut ue) = (open(fp, &set).unwrap(), open(up, &set).unwrap());
    for step in 0..4u32 {
        let sl = Tensor::u32(vec![rows], vec![0u32; rows]);
        let ps = Tensor::u32(
            vec![rows],
            (0..rows).map(|r| step * 32 + r as u32).collect(),
        );
        let vs = [q.view(), kv.view(), w.view(), sl.view(), ps.view()];
        let (fg, ug) = (fe.run(&vs).unwrap(), ue.run(&vs).unwrap());
        assert_eq!(
            fg[0].indices().unwrap(),
            ug[0].indices().unwrap(),
            "step={step}"
        );
    }
}
