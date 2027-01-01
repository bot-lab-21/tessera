use crate::ds41_dspark::{DsparkOffer, dspark_pins, is_dspark, parse_config, rules};
use std::collections::HashMap;
use std::sync::mpsc;
use tessera_bundle_core::Overrides;
use tessera_bundle_core::names::resolve;
use tessera_bundle_core::testing::{FloatOffer, ScaledOffer as SO, St, slice as slf};
use tessera_checkpoint::{Offer, Slice, Stored};
use tessera_engine::ds41::dspark::{Config, stepper, stepper_host_embed};
use tessera_engine::ds41::{
    Config as TargetCfg, Moe, RotatedMoe, rope_tables, stepper as ds41_stp,
};
use tessera_engine::form::named;
use tessera_engine::testing::{collect_ids, gen_ids, host_settings, open_target, req};
use tessera_engine::{BatchDFlash, CostModel, Drafter, Graph, PathSeg, Recipe, SpecLen, Speculate};
use tessera_engine::{Tensor, Weight};

const RELEASE_CFG: &str = r#"{"architectures":["DeepseekV41ForCausalLM"],"model_type":"deepseek_v41","text_config":{"model_type":"deepseek_v41_text","vocab_size":129280,"hidden_size":5120,"moe_intermediate_size":2304,"num_hidden_layers":40,"num_attention_heads":64,"head_dim":512,"qk_rope_head_dim":64,"q_lora_rank":1280,"o_lora_rank":1024,"o_groups":8,"swiglu_limit":10.0,"rms_norm_eps":1e-20,"rope_theta":10000,"n_routed_experts":384,"n_shared_experts":1,"num_experts_per_tok":6,"norm_topk_prob":true,"routed_scaling_factor":1.5,"sliding_window":128,"hc_mult":4,"hc_sinkhorn_iters":20,"hc_eps":1e-6,"num_nextn_predict_layers":3,"dspark_block_size":5,"dspark_noise_token_id":128799,"dspark_target_layer_ids":[37,38,39],"dspark_markov_rank":256,"dspark_n_routed_experts":128,"dspark_num_experts_per_tok":3}}"#;

fn checkpoint_slices(c: &Config) -> Vec<Slice> {
    let [mx8, mx4] = ["mxfp8", "mxfp4"].map(|f| Stored::Form(named(f).unwrap()));
    let (bf, f32s, st) = (Stored::BF16, Stored::F32, &c.stack);
    let [v, h, hd, nh, ffn] =
        [st.vocab, st.hidden, st.head_dim, st.heads, st.ffn].map(|x| x as usize);
    let [q, og, or, sf] = [c.q_latent, c.o_groups, c.o_rank, c.shared_ffn].map(|x| x as usize);
    let [ex, r, hm] = [c.experts, c.markov_rank, c.hc_mult].map(|x| x as usize);
    let (o_in, hc_in, hc_map) = ((nh / og) * hd, hm * h, (2 + hm) * hm);
    let mut s = vec![
        slf("embed.weight", [v, h], bf),
        slf("head.weight", [v, h], bf),
        slf("mtp.0.main_proj.weight", [h, c.tap_width() as usize], mx8),
        slf("mtp.0.main_norm.weight", [h], bf),
    ];
    let lay: [(&str, &[usize], Stored); 10] = [
        ("attn.wq_a.weight", &[q, h], mx8),
        ("attn.q_norm.weight", &[q], bf),
        ("attn.wq_b.weight", &[nh * hd, q], mx8),
        ("attn.wkv.weight", &[hd, h], mx8),
        ("attn.kv_norm.weight", &[hd], bf),
        ("attn.wo_a.weight", &[og * or, o_in], mx8),
        ("attn.wo_b.weight", &[h, og * or], mx8),
        ("attn.attn_sink", &[nh], f32s),
        ("ffn.gate.weight", &[ex, h], bf),
        ("ffn.gate.bias", &[ex], f32s),
    ];
    for l in 0..st.layers as usize {
        for p in ["hc_attn", "hc_ffn"] {
            s.push(slf(format!("mtp.{l}.{p}_fn"), [hc_map, hc_in], f32s));
            s.push(slf(format!("mtp.{l}.{p}_scale"), [3], f32s));
            s.push(slf(format!("mtp.{l}.{p}_base"), [hc_map], f32s));
        }
        for k in ["attn_norm", "ffn_norm"] {
            s.push(slf(format!("mtp.{l}.{k}.weight"), [h], bf));
        }
        for &(k, sh, dt) in &lay {
            s.push(slf(format!("mtp.{l}.{k}"), sh, dt));
        }
        let shared = std::iter::once(("shared_experts".to_string(), sf, mx8));
        for (p, f, dt) in shared.chain((0..ex).map(|e| (format!("experts.{e}"), ffn, mx4))) {
            for (k, sh) in [("w1", [f, h]), ("w3", [f, h]), ("w2", [h, f])] {
                s.push(slf(format!("mtp.{l}.ffn.{p}.{k}.weight"), sh, dt));
            }
        }
    }
    let last = st.layers - 1;
    for (k, sh) in [
        ("norm.weight", &[h][..]),
        ("markov_head.embed.weight", &[v, r]),
        ("markov_head.head.weight", &[v, r]),
        ("confidence_head.proj.weight", &[1, h + r]),
    ] {
        s.push(slf(format!("mtp.{last}.{k}"), sh, bf));
    }
    s
}

fn synth_weights(g: &Graph, ropes: &[(&str, Vec<f32>)], seed: u64) -> Vec<Tensor> {
    let mut ws = tessera_testkit::weights(g, &mut tessera_testkit::Noise(seed));
    for (w, t) in g.weights.iter().zip(&mut ws) {
        let name = PathSeg::dotted(&w.path);
        if let Some((_, tbl)) = ropes.iter().find(|(k, _)| *k == name) {
            *t = Tensor::f32(t.shape.clone(), tbl.clone());
        } else if name == "confidence_head.bias" || name.ends_with(".scale") {
            let v = if name.ends_with(".scale") { 0.1 } else { 0.0 };
            *t = Tensor::f32(t.shape.clone(), vec![v; t.len()]);
        }
    }
    ws
}

fn run_batch(batch: &mut BatchDFlash<'_>, prompts: &[&[u32]], max: usize) -> Vec<Vec<u32>> {
    let mut rxs = Vec::new();
    for p in prompts {
        let (tx, rx) = mpsc::channel();
        batch.submit(req(p, max), Box::new(move |e| tx.send(e).is_ok()));
        rxs.push(rx);
    }
    while batch.step().unwrap() {}
    let ids = |rx: mpsc::Receiver<_>| collect_ids(&rx.try_iter().collect::<Vec<_>>());
    rxs.into_iter().map(ids).collect()
}

#[test]
fn release_rules_and_offer() {
    let cfg = parse_config(RELEASE_CFG, [2, 256]).unwrap();
    let got = [cfg.stack.layers, cfg.block_size, cfg.experts, cfg.top_k];
    assert_eq!((got, cfg.noise_token), ([3, 5, 128, 3], 128_799));
    assert_eq!(cfg.target_layers, [37, 38, 39]);
    assert_eq!(cfg.markov_rank, 256);
    let wj = RELEASE_CFG.replace(
        r#""dspark_block_size":5"#,
        r#""dspark_block_size":5,"dspark_wide_block_size":7,"dspark_markov_shortlist":64"#,
    );
    let wc = parse_config(&wj, [2, 256]).unwrap();
    assert_eq!((wc.wide_block_size, wc.markov_shortlist), (Some(7), 64));

    // Rule bijection against traced graphs (plain + rotated, device + host embed).
    let sm = Config::small(&TargetCfg::ds41_small());
    for (rot, host, g) in [
        (false, false, stepper::<Moe>(&sm)),
        (false, true, stepper_host_embed::<Moe>(&sm)),
        (true, false, stepper::<RotatedMoe>(&sm)),
        (true, true, stepper_host_embed::<RotatedMoe>(&sm)),
    ] {
        let mut exp: Vec<_> = g.weights.iter().map(|w| PathSeg::dotted(&w.path)).collect();
        let mut got: Vec<_> = rules(&sm, rot, host).into_iter().map(|(k, _)| k).collect();
        exp.sort();
        got.sort();
        assert_eq!(got, exp);
    }
    // Real 1214 checkpoint tensor names & shapes resolve cleanly via DsparkOffer.
    let floats = HashMap::from([("mtp.0.hc_attn_scale".into(), vec![0.1f32, 0.2, 0.3])]);
    let slices = checkpoint_slices(&cfg);
    let fo = FloatOffer { slices, floats };
    let o = DsparkOffer::new(Box::new(fo), None, &cfg).unwrap();
    assert_eq!(o.floats("mtp.0.hc_attn_scale").unwrap().len(), 3);
    assert_eq!(o.floats("mtp.2.confidence_head.proj.bias").unwrap(), [0.0]);
    let cos = o.packed_rows("__ds41_dspark.plain_cos", (1, 2)).unwrap();
    assert_eq!(cos.len(), 256);
    let (g, r) = (stepper_host_embed::<Moe>(&cfg), rules(&cfg, false, true));
    let claims = resolve(&g, &o.slices(), &[&r]).unwrap();
    assert_eq!(claims.len(), g.weights.len());
    let fld = |s: &str| PathSeg::Field(s.into());
    let (hd, mk) = ([fld("head")], [fld("markov_head"), fld("markov_w2")]);
    for (opt, ling, want_h, want_m) in [
        (None, false, "int4_g32", "int4_g32"),
        (Some("native"), false, "bf16", "bf16"),
        (Some("mxfp8p"), false, "mxfp8p", "mxfp8p"),
        (Some("nvfp4p"), false, "nvfp4p", "nvfp4p"),
        (Some("w4a8p"), false, "w4a8p", "w4a8p"),
        (None, true, "bf16", "bf16"),
    ] {
        let p = dspark_pins(&g, &o, cfg.stack.layers, &r, opt, ling).unwrap();
        assert_eq!(
            (p.form(&hd).name(), p.form(&mk).name(), p.kept.name()),
            (want_h, want_m, "bf16")
        );
    }
}

#[test]
fn detect_builtin_dspark() {
    let dir = tessera_testkit::Scratch::new("ds41-dspark-detect");
    std::fs::write(dir.join("config.json"), RELEASE_CFG).unwrap();
    assert!(!is_dspark(&dir, &Overrides::default(), None).unwrap());
    let mut st = St::default();
    st.zeros("mtp.0.main_norm.weight", "BF16", &[4]);
    st.write(&dir.join("model.safetensors"));
    assert!(is_dspark(&dir, &Overrides::default(), None).unwrap());
}

#[test]
fn dspark_wide_e2e() {
    let mut tcfg = TargetCfg::ds41_small();
    (tcfg.stack.max_seqs, tcfg.stack.max_context) = (2, 48);
    let mut base = Config::small(&tcfg);
    base.wide_block_size = Some(5);
    tcfg.stack.taps = base.target_layers.clone();
    let tg = ds41_stp::<Moe>(&tcfg);
    let rn = "plain_cos plain_sin yarn_cos yarn_sin yarn_cos_r2 yarn_sin_r2";
    let tables = rope_tables(&tcfg).into_iter().flatten();
    let tr: Vec<_> = rn.split(' ').zip(tables).collect();
    let ([dpc, dps], s) = (base.plain_rope(), host_settings());
    let mut te = open_target(&tg, &synth_weights(&tg, &tr, 11), 48, &s);
    let (p0, p1) = (&[3u32, 11, 27, 5, 42][..], &[7u32, 19, 2, 14][..]);
    let (w0, w1) = (gen_ids(&mut te, req(p0, 8)), gen_ids(&mut te, req(p1, 8)));
    let want = vec![w0.clone(), w1];
    let dg = stepper::<Moe>(&base);
    assert_eq!(dg.entries.len(), 5);
    let dw_f = synth_weights(&dg, &[("plain_cos", dpc), ("plain_sin", dps)], 29);
    let dw: Vec<_> = dw_f.into_iter().map(Weight::Floats).collect();
    let blk = base.block_size as usize;
    let mut dr = Drafter::open(dg, 48, blk, base.noise_token, &Recipe::default(), &s).unwrap();
    dr.set_causal(false);
    dr.load(&dw).unwrap();
    assert!(dr.has_conf() && dr.has_ctx_pre() && dr.draft_k() == blk);
    assert_eq!((dr.wide_block(), dr.wide_cached()), (Some(5), true));
    let sl = SpecLen::adaptive(dr.max_draft_k(true), CostModel::dual_dflash())
        .with_fine_levels()
        .with_conf_prior();
    let chk = |wc: usize, b: u64, a: u64| assert!((wc != 0 || a > b) && (wc != 100 || a == b));
    for wc in [0usize, 50, 100] {
        let kn = |k: &str, n: &str| (k == "spec" && n == "wide_conf").then_some(wc);
        let (b0, mut ev) = (dr.wide_launches(), Vec::new());
        let sp = Speculate::new(&mut te, &mut dr).unwrap();
        let mut sink = |e| {
            ev.push(e);
            true
        };
        let st = sp
            .with_spec_len(sl.clone())
            .with_knobs(kn)
            .generate(req(p0, 8), &mut sink)
            .unwrap();
        assert!(collect_ids(&ev) == w0 && st.steps > 0);
        chk(wc, b0, dr.wide_launches());
        let bb = dr.wide_launches();
        let b = BatchDFlash::new(&mut te, &mut dr).unwrap();
        let mut b = b.with_spec_len(sl.clone().with_allow_zero()).with_knobs(kn);
        assert_eq!(run_batch(&mut b, &[p0, p1], 8), want);
        chk(wc, bb, dr.wide_launches());
    }
    for (chain, wc) in [(2usize, 0usize), (3, 0), (2, 100)] {
        let kn = |k: &str, n: &str| match (k, n) {
            ("spec", "wide_conf") => Some(wc),
            ("spec", "draft_chain") => Some(chain),
            ("spec", "chain_conf") => Some(0),
            _ => None,
        };
        let b0 = dr.wide_launches();
        let b = BatchDFlash::new(&mut te, &mut dr).unwrap();
        let mut b = b.with_spec_len(SpecLen::fixed(9)).with_knobs(kn);
        assert_eq!(run_batch(&mut b, &[p0, p1], 8), want);
        chk(wc, b0, dr.wide_launches());
    }
}

#[test]
fn offer_forwards_scales() {
    let (s, e) = ("__ds41_dspark.plain_cos", "embed.weight");
    let d = SO::named(vec![slf("x", [4], Stored::BF16)], &[("x", 0.25), (s, 0.9)]);
    let t = SO::named(vec![slf(e, [4, 4], Stored::BF16)], &[(e, 0.75)]);
    let c = Config::small(&TargetCfg::ds41_small());
    let o = DsparkOffer::new(Box::new(d), Some(Box::new(t)), &c).unwrap();
    let got = ["x", e, s, "m"].map(|k| o.input_scale(k));
    assert_eq!(got, [Some(0.25), Some(0.75), None, None]);
}

#[test]
fn markov_shift_offer() {
    let mut c = Config::small(&TargetCfg::ds41_small());
    (c.markov_shortlist, c.markov_shift) = (16, true);
    let fo = |floats| {
        Box::new(FloatOffer {
            slices: vec![],
            floats,
        })
    };
    assert!(DsparkOffer::new(fo(HashMap::new()), None, &c).is_err());
    let (v, r) = (c.stack.vocab as usize, c.markov_rank as usize);
    let k1 = "mtp.0.markov_head.embed.weight";
    let k2 = "mtp.0.markov_head.head.weight";
    let bad = HashMap::from([(k1.into(), vec![0.0; r]), (k2.into(), vec![0.0; v * r])]);
    assert!(DsparkOffer::new(fo(bad), None, &c).is_err());
    let mk = |a, b, s| -> Vec<f32> { (0..v * r).map(|i| (i * a % b) as f32 / 8.0 - s).collect() };
    let (w1, w2) = (mk(13, 29, 1.75), mk(7, 23, 1.375));
    let fl = HashMap::from([(k1.into(), w1.clone()), (k2.into(), w2.clone())]);
    let o = DsparkOffer::new(fo(fl), None, &c).unwrap();
    let col = |j| w1.iter().skip(j).step_by(r).map(|&x| f64::from(x));
    let m: Vec<f32> = (0..r)
        .map(|j| (col(j).sum::<f64>() / v as f64) as f32)
        .collect();
    let want: Vec<f32> = w2
        .chunks_exact(r)
        .map(|row| row.iter().zip(&m).map(|(&a, &b)| a * b).sum())
        .collect();
    assert_eq!(o.floats("__ds41_dspark.w2_bias").unwrap(), want);
    assert_eq!(o.floats("__ds41_dspark.w2_bias_rep").unwrap(), want);
    c.markov_shift = false;
    assert!(DsparkOffer::new(fo(HashMap::new()), None, &c).is_ok());
}
