use crate::speculate::TapJob;
use crate::speculate_test::{loaded, spec};
use tessera_engine::Settings;
use tessera_engine_hooks::TapsIn;
use tessera_graph::DimName::{Context, Picks, Rows, Segments, Seqs};
use tessera_graph::Role;
use tessera_interp::Tensor;
use tessera_lower::{Cache, Device, Wants};
use tessera_models::dflash;
use tessera_models::{decoder, shared::Swiglu};

fn wave(len: usize, m: usize, bias: f32, scale: f32) -> Vec<f32> {
    (0..len).map(|i| ((i % m) as f32 - bias) * scale).collect()
}

fn open_pair(slots: u64, seed: u64) -> (crate::Drafter, crate::Drafter) {
    let mut cfg = dflash::Config::toy(&spec(24, 16, 4, false), 4, 0, slots, 32);
    (cfg.causal, cfg.target_layers) = (true, vec![1, 2]);
    let g = dflash::stepper::<()>(&cfg);
    let mk = || {
        let mut d = loaded(&g, 32, 4, seed, &Settings::default());
        d.set_causal(true);
        d
    };
    (mk(), mk())
}

#[test]
fn ctx_pre_matches_entry0() {
    let (mut r, mut o) = open_pair(1, 77);
    let (tw, wants) = (r.tap_width(), r.draft_wants());
    let seed = wave(4 * tw, 13, 6.0, 0.05);
    let r0 = r.run_taps(0, 3, 4, 0, TapsIn::Host(&seed), wants).unwrap();
    let o0 = o.run_taps(0, 3, 4, 0, TapsIn::Host(&seed), wants).unwrap();
    assert_eq!(r.read_draft(&r0).unwrap(), o.read_draft(&o0).unwrap());
    let blk = wave(4 * tw, 17, 8.0, 0.04);
    let r1 = r
        .run_taps(0, 7, 6, 4, TapsIn::Host(&blk[..2 * tw]), wants)
        .unwrap();
    let pre = [
        Some(Tensor::f32(vec![4, tw], blk)),
        Some(Tensor::u32(vec![4], vec![4, 5, 6, 7])),
        Some(Tensor::u32(vec![4], vec![0; 4])),
    ];
    o.core
        .exec_entry(2, &pre, &[], &o.ctx_pre_sizes(8), Wants::NONE, true)
        .unwrap();
    let o1 = o.run_cached_query(0, 7, 6, wants).unwrap();
    assert_eq!(r.read_draft(&r1).unwrap(), o.read_draft(&o1).unwrap());

    // Intermediate prefill ingestion uses Entry-2 and matches Entry-0 KV.
    let (mut pr, mut po) = open_pair(1, 77);
    let chunk = wave(6 * tw, 19, 9.0, 0.04);
    pr.run_taps(0, 5, 6, 0, TapsIn::Host(&chunk), wants)
        .unwrap();
    po.ingest_prefill_taps(0, 5, 6, 0, TapsIn::Host(&chunk))
        .unwrap();
    assert_eq!(po.last_entry, 2);
    let pr1 = pr
        .run_taps(0, 9, 9, 6, TapsIn::Host(&seed[..3 * tw]), wants)
        .unwrap();
    let po1 = po
        .run_taps(0, 9, 9, 6, TapsIn::Host(&seed[..3 * tw]), wants)
        .unwrap();
    assert_eq!(pr.read_draft(&pr1).unwrap(), po.read_draft(&po1).unwrap());

    let mut t_cfg = decoder::Config::toy(1, 32);
    (t_cfg.stack.layers, t_cfg.stack.taps) = (4, vec![1, 2]);
    let tg = decoder::stepper::<(), Swiglu>(&t_cfg);
    let tw = Wants::roles(&tg, 0, &[Role::Tokens, Role::Taps]);
    let ts = [
        (Seqs, 1),
        (Rows, 4),
        (Context, 32),
        (Segments, 1),
        (Picks, 4),
    ];
    let mut cache = Cache::default();
    let (tp, _) = cache
        .wanting(&tg, 0, tw, &ts, &[], &Device::default())
        .unwrap();
    let ti = tg.entries[0]
        .outputs
        .iter()
        .filter(|o| matches!(o.role, Role::Tokens | Role::Taps))
        .position(|o| o.role == Role::Taps)
        .unwrap();
    assert!(
        tessera_run::slice::tap_split(tp, tp.outputs[ti].slot)
            .is_some_and(|s| s < tp.forward().end)
    );
}

#[test]
fn ctx_pre_batch_parity() {
    let (mut r, mut o) = open_pair(4, 91);
    let (tw, wants) = (r.tap_width(), r.draft_wants());
    let (s0, s1) = (wave(4 * tw, 13, 6.0, 0.05), wave(4 * tw, 11, 5.0, 0.06));
    let job = |slot, anchor, start, ctx_pos, taps| TapJob {
        slot,
        anchor,
        start,
        ctx_pos,
        taps: TapsIn::Host(taps),
        gumbel: None,
    };
    let init = [job(0, 3, 4, 0, &s0), job(2, 5, 4, 0, &s1)];
    let (r0, o0) = (
        r.run_taps_batch(&init, wants).unwrap(),
        o.run_taps_batch(&init, wants).unwrap(),
    );
    assert_eq!(
        r.read_draft_coupled(&r0, &[None, None]).unwrap(),
        o.read_draft_coupled(&o0, &[None, None]).unwrap()
    );
    // Slot 0 accepts 2, slot 2 accepts 3.
    let (b0, b1) = (wave(4 * tw, 17, 8.0, 0.04), wave(4 * tw, 19, 9.0, 0.03));
    let next = [
        job(0, 7, 6, 4, &b0[..2 * tw]),
        job(2, 11, 7, 4, &b1[..3 * tw]),
    ];
    let r1 = r.run_taps_batch(&next, wants).unwrap();
    let both = [b0.as_slice(), b1.as_slice()].concat();
    let pre = [
        Some(Tensor::f32(vec![8, tw], both)),
        Some(Tensor::u32(vec![8], vec![4, 5, 6, 7, 4, 5, 6, 7])),
        Some(Tensor::u32(vec![8], vec![0, 0, 0, 0, 2, 2, 2, 2])),
    ];
    let sz = o.ctx_pre_sizes_rows(8, 11);
    o.core
        .exec_entry(2, &pre, &[], &sz, Wants::NONE, true)
        .unwrap();
    let o1 = o
        .run_cached_query_batch(&[(0, 7, 6), (2, 11, 7)], wants)
        .unwrap();
    assert_eq!(
        r.read_draft_coupled(&r1, &[None, None]).unwrap(),
        o.read_draft_coupled(&o1, &[None, None]).unwrap()
    );
}
