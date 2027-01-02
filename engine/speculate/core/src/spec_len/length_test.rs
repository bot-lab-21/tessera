use super::{CostModel, DraftAction, LoadDepth, SkipEvent, SkipState, SpecLen};

#[test]
fn skip_state_steps() {
    let spec = SpecLen::adaptive(4, CostModel::mtp_metal()).with_allow_zero();
    let (z, r) = (
        SkipEvent::Verified(&spec, 4, 0, 0),
        SkipEvent::Ready(&spec, 4),
    );
    let (h, t) = (SkipEvent::Hold, SkipEvent::Throttle(true));
    let rows: [(&[SkipEvent], DraftAction); 5] = [
        (&[], DraftAction::Run),
        (&[h], DraftAction::Skip),
        (&[z, z, z, z, z, r], DraftAction::Skip),
        (&[t, z, z, z, z, z, r], DraftAction::Run),
        (&[h, z, z, z, z, z, r], DraftAction::Run),
    ];
    for (i, (events, want)) in rows.into_iter().enumerate() {
        let mut state = SkipState::default();
        let got = events.iter().fold(DraftAction::Run, |_, &e| state.step(e));
        assert_eq!(got, want, "row {i}");
    }
}

#[test]
fn stale_regime() {
    let mut spec = SpecLen::adaptive(7, CostModel::dflash());
    for _ in 0..4 {
        for r in 1..=8 {
            spec.observe_verify(r, 2.0 * (90.0 + 10.0 * r as f64));
        }
    }
    for _ in 0..60 {
        spec.observe_verify(8, 170.0);
    }
    let (v4, v8) = (spec.verify_ms(4), spec.verify_ms(8));
    assert!(v4 < v8, "v4={v4} v8={v8}");
}

#[test]
fn high_m_suffix_timing() {
    use crate::suffix::{SuffixCfg, SuffixState};
    use tessera_engine_comm::{Reader, Writer};

    let mut spec = SpecLen::fixed(5).with_cost(CostModel::dflash());
    for &(r, ms) in &[(6, 35.0), (32, 55.0), (128, 88.0)] {
        assert!(!spec.observe_verify(r, ms));
        assert!(spec.observe_verify(r, ms));
    }
    assert!((spec.verify_ms(128) - 88.0).abs() < 1e-6);
    assert!(spec.verify_ms(64) > 55.0 && spec.verify_ms(64) < 88.0);
    let mut w = Writer::default();
    spec.encode(&mut w);
    let dec = SpecLen::decode(&mut Reader(&w.0)).expect("decode high-M");
    assert_eq!(dec.verify_ms(128), spec.verify_ms(128));
    let mut hist: Vec<u32> = (10..260).collect();
    let cfg = SuffixCfg {
        min_len: 4,
        max_k: 128,
        bypass_min: 6,
        ..SuffixCfg::default()
    };
    let mut st = SuffixState::new(cfg, &hist);
    hist.extend_from_slice(&[10, 11, 12, 13, 14, 15, 16, 17]);
    let mut last_k = 0usize;
    for _ in 0..8 {
        let Some(byp) = st.peek_bypass(&hist, &[], &dec, 128) else {
            break;
        };
        last_k = byp.len();
        st.set_direct(last_k);
        assert_eq!(st.observe(last_k, last_k), (0, 0));
        hist.extend_from_slice(&byp);
    }
    assert!(last_k >= 120, "calibrated high-M suffix k={last_k}");
}

#[test]
fn auto_depth_pick() {
    let spec = SpecLen::fixed(SpecLen::MAX_K)
        .with_cost(CostModel::mtp_metal())
        .with_mtp_seeds();
    let mut load = LoadDepth::new(64);
    let mut seen = Vec::new();
    for _ in 0..10 {
        let d = load.pick([&spec].into_iter(), SpecLen::MAX_K);
        seen.push(d);
        let ms = 35.0 + 3.5 * d as f64 + 3.5 + 2.5 * (d.saturating_sub(1)) as f64;
        load.time(1, d, ms);
        let sent = load.take().unwrap();
        load.observe(sent);
    }
    assert!(seen.iter().all(|&d| d <= 5), "swept 15..1: {seen:?}");
    assert_eq!(seen[6..], [3, 3, 3, 3]);
    let mut m = SpecLen::adaptive(SpecLen::MAX_K, CostModel::mtp_metal()).with_mtp_seeds();
    let d3 = m.cost.draft_ms(3);
    assert!(!m.observe_draft_steps(3, d3 * 2.0) && m.observe_draft_steps(3, d3 * 2.0));
    assert!((m.draft_ms(3) - d3 * 2.0).abs() < 1e-6);
}

#[test]
fn prose_skip_recovery() {
    use super::SkipCooldown;

    let mut spec = SpecLen::adaptive(7, CostModel::dflash())
        .with_block_draft()
        .with_fine_levels()
        .with_allow_zero();
    for r in 1..=8 {
        let ms = 15.0 + 3.2 * (r - 1) as f64;
        spec.observe_verify(r, ms);
        spec.observe_verify(r, ms);
    }
    spec.observe_draft(2.9);
    spec.observe_draft(2.9);

    // High-entropy prose (~28% accept) converges unbiased and skips K=0.
    for i in 0..24 {
        let acc = usize::from(i % 4 == 0);
        spec.observe(4, acc, None);
    }
    assert!(spec.rate(1) < 0.35, "r1={}", spec.rate(1));
    assert!(spec.rate(4) < 0.35, "censored r4={}", spec.rate(4));
    assert_eq!(spec.choose(None, 7, 0), 0);
    let mut cd = SkipCooldown::default();
    assert_eq!(cd.decide(&spec, 7), DraftAction::Skip);
    for _ in 0..3 {
        assert_eq!(cd.decide(&spec, 7), DraftAction::Skip);
    }
    assert_eq!(cd.decide(&spec, 7), DraftAction::Probe);

    // Multi-token positive-EV probe wakes drafting immediately.
    spec.observe(5, 5, None);
    cd.on_step_result(&spec, 7, DraftAction::Probe, 5, 5);
    assert_eq!(cd.decide(&spec, 7), DraftAction::Run);

    // Code regime converges above 0.90 without downward prior drag.
    for _ in 0..20 {
        spec.observe(7, 7, None);
    }
    assert!(spec.rate(1) > 0.90 && spec.choose(None, 7, 0) == 7);
}

#[test]
fn batch_skip_regime() {
    let mut sp = SpecLen::adaptive(7, CostModel::dflash())
        .with_block_draft()
        .with_fine_levels()
        .with_allow_zero();
    for _ in 0..4 {
        sp.observe_verify(1, 7.0);
        sp.observe_verify(8, 10.0);
    }
    sp.observe_draft(2.0);
    sp.observe_draft(2.0);
    (0..5).for_each(|_| {
        sp.observe_verify(8, 45.0);
    });
    assert!(sp.verify_ms(1) > 15.0 && sp.choose(None, 7, 0) > 0);
    let (mut solo, mut hit, n) = (
        SkipState::default(),
        SkipState::default(),
        sp.skip_cfg().zero_streak,
    );
    for _ in 0..n {
        solo.step(SkipEvent::NegEv(true));
        solo.step(SkipEvent::Verified(&sp, 7, 1, 0));
        hit.step(SkipEvent::NegEv(true));
        hit.step(SkipEvent::Verified(&sp, 7, 1, 1));
    }
    assert_eq!(solo.step(SkipEvent::Ready(&sp, 7)), DraftAction::Skip);
    assert_eq!(hit.step(SkipEvent::Ready(&sp, 7)), DraftAction::Run);
    (0..24).for_each(|_| sp.observe(4, 0, None));
    assert_eq!(sp.choose(None, 7, 0), 0);
    let mut st = SkipState::default();
    assert_eq!(st.step(SkipEvent::ReadyBatch(&sp, 7)), DraftAction::Run);
    (0..n).for_each(|_| _ = st.step(SkipEvent::VerifiedBatch(&sp, 7, 0, 0)));
    assert_eq!(st.step(SkipEvent::ReadyBatch(&sp, 7)), DraftAction::Skip);
    for _ in 0..=sp.skip_cfg().min {
        if st.step(SkipEvent::ReadyBatch(&sp, 7)) == DraftAction::Probe {
            st.step(SkipEvent::VerifiedBatch(&sp, 7, 1, 1));
            break;
        }
    }
    assert_eq!(st.step(SkipEvent::ReadyBatch(&sp, 7)), DraftAction::Run);
}
