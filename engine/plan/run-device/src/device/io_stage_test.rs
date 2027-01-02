use super::Runner;
use super::io_stage::{IoStage, MIN_STAGE_BYTES as M, PAR_COPY_BYTES as P};
use super::replay_test::{OneLaunch, arm, lanes_ctx, mk_step, tap_seed};
use crate::tiny_test::{TinyDevice, graphed, make_plan, step_of};
use tessera_gpukit::device::{Device, OVERLAP_LANE as OV};
use tessera_lower::{KernelRef, Slot};
use tessera_run::{Drawn, Run, SampleRow, TapStageOp::Read, VerifyRow, held::Held};
#[test]
fn overlap_finish_work() {
    let (_guard, ctx) = lanes_ctx();
    ctx.state().unified = true;
    let [ctl, out] = [0, 1].map(|b| Slot::floats(b, 4));
    let mut plan = make_plan(vec![16; 2], vec![mk_step(0, vec![ctl], out, None)]);
    plan.inputs = vec![ctl];
    let open = |p| Runner::<TinyDevice>::new(p, &Default::default()).unwrap();
    let (mut t, mut d) = (open(plan.clone()), open(plan));
    tap_seed(&mut t);
    let cnt = || [ctx.state()].map(|s| (s.finishes, s.work_finishes))[0];
    let q_ov = |r: &mut Runner<TinyDevice>| {
        arm(ctx, 0, 0);
        r.held_mut().upload_at(ctl, 0, &[11; 4]).unwrap();
        r.set_lane(OV);
        r.queue(0..1).unwrap();
        r.set_lane(0);
    };
    let tap = |r: &mut Runner<TinyDevice>| {
        let mut d = [0];
        let (slot, epoch, dst) = (0, 1, &mut d);
        r.tap_stage(Read { slot, epoch, dst }).unwrap();
        d[0]
    };
    let row = SampleRow::new(1.0, 1.0, 0.0, 0.5, 0);
    let smp = |r: &mut Runner<TinyDevice>| r.sample_rows(out, 4, &[row]).unwrap().is_some();
    q_ov(&mut d);
    t.submit(0..1).unwrap();
    assert!(cnt() == (0, 1) && ctx.finished_ticket() == 0 && ctx.finished_work_ticket() > 0);
    assert!(tap(&mut t) == 7 && cnt() == (0, 2) && smp(&mut t) && cnt() == (0, 3));
    t.set_lane(OV);
    assert!(tap(&mut t) == 7 && smp(&mut t) && cnt() == (2, 3));
    q_ov(&mut d);
    assert!(d.submit(0..1).is_ok() && cnt() == (0, 1));
    d.held_mut().upload_at(ctl, 0, &[22; 4]).unwrap();
    assert!(cnt() == (1, 1) && ctx.state().observed[0] == [11; 4]);
    let (ab, w) = (Slot::floats(0, 770), Slot::floats(1, 256));
    let k = KernelRef::new(OneLaunch("cuda_dh_screen_ab"));
    let st0 = vec![step_of(0, k, vec![w; 3], ab)];
    let mut s = open(make_plan(vec![3080, 1024], st0));
    let v = [VerifyRow::new(row, u32::MAX, 0)];
    arm(ctx, 0, 0);
    for (l, c) in [(0, (0, 1)), (OV, (1, 1))] {
        s.set_lane(l);
        assert!(s.verify_rows(ab, 256, &v).unwrap() == Some(vec![Drawn::default()]) && cnt() == c);
    }
    let e = |io: &mut IoStage<_>, n| io.ensure(n, None).unwrap();
    assert!(!e(&mut IoStage::new(ctx), M));
    ctx.state().unified = false;
    let [big, sl] = [M, P + 123_460].map(|n| Slot::floats(0, n / 4));
    let st1 = vec![mk_step(0, vec![], sl, None)];
    let mut pr = open(make_plan(vec![P + 123_460], st1));
    pr.launching(graphed(true));
    let r: Vec<u8> = (0..P + 123_457).map(|i| (i ^ (i >> 8)) as u8).collect();
    let (mut st, mut o, spans) = (IoStage::new(ctx), vec![0u8; r.len()], [(big, 0, &r[..M])]);
    for (l, c) in [(0, (0, 1)), (OV, (1, 0))] {
        arm(ctx, 0, 0);
        let (h, mut sp) = (&pr.base.held, [(big, 0, &mut o[..M])]);
        assert!(ctx.on_lane(l, || st.download_spans(h, &mut sp, None).unwrap()) && cnt() == c);
    }
    assert!(st.upload_spans(&pr.base.held, &spans, None).unwrap());
    st.note_work_synced();
    assert!(!st.has_pending());
    let up_ov = |io: &mut IoStage<TinyDevice>, h: &Held| {
        arm(ctx, 0, 0);
        ctx.state().lanes = true;
        assert!(ctx.on_lane(OV, || io.upload_spans(h, &spans, None).unwrap()));
    };
    up_ov(&mut st, &pr.base.held);
    st.note_active_synced();
    assert!(st.has_pending() && st.drain().is_ok() && !st.has_pending() && cnt() == (1, 0));
    ctx.on_lane(OV, || {
        assert!(st.upload_spans(&pr.base.held, &spans, None).unwrap() && ctx.finish().is_ok());
        st.note_active_synced();
    });
    assert!(!st.has_pending() && cnt() == (2, 0));
    let p = |r: &Runner<TinyDevice>| r.io_stage.borrow().has_pending();
    let dr = |r: &Runner<TinyDevice>| r.io_stage.borrow_mut().drain().is_ok();
    up_ov(&mut pr.io_stage.borrow_mut(), &pr.base.held);
    assert!(pr.run_eager((0, 0, 0), 0..1, false, false, None).is_ok() && cnt() == (0, 1));
    assert!(p(&pr) && dr(&pr));
    for lanes in [true, false] {
        ctx.state().lanes = lanes;
        let _ = (!lanes).then(|| pr.submit(0..1).unwrap());
        let exp = ctx.state().replays + usize::from(!lanes);
        up_ov(&mut pr.io_stage.borrow_mut(), &pr.base.held);
        ctx.state().lanes = lanes;
        assert!(pr.can_record(&(0..1)) == !lanes && pr.submit(0..1).is_ok() && cnt() == (0, 1));
        assert!(p(&pr) && dr(&pr) && !p(&pr) && cnt() == (1, 1) && ctx.state().replays == exp);
    }
    let (h, mut cs) = (&pr.base.held, IoStage::new(ctx));
    let u = |io: &mut IoStage<_>, off, b: &[u8]| io.upload_spans(h, &[(sl, off, b)], None).unwrap();
    let d = |io: &mut IoStage<_>, b: &mut [u8]| io.download_spans(h, &mut [(sl, 0, b)], None);
    let chk = |n| u(&mut st, 0, &r[..n]) && d(&mut st, &mut o[..n]).unwrap() && o[..n] == r[..n];
    assert!([P - 17, P, P + 123_457].into_iter().all(chk));
    arm(ctx, 0, 0);
    let np0 = ctx.state().pins;
    ctx.state().max_pin = 2 * M;
    assert!(st.cap() >= 8 << 20 && e(&mut cs, 8 * M) && e(&mut cs, 16 * M) && cs.cap() == 2 * M);
    assert!(u(&mut cs, 0, &r[..M]) && cnt() == (0, 0) && u(&mut cs, M, &r[M..4 * M]));
    assert!(cnt() == (0, 1) && d(&mut cs, &mut o[..4 * M]).unwrap() && o[..4 * M] == r[..4 * M]);
    let u0 = ctx.state().unpins;
    assert!(u(&mut cs, 0, &r[..M]) && cs.has_pending() && ctx.state().pins == np0 + 1);
    ctx.state().fail_finish = 1;
    drop(cs);
    ctx.state().max_pin = M / 2;
    assert!(!e(&mut IoStage::new(ctx), M) && ctx.state().unpins == u0);
}
