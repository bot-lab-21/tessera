//! Unit tests for mapped vs bulk device I/O parity.

use crate::bounded_compact::BoundedState;
use crate::bounded_io::{decode_row, encode_row, rotate_k_raw};
use crate::bounded_kv::{BoundedKvConfig, BoundedKvMode, BoundedKvPlan, GlobalKvLayer, RopeSpec};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use tessera_graph::{DType, Pairs, Role};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, Load, U32_FORM};
use tessera_lower::{KeptInfo, Plan, Slot};
use tessera_mem::Buffer;
use tessera_run::testing::{host, lockstep};
use tessera_run::{Base, Error as RunError, Held, KvBulkOp, Platform, Precision, Run};
use tessera_testkit::{TestBuf, max_abs_diff};

pub(super) const CAP: usize = 256;
pub(super) type Spec = (Option<RopeSpec>, bool);
type Count = Arc<AtomicUsize>;

pub(super) fn lcg_vec(x: u64, len: usize) -> Vec<f32> {
    let mut n = tessera_testkit::Noise(x);
    (0..len).map(|_| n.draw()).collect()
}

pub(super) fn rope((o, w, t): (usize, usize, usize), theta: f32, pairs: Pairs) -> RopeSpec {
    RopeSpec {
        offset: o,
        width: w,
        turned: t,
        theta,
        pairs,
        mrope: None,
    }
}

pub(super) fn small_cfg(mode: BoundedKvMode) -> BoundedKvConfig {
    let mut c = BoundedKvConfig::default();
    (c.mode, c.sinks, c.merged, c.window, c.slack) = (mode, 64, 64, 64, 64);
    c
}

pub(super) fn states(plan: BoundedKvPlan) -> (BoundedState, BoundedState) {
    let a = BoundedState::new(plan.clone(), 1);
    (a, BoundedState::new(plan, 1))
}

pub(super) fn fill_frame(states: [&mut BoundedState; 2], round: usize) {
    for s in states {
        (s.slots[0].t_frame, s.slots[0].t_true) = (CAP, CAP + round * 64);
    }
}

fn kv_layer(k: u32, v: u32, bias: usize, h: usize, d: usize, r: Option<RopeSpec>) -> GlobalKvLayer {
    GlobalKvLayer {
        k_kept: k,
        v_kept: v,
        kv_heads: h,
        k_head_dim: d,
        v_head_dim: d,
        bias_offset: bias,
        rope: r,
        readers: 1,
    }
}

pub(super) fn fixture(
    mode: BoundedKvMode,
    form: &'static dyn Load,
    (page_rows, h, d): (usize, usize, usize),
    specs: &[Spec],
) -> (Plan, BoundedKvPlan) {
    let (w, elems) = (h * d, CAP * h * d);
    let mk = |id, form, e| Slot {
        form,
        ..Slot::floats(id, e)
    };
    let info = KeptInfo {
        slots: 1,
        context: CAP as u32,
        width: w as u32,
        interleaved: false,
        page_rows: page_rows as u32,
        sparse: false,
        replicated: false,
        ring: false,
    };
    let (mut plan, mut bplan, mut k) =
        (Plan::default(), BoundedKvPlan::empty(small_cfg(mode)), 0u32);
    for (i, &(r, aliased)) in specs.iter().enumerate() {
        let v = k + u32::from(!aliased);
        bplan.layers.push(kv_layer(k, v, i * h, h, d, r));
        k = v + 1;
    }
    let n = k as usize;
    (plan.buffers, plan.zones, plan.kept_info) =
        (vec![form.bytes(elems); n], vec![0; n], vec![info; n]);
    plan.kept = (0..n as u32).map(|i| (i, mk(i, form, elems))).collect();
    if page_rows < CAP {
        let pages = CAP.div_ceil(page_rows);
        plan.table = Some(mk(n as u32, U32_FORM, pages));
        plan.buffers.push(pages * 4);
        plan.zones.push(0);
    }
    bplan.total_bias_heads = specs.len() * h;
    (plan, bplan)
}

pub(super) fn runner(plan: &Plan, mapped: bool) -> (Box<dyn Run>, Count, Count) {
    let (dl, ul) = (Arc::default(), Arc::default());
    let mut r = lockstep(plan.clone(), &host()).unwrap();
    *r.held_mut() = Held::default();
    let mut kept = plan.kept.iter().enumerate();
    let bind = |z, n, _| {
        let (mut bytes, slot) = (vec![0u8; n], kept.next());
        if let Some((i, (_, s))) = slot {
            let v = lcg_vec(100 + i as u64 * 17, CAP * plan.kept_info[i].width as usize);
            encode_row(&v, s.form.dtype(), &mut bytes);
        } else if plan.table.is_some() {
            for (p, row) in bytes.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                *row = ((n / 4 - 1 - p) as u32).to_le_bytes();
            }
        }
        let mut buf = TestBuf::new(bytes, mapped || slot.is_none());
        (buf.downloads, buf.uploads) = (Arc::clone(&dl), Arc::clone(&ul));
        Ok(Buffer::new(z, buf))
    };
    r.held_mut().bind(plan, bind).unwrap();
    (r, dl, ul)
}

pub(super) fn same(a: &dyn Run, b: &dyn Run, sa: &BoundedState, sb: &BoundedState) {
    for &(_, slot) in &a.plan().kept {
        assert_eq!(a.held().bytes(slot).unwrap(), b.held().bytes(slot).unwrap());
    }
    let f = |s: &BoundedState| {
        s.feed_port(Role::SlotBias, 1, 1, None)
            .ok()
            .map(|t| t.floats().unwrap().to_vec())
    };
    assert_eq!(
        (f(sa).is_some(), f(sa)),
        (sa.plan.config.uses_slot_bias(), f(sb))
    );
}

struct BulkRunner(Box<dyn Run>, bool, [usize; 3]);

macro_rules! fwd {
    ($($n:ident(&self $(, $b:ident: $bt:ty)*) -> $r:ty;)* ; $($m:ident(&mut self $(, $a:ident: $t:ty)*) -> $mr:ty;)*) => {
        $(fn $n(&self $(, $b: $bt)*) -> $r { self.0.$n($($b),*) })*
        $(fn $m(&mut self $(, $a: $t)*) -> $mr { self.0.$m($($a),*) })*
    };
}

impl Run for BulkRunner {
    fwd! {
        base(&self) -> &Base; device(&self) -> String; platform(&self) -> Platform; precision(&self) -> Precision;
        validate_plan(&self, p: &Plan) -> Result<(), RunError>; ;
        base_mut(&mut self) -> &mut Base; replan(&mut self, p: &Plan) -> Result<(), RunError>;
        submit(&mut self, s: std::ops::Range<usize>) -> Result<(), RunError>; repeat(&mut self, s: usize, t: usize) -> Result<f64, RunError>;
    }
    fn kv_bulk(&mut self, op: KvBulkOp<'_, '_>) -> Result<bool, RunError> {
        if !self.1 {
            return Ok(false);
        }
        match op {
            KvBulkOp::ProbeShift | KvBulkOp::Warmup => {}
            KvBulkOp::Download(spans) => {
                for (s, off, d) in spans {
                    self.2[1] += d.len();
                    self.0.held().download(*s, *off, d)?;
                }
            }
            KvBulkOp::Upload(spans) => {
                for &(s, off, src) in spans {
                    self.2[2] += src.len();
                    self.0.held_mut().upload_at(s, off, src)?;
                }
            }
            KvBulkOp::Shift(ops) => {
                self.2[0] += ops.len();
                for &(slot, dt, [w, h, hd, ro, rw, rt, adj], sc_f, src, dst) in ops {
                    let rb = w as usize * dt.bytes();
                    let (held, mut raw) = (self.0.held(), vec![0u8; src.len() * rb]);
                    for (j, &r) in src.iter().enumerate() {
                        held.download(slot, r as usize * rb, &mut raw[j * rb..(j + 1) * rb])?;
                    }
                    if rw > 0 && rt > 0 {
                        let p = [Pairs::Halves, Pairs::Adjacent][(adj != 0) as usize];
                        let spec = rope((ro as usize, rw as usize, rt as usize), 1.0, p);
                        let c2 = sc_f.as_chunks::<2>().0;
                        let sc: Vec<_> = c2.iter().map(|&[s, c]| (s, c)).collect();
                        let lay = kv_layer(0, 1, 0, h as usize, hd as usize, Some(spec));
                        rotate_k_raw(&mut raw, w as usize, dt, &lay, &spec, &sc);
                    }
                    let held = self.0.held_mut();
                    for (j, &r) in dst.iter().enumerate() {
                        held.upload_at(slot, r as usize * rb, &raw[j * rb..(j + 1) * rb])?;
                    }
                }
            }
        }
        Ok(true)
    }
}

#[test]
fn bulk_io_parity() {
    use {BoundedKvMode::*, Pairs::Halves};
    let (rp, mla) = (rope((0, 8, 4), 1e6, Halves), rope((8, 8, 4), 1e6, Halves));
    let layouts: [(usize, usize, &[Spec]); 3] = [
        (2, 8, &[(Some(rp), false)]),
        (1, 16, &[(Some(mla), true)]),
        (1, 16, &[(Some(mla), true), (None, true), (Some(rp), false)]),
    ];
    let cases: [(BoundedKvMode, &'static dyn Load, usize, bool); 11] = [
        (Streaming, F32_FORM, CAP, false),
        (Streaming, F32_FORM, 16, false),
        (Streaming, FP8_FORM, CAP, false),
        (Merge, F32_FORM, CAP, false),
        (Merge, BF16_FORM, CAP, false),
        (Merge, FP8_FORM, CAP, false),
        (Merge, F32_FORM, 16, false),
        (Streaming, BF16_FORM, CAP, true),
        (Streaming, BF16_FORM, 16, true),
        (Merge, BF16_FORM, CAP, true),
        (Merge, BF16_FORM, 16, true),
    ];
    for (h, d, specs) in layouts {
        for (mode, form, page_rows, bulk) in cases {
            let (plan, mut bplan) = fixture(mode, form, (page_rows, h, d), specs);
            if mode == Merge && form.name() == "bf16" && specs[0].1 {
                bplan.config.cos_norm_gate = Some(0.15);
            }
            let ((mut rm, _, _), (inner, dl, ul)) = (runner(&plan, true), runner(&plan, false));
            let (mut rb, (mut sm, mut sb)) = (BulkRunner(inner, bulk, [0; 3]), states(bplan));
            let n = plan.kept.len();
            assert_eq!(sm.global_bytes(&*rm), (n * plan.buffers[0]) as u64);
            let ok =
                specs.len() == 3 && mode == Streaming && form.name() == "f32" && page_rows == CAP;
            let pre = ok.then(|| [0, 1].map(|i| rm.held().bytes(plan.kept[i].1).unwrap()));
            for round in 0..2usize {
                [&dl, &ul].iter().for_each(|c| c.store(0, Relaxed));
                fill_frame([&mut sm, &mut sb], round);
                sm.compact_slot(rm.as_mut(), 0).unwrap();
                sb.compact_slot(&mut rb, 0).unwrap();
                if let Some(raw0) = pre.as_ref().filter(|_| round == 0) {
                    let a = [0, 1].map(|i| rm.held().bytes(plan.kept[i].1).unwrap());
                    assert_eq!(&a[1][4096..12288], &raw0[1][8192..16384]);
                    for r in 64..192 {
                        let (mut w, mut g) = ([0.0f32; 16], [0.0f32; 16]);
                        decode_row(&raw0[0][(r + 64) * 64..(r + 65) * 64], DType::F32, &mut w);
                        decode_row(&a[0][r * 64..(r + 1) * 64], DType::F32, &mut g);
                        assert_eq!(g[..8], w[..8]);
                        mla.rotate(&mut w, -64);
                        assert!(max_abs_diff(&g[8..], &w[8..]) < 1e-6);
                    }
                }
                if bulk {
                    let w = [[n, 0, 0], [n, n * [4096, 2048][round], n * 2048]];
                    assert_eq!(std::mem::take(&mut rb.2), w[(mode == Merge) as usize]);
                } else {
                    let p = (page_rows < CAP) as usize;
                    let dn = [1, [8, 12][(mode == Merge && round == 0) as usize]][p];
                    let io = (dl.swap(0, Relaxed), ul.swap(0, Relaxed));
                    assert_eq!(io, (n * dn, n * [1, 8][p]));
                }
                same(rm.as_ref(), &rb, &sm, &sb);
            }
        }
    }
    type Edit = fn(&mut Plan);
    let check_bad = |p: &Plan, b: &BoundedKvPlan, s, map, m, f: Edit| {
        let mut bp = b.clone();
        bp.config.mode = m;
        let mut r = runner(p, map).0;
        f(Arc::make_mut(&mut r.base_mut().plan));
        assert!(BoundedState::new(bp, 1).compact_slot(&mut *r, s).is_err());
    };
    let (p, b) = fixture(Merge, F32_FORM, (CAP, 1, 16), &[(Some(rp), false)]);
    let bad_m: [Edit; 7] = [
        |p| p.kept[0].1.offset = usize::MAX - 3,
        |p| (p.kept[0].1.offset, p.kept[0].1.len) = (4, 0),
        |p| p.kept[1].1 = p.kept[0].1,
        |p| p.kept[1].1.buffer = 99,
        |p| p.kept_info[0].context = 128,
        |p| (p.kept_info[0].interleaved, p.kept_info[0].slots) = (true, 0),
        |p| p.kept_info[0].width = 8,
    ];
    bad_m
        .into_iter()
        .for_each(|f| check_bad(&p, &b, 0, true, Merge, f));
    let short: Edit = |p| (p.kept[0].1.offset, p.kept[0].1.len) = (4, 1);
    check_bad(&p, &b, 0, true, Streaming, short);
    check_bad(&p, &b, 0, true, Streaming, bad_m[3]);
    check_bad(&p, &b, 0, false, Merge, bad_m[3]);
    for f in [(|p| p.kept_info.truncate(1)) as Edit, |p| {
        p.kept[1].1.len = usize::MAX
    }] {
        for map in [true, false] {
            check_bad(&p, &b, 0, map, Streaming, f);
            check_bad(&p, &b, 0, map, Merge, f);
        }
    }
    check_bad(&p, &b, usize::MAX, true, Merge, |_| {});
    let (pp, bp) = fixture(Merge, F32_FORM, (16, 1, 16), &[(Some(rp), false)]);
    for f in [
        (|p| p.table.as_mut().unwrap().len = 17) as Edit,
        |p| p.table.as_mut().unwrap().offset = usize::MAX - 3,
        |p| p.table.as_mut().unwrap().buffer = 99,
    ] {
        [true, false]
            .into_iter()
            .for_each(|m| check_bad(&pp, &bp, 0, m, Merge, f));
    }
    let (p, mut b) = fixture(Merge, F32_FORM, (CAP, 1, 16), layouts[2].2);
    b.layers[2].k_kept = 0;
    check_bad(&p, &b, 0, true, Merge, |_| {});
}
