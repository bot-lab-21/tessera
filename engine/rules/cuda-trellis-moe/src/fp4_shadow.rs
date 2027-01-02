//! Opt-in Blackwell boot-time FP4 shadow prefill rule for trellis MoE.

use crate::moe_decode::match_moe_chain;
use crate::{U32_MOST, cuda_rule, scale_accepts, scale_mode};
use tessera_cuda_mx4::mx4_source;
use tessera_device::io::x_accepts;
use tessera_device::trellis_form::global_experts;
use tessera_device::{Backend, needs, sm_arch};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Compute, Draft, Fp4ShadowArg, Kernel, Launch, Load, Needs, Read, ShadowFormat, Shape,
    SignSide, Source, Step, T, Tree, load_key, plan_target,
};

const MAX_EXP: usize = 1024;
const BK: usize = 32;
const THR: usize = 256;

tessera_lower::knob_table! {
    kernel "cuda_trellis_fp4_shadow" as ShadowMoeTune;
    enabled = 1, knob 0..=1;
    min_rows = 256, knob 16..=65536;
    min_rpe = 6, knob 0..=4096;
    w4a4 = 0, knob 0..=2;
    bm, knob 64..=128, unset;
    sort_blocks = 64, knob 1..=1024;
}

fn u32_out<K>(_: &K, f: &dyn Stored) -> bool {
    f.name() == "u32"
}

fn mx4_defs(w4a4: bool, extra: &[(&'static str, usize)]) -> Vec<(&'static str, usize)> {
    let mut d = vec![("DS41_MX4_NO_TMA", 1)];
    if w4a4 {
        d.extend([
            ("DS41_MX4_ONLY_W4A4", 1),
            ("DS41_MX4_NO_BN128", 1),
            ("DS41_MX4_NO_DMR_F32", 1),
        ]);
    } else {
        d.push(("DS41_MX4_NO_W4A4", 1));
    }
    d.extend_from_slice(extra);
    d
}

fn sh_arg(step: &Step, idx: [usize; 3], first: [usize; 2], sg: Option<(usize, SignSide)>) -> Arg {
    Arg::Fp4Shadow(Box::new(Fp4ShadowArg {
        format: ShadowFormat::Mxfp4p,
        weight: step.reads[idx[0]],
        su: Some(step.reads[idx[1]]),
        sv: Some(step.reads[idx[2]]),
        signs: sg.map(|(i, _)| step.reads[i]),
        su_first: first[0],
        sv_first: first[1],
        sign_side: sg.map_or(SignSide::None, |(_, s)| s),
    }))
}

fn packed_words(rows: usize, dim: usize, w4: bool) -> usize {
    rows * (dim / if w4 { 8 } else { 4 }) + (rows * (dim / BK)).div_ceil(4)
}

#[derive(Clone, Copy, Debug, Hash)]
enum PrepKind {
    Quant([usize; 2], bool, bool),
    Hist([usize; 4]),
    Prefix([usize; 5]),
    Scatter([usize; 4]),
}

impl PrepKind {
    fn spec(self) -> (&'static str, usize, usize, usize) {
        const Q: [&str; 4] = [
            "ds41_mx4_quant_bf16",
            "ds41_mx4_quant_f32",
            "ds41_mx4_quant4_bf16",
            "ds41_mx4_quant4_f32",
        ];
        match self {
            Self::Quant([r, k], f32_in, w4) => (
                Q[usize::from(f32_in) | (usize::from(w4) << 1)],
                THR,
                0,
                r * k,
            ),
            Self::Hist([_, _, r, _]) => ("ds41_mx4_sort_hist", THR, MAX_EXP * 4, r),
            Self::Prefix([c, sb, ..]) => ("ds41_mx4_sort_prefix", THR, MAX_EXP * 16, c * sb),
            Self::Scatter([_, _, r, _]) => ("ds41_mx4_sort_scatter", 32, MAX_EXP * 4, r),
        }
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.op.spec().0,
    sizes = [self.op.spec().3],
    work = self.op.spec().3,
    accepts = prep_accepts,
    emits = u32_out,
    needs = Needs { mxfp8_tile: matches!(self.op, PrepKind::Quant(..)), ..needs(Backend::Cuda, self.op.spec().2, self.op.spec().1) },
    order = Order::PerConfig,
    source = prep_source(self),
    launches = prep_launches,
    load = prep_load,
    load_key = load_key(self.op),
    shared,
    unproven,
)]
struct ShadowPrep {
    op: PrepKind,
}

fn prep_accepts(k: &ShadowPrep, input: usize, f: &dyn Stored) -> bool {
    match k.op {
        PrepKind::Quant(_, f32_in, _) => {
            input == 0 && f.name() == if f32_in { "f32" } else { "bf16" }
        }
        _ => f.name() == "u32",
    }
}

fn prep_source(k: &ShadowPrep) -> Source {
    let defs = match k.op {
        PrepKind::Quant(_, _, true) => mx4_defs(true, &[("DS41_MX4_W4A4_KIND", 0)]),
        _ => mx4_defs(
            false,
            &[("DS41_MX4_NO_BN128", 1), ("DS41_MX4_NO_DMR_F32", 1)],
        ),
    };
    tessera_device::cuda_source_with(mx4_source(), k.op.spec().0, defs)
}

fn prep_launches(k: &ShadowPrep, step: &Step) -> Vec<Launch> {
    let (r0, out) = (step.read(0), step.out());
    let (mut args, tail, gx): (Vec<Arg>, &[usize], usize) = match k.op {
        PrepKind::Quant([r, k], ..) => (vec![r0, out], &[r, k], (r * (k / BK) * 2).div_ceil(THR)),
        PrepKind::Hist([c, sb, r, first]) => (vec![r0, out], &[r, c, first, sb], sb),
        PrepKind::Prefix([c, sb, mt, ct, bm]) => {
            let (off, w) = (sb * c, step.write);
            let cap = off + c + 2 + if ct > 0 { 1 + 2 * mt } else { 0 };
            let a = vec![
                r0,
                out,
                Arg::at(w, off),
                Arg::at(w, off + c + 2),
                Arg::at(w, cap),
            ];
            (a, &[c, sb, bm], 1)
        }
        PrepKind::Scatter([c, sb, r, first]) => {
            let a = vec![r0, step.read(1), Arg::at(step.reads[1], sb * c), out];
            (a, &[r, c, first, sb], sb)
        }
    };
    args.extend(tail.iter().map(|&v| Arg::count(v)));
    vec![Launch {
        args,
        shape: Shape::grid((gx, 1), k.op.spec().1),
    }]
}

fn prep_load(k: &ShadowPrep, _: usize) -> Option<Load> {
    let g = k.op.spec().1;
    let (th, reads, wr) = match k.op {
        PrepKind::Quant([r, k], f32_in, w4a4) => {
            let (ib, qb) = (
                if f32_in { 4 } else { 2 } * r * k,
                if w4a4 { k / 2 } else { k } + k / BK,
            );
            (r * (k / BK) * 2, vec![ib as f64], (r * qb) as f64)
        }
        PrepKind::Hist([c, sb, r, _]) => (sb * g, vec![(4 * r) as f64], (4 * sb * c) as f64),
        PrepKind::Prefix([c, sb, mt, ..]) => {
            (g, vec![(4 * sb * c) as f64], (4 * (sb * c + 2 * mt)) as f64)
        }
        PrepKind::Scatter([c, sb, r, _]) => (
            sb * g,
            vec![(4 * r) as f64, (4 * sb * c) as f64],
            (4 * r) as f64,
        ),
    };
    Some(Load {
        threads: th,
        group: g,
        trips: 1.0,
        reads,
        written: wr,
        flight: 256.0,
        ..Load::default()
    })
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.down { "cuda_trellis_fp4_shadow_down" } else { "cuda_trellis_fp4_shadow_gu" },
    sizes = [self.dims[0], self.dims[1], self.dims[2]],
    work = self.dims[0] * self.dims[1] * self.dims[2] * (2 - usize::from(self.down)),
    accepts = mm_accepts,
    emits = mm_emits,
    needs = mm_needs(self),
    order = if self.down { Order::Any } else { Order::PerConfig },
    source = mm_source(self),
    launches = mm_launches,
    load = mm_load,
    load_key = load_key((self.down, self.dims, self.grid, self.firsts, self.cfg, self.lim_bits, self.forms[0].name(), self.forms[1].name())),
    unproven,
)]
struct ShadowMm {
    down: bool,
    dims: [usize; 3],
    grid: [usize; 5],
    firsts: [usize; 4],
    cfg: u32,
    lim_bits: u32,
    forms: [&'static dyn Stored; 2],
}

fn mm_accepts(k: &ShadowMm, input: usize, f: &dyn Stored) -> bool {
    let (sc, hs, sbf) = (
        (k.cfg >> 2) & 0xff,
        (k.cfg >> 10) & 1 != 0,
        (k.cfg >> 11) & 1 != 0,
    );
    match (k.down, input) {
        (_, 0) | (true, 5 | 6) | (false, 7 | 8) => f.name() == "u32",
        (_, 1) => f.name() == k.forms[0].name(),
        (_, 2) => scale_accepts(sc, 0, f),
        (_, 3) => scale_accepts(sc, 2, f),
        (true, 4) => x_accepts((k.cfg >> 12) & 1 != 0, f),
        (false, 4) => f.name() == k.forms[1].name(),
        (false, 5) => scale_accepts(sc, 4, f),
        (false, 6) => scale_accepts(sc, 6, f),
        (true, 7) | (false, 9) if hs => x_accepts(sbf, f),
        _ => false,
    }
}

fn mm_emits(k: &ShadowMm, f: &dyn Stored) -> bool {
    f.name() == if k.down { k.forms[1].name() } else { "u32" }
}

fn mm_threads(k: &ShadowMm) -> usize {
    match (k.down, k.cfg & 3 != 0) {
        (true, _) => [256, 512][usize::from(k.dims[1].is_multiple_of(256))],
        (false, true) => (k.grid[2] / 32) * 128,
        (false, false) => 512,
    }
}

fn mm_needs(k: &ShadowMm) -> Needs {
    let (w4, bm, bn256) = (k.cfg & 3, k.grid[2] == 64, k.dims[1].is_multiple_of(256));
    let sm = if k.down {
        match (w4 == 1, bn256, bm) {
            (true, true, true) => 44_544,
            (true, true, false) => 79_872,
            (true, false, true) => 40_192,
            (true, false, false) => 36_352,
            (false, true, _) => 99_328,
            (false, false, _) => 49_408,
        }
    } else {
        match (w4 != 0, bm) {
            (true, true) => 44_032,
            (true, false) => 79_104,
            (false, true) => 82_432,
            (false, false) => 99_328,
        }
    };
    Needs {
        mxfp8_tile: true,
        dynamic_shared: sm,
        ..needs(Backend::Cuda, 0, mm_threads(k))
    }
}

fn mm_source(k: &ShadowMm) -> Source {
    const DM: [&str; 8] = [
        "ds41_mx4_dmr128p_sq",
        "ds41_mx4_dmr128p_sq_f32",
        "ds41_mx4_dmr256p_sq",
        "ds41_mx4_dmr256p_sq_f32",
        "ds41_mx4_dm4_128p_sq_bf16",
        "ds41_mx4_dm4_128p_sq_f32",
        "ds41_mx4_dm4_256p_sq_bf16",
        "ds41_mx4_dm4_256p_sq_f32",
    ];
    const GU: [&str; 3] = [
        "ds41_mx4_guq_bn128p",
        "ds41_mx4_gu4_bn128p_q4",
        "ds41_mx4_gu4_bn128p_q8",
    ];
    let (w4, bm, f32o, bn256) = (
        k.cfg & 3,
        k.grid[2],
        k.forms[1].name() == "f32",
        k.dims[1].is_multiple_of(256),
    );
    let (entry, use_w4, kind, out4, f32_d, sq) = if k.down {
        let idx = (usize::from(w4 == 1) << 2) | (usize::from(bn256) << 1) | usize::from(f32o);
        (DM[idx], w4 == 1, 2, 1, usize::from(f32o), 1)
    } else {
        (
            GU[(w4 as usize).min(2)],
            w4 != 0,
            1,
            usize::from(w4 == 1),
            0,
            0,
        )
    };
    let defs = if use_w4 {
        mx4_defs(
            true,
            &[
                ("DS41_MX4_W4A4_KIND", kind),
                ("DS41_MX4_W4A4_BM", bm),
                ("DS41_MX4_W4A4_PLANAR", 1),
                ("DS41_MX4_W4A4_OUT4", out4),
                ("DS41_MX4_W4A4_F32", f32_d),
                ("DS41_MX4_W4A4_SQ", sq),
            ],
        )
    } else {
        let mut d = if k.down {
            let f = [("DS41_MX4_NO_DMR_F32", 1), ("DS41_MX4_ONLY_DMR_F32", 1)][usize::from(f32o)];
            mx4_defs(false, &[("DS41_MX4_NO_BN128", 1), f])
        } else {
            mx4_defs(
                false,
                &[
                    ("DS41_MX4_ONLY_BN128", 1),
                    ("DS41_MX4_BN128_PLANAR", 1),
                    ("DS41_MX4_NO_DMR_F32", 1),
                ],
            )
        };
        if bm == 64 {
            d.push((
                ["DS41_MX4_GU_BM", "DS41_MX4_DMR_BM"][usize::from(k.down)],
                64,
            ));
        }
        d
    };
    tessera_device::cuda_source_with(mx4_source(), entry, defs)
}

fn mm_launches(k: &ShadowMm, step: &Step) -> Vec<Launch> {
    let ([rows, n, kv], [count, rep, bm, max_t, sb], w4) = (k.dims, k.grid, k.cfg & 3);
    let (off, has_sg) = (sb * count, (k.cfg >> 10) & 1 != 0);
    if !k.down {
        let xs = (rows / rep) * (kv / if w4 != 0 { 8 } else { 4 });
        let os = rows * (n / if w4 == 1 { 8 } else { 4 });
        let sg = has_sg.then_some((9, SignSide::Input));
        let lim = f32::from_bits(k.lim_bits);
        let mut args = vec![
            step.read(0),
            Arg::at(step.reads[0], xs),
            sh_arg(step, [1, 2, 3], [k.firsts[0], k.firsts[2]], sg),
            sh_arg(step, [4, 5, 6], [k.firsts[1], k.firsts[3]], sg),
            Arg::at(step.reads[7], off),
            step.read(8),
            Arg::at(step.reads[7], off + count + 2),
            step.out(),
            Arg::at(step.write, os),
        ];
        args.extend([n, kv, n, rep].map(Arg::count));
        args.push(Arg::value(&lim));
        return vec![Launch {
            args,
            shape: Shape::grid((n / 128, max_t), mm_threads(k)),
        }];
    }
    let (out_rows, xs, need_cap) = (
        rows / rep,
        rows * (kv / if w4 == 1 { 8 } else { 4 }),
        w4 != 1 && rows > bm,
    );
    let meta = if need_cap {
        off + count + 3 + 2 * max_t
    } else {
        off + count + 2
    };
    let down = sh_arg(
        step,
        [1, 2, 3],
        [k.firsts[0], k.firsts[1]],
        has_sg.then_some((7, SignSide::Output)),
    );
    let g_bf16 = usize::from((k.cfg >> 12) & 1 != 0);
    let mk = |k_arg, r_arg| {
        let mut a = vec![
            step.read(0),
            Arg::at(step.reads[0], xs),
            down.clone(),
            step.read(4),
            Arg::at(step.reads[5], off),
            step.read(6),
            Arg::at(step.reads[5], meta),
            step.out(),
        ];
        a.extend([n, k_arg, n, 0, r_arg, g_bf16, rep].map(Arg::count));
        a.extend([step.read(4), Arg::count(0)]);
        if w4 != 1 {
            a.extend([0, out_rows, out_rows].map(Arg::count));
        }
        a
    };
    let v4 = (out_rows * n) >> if k.forms[1].name() == "f32" { 2 } else { 3 };
    let bn = if n.is_multiple_of(256) { 256 } else { 128 };
    let yt = if need_cap {
        count + rows.div_ceil(1024)
    } else {
        max_t
    };
    vec![
        Launch {
            args: mk(out_rows, 0),
            shape: Shape::grid((v4.div_ceil(THR), 1), THR),
        },
        Launch {
            args: mk(kv, 1),
            shape: Shape::grid((n / bn, yt), mm_threads(k)),
        },
    ]
}

fn mm_load(k: &ShadowMm, _: usize) -> Option<Load> {
    let ([rows, n, kv], [count, rep, bm, ..], w4) = (k.dims, k.grid, k.cfg & 3);
    let (act, wr, th) = (count.min(rows), (kv / 32) * 17, mm_threads(k));
    let (bn, wm, xr_rows, x_w4, wr_out) = if k.down {
        (
            if n.is_multiple_of(256) { 256 } else { 128 },
            1,
            rows,
            w4 == 1,
            k.forms[1].bytes((rows / rep) * n),
        )
    } else {
        (
            128,
            2,
            rows / rep,
            w4 != 0,
            rows * (if w4 == 1 { n / 2 } else { n } + n / BK),
        )
    };
    let xr = if x_w4 { kv / 2 } else { kv } + kv / BK;
    let mut load = Load {
        threads: (n / bn) * rows.div_ceil(bm).max(act) * th,
        group: th,
        trips: (kv / BK) as f64,
        reads: vec![(wm * act * n * wr) as f64, (xr_rows * xr) as f64],
        written: wr_out as f64,
        flight: 1024.0,
        ..Load::default()
    };
    (load.trip.loads, load.trip.width, load.trip.fresh) = (1.0, 16.0, 1.0);
    Some(load)
}

/// Lowers routed trellis MoE prefill onto boot-time `mxfp4p` shadows.
fn propose_shadow(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if tree.prefill_shadow.is_off() || !sm_arch(&tree.chip).is_some_and(|v| v >= 120) {
        return None;
    }
    let m = match_moe_chain(tree, at)?;
    let (g, u, d, out_f) = (&m.gate, &m.up, &m.down, tree.node(at).form);
    if m.compute != Compute::Bf16
        || !matches!(out_f.name(), "bf16" | "f32")
        || !(1..=MAX_EXP).contains(&d.count)
        || m.total_rows as u64 > U32_MOST
        || d.k != g.n
        || [g.k, g.n, d.n].iter().any(|x| !x.is_multiple_of(128))
    {
        return None;
    }
    let lim = match (g.post, u.post) {
        (2, 0) => 0.0f32,
        (7, 6) if (g.cap - u.cap).abs() <= 1e-6 => g.cap,
        _ => return None,
    };
    let tgt = plan_target(tree, m.rows);
    let tune = ShadowMoeTune::at(&tree.knobs, tgt);
    let (ex, w4) = (
        global_experts(tree, m.down_reads[1], d.count),
        tune.w4a4() as u32,
    );
    // Guard sm_121 W4A4 MoE shadows below BM=128.
    let no_rpe = tree
        .knobs
        .lookup_at("cuda_trellis_fp4_shadow", "min_rpe", &tgt)
        .is_none();
    let min_rpe = if w4 != 0 && sm_arch(&tree.chip) == Some(121) && no_rpe {
        tune.min_rpe().max(48)
    } else {
        tune.min_rpe()
    };
    if tune.enabled() == 0
        || m.rows < tune.min_rows()
        || m.total_rows < ex.saturating_mul(min_rpe)
        || (w4 != 1 && d.k > 576)
    {
        return None;
    }
    let bm = match tune.bm() {
        Some(v) if v < 128 => 64,
        Some(_) => 128,
        None if m.total_rows < d.count.saturating_mul(49) => 64,
        None => 128,
    };
    let (sb, c, tr) = (tune.sort_blocks(), d.count, m.total_rows);
    let max_t = c + tr.div_ceil(bm);
    let cap_t = if w4 != 1 && tr > bm {
        c + tr.div_ceil(1024)
    } else {
        0
    };
    let extra = if cap_t > 0 { 1 + 2 * cap_t } else { 0 };
    let (gr, ur, dr) = (&m.gate_reads, &m.up_reads, &m.down_reads);
    let sm = |t: T, sh: u32| scale_mode(tree.node(t).form.name()) << sh;
    let gu_sc = sm(gr[3], 0) | sm(gr[4], 2) | sm(ur[3], 4) | sm(ur[4], 6);
    let dn_sc = sm(dr[3], 0) | sm(dr[4], 2);
    let mut gu_r = vec![Read::Draft(0)];
    gu_r.extend([gr[1], gr[3], gr[4], ur[1], ur[3], ur[4]].map(Read::Node));
    gu_r.extend([Read::Draft(2), Read::Draft(3)]);
    let (hi, ib) = m.signs_in.map_or((false, false), |(v, b)| {
        gu_r.push(Read::Node(v));
        (true, b)
    });
    let mut dn_r = vec![Read::Draft(4)];
    dn_r.extend([dr[1], dr[3], dr[4], m.w_t].map(Read::Node));
    dn_r.extend([Read::Draft(2), Read::Draft(3)]);
    let (ho, ob) = if d.post == 1 {
        dn_r.push(Read::Node(dr[5]));
        (true, d.o_bf16)
    } else {
        (false, false)
    };
    let cfg = |sc, hs, sbf, gb| {
        w4 | (sc << 2) | (u32::from(hs) << 10) | (u32::from(sbf) << 11) | (u32::from(gb) << 12)
    };
    let gu = ShadowMm {
        down: false,
        dims: [tr, g.n, g.k],
        grid: [c, g.repeat, bm, max_t, sb],
        firsts: [g.su_first, u.su_first, g.sv_first, u.sv_first],
        cfg: cfg(gu_sc, hi, ib, false),
        lim_bits: lim.to_bits(),
        forms: [g.form, u.form],
    };
    let dn = ShadowMm {
        down: true,
        dims: [tr, m.out_dim, d.k],
        grid: [c, m.k_top, bm, max_t, sb],
        firsts: [d.su_first, d.sv_first, 0, 0],
        cfg: cfg(dn_sc, ho, ob, tree.node(m.w_t).form.name() == "bf16"),
        lim_bits: 0,
        forms: [d.form, out_f],
    };
    let p = |op| ShadowPrep { op };
    let q_op = PrepKind::Quant([m.rows, g.k], !m.x_bf16, w4 != 0);
    let (h_op, s_op) = (
        PrepKind::Hist([c, sb, tr, d.first]),
        PrepKind::Scatter([c, sb, tr, d.first]),
    );
    let px_op = PrepKind::Prefix([c, sb, max_t, cap_t, bm]);
    Some(vec![
        Draft::new(
            p(q_op),
            [Read::Node(m.x_in)],
            packed_words(m.rows, g.k, w4 != 0),
        ),
        Draft::new(p(h_op), [Read::Node(dr[2])], sb * c),
        Draft::new(
            p(px_op),
            [Read::Draft(1)],
            sb * c + c + 3 + 2 * max_t + extra,
        ),
        Draft::new(p(s_op), [Read::Node(dr[2]), Read::Draft(2)], tr),
        Draft::new(gu, gu_r, packed_words(tr, g.n, w4 == 1)),
        Draft::new(dn, dn_r, m.rows * m.out_dim),
    ])
}

cuda_rule!("cuda_trellis_fp4_shadow", propose_shadow);
