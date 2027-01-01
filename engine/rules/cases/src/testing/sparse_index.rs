//! Shared graph builder and timing for sparse index tests.

use super::has_step;
use super::metal::advance;
use tessera_graph::{DType, Dim, DimExpr, EntryKind, Graph, Port, Role, SparseIndex, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, FP8_FORM, NVFP4_FORM};
use tessera_lower::kept::{Dense, Layout, PAGED16, Ring};
use tessera_lower::{Device, Pins, Settings, lower};
use tessera_run::open;
use tessera_testkit::Noise;
use tessera_trace::DimName::{self, Context, HeadDim, Heads, Rows, Seqs};
use tessera_trace::Model;

const IH: DimName = DimName::named("Ih");
const ID: DimName = DimName::named("Id");
const KD: DimName = DimName::named("Kd");
const APPEND_ROWS: DimName = DimName::named("AppendRows");

/// Candidate list layout: blocks placed at `off`, rest empty.
#[derive(Clone, Copy, Debug)]
struct Cand {
    stride: usize,
    off: usize,
    blocks: &'static [u32],
}

/// Score pattern for generated inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Random,
    Ties,
    Mixed,
    Negative,
}

/// One sparse index test case.
#[derive(Clone, Copy, Debug)]
pub struct Case {
    seqs: usize,
    rows: usize,
    ctx: usize,
    ih: usize,
    id: usize,
    ratio: usize,
    topk: u32,
    ctopk: u32,
    bs: u32,
    pub ragged: bool,
    cand: Option<Cand>,
    pub(super) kind: Kind,
    bad_slot: bool,
    bad_pos: bool,
    bf16_vals: bool,
    act_bf16: bool,
}

impl Default for Case {
    fn default() -> Self {
        Self {
            seqs: 1,
            rows: 1,
            ctx: 1,
            ih: 2,
            id: 8,
            ratio: 1,
            topk: 512,
            ctopk: 0,
            bs: 8,
            ragged: true,
            cand: None,
            kind: Kind::Random,
            bad_slot: false,
            bad_pos: false,
            bf16_vals: false,
            act_bf16: false,
        }
    }
}

impl Case {
    /// Dense case with `ctx` columns.
    pub fn dense(ctx: usize) -> Self {
        Self {
            ragged: false,
            ctx,
            ..Self::default()
        }
    }

    /// Ragged case with `rows` rows.
    pub fn ragged(ctx: usize, rows: usize) -> Self {
        Self {
            ctx,
            rows,
            ..Self::default()
        }
    }

    /// Candidate mode with `blocks` at the default layout.
    pub fn cand(ctx: usize, blocks: &'static [u32]) -> Self {
        let cand = Some(Cand {
            stride: 2560,
            off: 512,
            blocks,
        });
        Self {
            ctx,
            cand,
            ..Self::default()
        }
    }

    pub fn ratio(mut self, ratio: usize) -> Self {
        self.ratio = ratio;
        self
    }

    pub fn rows(mut self, rows: usize) -> Self {
        self.rows = rows;
        self
    }

    pub fn seqs(mut self, seqs: usize) -> Self {
        self.seqs = seqs;
        self
    }

    pub fn ctopk(mut self, ctopk: u32) -> Self {
        self.ctopk = ctopk;
        self
    }

    pub fn kind(mut self, kind: Kind) -> Self {
        self.kind = kind;
        self
    }

    pub fn bad(mut self, slot: bool, pos: bool) -> Self {
        self.bad_slot = slot;
        self.bad_pos = pos;
        self
    }

    pub fn dims(mut self, ih: usize, id: usize) -> Self {
        self.ih = ih;
        self.id = id;
        self
    }

    pub fn bs(mut self, bs: u32) -> Self {
        self.bs = bs;
        self
    }

    pub fn bf16(mut self, act: bool) -> Self {
        self.bf16_vals = true;
        self.act_bf16 = act;
        self
    }
}

fn port(dims: Vec<DimExpr>, dt: DType) -> Port {
    Port {
        role: Role::Tokens,
        ty: TensorType::new(dims, dt),
    }
}

fn fill_k(
    rows: &mut [f32],
    width: usize,
    klen: usize,
    ratio: usize,
    ctx: usize,
    seqs: usize,
    dense: bool,
) {
    for s in 0..seqs {
        for j in 0..klen {
            let pos = if dense {
                j * ratio + ratio - 1
            } else {
                j * ratio
            };
            let base = (s * ctx + pos) * width;
            let v = if j < klen / 2 { 2.0 } else { 1.0 };
            rows[base..base + width].fill(v);
        }
    }
}

fn snap_bf16(t: Tensor) -> Tensor {
    let shape = t.shape.clone();
    let vals = t.floats().unwrap();
    let packed = BF16_FORM.pack(vals);
    let rounded: Vec<f32> = (0..vals.len())
        .map(|i| BF16_FORM.unpack(&packed, i))
        .collect();
    Tensor::f32(shape, rounded)
}

fn make_qwk(
    case: &Case,
    seed: u64,
    q_shape: Vec<usize>,
    w_shape: Vec<usize>,
    k_shape: Vec<usize>,
) -> [Tensor; 3] {
    let (seqs, ctx, ratio) = (case.seqs, case.ctx, case.ratio);
    let klen = ctx / ratio;
    let kd = *k_shape.last().unwrap();
    let dense = q_shape.len() == 4;
    let mut draws = Noise(seed);
    let mut q = draws.tensor(q_shape.clone());
    let mut w = draws.tensor(w_shape.clone());
    let mut k = draws.tensor(k_shape.clone());
    if case.kind != Kind::Random {
        let qn = q_shape.iter().product();
        q = Tensor::f32(q_shape.clone(), vec![1.0; qn]);
        let wv = if case.kind == Kind::Negative {
            -1.0
        } else {
            1.0
        };
        let wn = w_shape.iter().product();
        w = Tensor::f32(w_shape.clone(), vec![wv; wn]);
        let kn = k_shape.iter().product();
        let mut kv = vec![1.0f32; kn];
        if case.kind != Kind::Ties {
            fill_k(&mut kv, kd, klen, ratio, ctx, seqs, dense);
        }
        k = Tensor::f32(k_shape, kv);
    }
    if case.bf16_vals {
        [snap_bf16(q), snap_bf16(w), snap_bf16(k)]
    } else {
        [q, w, k]
    }
}

fn cand_tensor(shape: Vec<usize>, rows: usize, c: Cand) -> Tensor {
    let mut data = vec![u32::MAX; rows * c.stride];
    for r in 0..rows {
        for (i, &blk) in c.blocks.iter().enumerate() {
            data[r * c.stride + c.off + i] = blk;
        }
    }
    Tensor::u32(shape, data)
}

/// Builds only the graph and lower sizes for `case`.
pub fn graph(case: &Case) -> (Graph, Vec<(DimName, u64)>) {
    let (seqs, rows, ctx, ratio) = (case.seqs, case.rows, case.ctx, case.ratio);
    let (ih, id) = (case.ih, case.id);
    let kd = id / ratio;
    let mut dims = vec![
        Dim::fixed(Seqs, seqs as u64),
        Dim::fixed(Heads, 1),
        Dim::fixed(HeadDim, 1),
        Dim::fixed(IH, ih as u64),
        Dim::fixed(ID, id as u64),
        Dim::fixed(KD, kd as u64),
    ];
    let mut sizes = Vec::new();
    if case.ragged {
        dims.push(Dim::bounded(Context, ctx as u64));
        dims.push(Dim::bounded(Rows, rows as u64));
        dims.push(Dim::bounded(APPEND_ROWS, (seqs * ctx) as u64));
        sizes.extend([
            (Rows, rows as u64),
            (Context, ctx as u64),
            (APPEND_ROWS, (seqs * ctx) as u64),
        ]);
    } else {
        dims.push(Dim::fixed(Context, ctx as u64));
    }
    let m = Model::new(dims);
    let cfg = SparseIndex {
        ratio: ratio as u32,
        topk: case.topk,
        cand_topk: case.ctopk,
        block_size: case.bs,
        cand_off: case.cand.map_or(0, |c| c.off as u32),
        has_cand: false,
        ragged: case.ragged,
    };
    let g = if case.ragged {
        let mut ports = vec![
            port(vec![Rows.into(), IH.into(), ID.into()], DType::F32),
            port(vec![Rows.into(), IH.into()], DType::F32),
            port(vec![APPEND_ROWS.into(), KD.into()], DType::F32),
        ];
        if let Some(c) = case.cand {
            ports.push(port(
                vec![Rows.into(), (c.stride as u64).into()],
                DType::U32,
            ));
        }
        for _ in 0..2 {
            ports.push(port(vec![APPEND_ROWS.into()], DType::U32));
        }
        for _ in 0..2 {
            ports.push(port(vec![Rows.into()], DType::U32));
        }
        let ins = m.entry_many(EntryKind::Step, &ports);
        let q_in = if case.act_bf16 {
            ins[0].scale(1.0)
        } else {
            ins[0].clone()
        };
        let w_in = if case.act_bf16 {
            ins[1].scale(1.0)
        } else {
            ins[1].clone()
        };
        let kept = m.kept(TensorType::new([Seqs, Context, KD], DType::F32));
        let k_all = ins[2].append(
            &kept,
            [
                &ins[3 + usize::from(case.cand.is_some())],
                &ins[4 + usize::from(case.cand.is_some())],
            ],
        );
        let b = 3 + usize::from(case.cand.is_some());
        let cand = case.cand.map(|_| &ins[3]);
        let out = m.sparse_index(
            cfg,
            [&q_in, &w_in, &k_all],
            cand,
            Some([&ins[b + 2], &ins[b + 3]]),
        );
        m.finish([(Role::Tokens, &out)])
    } else {
        let mut ports = vec![
            port(
                vec![Seqs.into(), Context.into(), IH.into(), ID.into()],
                DType::F32,
            ),
            port(vec![Seqs.into(), Context.into(), IH.into()], DType::F32),
            port(vec![Seqs.into(), Context.into(), ID.into()], DType::F32),
        ];
        if let Some(c) = case.cand {
            ports.push(port(
                vec![Seqs.into(), Context.into(), (c.stride as u64).into()],
                DType::U32,
            ));
        }
        let ins = m.entry_many(EntryKind::Forward, &ports);
        let q_in = if case.act_bf16 {
            ins[0].scale(1.0)
        } else {
            ins[0].clone()
        };
        let w_in = if case.act_bf16 {
            ins[1].scale(1.0)
        } else {
            ins[1].clone()
        };
        let cand = case.cand.map(|_| &ins[3]);
        let out = m.sparse_index(cfg, [&q_in, &w_in, &ins[2]], cand, None);
        m.finish([(Role::Tokens, &out)])
    };
    (g, sizes)
}

/// Builds the graph, inputs and lower sizes for `case`.
pub fn build(case: &Case) -> (Graph, Vec<Tensor>, Vec<(DimName, u64)>) {
    let (seqs, rows, ctx, ratio) = (case.seqs, case.rows, case.ctx, case.ratio);
    let (ih, id) = (case.ih, case.id);
    let kd = id / ratio;
    let (g, sizes) = graph(case);
    let mut inputs = Vec::new();
    if case.ragged {
        let [q, w, k] = make_qwk(
            case,
            (9001 + rows + ctx) as u64,
            vec![rows, ih, id],
            vec![rows, ih],
            vec![seqs * ctx, kd],
        );
        inputs.extend([q, w, k]);
        if let Some(c) = case.cand {
            inputs.push(cand_tensor(vec![rows, c.stride], rows, c));
        }
        let mut sl_a = Vec::new();
        let mut ps_a = Vec::new();
        for s in 0..seqs {
            for p in 0..ctx {
                sl_a.push(s as u32);
                ps_a.push(p as u32);
            }
        }
        let mut sl_b: Vec<u32> = (0..rows).map(|r| (r % seqs) as u32).collect();
        let mut ps_b: Vec<u32> = (0..rows).map(|r| (ctx - rows + r) as u32).collect();
        if case.bad_slot {
            sl_b[0] = seqs as u32;
        }
        if case.bad_pos {
            let last = rows - 1;
            ps_b[last] = ctx as u32;
        }
        inputs.extend([
            Tensor::u32(vec![seqs * ctx], sl_a),
            Tensor::u32(vec![seqs * ctx], ps_a),
            Tensor::u32(vec![rows], sl_b),
            Tensor::u32(vec![rows], ps_b),
        ]);
    } else {
        let [q, w, k] = make_qwk(
            case,
            (9001 + ctx) as u64,
            vec![seqs, ctx, ih, id],
            vec![seqs, ctx, ih],
            vec![seqs, ctx, id],
        );
        inputs.extend([q, w, k]);
        if let Some(c) = case.cand {
            inputs.push(cand_tensor(vec![seqs, ctx, c.stride], seqs * ctx, c));
        }
    }
    (g, inputs, sizes)
}

/// Checks exact id parity against the interpreter.
pub fn check(case: &Case, settings: &Settings) {
    let (g, inputs, sizes) = build(case);
    let mut store = Store::default();
    let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap()[0]
        .indices()
        .unwrap();
    let dev = Device::guess(settings).favoring("sparse_index_metal");
    let plan = lower(&g, 0, &sizes, &dev).unwrap();
    assert!(has_step(&plan, "ds_sel_metal"), "case {case:?}");
    let mut runner = None;
    let got = advance(&mut runner, plan, settings, None, &inputs).remove(0);
    assert_eq!(got.indices().unwrap(), want, "case {case:?}");
}

/// Checks Metal 4 scorer + selector parity across modes and layouts.
pub fn check_tx_suite(settings: &Settings) {
    let pins_f32 = Pins::default();
    let pins_kbf = Pins::default().kept(BF16_FORM);
    let mut pins_all = Pins::default().kept(BF16_FORM);
    pins_all.activations = BF16_FORM;

    let layouts: [&'static dyn Layout; 3] = [&Dense, &Ring, &PAGED16];
    for layout in layouts {
        for (pins, act) in [
            (pins_f32.clone(), false),
            (pins_kbf.clone(), false),
            (pins_all.clone(), true),
        ] {
            for rows in [1usize, 7, 64] {
                let c_a = Case::ragged(256, rows).dims(32, 128).bs(8).bf16(act);
                let c_b = Case::ragged(256, rows)
                    .dims(32, 128)
                    .ratio(2)
                    .bs(1)
                    .bf16(act);
                let c_c = Case::cand(256, &[3, u32::MAX, 1, 7])
                    .rows(rows)
                    .dims(32, 128)
                    .bf16(act);
                for c in [c_a, c_b, c_c] {
                    // #4708: Ring splits compressed rows across wraps, so ratio>1 declines.
                    if c.ratio > 1 && layout.name() == "ring" {
                        continue;
                    }
                    check_tx(&c, settings, pins.clone(), layout);
                }
            }
        }
    }
    for c in [
        Case::cand(70, &[8, 0]).dims(32, 128).bf16(false),
        Case::cand(256, &[1, 100000]).dims(32, 128).bf16(false),
        Case::ragged(128, 7)
            .dims(32, 128)
            .bad(true, false)
            .bf16(false),
        Case::ragged(128, 7)
            .dims(32, 128)
            .bad(false, true)
            .bf16(false),
        Case::dense(128).dims(32, 128).bf16(false),
        Case::dense(128).dims(32, 128).ratio(2).bs(1).bf16(false),
    ] {
        check_tx(&c, settings, pins_kbf.clone(), &Dense);
    }
}

/// Checks Metal 4 scorer + selector parity for `case`.
pub fn check_tx(case: &Case, settings: &Settings, pins: Pins, layout: &'static dyn Layout) {
    let mut dev = Device::guess(settings)
        .pinned(pins)
        .favoring("ds_score_metal");
    if !dev.platform.limits.tensor_ops || !dev.platform.limits.msl_bfloat {
        return;
    }
    dev.kept = layout;
    let (g, inputs, sizes) = build(case);
    let mut store = Store::default();
    let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap()[0]
        .indices()
        .unwrap();
    let plan = lower(&g, 0, &sizes, &dev).unwrap();
    assert!(has_step(&plan, "ds_score_metal"), "case {case:?}");
    assert!(has_step(&plan, "ds_sel_metal"), "case {case:?}");
    let mut runner = None;
    let got = advance(&mut runner, plan, settings, None, &inputs).remove(0);
    assert_eq!(got.indices().unwrap(), want, "case {case:?}");
}

/// Times the select kernel per launch, in microseconds.
pub fn time(case: &Case, settings: &Settings, ours: bool, runs: usize) -> f64 {
    let (g, inputs, sizes) = build(case);
    let dev = Device::guess(settings);
    let dev = if ours {
        dev.favoring("sparse_index_metal")
    } else {
        dev.without("sparse_index_metal")
    };
    let plan = lower(&g, 0, &sizes, &dev).unwrap();
    let name = if ours {
        "ds_sel_metal"
    } else if case.ragged {
        "ds_idx_sel_rows"
    } else {
        "ds_idx_sel"
    };
    let mut runner = open(plan, settings).unwrap();
    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
    for _ in 0..2 {
        runner.run(&views).unwrap();
    }
    runner.profiling(true);
    for _ in 0..runs {
        runner.run(&views).unwrap();
    }
    let prof = runner.take_profile().unwrap();
    let prefix = format!("{name} ");
    let s = prof
        .spent
        .iter()
        .find(|(k, _)| k.as_str() == name || k.starts_with(&prefix))
        .map(|(_, v)| v)
        .unwrap_or_else(|| panic!("no {name} in {:?}", prof.spent.keys().collect::<Vec<_>>()));
    s.seconds / s.count as f64 * 1e6
}

/// Checks quantized KV (`fp8`, `nvfp4_g16`) lowering and optional Metal parity.
pub fn check_qkv(base: &Device, set: Option<&Settings>) {
    let (sm, sl, b8) = ("ds_score_metal", "ds_sel_metal", "ds_score_metal_bq8");
    let r = |n, m| Case::ragged(n, m).dims(32, 128).bs(8).bf16(true);
    let ca = Case::cand(4096, &[3, 1, 7]).rows(4).dims(32, 128);
    for (kv, wk, ov) in [(FP8_FORM, "fp8", 85), (NVFP4_FORM, "nvfp4_g16", 70)] {
        let p0 = Pins::default().kept(kv).activations(BF16_FORM);
        for (lay, bq, c, ex) in [
            (&Dense as &dyn Layout, 1, ca.bs(8).bf16(true), sm),
            (&Ring, 4, r(8192, 16), "ds_score_metal_bq4"),
            (
                &PAGED16,
                4,
                r(8192, 16).ratio(2).bs(1),
                "ds_score_metal_bq4",
            ),
            (&PAGED16, 8, r(4096, 16).bad(true, false), b8),
        ] {
            let mut dev = base.clone().pinned(p0.clone());
            dev.kept = lay;
            dev.knobs.parse(&format!("{sm}:bq={bq}")).unwrap();
            let (g, ins, sz) = build(&c);
            let p = lower(&g, 0, &sz, &dev).unwrap();
            let s = p.steps.iter().find(|s| s.kernel.name() == sm).unwrap();
            assert!(s.kernel.source().entry() == ex && s.reads[2].form.name() == wk);
            assert!(has_step(&p, sl) && !has_step(&p, "widen"));
            assert!(p.steps.iter().all(|t| t.zone == 0));
            if let Some(set) = set {
                let w = run_kept(&g, &[], &mut Store::default(), 0, &ins).unwrap();
                let got = advance(&mut None, p, set, None, &ins);
                let (wi, gi) = (w[0].indices().unwrap(), got[0].indices().unwrap());
                for (row_i, (a, b)) in wi
                    .chunks(c.topk as usize)
                    .zip(gi.chunks(c.topk as usize))
                    .enumerate()
                {
                    let hit = a.iter().filter(|x| b.contains(x)).count();
                    assert!(
                        hit * 100 >= a.len() * ov,
                        "{wk} {} bq={bq} row={row_i}: hit={hit}/{} (< {ov}%)",
                        lay.name(),
                        a.len()
                    );
                }
            }
        }
    }
}
