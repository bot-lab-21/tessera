//! Shared QSA GQA-256 test helpers.

#![allow(dead_code)]

use super::{SCALE, find_entry, snap_fp8};
use tessera_graph::DimName::{self, Context, HeadDim, Heads, KvHeads, Rows, Seqs};
use tessera_graph::{DType, Dim, EntryKind, Graph, Mask, PathSeg, Port, Qsa, Role, TensorType};
use tessera_interp::Tensor;
use tessera_lower::{Compute, Device, Pins, Settings, lower};
use tessera_rule_cases::testing::cuda::with_knobs;
use tessera_rule_cases::testing::reverse_pages;
use tessera_run::open;
use tessera_testkit::{Noise, fill};
use tessera_trace::Model;

pub const IDX_H: DimName = DimName::named("IndexH");
pub const IDX_D: DimName = DimName::named("IndexD");
pub const IDX_B: DimName = DimName::named("IndexB");
pub const IDX_HEADS: u64 = 4;
pub const IDX_DIM: u64 = 16;
pub const IDX_BDIM: u64 = 4;

pub fn share_mode_for(share_rows: usize) -> usize {
    match share_rows {
        2 => 1,
        4 => 2,
        8 => 3,
        _ => 0,
    }
}

pub fn share_dev_splits(
    settings: &Settings,
    pins: Pins,
    share_rows: usize,
    splits: usize,
) -> Device {
    let mut dev = Device::guess(settings)
        .pinned(pins)
        .with_compute(Compute::Bf16);
    let mode = share_mode_for(share_rows);
    for knob in [format!("splits={splits}"), format!("share_mode={mode}")] {
        dev = with_knobs(dev, "fast_gqa256_attend", &[&knob]);
    }
    dev
}

pub fn share_dev(settings: &Settings, pins: Pins, share_rows: usize) -> Device {
    share_dev_splits(settings, pins, share_rows, 1)
}

pub fn base_fp8_dev(settings: &Settings, pins: Pins) -> Device {
    let mut dev = share_dev(settings, pins, 0);
    dev.knobs.parse("fast_gqa256_attend:fp8_mma=0").unwrap();
    dev
}

/// Index keys of `rows` rows, each value `val`.
pub fn const_ik(rows: usize, val: f32) -> Tensor {
    let d = IDX_DIM as usize;
    Tensor::f32(vec![rows, d], vec![val; rows * d])
}

pub fn ones_idx(rows: usize) -> (Tensor, Tensor) {
    let iq = Tensor::f32(
        vec![rows, IDX_HEADS as usize, IDX_DIM as usize],
        vec![1.0; rows * (IDX_HEADS * IDX_DIM) as usize],
    );
    (iq, const_ik(rows, 1.0))
}

pub fn unit_kn() -> Tensor {
    Tensor::f32(vec![IDX_DIM as usize], vec![1.0f32; IDX_DIM as usize])
}

pub fn has_fp8_mma(settings: &Settings) -> bool {
    let dev = Device::guess(settings);
    dev.platform
        .row
        .as_ref()
        .is_some_and(|r| r.mxfp8_tile.is_some())
        || tessera_device::sm_arch(&dev.platform.arch) == Some(89)
}

fn port(role: Role, dims: &[DimName], dtype: DType) -> Port {
    let sh = tessera_graph::Shape(dims.iter().map(|&d| d.into()).collect());
    Port {
        role,
        ty: TensorType::new(sh, dtype),
    }
}

#[derive(Clone, Copy)]
pub struct QsaSpec {
    pub seqs: u64,
    pub ctx: u64,
    pub max_rows: u64,
    pub heads: u64,
    pub kv_heads: u64,
    pub budget: u32,
    pub with_sinks: bool,
    pub emit_ids: bool,
}

impl QsaSpec {
    pub const fn basic(seqs: u64, ctx: u64, max_rows: u64, heads: u64, budget: u32) -> Self {
        Self {
            seqs,
            ctx,
            max_rows,
            heads,
            kv_heads: 2,
            budget,
            with_sinks: false,
            emit_ids: false,
        }
    }
}

pub fn qsa_gqa256_graph(s: QsaSpec) -> Graph {
    let dims = vec![
        Dim::fixed(Seqs, s.seqs),
        Dim::bounded(Context, s.ctx),
        Dim::bounded(Rows, s.max_rows),
        Dim::fixed(Heads, s.heads),
        Dim::fixed(KvHeads, s.kv_heads),
        Dim::fixed(HeadDim, 256),
        Dim::fixed(IDX_H, IDX_HEADS),
        Dim::fixed(IDX_D, IDX_DIM),
        Dim::fixed(IDX_B, IDX_BDIM),
    ];
    let ports = vec![
        port(Role::Tokens, &[Rows, Heads, HeadDim], DType::F32),
        port(Role::Tokens, &[Rows, KvHeads, HeadDim], DType::F32),
        port(Role::Tokens, &[Rows, KvHeads, HeadDim], DType::F32),
        port(Role::Tokens, &[Rows, IDX_H, IDX_D], DType::F32),
        port(Role::Tokens, &[Rows, IDX_D], DType::F32),
        port(Role::Slots, &[Rows], DType::U32),
        port(Role::Positions, &[Rows], DType::U32),
    ];
    let m = Model::new(dims);
    let e = m.entry_many(EntryKind::Step, &ports);
    let by = [&e[5], &e[6]];
    let kept_kv = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    let ka = e[1].append(&m.kept(kept_kv.clone()), by);
    let va = e[2].append(&m.kept(kept_kv), by);
    let kn = m.weight(
        &[PathSeg::Field("kn".into())],
        TensorType::new([IDX_D], DType::F32),
    );
    let ik = e[4].append(
        &m.kept(TensorType::new([Seqs, Context, IDX_D], DType::F32)),
        by,
    );
    let bk = m.kept(TensorType::new([Seqs, Context, IDX_B], DType::F32));
    let op = Qsa {
        compress: 4,
        budget: s.budget,
        rotary: 0,
        theta: 1e4,
        eps: 1e-6,
        ragged: false,
        mrope: None,
        block_cache: None,
    };
    let ids = m.qsa_rows_cached(op, [&e[3], &ik, &kn], by, &bk);
    let out = if s.with_sinks {
        let sinks = m.weight(
            &[PathSeg::Field("sinks".into())],
            TensorType::new([Heads], DType::F32),
        );
        m.attend_rows_sinks(
            Mask::Causal,
            SCALE,
            [&e[0], &ka, &va],
            by,
            Some(&ids),
            &sinks,
        )
    } else {
        m.attend_rows(Mask::Causal, SCALE, [&e[0], &ka, &va], by, Some(&ids))
    };
    if s.emit_ids {
        m.finish([(Role::Logits, &out), (Role::Picks, &ids)])
    } else {
        m.finish([(Role::Logits, &out)])
    }
}

pub fn qsa_qkv_fp8(g: &Graph, sizes: &[(DimName, u64)], seed: u64) -> ([Tensor; 5], Tensor) {
    let mut noise = Noise(seed);
    let mut draw = |i: usize| fill(g, &g.entries[0].inputs[i].ty, sizes, &mut noise).unwrap();
    let inputs = [
        draw(0),
        snap_fp8(draw(1)),
        snap_fp8(draw(2)),
        draw(3),
        snap_fp8(draw(4)),
    ];
    (inputs, unit_kn())
}

pub fn pack_qsa_feeds(inputs: [Tensor; 5], slots: Vec<u32>, positions: Vec<u32>) -> [Tensor; 7] {
    let r = slots.len();
    let [q, k, v, iq, ik] = inputs;
    [
        q,
        k,
        v,
        iq,
        ik,
        Tensor::u32(vec![r], slots),
        Tensor::u32(vec![r], positions),
    ]
}

pub fn set_q_dtype(g: &mut Graph, dt: DType) {
    g.entries[0].inputs[0].ty.dtype = dt;
    g.nodes[0].ty.dtype = dt;
}

pub struct ShareRun<'a> {
    pub graph: &'a Graph,
    pub sizes: &'a [(DimName, u64)],
    pub settings: &'a Settings,
    pub kn: &'a Tensor,
}

impl ShareRun<'_> {
    pub fn run(
        &self,
        dev: &Device,
        reverse: bool,
        runs: &[&[Tensor]],
        want_entry: &str,
    ) -> Vec<Tensor> {
        let plan = lower(self.graph, 0, self.sizes, dev).unwrap();
        assert_eq!(find_entry(&plan, "fast_gqa256_attend").0, want_entry);
        let mut runner = open(plan, self.settings).unwrap();
        runner.load(0, self.kn.view()).unwrap();
        if reverse {
            reverse_pages(runner.as_mut()).unwrap();
        }
        let mut last = Vec::new();
        for feeds in runs {
            let views: Vec<_> = feeds.iter().map(Tensor::view).collect();
            last = runner.run(&views).unwrap();
        }
        last
    }
}
