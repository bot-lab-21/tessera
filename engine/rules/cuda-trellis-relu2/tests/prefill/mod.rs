//! Weight and graph fixtures of the ReLU^2 prefill tests.

use crate::common::R2Cfg;
use tessera_graph::{
    DType, DimExpr, Graph, NodeId, Op, Output, Port, Role, Row, Select, Stage, TensorType, View,
};
use tessera_interp::Tensor;
use tessera_lower::form::{Load as Stored, named};
use tessera_lower::{Plan, Settings, Weight};
use tessera_mem::trellis;
use tessera_rule_cases::testing::cuda::{push_f32_weight, ref_out};
use tessera_run::{Run, open};
use tessera_testkit::graphs::push_node;
use tessera_testkit::{Noise, x_pair_of};

/// Random unit signs.
fn rand_signs(len: usize, rng: &mut Noise) -> Tensor {
    let v = (0..len)
        .map(|_| if (rng.word() & 1) == 0 { 1.0 } else { -1.0 })
        .collect();
    Tensor::f32(vec![len], v)
}

/// Random packed trellis weights of form `fname`.
fn pack_trellis(e: usize, in_d: usize, out_d: usize, fname: &str, rng: &mut Noise) -> Vec<u8> {
    let k2 = trellis::parse_form_half(fname).unwrap().0 as usize;
    let raw: Vec<u8> = (0..e * out_d * in_d * k2 / 16)
        .map(|_| (rng.word() & 0xFF) as u8)
        .collect();
    trellis::packed(in_d, out_d, 1, &raw)
}

/// Packed weights and scales of one ReLU^2 MoE graph.
pub struct R2Weights {
    projs: [(&'static dyn Stored, Vec<u8>, Tensor, Tensor); 2],
    signs_in: Option<Tensor>,
    signs_out: Option<Tensor>,
    expert_norm: Option<Tensor>,
}

impl R2Weights {
    /// Random weights for `cfg` in the named forms.
    pub fn make(cfg: R2Cfg, up_name: &str, dn_name: &str, rng: &mut Noise) -> Self {
        let (e, h, f) = (cfg.experts as usize, cfg.hidden as usize, cfg.ffn as usize);
        let mk = |in_d, out_d, name, rng: &mut Noise| {
            let w = pack_trellis(e, in_d, out_d, name, rng);
            let su = rng.scaled(&[e, in_d], false, 0.5);
            let sv = rng.scaled(&[e, out_d], false, 0.5);
            (named(name).unwrap(), w, su, sv)
        };
        Self {
            projs: [mk(h, f, up_name, rng), mk(f, h, dn_name, rng)],
            signs_in: cfg.signs_in.then(|| rand_signs(h, rng)),
            signs_out: cfg.signs_out.then(|| rand_signs(h, rng)),
            expert_norm: cfg.with_tail.then(|| rng.scaled(&[e, h], false, 0.8)),
        }
    }

    /// Unpacked weights in graph order.
    pub fn ref_tensors(&self, cfg: R2Cfg) -> Vec<Tensor> {
        let (e, h, f) = (cfg.experts as usize, cfg.hidden as usize, cfg.ffn as usize);
        let mut out: Vec<Tensor> = self.signs_in.iter().cloned().collect();
        for ((form, w, su, sv), dims) in self.projs.iter().zip([[e, f, h], [e, h, f]]) {
            out.push(Tensor::f32(dims.into(), form.unpack_all(w)));
            out.extend([su.clone(), sv.clone()]);
        }
        out.extend(self.signs_out.iter().chain(&self.expert_norm).cloned());
        out
    }

    /// Loads every weight into `r`.
    pub fn load_into(&self, r: &mut dyn Run) {
        let mut wi = 0u32;
        if let Some(t) = &self.signs_in {
            r.load(wi, t.view()).unwrap();
            wi += 1;
        }
        for (form, w, su, sv) in &self.projs {
            r.load_weight(wi, &Weight::Packed(*form, w.clone()))
                .unwrap();
            r.load(wi + 1, su.view()).unwrap();
            r.load(wi + 2, sv.view()).unwrap();
            wi += 3;
        }
        for t in self.signs_out.iter().chain(&self.expert_norm) {
            r.load(wi, t.view()).unwrap();
            wi += 1;
        }
    }
}

/// `g` with means of `run` neighbours as its first output.
pub fn with_run_means(mut g: Graph, run: u64) -> Graph {
    let part = g.entries[0].outputs[0].node;
    let ty = g.nodes[part.0 as usize].ty.clone();
    let r = ty.shape.0.len() - 1;
    let width = ty.shape.0[r].value(&g.dims, &|_| None).unwrap();
    let shaped = |tail: &[u64]| {
        let t = tail.iter().map(|&d| DimExpr::Const(d));
        let dims: Vec<_> = ty.shape.0[..r].iter().cloned().chain(t).collect();
        TensorType {
            shape: dims.into(),
            ..ty.clone()
        }
    };
    let split_ty = shaped(&[width / run, run]);
    let view = Op::View(View::Reshape(split_ty.shape.clone()));
    let split = push_node(&mut g, view, vec![part], split_ty);
    let op = Op::Mean((r + 1) as u32);
    let node = push_node(&mut g, op, vec![split], shaped(&[width / run]));
    let role = Role::Logits;
    g.entries[0].outputs.insert(0, Output { node, role });
    g
}

/// `g` with run means and a table mix as outputs.
pub fn with_mean_mix(g: Graph, experts: u64, run: u64) -> Graph {
    let mut g = with_run_means(g, run);
    let part = g.entries[0].outputs[1].node;
    let ty = g.nodes[part.0 as usize].ty.clone();
    let [rows, picks, width] = &ty.shape.0[..] else {
        panic!("a partial has three axes");
    };
    let gates_ty = TensorType::new(vec![rows.clone(), picks.clone()], DType::F32);
    let ids = g
        .nodes
        .iter()
        .position(|n| matches!(n.op, Op::Input { port: 1, .. }));
    let (ids, role) = (NodeId(ids.unwrap() as u32), Role::Logits);
    g.entries[0].inputs.push(Port {
        role,
        ty: gates_ty.clone(),
    });
    let input = Op::Input { entry: 0, port: 2 };
    let gates = push_node(&mut g, input, vec![], gates_ty.clone());
    let dims = vec![DimExpr::Const(experts), width.clone()];
    let table = push_f32_weight(&mut g, &["expert_norm"], dims);
    let mul = || Op::Row(Row(vec![Stage::Mul]));
    let gather = Op::Select(Select::Gather);
    let picked = push_node(&mut g, gather, vec![table, ids], ty.clone());
    let scaled = push_node(&mut g, mul(), vec![part, picked], ty.clone());
    let scales = push_node(&mut g, mul(), vec![gates, gates], gates_ty);
    let mix_ty = TensorType::new(vec![rows.clone(), width.clone()], DType::F32);
    let node = push_node(&mut g, Op::Mix(1), vec![scaled, scales], mix_ty);
    g.entries[0].outputs[1] = Output { node, role };
    g
}

pub use crate::common::with_direct_mix;

pub fn make_ids(rows: usize, top_k: usize, experts: u32, rng: &mut Noise) -> Tensor {
    let mut ids = Vec::with_capacity(rows * top_k);
    for _ in 0..rows {
        let base = rng.word() % experts;
        ids.extend((0..top_k).map(|j| (base + j as u32 * 3) % experts));
    }
    Tensor::u32(vec![rows, top_k], ids)
}

/// Reference and device inputs: x, ids and tail gates.
pub fn pf_inputs(cfg: R2Cfg, rows: usize, bf16: bool, rng: &mut Noise) -> [Vec<Tensor>; 2] {
    let h = cfg.hidden as usize;
    let x_vals: Vec<f32> = (0..rows * h).map(|_| rng.draw() * 0.5).collect();
    let (xr, xg) = x_pair_of(vec![rows, h], x_vals, bf16);
    let ids = make_ids(rows, cfg.top_k as usize, cfg.experts as u32, rng);
    let (mut r_ins, mut g_ins) = (vec![xr, ids.clone()], vec![xg, ids]);
    if cfg.with_tail {
        let gates = rng.scaled(&[rows, cfg.top_k as usize], false, 0.5);
        r_ins.push(gates.clone());
        g_ins.push(gates);
    }
    [r_ins, g_ins]
}

pub fn eval_outs(plan: Plan, set: &Settings, w: &R2Weights, ins: &[Tensor]) -> Vec<Vec<f32>> {
    let mut runner = open(plan, set).unwrap();
    w.load_into(&mut *runner);
    let views: Vec<_> = ins.iter().map(Tensor::view).collect();
    let outs = runner.run(&views).unwrap();
    outs.iter().map(|o| o.floats().unwrap().to_vec()).collect()
}

pub fn eval_plan(plan: Plan, set: &Settings, w: &R2Weights, ins: &[Tensor]) -> Vec<f32> {
    eval_outs(plan, set, w, ins).remove(0)
}

pub fn eval_ref(base: &Graph, w: &R2Weights, cfg: R2Cfg, ins: &[Tensor]) -> Vec<f32> {
    ref_out(base, &w.ref_tensors(cfg), ins)
}
