//! Weight and graph fixtures of the ReLU^2 prefill tests.

use crate::common::R2Cfg;
use tessera_graph::{
    DType, DimExpr, Graph, NodeId, Op, Output, Port, Role, Row, Select, Stage, TensorType, View,
};
use tessera_interp::Tensor;
use tessera_lower::Weight;
use tessera_lower::form::{Load as Stored, named};
use tessera_mem::trellis;
use tessera_rule_cases::testing::cuda::push_f32_weight;
use tessera_run::Run;
use tessera_testkit::Noise;
use tessera_testkit::graphs::push_node;

/// Random unit signs.
fn rand_signs(len: usize, rng: &mut Noise) -> Tensor {
    Tensor::f32(
        vec![len],
        (0..len)
            .map(|_| if (rng.word() & 1) == 0 { 1.0 } else { -1.0 })
            .collect(),
    )
}

/// Random packed trellis weights of form `fname`.
fn pack_trellis(e: usize, in_d: usize, out_d: usize, fname: &str, rng: &mut Noise) -> Vec<u8> {
    let (k2, _) = trellis::parse_form_half(fname).unwrap();
    let raw: Vec<u8> = (0..e * out_d * in_d * k2 as usize / 16)
        .map(|_| (rng.word() & 0xFF) as u8)
        .collect();
    trellis::packed(in_d, out_d, 1, &raw)
}

/// Packed weights and scales of one ReLU^2 MoE graph.
pub struct R2Weights {
    up_form: &'static dyn Stored,
    dn_form: &'static dyn Stored,
    signs_in: Option<Tensor>,
    up_w: Vec<u8>,
    up_su: Tensor,
    up_sv: Tensor,
    dn_w: Vec<u8>,
    dn_su: Tensor,
    dn_sv: Tensor,
    signs_out: Option<Tensor>,
    expert_norm: Option<Tensor>,
}

impl R2Weights {
    /// Random weights for `cfg` in the named forms.
    pub fn make(cfg: R2Cfg, up_name: &str, dn_name: &str, rng: &mut Noise) -> Self {
        let (e, h, f) = (cfg.experts as usize, cfg.hidden as usize, cfg.ffn as usize);
        Self {
            up_form: named(up_name).unwrap(),
            dn_form: named(dn_name).unwrap(),
            signs_in: cfg.signs_in.then(|| rand_signs(h, rng)),
            up_w: pack_trellis(e, h, f, up_name, rng),
            up_su: rng.scaled(&[e, h], false, 0.5),
            up_sv: rng.scaled(&[e, f], false, 0.5),
            dn_w: pack_trellis(e, f, h, dn_name, rng),
            dn_su: rng.scaled(&[e, f], false, 0.5),
            dn_sv: rng.scaled(&[e, h], false, 0.5),
            signs_out: cfg.signs_out.then(|| rand_signs(h, rng)),
            expert_norm: cfg.with_tail.then(|| rng.scaled(&[e, h], false, 0.8)),
        }
    }

    /// Unpacked weights in graph order.
    pub fn ref_tensors(&self, cfg: R2Cfg) -> Vec<Tensor> {
        let (e, h, f) = (cfg.experts as usize, cfg.hidden as usize, cfg.ffn as usize);
        let mut out: Vec<Tensor> = self.signs_in.iter().cloned().collect();
        out.push(Tensor::f32(
            vec![e, f, h],
            self.up_form.unpack_all(&self.up_w),
        ));
        out.extend([self.up_su.clone(), self.up_sv.clone()]);
        out.push(Tensor::f32(
            vec![e, h, f],
            self.dn_form.unpack_all(&self.dn_w),
        ));
        out.extend([self.dn_su.clone(), self.dn_sv.clone()]);
        out.extend(self.signs_out.iter().cloned());
        out.extend(self.expert_norm.iter().cloned());
        out
    }

    /// Loads every weight into `r`.
    pub fn load_into(&self, r: &mut dyn Run) {
        let mut wi = 0u32;
        if let Some(t) = &self.signs_in {
            r.load(wi, t.view()).unwrap();
            wi += 1;
        }
        for (form, w, su, sv) in [
            (self.up_form, &self.up_w, &self.up_su, &self.up_sv),
            (self.dn_form, &self.dn_w, &self.dn_su, &self.dn_sv),
        ] {
            r.load_weight(wi, &Weight::Packed(form, w.clone())).unwrap();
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
    let width = ty.shape.0[2].value(&g.dims, &|_| None).unwrap();
    let shaped = |tail: &[u64]| {
        let tail = tail.iter().map(|&d| DimExpr::Const(d));
        let dims: Vec<_> = ty.shape.0[..2].iter().cloned().chain(tail).collect();
        TensorType {
            shape: dims.into(),
            ..ty.clone()
        }
    };
    let split_ty = shaped(&[width / run, run]);
    let view = Op::View(View::Reshape(split_ty.shape.clone()));
    let split = push_node(&mut g, view, vec![part], split_ty);
    let node = push_node(&mut g, Op::Mean(3), vec![split], shaped(&[width / run]));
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
    let ids = NodeId(ids.unwrap() as u32);
    let port = Port {
        role: Role::Logits,
        ty: gates_ty.clone(),
    };
    let input = Op::Input { entry: 0, port: 2 };
    g.entries[0].inputs.push(port);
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
    let role = Role::Logits;
    g.entries[0].outputs[1] = Output { node, role };
    g
}
