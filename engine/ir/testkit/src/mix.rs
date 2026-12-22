//! RMS norm, a gathered expert scale, then a weighted mix.

use serde::Deserialize;
use tessera_graph::DimName::{Experts, Hidden, Rows, Seqs, TopK};
use tessera_graph::{Act, DType, Dim, DimExpr, Graph, PathSeg, TensorType};
use tessera_trace::{EntryKind, Model, Port, Role};

/// One RMS mix graph over picked rows.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RmsMix {
    pub top_k: u64,
    pub experts: u64,
    pub width: u64,
    pub max_rows: u64,
    /// The expert scale table is a weight, not an input.
    pub table_weight: bool,
    /// Leading sequences. Zero leaves that axis out.
    #[serde(default)]
    pub seqs: u64,
}

/// The graph `spec` names.
pub fn rms_mix(spec: &RmsMix) -> Graph {
    let mut dims = vec![
        Dim::bounded(Rows, spec.max_rows),
        Dim::fixed(TopK, spec.top_k),
        Dim::fixed(Experts, spec.experts),
        Dim::fixed(Hidden, spec.width),
    ];
    let mut lead: Vec<DimExpr> = Vec::new();
    if spec.seqs > 0 {
        dims.push(Dim::fixed(Seqs, spec.seqs));
        lead.push(Seqs.into());
    }
    let m = Model::new(dims);
    let rows = |tail: &[DimExpr], dtype| {
        let shape: Vec<DimExpr> = lead.iter().chain(tail).cloned().collect();
        TensorType::new(shape, dtype)
    };
    let picks = [Rows.into(), TopK.into()];
    let port = |ty| Port {
        role: Role::Tokens,
        ty,
    };
    let table = TensorType::new([Experts, Hidden], DType::F32);
    let mut ports = vec![
        port(rows(&[Rows.into(), TopK.into(), Hidden.into()], DType::F32)),
        port(rows(&picks, DType::U32)),
        port(rows(&picks, DType::F32)),
    ];
    if !spec.table_weight {
        ports.push(port(table.clone()));
    }
    let ins = m.entry_many(EntryKind::Forward, &ports);
    let tbl = match ins.get(3) {
        Some(t) => t.clone(),
        None => m.weight(&[PathSeg::Field("expert_norm".into())], table),
    };
    let ports = [
        ("x", &ins[0]),
        ("table", &tbl),
        ("ids", &ins[1]),
        ("gates", &ins[2]),
    ];
    let [out] = m.named("rms_gather_mix", &ports, ["mix"], || {
        let normed = ins[0].rms(1e-6);
        let scaled = normed.mul(&tbl.gather(&ins[1]));
        let mixed = scaled.mix(lead.len() as u32 + 1, &ins[2]);
        ([mixed], vec![("eps", normed)])
    });
    m.finish([(Role::Logits, &out)])
}

/// A sketched pick mix. `late` turns signs after the mix.
pub fn sketched_mix(block: u64, late: bool) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, 8),
        Dim::fixed(TopK, 4),
        Dim::fixed(Experts, 6),
        Dim::fixed(Hidden, 64),
    ]);
    let port = |ty| Port {
        role: Role::Tokens,
        ty,
    };
    let [x, ids, gates] = m.entry(
        EntryKind::Forward,
        [
            port(TensorType::new([Rows, TopK, Hidden], DType::F32)),
            port(TensorType::new([Rows, TopK], DType::U32)),
            port(TensorType::new([Rows, TopK], DType::F32)),
        ],
    );
    let weight = |name: &str, ty| m.weight(&[PathSeg::Field(name.into())], ty);
    let signs = weight("signs_out", TensorType::new([Hidden], DType::F32));
    let table = weight(
        "expert_norm",
        TensorType::new([Experts, Hidden], DType::F32),
    );
    let part = if late { x.clone() } else { x.mul(&signs) };
    let runs: Vec<DimExpr> = vec![Rows.into(), TopK.into(), (64 / block).into(), block.into()];
    let strided: Vec<DimExpr> = vec![Rows.into(), TopK.into(), block.into(), (64 / block).into()];
    let means = if late {
        x.reshape(strided).mean(2)
    } else {
        part.mul(&signs).reshape(runs).mean(3)
    };
    let scale = (means.mul(&means).mean(2))
        .scale(block as f32)
        .shift(1e-6)
        .act(Act::Rsqrt);
    let mixed = part.mul(&table.gather(&ids)).mix(1, &gates.mul(&scale));
    let out = if late { mixed.mul(&signs) } else { mixed };
    m.finish([(Role::Logits, &out)])
}
