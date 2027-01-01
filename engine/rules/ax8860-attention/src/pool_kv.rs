//! Softmax-gated KV pooling lowering rule for the NPU.

use crate::cache_comp::ramp_words;
use crate::{ATTEND_INCLUDES, BEAT_BYTES};
use tessera_ax8860_axk::{AxKernel, Axk, Const, KeptKernel, KeptOut, LACKS, fp32_flag};
use tessera_graph::Op;
use tessera_lower::form::F32_FORM;
use tessera_lower::{Draft, Keeping, Load, Ops, Read, T, Term, Tree, plan_target};

static KERNEL: Axk = Axk::including(include_str!("pool_kv.axk"), ATTEND_INCLUDES);
/// Minimum vector width alignment in elements.
const DIM_STEP: usize = 16;

tessera_lower::knob_table! {
    kernel "ax8860_pool_kv" as PoolTune;
    // Rows of one pass.
    row_tile = 64, knob 1..=u32::MAX as u64;
    // Rows batched per pooled RMSNorm step.
    chunk_rows = 8, knob 1..=8;
    // Forward groups batched per segment.
    group_batch = 8, knob 1..=8;
    // Minimum work units to split across cores.
    core_rows = 4, knob 1..=1024;
    // Maximum cores for one launch.
    max_cores = 4, knob 1..=4;
}

fn compile_pool(
    tree: &Tree,
    base: &[(&'static str, usize)],
    inv_dim: f32,
    eps: f32,
    min_ramp: usize,
    max_tile: usize,
) -> Option<(&'static str, usize)> {
    let mut tile = max_tile.max(1);
    while tile > 0 {
        let ramp_n = min_ramp.max(tile).max(8).div_ceil(8) * 8;
        let mut params = base.to_vec();
        params.push(("ramp_n", ramp_n));
        let consts = [
            ("inv_dim", Const::Value(inv_dim)),
            ("eps_val", Const::Value(eps)),
            ("ramp_words", Const::Words(ramp_words(ramp_n))),
        ];
        if let Some(hit) = KERNEL.largest_with(tree, &params, &consts, "row_tile", tile) {
            return Some(hit);
        }
        tile /= 2;
    }
    None
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let Term::Op(Op::PoolKv(cfg)) = &node.term else {
        return None;
    };
    let ratio = cfg.ratio as usize;
    if ratio < 2 || !cfg.eps.is_finite() {
        return None;
    }
    let (&kv, &gate, &norm) = (node.args.first()?, node.args.get(1)?, node.args.get(2)?);
    let (kvn, gn, nn) = (tree.node(kv), tree.node(gate), tree.node(norm));
    if gn.shape != kvn.shape {
        return None;
    }
    let (fv, fnm, fo) = (
        fp32_flag(kvn.form)?,
        fp32_flag(nn.form)?,
        fp32_flag(node.form)?,
    );
    if fp32_flag(gn.form)? != fv {
        return None;
    }
    let (ragged, seqs, batch, dim, state_idx, extra) = match cfg.state {
        Some(idx) => {
            let &[rows, d] = &kvn.shape[..] else {
                return None;
            };
            let [sl, pos] = [*node.args.get(3)?, *node.args.get(4)?];
            if tree.node(sl).form.name() != "u32" || tree.node(pos).form.name() != "u32" {
                return None;
            }
            let seqs = *tree.fixed_kept(idx)?.first()?;
            (true, seqs, rows, d, Some(idx), Some([sl, pos]))
        }
        None => {
            let &[s, ctx, d] = &kvn.shape[..] else {
                return None;
            };
            (false, s, ctx, d, None, None)
        }
    };
    if seqs == 0 || batch == 0 || dim == 0 || !dim.is_multiple_of(DIM_STEP) || nn.shape != [dim] {
        return None;
    }
    let tune = PoolTune::at(&tree.knobs, plan_target(tree, batch));
    let work = if ragged { seqs } else { seqs * (batch / ratio) };
    let mut active = if work >= 2
        && tune.max_cores() >= 2
        && (if ragged { batch } else { work }) >= tune.core_rows()
    {
        work.min(tune.max_cores())
    } else {
        1
    };
    let keeping = state_idx.map(|_| tree.keeping());
    let copy_state = usize::from(keeping == Some(Keeping::Peeks));
    let inv_dim = 1.0 / dim as f32;
    let min_ramp = if ragged { seqs.max(ratio) } else { 8 };
    let max_tile = tune.row_tile().min(batch).max(1);
    let make_base = |ac: usize, cs: usize| {
        let nc = if ac > 1 { 4 } else { 1 };
        [
            ("n_cores", nc),
            ("active_cores", ac),
            ("ragged", usize::from(ragged)),
            ("slots", seqs),
            ("batch", batch),
            ("dim", dim),
            ("ratio", ratio),
            ("fp32_val", fv),
            ("fp32_norm", fnm),
            ("fp32_out", fo),
            ("copy_state", cs),
            ("chunk_rows", tune.chunk_rows()),
            ("group_batch", tune.group_batch()),
        ]
    };
    let (text, tile_used) = if let Some(hit) = compile_pool(
        tree,
        &make_base(active, copy_state),
        inv_dim,
        cfg.eps,
        min_ramp,
        max_tile,
    ) {
        hit
    } else if active > 1 {
        active = 1;
        compile_pool(
            tree,
            &make_base(1, copy_state),
            inv_dim,
            cfg.eps,
            min_ramp,
            max_tile,
        )?
    } else {
        return None;
    };
    let commit_text = if keeping == Some(Keeping::Peeks) {
        Some(
            compile_pool(
                tree,
                &make_base(active, 0),
                inv_dim,
                cfg.eps,
                min_ramp,
                tile_used,
            )?
            .0,
        )
    } else {
        None
    };

    let mut reads = vec![Read::Node(kv), Read::Node(gate), Read::Node(norm)];
    let mut read_forms = vec![kvn.form, gn.form, nn.form];
    if let (Some([sl, pos]), Some(idx)) = (extra, state_idx) {
        reads.extend([Read::Node(sl), Read::Node(pos), Read::Kept(idx)]);
        read_forms.extend([tree.node(sl).form, tree.node(pos).form, F32_FORM]);
    }
    let out_len = if ragged { batch } else { seqs * batch } * dim;
    let state_bytes = if ragged {
        F32_FORM.bytes(seqs * 2 * ratio * dim)
    } else {
        0
    };
    let load = Load {
        flight: BEAT_BYTES as f64,
        reads: vec![
            kvn.form.bytes(out_len) as f64,
            gn.form.bytes(out_len) as f64,
            state_bytes as f64,
        ],
        trip: Ops {
            float: (ratio * 16) as f64,
            loads: 1.0,
            width: BEAT_BYTES as f64,
            fresh: 1.0,
            ..Ops::default()
        },
        trips: (out_len * ratio).div_ceil(8 * active) as f64,
        group: 1,
        threads: active,
        written: (node.form.bytes(out_len) + state_bytes) as f64,
        ..Load::default()
    };
    let writes = if ragged {
        vec![node.form, F32_FORM]
    } else {
        vec![node.form]
    };
    let kernel = KeptKernel {
        base: AxKernel {
            name: "ax8860_pool_kv",
            text,
            sizes: vec![seqs, batch, dim, ratio, active],
            work: out_len * ratio * 6,
            reads: read_forms,
            writes,
            load,
        },
        kept_out: keeping.map_or(KeptOut::None, KeptOut::Single),
        skip_tail: 0,
        commit_text,
    };
    Some(vec![Draft::new(kernel, reads, out_len)])
}

tessera_lower::rule!("ax8860_pool_kv", propose, lacks = LACKS);
