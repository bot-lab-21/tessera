//! Extended ragged attention lowering rule for AX8860P.

use crate::{ATTEND_INCLUDES, PRODUCT_KEYS, attend_load};
use tessera_ax8860_axk::{AxKernel, Axk, Const, LACKS, fp32_flag, pick_cores};
use tessera_graph::{Mask, Op, View};
use tessera_lower::{Draft, T, Term, Tree, plan_target};

static KERNEL: Axk = Axk::including(include_str!("mla.axk"), ATTEND_INCLUDES);
/// Minimum head width alignment in elements.
const WIDTH_STEP: usize = 16;

tessera_lower::knob_table! {
    kernel "ax8860_mla" as MlaTune;
    // Products of one segment, if OCM has space.
    products = 16, knob 1..=1024;
    // Most rows of one pass.
    rows = 64, knob 1..=u32::MAX as u64;
    // Minimum heads to split across cores.
    core_heads = 4, knob 1..=1024;
    // Minimum rows to split across cores.
    core_rows = 4, knob 1..=1024;
    // Split rows across cores instead of heads.
    by_row = 1, knob 0..=1;
    // Maximum cores for one launch.
    max_cores = 4, knob 1..=4;
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let outer = tree.node(at);
    let (attend_t, sliced_out) = if let Term::Op(Op::View(View::Slice { axis: 2, start, .. })) =
        &outer.term
        && start.value(&tree.g.dims, &|d| tree.size(d)) == Some(0)
        && !tree.root(outer.args[0])
        && matches!(tree.node(outer.args[0]).term, Term::Op(Op::Attend(_)))
    {
        (outer.args[0], *outer.shape.last()?)
    } else {
        (at, 0)
    };
    let node = tree.node(attend_t);
    let Term::Op(Op::Attend(a)) = &node.term else {
        return None;
    };
    if !a.ragged
        || a.tree
        || a.slot_bias
        || a.rel_bias
        || !a.scale.is_finite()
        || node.args.len() < 5
    {
        return None;
    }
    let window = match a.mask {
        Mask::Causal => 0usize,
        Mask::Back(w) => w as usize,
        _ => return None,
    };
    let [q, k, v, sl, pos] = [
        node.args[0],
        node.args[1],
        node.args[2],
        node.args[3],
        node.args[4],
    ];
    let (&[batch, heads, k_width], &[seqs, most, kv_heads, kw]) =
        (&tree.node(q).shape[..], &tree.node(k).shape[..])
    else {
        return None;
    };
    let &[v_seqs, v_most, v_kv, v_width] = &tree.node(v).shape[..] else {
        return None;
    };
    let out_width = if sliced_out > 0 { sliced_out } else { v_width };
    let (Term::Op(Op::Append(ki)), Term::Op(Op::Append(vi))) =
        (&tree.node(k).term, &tree.node(v).term)
    else {
        return None;
    };
    let (_, kept, context) = tree.kept_layout(*ki)?;
    let (_, vk, vc) = tree.kept_layout(*vi)?;
    let ring_kv = kept.name() == "ring";
    let extended = k_width != v_width || sliced_out > 0 || a.sinks || a.picked || ring_kv;
    if !extended
        || kw != k_width
        || seqs == 0
        || context == 0
        || vk != kept
        || vc != context
        || v_seqs != seqs
        || v_most != most
        || v_kv != kv_heads
        || out_width > v_width
        || batch == 0
        || heads == 0
        || kv_heads == 0
        || !heads.is_multiple_of(kv_heads)
        || [k_width, v_width, out_width]
            .iter()
            .any(|&d| d == 0 || !d.is_multiple_of(WIDTH_STEP))
        || (!ring_kv && kept.name() != "dense")
        || (ring_kv && (a.picked || window == 0 || context <= window))
    {
        return None;
    }
    if tree.node(sl).form.name() != "u32" || tree.node(pos).form.name() != "u32" {
        return None;
    }
    let keys = tree.node(k).extents[1].most().min(context);
    let mut from = vec![q, k, v, sl, pos];
    let picks = match a.ids_arg() {
        Some(i) => {
            let ids = *node.args.get(i)?;
            let ids_node = tree.node(ids);
            if ids_node.form.name() != "u32"
                || ids_node.shape.len() != 2
                || ids_node.shape[0] != batch
            {
                return None;
            }
            from.push(ids);
            ids_node.shape[1]
        }
        None => 1,
    };
    let fp32_sinks = match a.sinks_arg() {
        Some(i) => {
            let sk = *node.args.get(i)?;
            if tree.node(sk).shape != [heads] {
                return None;
            }
            from.push(sk);
            fp32_flag(tree.node(sk).form)?
        }
        None => 1,
    };
    let (fq, fk, fv, fo) = (
        fp32_flag(tree.node(q).form)?,
        fp32_flag(tree.node(k).form)?,
        fp32_flag(tree.node(v).form)?,
        fp32_flag(outer.form)?,
    );
    let seen = if a.picked { picks } else { keys };
    if keys == 0 || seen == 0 {
        return None;
    }
    let tune = MlaTune::at(&tree.knobs, plan_target(tree, batch));
    let head_cores = pick_cores(heads, tune.core_heads(), tune.max_cores());
    let row_cores = pick_cores(batch, tune.core_rows(), tune.max_cores());
    let want_row = tune.by_row() != 0 && row_cores > 1;
    let consts = [("scale", Const::Value(a.scale))];
    let max_prods = seen.div_ceil(PRODUCT_KEYS).min(tune.products());
    let compile_mode = |nc: usize, br: usize| {
        let params = [
            ("n_cores", nc),
            ("by_row", br),
            ("batch", batch),
            ("heads", heads),
            ("kv_heads", kv_heads),
            ("k_width", k_width),
            ("v_width", v_width),
            ("out_width", out_width),
            ("slots", seqs),
            ("context", context),
            ("keys", keys),
            ("window", window),
            ("ring_kv", usize::from(ring_kv)),
            ("has_sinks", usize::from(a.sinks)),
            ("picked", usize::from(a.picked)),
            ("picks", picks),
            ("fp32_q", fq),
            ("fp32_k", fk),
            ("fp32_v", fv),
            ("fp32_sinks", fp32_sinks),
            ("fp32_out", fo),
        ];
        let own_r = if br == 1 { batch.div_ceil(nc) } else { batch };
        let mut r = if a.picked { 1 } else { own_r.min(tune.rows()) };
        while r > 0 {
            let mut p = params.to_vec();
            p.push(("rows", r));
            if let Some(hit) = KERNEL.largest_with(tree, &p, &consts, "products", max_prods) {
                return Some(hit);
            }
            r /= 2;
        }
        None
    };
    let (cores, text) = if want_row && let Some((t, _)) = compile_mode(row_cores, 1) {
        (row_cores, t)
    } else {
        (head_cores, compile_mode(head_cores, 0)?.0)
    };

    let reads: Vec<_> = from.iter().map(|&t| tree.node(t).form).collect();
    let len = batch * heads * out_width;
    let kv_rows = if ring_kv { keys } else { most };
    let load = attend_load(
        vec![
            reads[0].bytes(batch * heads * k_width) as f64,
            reads[1].bytes(kv_rows * kv_heads * k_width) as f64,
            reads[2].bytes(kv_rows * kv_heads * out_width) as f64,
        ],
        (batch * heads * (k_width + out_width) * seen).div_ceil(PRODUCT_KEYS * cores),
        cores,
        outer.form.bytes(len),
    );
    let kernel = AxKernel {
        name: "ax8860_mla",
        text,
        sizes: vec![batch, heads, kv_heads, k_width, out_width, seen],
        work: batch * heads * seen * (k_width + out_width),
        reads,
        writes: vec![outer.form],
        load,
    };
    Some(vec![Draft::new(kernel, from, len)])
}

tessera_lower::rule!("ax8860_mla", propose, lacks = LACKS);
