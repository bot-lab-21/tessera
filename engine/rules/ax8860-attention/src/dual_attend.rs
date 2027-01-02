//! Dual-bank sparse and window attention lowering rule for the NPU.

use crate::{ATTEND_INCLUDES, PRODUCT_KEYS};
use tessera_ax8860_axk::{AxKernel, Axk, Const, KeptKernel, KeptOut, LACKS, fp32_flag, pick_cores};
use tessera_graph::Op;
use tessera_lower::form::{Load as Stored, kv_read, plain, writable};
use tessera_lower::{Draft, Read, T, Term, Tree, plan_target};

static KERNEL: Axk = Axk::including(include_str!("dual_attend.axk"), ATTEND_INCLUDES);
/// Minimum head width alignment in elements.
const DIM_STEP: usize = 16;

tessera_lower::knob_table! {
    kernel "ax8860_dual_attend" as DualTune;
    // Query rows of one pass.
    q_tile = 32, knob 1..=u32::MAX as u64;
    // Window key products per segment.
    products = 4, knob 1..=1024;
    // Picked key products per segment.
    pick_products = 4, knob 1..=1024;
    // Minimum heads to split across cores.
    core_heads = 4, knob 1..=1024;
    // Minimum rows to split across cores.
    core_rows = 4, knob 1..=1024;
    // Split rows across cores instead of heads.
    by_row = 1, knob 0..=1;
    // Maximum cores for one launch.
    max_cores = 4, knob 1..=4;
}

/// Resolves a compressed KV cache input from `Append` or `CacheComp`.
fn resolve_comp(
    tree: &Tree,
    id: T,
    seqs: usize,
    dim: usize,
    ratio: usize,
) -> Option<(usize, Read, Option<Read>, &'static dyn Stored)> {
    let node = tree.node(id);
    let (ki, read, dep, form, want_w) = if let Term::Op(Op::Append(k)) = node.term {
        (k, Read::Node(id), None, kv_read(node.form), dim)
    } else if let Term::Op(Op::CacheComp(c)) = node.term {
        let form = kv_read(tree.kept_row_form(c.kept));
        (
            c.kept,
            Read::Kept(c.kept),
            Some(Read::Node(id)),
            form,
            dim / ratio,
        )
    } else {
        return None;
    };
    let (_, layout, ctx) = tree.kept_layout(ki)?;
    let kept_shape = tree.fixed_kept(ki)?;
    if layout.name() != "dense"
        || ctx == 0
        || kept_shape.first().copied() != Some(seqs)
        || kept_shape.last().copied() != Some(want_w)
    {
        return None;
    }
    Some((ctx, read, dep, form))
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let Term::Op(Op::DualAttend(cfg)) = &node.term else {
        return None;
    };
    let (&q, &swa, &comp, &ids) = (
        node.args.first()?,
        node.args.get(1)?,
        node.args.get(2)?,
        node.args.get(3)?,
    );
    let sinks = if cfg.no_sinks {
        None
    } else {
        Some(*node.args.get(4)?)
    };
    let off = 5 - usize::from(cfg.no_sinks);
    let id_stride = *tree.node(ids).shape.last()?;
    if tree.node(ids).form.name() != "u32"
        || cfg.ratio == 0
        || cfg.window == 0
        || !cfg.scale.is_finite()
    {
        return None;
    }
    let topk = if cfg.topk > 0 {
        (cfg.topk as usize).min(id_stride)
    } else {
        id_stride
    };
    let ratio = cfg.ratio as usize;
    let window = cfg.window as usize;

    let (
        seqs,
        batch,
        heads,
        dim,
        swa_ctx,
        swa_keys,
        ring_swa,
        comp_ctx,
        comp_read,
        dep,
        swa_form,
        comp_form,
    ) = if cfg.ragged {
        let &[rows, h, d] = &tree.node(q).shape[..] else {
            return None;
        };
        let sn = tree.node(swa);
        let &[s, _, s_kv, s_d] = &sn.shape[..] else {
            return None;
        };
        if s_kv != 1 || s_d != d || !d.is_multiple_of(ratio) {
            return None;
        }
        let Term::Op(Op::Append(swa_i)) = sn.term else {
            return None;
        };
        let (_, swa_kept, s_ctx) = tree.kept_layout(swa_i)?;
        let ring = swa_kept.name() == "ring";
        if (!ring && swa_kept.name() != "dense") || s_ctx == 0 || (ring && s_ctx < window) {
            return None;
        }
        let (c_ctx, c_read, dep, c_form) = resolve_comp(tree, comp, s, d, ratio)?;
        if !c_ctx.is_multiple_of(ratio) {
            return None;
        }
        let s_keys = sn.extents[1].most().min(s_ctx);
        (
            s,
            rows,
            h,
            d,
            s_ctx,
            s_keys,
            ring,
            c_ctx,
            c_read,
            dep,
            kv_read(sn.form),
            c_form,
        )
    } else {
        let &[s, ctx, h, d] = &tree.node(q).shape[..] else {
            return None;
        };
        if tree.node(swa).shape != [s, ctx, 1, d] || tree.node(comp).shape != [s, ctx, d] {
            return None;
        }
        (
            s,
            ctx,
            h,
            d,
            ctx,
            ctx,
            false,
            ctx,
            Read::Node(comp),
            None,
            plain(tree.node(swa).form),
            plain(tree.node(comp).form),
        )
    };
    if seqs == 0
        || batch == 0
        || heads == 0
        || dim == 0
        || !dim.is_multiple_of(DIM_STEP)
        || swa_keys == 0
        || comp_ctx == 0
        || (topk > 0 && id_stride == 0)
    {
        return None;
    }
    let q_form = plain(tree.node(q).form);
    let out_form = writable(node.form);
    let (fq, fs, fc, fo) = (
        fp32_flag(q_form)?,
        fp32_flag(swa_form)?,
        fp32_flag(comp_form)?,
        fp32_flag(out_form)?,
    );
    let fsk = match sinks {
        Some(sk) => {
            if tree.node(sk).shape != [heads] {
                return None;
            }
            fp32_flag(plain(tree.node(sk).form))?
        }
        None => 1,
    };
    let (sl, pos) = if cfg.ragged {
        let [s, p] = [*node.args.get(off)?, *node.args.get(off + 1)?];
        if tree.node(s).form.name() != "u32" || tree.node(p).form.name() != "u32" {
            return None;
        }
        (Some(s), Some(p))
    } else {
        (None, None)
    };
    let total_rows = if cfg.ragged { batch } else { seqs * batch };
    let tune = DualTune::at(&tree.knobs, plan_target(tree, total_rows));
    let head_cores = pick_cores(heads, tune.core_heads(), tune.max_cores());
    let row_cores = pick_cores(total_rows, tune.core_rows(), tune.max_cores());
    let want_row = tune.by_row() != 0 && row_cores > 1;
    let consts = [("scale", Const::Value(cfg.scale))];
    // Each row reads only its window of the kept keys.
    let near = swa_keys.min(window.saturating_add(PRODUCT_KEYS));
    let max_prods = near.div_ceil(PRODUCT_KEYS).min(tune.products()).max(1);
    let max_pick = topk
        .max(1)
        .div_ceil(PRODUCT_KEYS)
        .min(tune.pick_products())
        .max(1);
    let compile_mode = |nc: usize, br: usize| {
        let base = [
            ("n_cores", nc),
            ("by_row", br),
            ("ragged", usize::from(cfg.ragged)),
            ("slots", seqs),
            ("batch", batch),
            ("heads", heads),
            ("dim", dim),
            ("swa_ctx", swa_ctx),
            ("swa_keys", swa_keys),
            ("ring_swa", usize::from(ring_swa)),
            ("comp_ctx", comp_ctx),
            ("window", window),
            ("ratio", ratio),
            ("id_stride", id_stride),
            ("topk", topk),
            ("no_sinks", usize::from(cfg.no_sinks)),
            ("fp32_q", fq),
            ("fp32_swa", fs),
            ("fp32_comp", fc),
            ("fp32_sinks", fsk),
            ("fp32_out", fo),
        ];
        let own_r = if br == 1 {
            total_rows.div_ceil(nc)
        } else {
            total_rows
        };
        let mut qt = own_r.min(tune.q_tile());
        while qt > 0 {
            let mut pp = max_pick;
            while pp > 0 {
                let mut p = base.to_vec();
                p.push(("q_tile", qt));
                p.push(("pick_products", pp));
                if let Some(hit) = KERNEL.largest_with(tree, &p, &consts, "products", max_prods) {
                    return Some(hit);
                }
                pp /= 2;
            }
            qt /= 2;
        }
        None
    };
    let by_row = want_row.then(|| compile_mode(row_cores, 1)).flatten();
    let (text, _) = by_row.or_else(|| compile_mode(head_cores, 0))?;

    let mut reads = vec![Read::Node(q), Read::Node(swa), comp_read, Read::Node(ids)];
    let mut read_forms = vec![q_form, swa_form, comp_form, tree.node(ids).form];
    if let Some(sk) = sinks {
        reads.push(Read::Node(sk));
        read_forms.push(plain(tree.node(sk).form));
    }
    if let (Some(s), Some(p)) = (sl, pos) {
        reads.extend([Read::Node(s), Read::Node(p)]);
        read_forms.extend([tree.node(s).form, tree.node(p).form]);
    }
    let skip_tail = usize::from(dep.is_some());
    if let Some(d) = dep {
        reads.push(d);
        read_forms.push(tree.node(comp).form);
    }
    let seen = swa_keys + topk;
    let out_len = total_rows * heads * dim;
    let kernel = KeptKernel {
        base: AxKernel {
            name: "ax8860_dual_attend",
            text,
            sizes: vec![seqs, total_rows, heads, dim, swa_keys, topk],
            work: out_len * seen * 2,
            reads: read_forms,
            writes: vec![out_form],
        },
        kept_out: KeptOut::None,
        skip_tail,
        passes: 1,
        commit_text: None,
    };
    Some(vec![Draft::new(kernel, reads, out_len)])
}

tessera_lower::rule!("ax8860_dual_attend", propose, lacks = LACKS);
