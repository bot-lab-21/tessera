//! Extended attention lowering rule for the NPU.

use crate::attention::places;
use crate::rope_util::exact_offset;
use crate::{ATTEND_INCLUDES, PRODUCT_KEYS};
use tessera_ax8860_axk::{AxKernel, Axk, Const, LACKS, fp32_flag, pick_cores};
use tessera_graph::{Mask, Op, View};
use tessera_lower::{Draft, T, Term, Tree, plan_target};

static KERNEL: Axk = Axk::including(include_str!("mla.axk"), ATTEND_INCLUDES);
/// Minimum head width alignment in elements.
const WIDTH_STEP: usize = 16;
/// Limit for exact 24-bit ID decoding.
const MAX_ID: usize = 1 << 23;
/// Width of one dynamic relative-bias window load.
const REL_DYN_W: usize = 144;
/// Maximum static relative-bias window width for one conv pass.
const REL_STATIC_MAX: usize = 384;

tessera_lower::knob_table! {
    kernel "ax8860_mla" as MlaTune;
    // Products of one segment, if OCM has space.
    products = 16, knob 1..=1024;
    // Most rows of one pass.
    rows = 64, knob 1..=u32::MAX as u64;
    // Most rows of one pass when relative bias is present.
    rel_rows = 4, knob 1..=u32::MAX as u64;
    // Minimum heads to split across cores.
    core_heads = 4, knob 1..=1024;
    // Minimum rows to split across cores.
    core_rows = 4, knob 1..=1024;
    // Split rows across cores instead of heads.
    by_row = 1, knob 0..=1;
    // Maximum cores for one launch.
    max_cores = 4, knob 1..=4;
}

struct Shapes {
    batch: usize,
    queries: usize,
    heads: usize,
    k_width: usize,
    v_width: usize,
    out_width: usize,
    seqs: usize,
    most: usize,
    kv_heads: usize,
    context: usize,
    keys: usize,
    ring_kv: bool,
    window: usize,
    whole_step: Option<[usize; 2]>,
    from: Vec<T>,
}

fn parse_shapes(tree: &Tree, node_t: T, sliced_out: usize) -> Option<Shapes> {
    let node = tree.node(node_t);
    let Term::Op(Op::Attend(a)) = &node.term else {
        return None;
    };
    if a.tree || a.packed() || !a.scale.is_finite() {
        return None;
    }
    if a.ragged {
        if node.args.len() < 5 {
            return None;
        }
        let window = match a.mask {
            Mask::Causal => 0usize,
            Mask::Back(w) if w > 0 => usize::try_from(w).ok()?,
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
        let extended = k_width != v_width
            || sliced_out > 0
            || a.sinks
            || a.picked
            || ring_kv
            || a.rel_bias
            || a.slot_bias;
        if !extended
            || kw != k_width
            || vk != kept
            || vc != context
            || v_seqs != seqs
            || v_most != most
            || v_kv != kv_heads
            || (!ring_kv && kept.name() != "dense")
            || (ring_kv && (a.picked || window == 0 || context <= window))
            || tree.node(sl).form.name() != "u32"
            || tree.node(pos).form.name() != "u32"
        {
            return None;
        }
        let keys = tree.node(k).extents[1].most().min(context);
        Some(Shapes {
            batch,
            queries: 1,
            heads,
            k_width,
            v_width,
            out_width,
            seqs,
            most,
            kv_heads,
            context,
            keys,
            ring_kv,
            window,
            whole_step: None,
            from: vec![q, k, v, sl, pos],
        })
    } else {
        if sliced_out > 0 || a.picked || node.args.len() < 3 {
            return None;
        }
        let [q, k, v] = [node.args[0], node.args[1], node.args[2]];
        let (&[seqs, queries, heads, k_width], &[k_seqs, keys, kv_heads, kw]) =
            (&tree.node(q).shape[..], &tree.node(k).shape[..])
        else {
            return None;
        };
        let &[v_seqs, v_keys, v_kv, v_width] = &tree.node(v).shape[..] else {
            return None;
        };
        let extended = k_width != v_width || a.sinks || a.rel_bias || a.slot_bias;
        // The places are constants of the kernel.
        let runtime = [q, k]
            .iter()
            .any(|&t| tree.node(t).extents[..2].iter().any(|e| e.runtime()));
        if !extended
            || runtime
            || kw != k_width
            || k_seqs != seqs
            || v_seqs != seqs
            || v_keys != keys
            || v_kv != kv_heads
            || queries == 0
            || seqs > MAX_ID
            || keys > MAX_ID
        {
            return None;
        }
        let (window, whole_step) = match a.mask {
            Mask::Causal => (0, [keys.checked_sub(queries)?, 1]),
            Mask::Back(w) if w > 0 => (usize::try_from(w).ok()?, [keys.checked_sub(queries)?, 1]),
            Mask::Bidirectional if !a.rel_bias => (0, [keys.checked_sub(1)?, 0]),
            _ => return None,
        };
        Some(Shapes {
            batch: seqs.checked_mul(queries)?,
            queries,
            heads,
            k_width,
            v_width,
            out_width: v_width,
            seqs,
            most: keys,
            kv_heads,
            context: keys,
            keys,
            ring_kv: false,
            window,
            whole_step: Some(whole_step),
            from: vec![q, k, v],
        })
    }
}

struct Extras {
    picks: usize,
    row_sinks: usize,
    fp32_sinks: usize,
    rel_win: usize,
    rel_dyn: usize,
    fp32_rel: usize,
    sb_stride: usize,
}

fn parse_extras(
    tree: &Tree,
    attend_t: T,
    a: &tessera_graph::Attend,
    sh: &mut Shapes,
) -> Option<Extras> {
    let node = tree.node(attend_t);
    let picks = match a.ids_arg() {
        Some(i) => {
            let ids = *node.args.get(i)?;
            let ids_node = tree.node(ids);
            if ids_node.form.name() != "u32"
                || ids_node.shape.len() != 2
                || ids_node.shape[0] != sh.batch
            {
                return None;
            }
            sh.from.push(ids);
            ids_node.shape[1]
        }
        None => 1,
    };
    let (row_sinks, fp32_sinks) = match a.sinks_arg() {
        Some(i) => {
            let sk = *node.args.get(i)?;
            let sk_shape = &tree.node(sk).shape[..];
            let per_row = if sk_shape == [sh.heads] {
                0usize
            } else if (a.ragged && sk_shape == [sh.batch, sh.heads])
                || (!a.ragged && sk_shape == [sh.seqs, sh.queries, sh.heads])
            {
                1usize
            } else {
                return None;
            };
            sh.from.push(sk);
            (per_row, fp32_flag(tree.node(sk).form)?)
        }
        None => (0, 1),
    };
    let (rel_win, rel_dyn, fp32_rel) = match a.rel_bias_arg() {
        Some(i) => {
            let rb = *node.args.get(i)?;
            let rb_node = tree.node(rb);
            let rw = if a.ragged {
                let &[b, h, rw] = &rb_node.shape[..] else {
                    return None;
                };
                if b != sh.batch || h != sh.heads {
                    return None;
                }
                rw
            } else {
                let &[s, q, h, rw] = &rb_node.shape[..] else {
                    return None;
                };
                if s != sh.seqs || q != sh.queries || h != sh.heads {
                    return None;
                }
                rw
            };
            if rw == 0 {
                return None;
            }
            let fr = fp32_flag(rb_node.form)?;
            let dyn_win = usize::from(
                rw > REL_DYN_W
                    && rw.is_multiple_of(WIDTH_STEP)
                    && !(a.picked && rw <= REL_STATIC_MAX),
            );
            if (dyn_win == 0 && rw > REL_STATIC_MAX) || (dyn_win == 1 && a.picked) {
                return None;
            }
            if dyn_win == 1 {
                let blocks = sh
                    .batch
                    .checked_mul(sh.heads)?
                    .checked_mul(rw / WIDTH_STEP)?;
                if !exact_offset(blocks, WIDTH_STEP * (2 + 2 * fr)) {
                    return None;
                }
            }
            sh.from.push(rb);
            (rw, dyn_win, fr)
        }
        None => (1, 0, 1),
    };
    let sb_stride = if let Some(i) = a.slot_bias_arg() {
        let sb = *node.args.get(i)?;
        let sb_node = tree.node(sb);
        if sb_node.form.name() != "f32"
            || sb_node.shape != [sh.seqs, sh.most, sh.kv_heads]
            || (a.picked && sh.most != sh.context)
            || (sb_node.extents[1].runtime() && (sh.seqs > 1 || a.picked))
            || sh.ring_kv
        {
            return None;
        }
        sh.from.push(sb);
        sh.most
    } else {
        1
    };
    Some(Extras {
        picks,
        row_sinks,
        fp32_sinks,
        rel_win,
        rel_dyn,
        fp32_rel,
        sb_stride,
    })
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
    let mut sh = parse_shapes(tree, attend_t, sliced_out)?;
    if sh.seqs == 0
        || sh.context == 0
        || sh.out_width > sh.v_width
        || sh.batch == 0
        || sh.heads == 0
        || sh.kv_heads == 0
        || !sh.heads.is_multiple_of(sh.kv_heads)
        || [sh.k_width, sh.v_width, sh.out_width]
            .iter()
            .any(|&d| d == 0 || !d.is_multiple_of(WIDTH_STEP))
    {
        return None;
    }
    let ex = parse_extras(tree, attend_t, a, &mut sh)?;
    let (fq, fk, fv, fo) = (
        fp32_flag(tree.node(sh.from[0]).form)?,
        fp32_flag(tree.node(sh.from[1]).form)?,
        fp32_flag(tree.node(sh.from[2]).form)?,
        fp32_flag(outer.form)?,
    );
    let seen = if a.picked { ex.picks } else { sh.keys };
    if sh.keys == 0 || seen == 0 {
        return None;
    }
    let listed = usize::from(a.ragged);
    let tune = MlaTune::at(&tree.knobs, plan_target(tree, sh.batch));
    let head_cores = pick_cores(sh.heads, tune.core_heads(), tune.max_cores());
    let row_cores = pick_cores(sh.batch, tune.core_rows(), tune.max_cores());
    let want_row = a.ragged && tune.by_row() != 0 && row_cores > 1;
    // Each row reads only its window of the kept keys.
    let near = if sh.window == 0 || a.picked {
        seen
    } else {
        seen.min(sh.window + PRODUCT_KEYS)
    };
    let max_prods = near.div_ceil(PRODUCT_KEYS).min(tune.products());
    let max_pass_rows = if a.rel_bias {
        tune.rows().min(tune.rel_rows())
    } else {
        tune.rows()
    };
    let compile_mode = |nc: usize, br: usize| {
        if a.picked
            && a.slot_bias
            && !(sh.kv_heads.is_multiple_of(8) && (br == 1 || sh.kv_heads.is_multiple_of(nc * 8)))
            && !exact_offset(sh.seqs.saturating_mul(sh.most), sh.kv_heads * 4)
        {
            return None;
        }
        let params = [
            ("n_cores", nc),
            ("by_row", br),
            ("listed", listed),
            ("batch", sh.batch),
            ("heads", sh.heads),
            ("kv_heads", sh.kv_heads),
            ("k_width", sh.k_width),
            ("v_width", sh.v_width),
            ("out_width", sh.out_width),
            ("slots", sh.seqs),
            ("context", sh.context),
            ("keys", sh.keys),
            ("window", sh.window),
            ("ring_kv", usize::from(sh.ring_kv)),
            ("has_sinks", usize::from(a.sinks)),
            ("row_sinks", ex.row_sinks),
            ("has_rel", usize::from(a.rel_bias)),
            ("rel_win", ex.rel_win),
            ("rel_dyn", ex.rel_dyn),
            ("has_sb", usize::from(a.slot_bias)),
            ("sb_stride", ex.sb_stride),
            ("picked", usize::from(a.picked)),
            ("picks", ex.picks),
            ("fp32_q", fq),
            ("fp32_k", fk),
            ("fp32_v", fv),
            ("fp32_sinks", ex.fp32_sinks),
            ("fp32_rel", ex.fp32_rel),
            ("fp32_out", fo),
        ];
        let own_r = if br == 1 {
            sh.batch.div_ceil(nc)
        } else {
            sh.batch
        };
        let own_h = if br == 1 { sh.heads } else { sh.heads / nc };
        let tiles = sh.keys.div_ceil(PRODUCT_KEYS);
        let rel_tile = if !a.rel_bias {
            0
        } else if ex.rel_dyn == 1 {
            38 + 4 * ex.fp32_rel + own_h
        } else {
            8 + ex.fp32_rel + own_h
        };
        let rel_posts = own_r
            .saturating_mul(sh.seqs)
            .saturating_mul(tiles)
            .saturating_mul(rel_tile);
        let min_blocks = sh.keys.div_ceil(max_prods * PRODUCT_KEYS);
        let pass_posts = 9 + sh.seqs
            * min_blocks
            * (14 + usize::from(a.rel_bias || a.slot_bias) * (4 + 2 * own_h));
        let mut r = if a.picked {
            1
        } else {
            own_r.min(max_pass_rows)
        };
        while r > 0 {
            if !a.picked {
                // The hardware sync counter is 16-bit (`u16::MAX` posts per unit).
                let posts = own_r
                    .div_ceil(r)
                    .saturating_mul(pass_posts)
                    .saturating_add(rel_posts);
                if posts > u16::MAX as usize {
                    break;
                }
            }
            let mut consts = vec![("scale", Const::Value(a.scale))];
            if let Some(step) = sh.whole_step {
                let words = places(sh.batch, sh.queries, step, r);
                consts.push(("places", Const::Words(words)));
            }
            let mut p = params.to_vec();
            p.push(("rows", r));
            if let Some(hit) = KERNEL.largest_with(tree, &p, &consts, "products", max_prods) {
                return Some(hit);
            }
            r /= 2;
        }
        None
    };
    let by_row = want_row.then(|| compile_mode(row_cores, 1)).flatten();
    let (text, _) = by_row.or_else(|| compile_mode(head_cores, 0))?;

    let reads: Vec<_> = sh.from.iter().map(|&t| tree.node(t).form).collect();
    let len = sh.batch * sh.heads * sh.out_width;
    let kernel = AxKernel {
        name: "ax8860_mla",
        text,
        sizes: vec![
            sh.batch,
            sh.heads,
            sh.kv_heads,
            sh.k_width,
            sh.out_width,
            seen,
        ],
        work: sh.batch * sh.heads * seen * (sh.k_width + sh.out_width),
        reads,
        writes: vec![outer.form],
    };
    Some(vec![Draft::new(kernel, sh.from, len)])
}

tessera_lower::rule!("ax8860_mla", propose, lacks = LACKS);
