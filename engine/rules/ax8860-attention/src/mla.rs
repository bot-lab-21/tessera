//! Extended attention lowering rule for the NPU.

use crate::attention::places;
use crate::chunk::{Built, Chunk, TimedKernel};
use crate::dual_attend::byte_values;
use crate::passes::{Reach, RowPasses, core_rows};
use crate::rope_util::exact_offset;
use crate::tiles::{Bank, tile_table};
use crate::{ATTEND_INCLUDES, PRODUCT_KEYS};
use std::cell::Cell;
use tessera_ax8860_axk::{
    AxKernel, Axk, Const, KeptKernel, KeptOut, LACKS, case_cycles, fp32_flag, mean_cycles,
    pick_cores,
};
use tessera_graph::{Mask, Op, View};
use tessera_lower::{Draft, T, Term, Tree, plan_target};

static KERNEL: Axk = Axk::including(include_str!("mla.axk"), ATTEND_INCLUDES);
/// Minimum head width alignment in elements.
const WIDTH_STEP: usize = 16;
/// Limit for exact 24-bit ID decoding.
const MAX_ID: usize = 1 << 23;
/// OCM bytes of one core.
const OCM_BYTES: usize = 7 << 20;
/// Least program bytes of one job.
const JOB_BYTES: usize = 64;
/// Width of one dynamic relative-bias window load.
const REL_DYN_W: usize = 144;
/// Maximum static relative-bias window width for one conv pass.
const REL_STATIC_MAX: usize = 384;

tessera_lower::knob_table! {
    kernel "ax8860_mla" as MlaTune;
    // Products of one run, if OCM has space.
    products = 24, knob 1..=1024;
    // Most rows of one pass.
    rows = 64, knob 1..=u32::MAX as u64;
    // Most rows of one pass when relative bias is present.
    rel_rows = 4, knob 1..=u32::MAX as u64;
    // Minimum heads to split across cores.
    core_heads = 4, knob 1..=1024;
    // Minimum rows of several slots to split across cores.
    core_rows = 4, knob 1..=1024;
    // Minimum rows of one slot to split across cores.
    slot_rows = 40, knob 1..=1024;
    // Least score and value elements for each vector unit.
    unit_work = 6144, knob 1..=u32::MAX as u64;
    // Most unrolled passes over rows, if a loop fits.
    row_passes = 4, knob 0..=u32::MAX as u64;
    // Row split: 0 never, 1 if faster, 2 always.
    by_row = 1, knob 0..=2;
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
    // Rows of different slots read different keys.
    let least_rows = if sh.seqs > 1 {
        tune.core_rows()
    } else {
        tune.slot_rows()
    };
    let row_cores = pick_cores(sh.batch, least_rows, tune.max_cores());
    let want_row = a.ragged && tune.by_row() != 0 && row_cores > 1;
    // Each row reads only its window of the kept keys.
    let near_tiles = |rows: usize| {
        let near = if sh.window == 0 || a.picked {
            seen
        } else {
            // The first key can be the last of its tile.
            seen.min(sh.window + rows + PRODUCT_KEYS - 1)
        };
        near.div_ceil(PRODUCT_KEYS)
    };
    let max_pass_rows = if a.rel_bias {
        tune.rows().min(tune.rel_rows())
    } else {
        tune.rows()
    };
    let bank = Bank {
        slots: sh.seqs,
        keys: sh.keys,
        ring: sh.ring_kv,
    };
    let reach = Reach {
        bank: &bank,
        earlier: (sh.window > 0).then_some(sh.window),
        batch: sh.batch,
        starts: None,
    };
    let fastest = Cell::new(f64::INFINITY);
    let tile_words = if a.picked {
        None
    } else {
        let key_row = sh.kv_heads * sh.k_width * (2 + 2 * fk);
        let value_row = sh.kv_heads * sh.v_width * (2 + 2 * fv);
        let rows = [
            (sh.context, key_row),
            (sh.context, value_row),
            (ex.sb_stride, sh.kv_heads * 4),
        ];
        Some(tile_table(&bank, rows)?)
    };
    let compile_mode = |nc: usize, br: usize| {
        if a.picked
            && a.slot_bias
            && !(sh.kv_heads.is_multiple_of(8) && (br == 1 || sh.kv_heads.is_multiple_of(nc * 8)))
            && !exact_offset(sh.seqs.saturating_mul(sh.most), sh.kv_heads * 4)
        {
            return Vec::new();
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
            ("unit_work", tune.unit_work()),
        ];
        let own_r = if br == 1 {
            sh.batch.div_ceil(nc)
        } else {
            sh.batch
        };
        let own_h = if br == 1 { sh.heads } else { sh.heads / nc };
        let rel_posts = if !a.rel_bias {
            0
        } else if ex.rel_dyn == 1 {
            38 + 4 * ex.fp32_rel + own_h
        } else {
            8 + ex.fp32_rel + own_h
        };
        // Least writes of the busiest unit for each pass.
        let pass_posts = 23 + usize::from(a.rel_bias || a.slot_bias) * (4 + 2 * own_h);
        let mut r = if a.picked {
            1
        } else {
            own_r.min(max_pass_rows)
        };
        // Limits are the 16-bit sync counter and the OCM.
        let most_posts = (OCM_BYTES / (JOB_BYTES * nc)).min(u16::MAX as usize);
        let mut hits = Vec::new();
        let mut best = usize::MAX;
        while r > 0 {
            let mut consts = vec![
                ("scale", Const::Value(a.scale)),
                ("byte_values", Const::Words(byte_values())),
            ];
            if let Some(step) = sh.whole_step {
                let words = places(sh.batch, sh.queries, step, r);
                consts.push(("places", Const::Words(words)));
            }
            if let Some(words) = &tile_words {
                consts.push(("tile_tbl", Const::Words(words.clone())));
            }
            let row_passes = RowPasses {
                cores: if br == 1 {
                    core_rows(sh.batch, nc)
                } else {
                    vec![0..sh.batch; nc]
                },
                size: r,
            };
            let long = row_passes.most() > 1;
            let near_tiles = near_tiles(r);
            let least_runs = near_tiles.div_ceil(tune.products());
            let many = !a.picked && row_passes.most() > tune.row_passes().max(1);
            if many && fastest.get().is_finite() {
                break;
            }
            let mut runs = least_runs;
            // Half the rows must need half the runs.
            while runs <= best / 2 {
                let products = near_tiles.div_ceil(runs);
                let passes = own_r.div_ceil(r).saturating_mul(pass_posts);
                let posts = passes.saturating_add((own_r * products).saturating_mul(rel_posts));
                let fits = a.picked || posts <= most_posts;
                let text_with = |only_pass, folded| {
                    let own = [
                        ("rows", r),
                        ("products", products),
                        ("only_pass", only_pass),
                        ("folded", folded),
                    ];
                    KERNEL.exact_with(tree, &[&params[..], &own].concat(), &consts)
                };
                let first_pass = usize::from(long);
                let folded = usize::from(fits && text_with(first_pass, 1).is_some());
                let text_of = |only_pass| text_with(only_pass, folded);
                let timed = || {
                    row_passes.parts(&reach, text_of, |_, tiles| {
                        let tiles = if a.picked { near_tiles } else { tiles };
                        tiles.div_ceil(products)
                    })
                };
                if let Some(timed) = fits.then(timed).flatten() {
                    best = runs;
                    // A long program must be faster than the others.
                    let time = mean_cycles(&timed);
                    if (!long || time < fastest.get())
                        && let Some(text) = text_of(0)
                    {
                        hits.push(Built {
                            text,
                            timed: vec![timed],
                            scratch: 0,
                        });
                        fastest.set(fastest.get().min(time));
                    }
                } else if products == 1 {
                    break;
                } else {
                    runs = near_tiles.div_ceil(products - 1);
                }
            }
            if best == least_runs {
                break;
            }
            r /= 2;
        }
        hits
    };
    let plain = a.ragged && !a.picked && !a.rel_bias && !a.slot_bias && ex.row_sinks == 0;
    let chunk = Chunk {
        params: vec![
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
            ("fp32_q", fq),
            ("fp32_k", fk),
            ("fp32_v", fv),
            ("fp32_sinks", ex.fp32_sinks),
            ("fp32_out", fo),
        ],
        scale: a.scale,
        batch: sh.batch,
        heads: sh.heads,
        kv_heads: sh.kv_heads,
        k_width: sh.k_width,
        out_width: sh.out_width,
        one_bank: false,
        bank: &bank,
        window: sh.window,
        starts: None,
        rows: [
            (sh.context, sh.kv_heads * sh.k_width * (2 + 2 * fk)),
            (sh.context, sh.kv_heads * sh.v_width * (2 + 2 * fv)),
        ],
        ends: [(sh.k_width, fq), (sh.out_width, fo)]
            .map(|(width, long)| sh.heads * width * (2 + 2 * long)),
        picks: None,
        tree,
    };
    let looped = if plain { chunk.build() } else { Vec::new() };
    for one in &looped {
        fastest.set(fastest.get().min(case_cycles(&one.timed)));
    }
    let only_loops = chunk.always() && !looped.is_empty();
    let mut hits = Vec::new();
    if want_row && !only_loops {
        hits = compile_mode(row_cores, 1);
    }
    if !only_loops && (hits.is_empty() || tune.by_row() < 2) {
        hits.extend(compile_mode(head_cores, 0));
    }
    // The sinks are before the slots in the loop.
    let mut loop_from = sh.from.clone();
    if plain {
        loop_from[3..].rotate_right(usize::from(a.sinks));
    }
    let hits = hits.into_iter().map(|hit| (hit, &sh.from));
    let hits = hits.chain(looped.into_iter().map(|hit| (hit, &loop_from)));

    let len = sh.batch * sh.heads * sh.out_width;
    let mut drafts = Vec::new();
    for (choice, (Built { text, timed, .. }, from)) in (0..).zip(hits) {
        let reads = from.iter().map(|&t| tree.node(t).form).collect();
        let run = KeptKernel {
            base: AxKernel {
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
            },
            kept_out: KeptOut::None,
            skip_tail: 0,
            passes: 1.into(),
            commit_text: None,
        };
        drafts.push(Draft::new(TimedKernel { run, timed }, from.clone(), len).choice(choice));
    }
    Some(drafts)
}

tessera_lower::rule!("ax8860_mla", propose, lacks = LACKS);
