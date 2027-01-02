//! Sparse top-k indexer (`Op::SparseIndex`) lowering rule for the NPU.

use crate::PRODUCT_KEYS;
use std::iter::successors;
use tessera_ax8860_axk::{
    AxKernel, Axk, Const, IDS_AXK, INT_MATH_AXK, KeptKernel, KeptOut, LACKS, fp32_flag,
};
use tessera_graph::{Op, SparseIndex, Stage};
use tessera_lower::form::{F32_FORM, Load as Stored, U32_FORM, kv_read, plain};
use tessera_lower::{Draft, Read, T, Term, Tree, plan_target};

const INCLUDES: &[(&str, &str)] = &[
    ("ids.axk", IDS_AXK),
    ("int_math.axk", INT_MATH_AXK),
    ("top_k.axk", include_str!("top_k.axk")),
    ("sparse_batch.axk", include_str!("sparse_batch.axk")),
];
static KERNEL: Axk = Axk::including(include_str!("sparse_index.axk"), INCLUDES);
const DIM_STEP: usize = 16;
/// Words of one pass.
const PASS_WORDS: usize = 16;

tessera_lower::knob_table! {
    kernel "ax8860_sparse_index" as SparseIndexTune;
    // Key products scored per tile.
    products = 4, knob 1..=64;
    // Mantissa bits of the top-k threshold. 23 is exact.
    bsearch_steps = 23, knob 16..=23;
    // Search radix for single-row threshold search (2 or 4).
    bsearch_radix = 4, knob 2..=4;
    // Cooperate across 4 cores on small batches.
    coop = 1, knob 0..=1;
    // Parallel vector units per core.
    teng_units = 4, knob 1..=4;
    // Rows batched per vector reduction.
    row_batch = 8, knob 1..=8;
    // Row groups processed per loop pass.
    groups_per_pass = 1, knob 1..=8;
    // Most kilobytes of OCM for a program.
    prog_kb = 1536, knob 256..=4096;
    // Kilobytes for a program to try first.
    least_kb = 360, knob 360..=4096;
    // Most keys of a row that one pass scores.
    span_keys = 262144, knob 512..=1048576;
    // Columns of the last sum of a count.
    fold_least = 512, knob 128..=16384;
    // Minimum rows to split across cores.
    core_rows = 4, knob 1..=1024;
    // Maximum cores for one launch.
    max_cores = 4, knob 1..=4;
}

fn kept_comp(
    tree: &Tree,
    id: T,
    seqs: usize,
    want_w: usize,
) -> Option<(usize, Read, Option<Read>, &'static dyn Stored)> {
    let node = tree.node(id);
    let (ki, read, dep, form) = if let Term::Op(Op::CacheComp(c)) = node.term {
        let form = kv_read(tree.kept_row_form(c.kept));
        (c.kept, Read::Kept(c.kept), Some(Read::Node(id)), form)
    } else if let Term::Op(Op::Append(k)) = node.term {
        (k, Read::Node(id), None, kv_read(node.form))
    } else {
        return None;
    };
    let (_, layout, ctx) = tree.kept_layout(ki)?;
    let shape = tree.fixed_kept(ki)?;
    if layout.name() != "dense"
        || ctx == 0
        || shape.first().copied() != Some(seqs)
        || shape.last().copied() != Some(want_w)
    {
        return None;
    }
    Some((ctx, read, dep, form))
}

fn checked_i32(val: usize) -> Option<i32> {
    i32::try_from(val).ok()
}

/// Bytes from one row to the next.
struct Strides {
    q: usize,
    w: usize,
    /// Slots and positions. 0 for whole sequences.
    ids: usize,
    out: usize,
    cand: usize,
}

/// Spans and cores of one row.
#[derive(Clone, Copy)]
struct Spans {
    count: usize,
    keys: usize,
    /// All keys of a slot.
    all: usize,
    block: usize,
    ways: usize,
    /// Key columns that one way keeps.
    kept: usize,
}

impl Spans {
    /// FP32 elements of one row, for keys and then blocks.
    fn row_words(&self) -> usize {
        2 * self.ways * self.kept + self.count * (self.keys / self.block)
    }
}

/// The rows and spans of one core, in order.
fn passes(core: usize, [cores, rows, each]: [usize; 3], spans: &Spans) -> Vec<(usize, usize)> {
    let (count, ways) = (spans.count, spans.ways);
    let mut out = Vec::new();
    if ways > 1 {
        let own = count / ways;
        for row in 0..rows {
            out.extend((core * own..(core + 1) * own).map(|span| (row, span)));
        }
    } else if core < cores {
        let (base, rem) = (rows / cores, rows % cores);
        let start = core * base + core.min(rem);
        let len = base + usize::from(core < rem);
        for group in 0..len.div_ceil(each) {
            let row = start + (group * each).min(len - each);
            out.extend((0..count).map(|span| (row, span)));
        }
    }
    out
}

fn build_steps(
    hw_cores: usize,
    shape: [usize; 3],
    spans: &Spans,
    strides: &Strides,
) -> Option<(Vec<i32>, usize)> {
    let of_cores: Vec<_> = (0..hw_cores).map(|c| passes(c, shape, spans)).collect();
    let most = of_cores.iter().map(Vec::len).max()?;
    let mut words = vec![0i32; hw_cores * (most + 1) * PASS_WORDS];
    for (c, own) in of_cores.iter().enumerate() {
        let table = c * (most + 1);
        for (p, &(row, span)) in own.iter().enumerate() {
            let way = span * spans.ways / spans.count;
            let work = row * spans.row_words() * 4;
            let begin = span * spans.keys;
            let from = begin.min(spans.all - spans.keys);
            let old = begin - from;
            let in_row = [
                row * strides.q,
                row * strides.w,
                row * strides.ids.max(1),
                row * strides.ids,
                row * strides.out,
                row * strides.cand,
                (table + p + 1) * PASS_WORDS * 4,
                0,
                work + (2 * spans.ways * spans.kept + span * (spans.keys / spans.block)) * 4,
                old,
                from,
                usize::from((span * spans.ways).is_multiple_of(spans.count)),
                span,
                from / spans.block,
                old / spans.block,
                work + way * spans.kept * 4,
            ];
            for (i, value) in in_row.into_iter().enumerate() {
                words[(table + p) * PASS_WORDS + i] = checked_i32(value)?;
            }
        }
        words[(table + own.len()) * PASS_WORDS + 7] = 1;
    }
    Some((words, most))
}

/// Rows with the factors of the threshold search.
fn power_words() -> Vec<i32> {
    let mut words = vec![0i32; 64];
    for (i, e) in [64, 64, 32, 16, 8, 4, 2, 1].into_iter().enumerate() {
        words[i * 8] = 2f32.powi(e).to_bits() as i32;
    }
    words
}

/// 4-way exponent trials and mantissa step weights.
fn power_words4() -> Vec<i32> {
    let mut words = vec![0i32; 16 * 8];
    let vals: [f32; 15] = [
        2f32.powi(-28),
        2f32.powi(36),
        2f32.powi(36),
        2f32.powi(16),
        2f32.powi(32),
        2f32.powi(48),
        2f32.powi(4),
        2f32.powi(8),
        2f32.powi(12),
        2f32.powi(1),
        2f32.powi(2),
        2f32.powi(3),
        1.0,
        2.0,
        3.0,
    ];
    for (i, v) in vals.into_iter().enumerate() {
        words[i * 8] = v.to_bits() as i32;
    }
    words
}

/// Absorbs an unshared scalar multiplier on `w`.
fn unscale_w(tree: &Tree, w: T) -> (T, f32, bool) {
    if !tree.leaf(w) && !tree.output(w) && tree.readers_of(w).len() == 1 {
        let node = tree.node(w);
        if let Term::Stage(Stage::Scale(s)) = node.term
            && s.is_finite()
        {
            let src = node.args[0];
            if fp32_flag(plain(tree.node(src).form)).is_some() {
                let is_bf16 = fp32_flag(plain(node.form)) == Some(0);
                let exact_pow2 = s != 0.0 && (s.to_bits() & 0x7f_ffff) == 0;
                return (src, s, is_bf16 && !exact_pow2);
            }
        }
    }
    (w, 1.0, false)
}

/// The first byte of each span of each slot.
fn key_offsets(slots: usize, slot_bytes: usize, key: usize, spans: &Spans) -> Option<Vec<i32>> {
    let mut words = Vec::with_capacity(slots * spans.count * 8);
    for slot in 0..slots {
        for span in 0..spans.count {
            let from = (span * spans.keys).min(spans.all - spans.keys);
            let at = slot.checked_mul(slot_bytes)?.checked_add(from * key)?;
            words.extend([checked_i32(at)?, 0, 0, 0, 0, 0, 0, 0]);
        }
    }
    Some(words)
}

/// The values for all kernels of one node.
struct Site<'a> {
    tree: &'a Tree<'a>,
    base: Vec<(&'static str, usize)>,
    slots: usize,
    slot_bytes: usize,
    key_bytes: usize,
    hw_cores: usize,
    active: usize,
    rows: usize,
    products: usize,
    /// Kilobytes for a program to try first.
    least_kb: usize,
    w_scale: f32,
    bsearch_radix: usize,
    strides: Strides,
    /// Whether rows of a slot share key tiles.
    share_keys: bool,
}

/// A kernel text, its passes and its temporary elements.
type Built = (&'static str, usize, usize);

impl Site<'_> {
    /// The kernel for groups of `[units, row_batch, parts, groups]`.
    fn build(&self, masked: bool, spans: &Spans, group: [usize; 4], coop: bool) -> Option<Built> {
        let [units, batch, parts, groups] = group;
        let wide = spans.ways > 1;
        let (hw, active) = if wide || coop {
            (4, 4)
        } else {
            (self.hw_cores, self.active)
        };
        let (steps, passes) = if coop {
            (vec![0i32; 4 * 2 * PASS_WORDS], 1)
        } else {
            let shape = [active, self.rows, units * batch * groups];
            build_steps(hw, shape, spans, &self.strides)?
        };
        let offsets = key_offsets(self.slots, self.slot_bytes, self.key_bytes, spans)?;
        let radix = if self.bsearch_radix >= 4 && batch == 1 {
            4
        } else {
            2
        };
        let mut params = self.base.clone();
        params.extend([
            ("n_cores", hw),
            ("active_cores", active),
            ("masked", usize::from(masked)),
            ("spans", spans.count),
            ("span_keys", if spans.count > 1 { spans.keys } else { 0 }),
            ("ways", spans.ways),
            ("coop", usize::from(coop)),
            ("share_keys", usize::from(self.share_keys)),
            ("teng_units", units),
            ("row_batch", batch),
            ("parts", parts),
            ("groups_per_pass", groups),
            ("max_passes", passes),
            ("bsearch_radix", radix),
        ]);
        let mut consts = vec![
            ("step_words", Const::Words(steps)),
            ("k_slot_offs", Const::Words(offsets)),
            ("none_words", Const::Words(vec![-1i32; 128])),
            ("w_scale", Const::Value(self.w_scale)),
        ];
        if radix == 4 {
            consts.push(("power_words4", Const::Words(power_words4())));
        } else {
            consts.push(("power_words", Const::Words(power_words())));
        }
        let part_step = PRODUCT_KEYS * parts;
        let cols_pad = spans.keys.next_multiple_of(part_step);
        let most = if coop {
            (cols_pad / (4 * parts))
                .div_ceil(PRODUCT_KEYS)
                .min(self.products)
        } else {
            spans.keys.div_ceil(PRODUCT_KEYS).min(self.products)
        };
        let (text, products) =
            KERNEL.largest_with(self.tree, &params, &consts, "products", most.max(1))?;
        // Joined kernels share the largest program size.
        params.push(("products", products));
        let least = ("prog_kb", self.least_kb);
        let small = KERNEL.least_with(self.tree, &params, &consts, least);
        let text = small.unwrap_or(text);
        let scratch = if coop {
            self.rows * (cols_pad + cols_pad / 2)
        } else if wide {
            self.rows * spans.row_words()
        } else {
            0
        };
        Some((text, passes, scratch))
    }

    /// The largest groups of rows that fit in one pass.
    fn grouped(&self, masked: bool, spans: &Spans, knobs: [usize; 3]) -> Option<Built> {
        let least = self.rows / self.active;
        let [max_u, max_rb, max_gpp] = knobs;
        let halves = |most: usize| successors(Some(most.max(1)), |&n| (n > 1).then_some(n / 2));
        for units in halves(least.min(max_u)) {
            for batch in halves((least / units).min(max_rb)) {
                // One row can use the free units.
                let most_parts = if batch == 1 {
                    1 << (max_u / units).ilog2()
                } else {
                    1
                };
                for parts in halves(most_parts) {
                    for groups in halves((least / (units * batch)).min(max_gpp)) {
                        let group = [units, batch, parts, groups];
                        if let Some(built) = self.build(masked, spans, group, false) {
                            return Some(built);
                        }
                    }
                }
            }
        }
        None
    }
}

fn live_cand_len(tree: &Tree, c: T, cand_stride: usize, cand_off: usize) -> usize {
    let raw = cand_stride - cand_off;
    let Term::Op(Op::SparseIndex(src)) = tree.node(c).term else {
        return raw;
    };
    if src.has_cand || src.cand_topk == 0 || cand_off < src.topk as usize || src.ratio == 0 {
        return raw;
    }
    let Some(&sk) = tree.node(c).args.get(2) else {
        return raw;
    };
    let sctx = if src.ragged {
        let &[ss, _, skd] = &tree.node(sk).shape[..] else {
            return raw;
        };
        let Some((k_ctx, _, _, _)) = kept_comp(tree, sk, ss, skd) else {
            return raw;
        };
        k_ctx
    } else if let Some(&c_dim) = tree.node(sk).shape.get(1) {
        c_dim
    } else {
        return raw;
    };
    let blks = (sctx / src.ratio as usize).div_ceil(src.block_size.max(1) as usize);
    let live = blks.saturating_sub(cand_off - src.topk as usize);
    raw.min(live.max(1))
}

/// Whether a list is in order, with empty entries last.
fn is_ordered(tree: &Tree, c: T, cand_off: usize) -> bool {
    let Term::Op(Op::SparseIndex(src)) = &tree.node(c).term else {
        return false;
    };
    cand_off == src.topk as usize && src.cand_topk > 0
}

/// Whether the candidate list of `at` has all visible blocks.
fn lists_all_blocks(tree: &Tree, at: T, cfg: &SparseIndex, max_blks: usize) -> bool {
    let args = &tree.node(at).args;
    let source = tree.node(args[3]);
    let Term::Op(Op::SparseIndex(src)) = &source.term else {
        return false;
    };
    let same = (src.ratio, src.block_size, src.ragged) == (cfg.ratio, cfg.block_size, cfg.ragged);
    same && !src.has_cand
        && src.topk == cfg.cand_off
        && src.cand_topk as usize >= max_blks
        && (source.args[2], &source.args[3..]) == (args[2], &args[4..])
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if tree.lanes != 16 {
        return None;
    }
    let node = tree.node(at);
    let Term::Op(Op::SparseIndex(cfg)) = &node.term else {
        return None;
    };
    let ratio = cfg.ratio as usize;
    let topk = cfg.topk as usize;
    let ctopk = cfg.cand_topk as usize;
    let bs = cfg.block_size.max(1) as usize;
    if ratio == 0 || topk == 0 || (cfg.has_cand && ctopk > 0) {
        return None;
    }
    let (&q, &w, &k) = (node.args.first()?, node.args.get(1)?, node.args.get(2)?);
    let (seqs, total_rows, ctx, ih, id, k_read, dep, k_form) = if cfg.ragged {
        let &[rows, h, d] = &tree.node(q).shape[..] else {
            return None;
        };
        let &[s, _, kd] = &tree.node(k).shape[..] else {
            return None;
        };
        if !d.is_multiple_of(ratio) || kd != d / ratio {
            return None;
        }
        let (k_ctx, rd, dp, kf) = kept_comp(tree, k, s, kd)?;
        if !k_ctx.is_multiple_of(ratio) {
            return None;
        }
        (s, rows, k_ctx, h, d, rd, dp, kf)
    } else {
        let &[s, c, h, d] = &tree.node(q).shape[..] else {
            return None;
        };
        if tree.node(k).shape != [s, c, d] {
            return None;
        }
        (
            s,
            s.checked_mul(c)?,
            c,
            h,
            d,
            Read::Node(k),
            None,
            plain(tree.node(k).form),
        )
    };
    if seqs == 0
        || total_rows == 0
        || ctx < ratio
        || ctx >= 1 << 23
        || ih == 0
        || id == 0
        || !id.is_multiple_of(DIM_STEP)
    {
        return None;
    }
    let (w_src, w_scale, round_w) = unscale_w(tree, w);
    let q_form = plain(tree.node(q).form);
    let w_form = plain(tree.node(w_src).form);
    let (fq, fw, fk) = (fp32_flag(q_form)?, fp32_flag(w_form)?, fp32_flag(k_form)?);
    let max_comp = ctx / ratio;
    let has_cand = cfg.has_cand && !lists_all_blocks(tree, at, cfg, max_comp.div_ceil(bs));
    let (cand, cand_stride, cand_off, cand_len) = if has_cand {
        let c = *node.args.get(3)?;
        if tree.node(c).form.name() != "u32" {
            return None;
        }
        let stride = *tree.node(c).shape.last()?;
        let off = (cfg.cand_off as usize).min(stride);
        if stride <= off {
            return None;
        }
        let len = live_cand_len(tree, c, stride, off);
        (Some(c), stride, off, len)
    } else {
        (None, 1, 0, 1)
    };
    let (sl, pos) = if cfg.ragged {
        let off = 3 + usize::from(cfg.has_cand);
        let [s, p] = [*node.args.get(off)?, *node.args.get(off + 1)?];
        if tree.node(s).form.name() != "u32" || tree.node(p).form.name() != "u32" {
            return None;
        }
        (Some(s), Some(p))
    } else {
        (None, None)
    };

    let tune = SparseIndexTune::at(&tree.knobs, plan_target(tree, total_rows));
    let active = if total_rows >= 2 && tune.max_cores() >= 2 && total_rows >= tune.core_rows() {
        total_rows.min(tune.max_cores())
    } else {
        1
    };
    let hw_cores = if active > 1 { 4 } else { 1 };
    let max_cols = if has_cand { cand_len * bs } else { max_comp };
    let out_w = cfg.out_len() as usize;
    let k_elem = if fk == 1 { 4 } else { 2 };
    let (slot_rows, per_key) = if cfg.ragged {
        (max_comp, 1)
    } else {
        (ctx, ratio)
    };
    let strides = Strides {
        q: ih * id * if fq == 1 { 4 } else { 2 },
        w: ih * if fw == 1 { 4 } else { 2 },
        ids: if cfg.ragged { 4 } else { 0 },
        out: out_w * 4,
        cand: if has_cand { cand_stride * 4 } else { 0 },
    };
    let base = vec![
        ("ragged", usize::from(cfg.ragged)),
        ("slots", seqs),
        ("batch", total_rows),
        ("ctx", ctx),
        ("ih", ih),
        ("id", id),
        ("ratio", ratio),
        ("topk", topk),
        ("cand_topk", ctopk),
        ("bs", bs),
        ("has_cand", usize::from(has_cand)),
        ("cand_stride", cand_stride),
        ("cand_off", cand_off),
        ("cand_len", cand_len),
        ("fp32_q", fq),
        ("fp32_w", fw),
        ("round_w", usize::from(round_w)),
        ("fp32_k", fk),
        ("fold_least", tune.fold_least()),
        ("bsearch_steps", tune.bsearch_steps()),
        ("prog_kb", tune.prog_kb()),
    ];
    let mut site = Site {
        tree,
        base,
        slots: seqs,
        slot_bytes: slot_rows.checked_mul(id)?.checked_mul(k_elem)?,
        key_bytes: per_key * id * k_elem,
        hw_cores,
        active,
        rows: total_rows,
        products: tune.products(),
        least_kb: tune.least_kb(),
        w_scale,
        bsearch_radix: tune.bsearch_radix(),
        strides,
        share_keys: true,
    };
    let knobs = [tune.teng_units(), tune.row_batch(), tune.groups_per_pass()];
    let whole = Spans {
        count: 1,
        keys: max_comp,
        all: max_comp,
        block: bs,
        ways: 1,
        kept: 0,
    };
    let in_one_pass = max_comp <= tune.span_keys();
    let mut built = vec![
        in_one_pass
            .then(|| site.grouped(has_cand, &whole, knobs))
            .flatten(),
    ];
    let parts = 1 << tune.teng_units().ilog2();
    let part_step = PRODUCT_KEYS * parts;
    let cols_pad = max_comp.next_multiple_of(part_step);
    let coop_ok = tune.coop() > 0
        && in_one_pass
        && !has_cand
        && topk < max_comp
        && total_rows < 4
        && tune.max_cores() >= 4
        && topk.div_ceil(PRODUCT_KEYS) >= 4
        && cols_pad.is_multiple_of(4 * part_step)
        && max_comp > 3 * (cols_pad / 4);
    if coop_ok {
        built.push(site.build(false, &whole, [1, 1, parts, 1], true));
    }
    let full_blocks = max_comp.is_multiple_of(bs) && bs <= 16 && 128usize.is_multiple_of(bs);
    if has_cand
        && full_blocks
        && (cfg.ragged || ratio == 1)
        && is_ordered(tree, *node.args.get(3)?, cand_off)
    {
        built.push(site.grouped(false, &whole, knobs));
    }
    // A row in spans uses all units of a core.
    let step = lcm(parts * PRODUCT_KEYS, 8 * bs);
    for ways in [1, 4] {
        // Full groups of rows already use all cores.
        if ways > 1 && total_rows.is_multiple_of(ways) {
            continue;
        }
        let least = max_comp.div_ceil(tune.span_keys()).max(2);
        let least = least.next_multiple_of(ways);
        // The longest span that fits
        for count in successors(Some(least), |&n| Some(n * 2)) {
            let keys = max_comp.div_ceil(count).next_multiple_of(step);
            let fits = keys * (count - 1) < max_comp && (max_comp - keys).is_multiple_of(bs);
            if !fits || tune.max_cores() < ways {
                break;
            }
            let spans = Spans {
                count,
                keys,
                ways,
                kept: topk.next_multiple_of(parts * PRODUCT_KEYS),
                ..whole
            };
            if let Some(one) = site.build(has_cand, &spans, [1, 1, parts, 1], false) {
                built.push(Some(one));
                break;
            }
        }
    }

    // Own keys need less OCM, so more units can fit.
    if in_one_pass && seqs == 1 && total_rows / active >= 2 {
        site.share_keys = false;
        built.push(site.grouped(has_cand, &whole, knobs));
    }

    let mut reads = vec![Read::Node(q), Read::Node(w_src), k_read];
    let mut read_forms = vec![q_form, w_form, k_form];
    if let Some(c) = cand {
        reads.push(Read::Node(c));
        read_forms.push(U32_FORM);
    }
    if let (Some(s), Some(p)) = (sl, pos) {
        reads.extend([Read::Node(s), Read::Node(p)]);
        read_forms.extend([U32_FORM, U32_FORM]);
    }
    let bound = reads.len();
    if let Some(d) = dep {
        reads.push(d);
        read_forms.push(tree.node(k).form);
    }
    if cfg.has_cand && !has_cand {
        reads.push(Read::Node(node.args[3]));
        read_forms.push(U32_FORM);
    }
    let skip_tail = reads.len() - bound;
    let out_len = total_rows * out_w;
    let mut drafts = Vec::new();
    for (choice, (text, passes, scratch)) in built.into_iter().flatten().enumerate() {
        let mut writes: Vec<&'static dyn Stored> = vec![U32_FORM];
        if scratch > 0 {
            writes.push(F32_FORM);
        }
        let kernel = KeptKernel {
            base: AxKernel {
                name: "ax8860_sparse_index",
                text,
                sizes: vec![seqs, total_rows, max_cols, ih, id, topk, ctopk],
                work: total_rows * max_cols * ih * id * 2,
                reads: read_forms.clone(),
                writes,
            },
            kept_out: KeptOut::None,
            skip_tail,
            passes: passes.into(),
            commit_text: None,
        };
        let draft = Draft::new(kernel, reads.clone(), out_len);
        drafts.push(draft.scratch(scratch).choice(choice));
    }
    Some(drafts)
}

fn lcm(a: usize, b: usize) -> usize {
    let (mut x, mut y) = (a, b);
    while y > 0 {
        (x, y) = (y, x % y);
    }
    a / x * b
}

tessera_lower::rule!("ax8860_sparse_index", propose, lacks = LACKS);
