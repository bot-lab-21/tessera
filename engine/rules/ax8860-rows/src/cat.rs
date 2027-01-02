//! Non-last-axis and multi-input concat lowering.

use crate::cost::{Costs, Tile, load, store};
use crate::permute::elem_bytes;
use crate::pick_cores;
use crate::view::{INNER_STEP, Spec, ViewTune, elem_kind};
use tessera_ax8860_axk::{
    AxKernel, Axk, Const, LANES, OCM_BYTES, Passes, core_part, largest_tiles,
};
use tessera_graph::{Op, View};
use tessera_lower::form::Load as Stored;
use tessera_lower::{Draft, T, Term, Tree, plan_target};

static CAT_MANY: Axk = Axk::new(include_str!("cat_many.axk"));
// Step table holds 8 input offsets per row.
const MAX_INPUTS: usize = 8;
const ROW_WORDS: usize = 16;
const ROW_BYTES: usize = ROW_WORDS * size_of::<i32>();

/// Inverse of a valid permutation of `0..order.len()`.
fn inverse_perm(order: &[u32]) -> Option<Vec<u32>> {
    let n = order.len();
    let mut inv = vec![u32::MAX; n];
    for (i, &ax) in order.iter().enumerate() {
        let slot = inv.get_mut(ax as usize)?;
        if *slot != u32::MAX {
            return None;
        }
        *slot = i as u32;
    }
    Some(inv)
}

/// Matches `Permute(out_ord)(Concat(Permute(in_ord)(a), Permute(in_ord)(b)))`.
fn match_axis<'a>(
    tree: &'a Tree,
    at: T,
    want_ax: Option<usize>,
    want_mid: Option<&str>,
) -> Option<(usize, &'a dyn Stored, T, T)> {
    let node = tree.node(at);
    let Term::Op(Op::View(View::Permute(out_ord))) = &node.term else {
        return None;
    };
    let rank = out_ord.len();
    if rank < 2 || node.shape.len() != rank {
        return None;
    }
    let in_ord = inverse_perm(out_ord)?;
    let ax = in_ord[rank - 1] as usize;
    if ax >= rank - 1 || want_ax.is_some_and(|w| w != ax) {
        return None;
    }
    let cat_id = node.args[0];
    if tree.root(cat_id) {
        return None;
    }
    let cat = tree.node(cat_id);
    if cat.term != Term::Op(Op::View(View::Concat)) || cat.args.len() != 2 {
        return None;
    }
    if want_mid.is_some_and(|w| cat.form.name() != w) {
        return None;
    }
    let unwrap = |p: T| {
        if tree.root(p) {
            return None;
        }
        let pn = tree.node(p);
        if pn.form.name() != cat.form.name() {
            return None;
        }
        let Term::Op(Op::View(View::Permute(ord))) = &pn.term else {
            return None;
        };
        (*ord == in_ord).then_some(pn.args[0])
    };
    let (a, b) = (unwrap(cat.args[0])?, unwrap(cat.args[1])?);
    let (an, bn) = (tree.node(a), tree.node(b));
    if an.shape.len() != rank || bn.shape.len() != rank {
        return None;
    }
    for i in 0..rank {
        if i != ax && (an.shape[i] != node.shape[i] || bn.shape[i] != node.shape[i]) {
            return None;
        }
    }
    if an.shape[ax].checked_add(bn.shape[ax])? != node.shape[ax] {
        return None;
    }
    Some((ax, cat.form, a, b))
}

fn match_last<'a>(tree: &'a Tree, at: T, want_mid: Option<&str>) -> Option<(&'a dyn Stored, T, T)> {
    let node = tree.node(at);
    if node.term != Term::Op(Op::View(View::Concat)) || node.args.len() != 2 {
        return None;
    }
    if want_mid.is_some_and(|w| node.form.name() != w) {
        return None;
    }
    let (a, b) = (node.args[0], node.args[1]);
    let (an, bn) = (tree.node(a), tree.node(b));
    let rank = node.shape.len();
    if rank == 0
        || an.shape.len() != rank
        || bn.shape.len() != rank
        || an.shape[..rank - 1] != bn.shape[..rank - 1]
    {
        return None;
    }
    Some((node.form, a, b))
}

/// Flattens binary concat trees along one axis.
fn flatten(tree: &Tree, t: T, ax: usize, rank: usize, mid: &str, limit: usize, out: &mut Vec<T>) {
    if out.len() >= limit || tree.root(t) {
        out.push(t);
        return;
    }
    let next = if ax == rank - 1 {
        match_last(tree, t, Some(mid)).map(|(_, a, b)| (a, b))
    } else if tree.node(t).form.name() == mid {
        match_axis(tree, t, Some(ax), Some(mid)).map(|(_, _, a, b)| (a, b))
    } else {
        None
    };
    if let Some((a, b)) = next
        && out.len() + 2 <= limit
    {
        flatten(tree, a, ax, rank, mid, limit - 1, out);
        flatten(tree, b, ax, rank, mid, limit, out);
    } else {
        out.push(t);
    }
}

struct Chain {
    reads: Vec<T>,
    kinds: Vec<usize>,
    widths: Vec<usize>,
    outer: usize,
    dst_w: usize,
    out_kind: usize,
}

/// The larger concat on the same axis that `at` feeds.
fn next_concat(tree: &Tree, at: T, ax: usize, rank: usize, mid: &str) -> Option<T> {
    if tree.root(at) {
        return None;
    }
    let &[u] = tree.users(at) else {
        return None;
    };
    if ax == rank - 1 {
        return match_last(tree, u, Some(mid)).map(|_| u);
    }
    if tree.node(at).form.name() != mid || tree.root(u) {
        return None;
    }
    let &[c] = tree.users(u) else {
        return None;
    };
    if tree.root(c) {
        return None;
    }
    let &[p] = tree.users(c) else {
        return None;
    };
    match_axis(tree, p, Some(ax), Some(mid)).map(|_| p)
}

/// The inputs that one kernel joins at `at`.
fn inputs_of(tree: &Tree, at: T, ax: usize, mid: &str, limit: usize) -> Option<Vec<T>> {
    let rank = tree.node(at).shape.len();
    let (a, b) = if ax == rank - 1 {
        match_last(tree, at, Some(mid)).map(|(_, a, b)| (a, b))?
    } else {
        match_axis(tree, at, Some(ax), Some(mid)).map(|(_, _, a, b)| (a, b))?
    };
    let mut inputs = Vec::with_capacity(limit);
    flatten(tree, a, ax, rank, mid, limit - 1, &mut inputs);
    flatten(tree, b, ax, rank, mid, limit, &mut inputs);
    Some(inputs)
}

/// Whether the kernel of a larger concat includes `at`.
fn in_larger(tree: &Tree, at: T, ax: usize, mid: &str, limit: usize) -> bool {
    let rank = tree.node(at).shape.len();
    let mut ups = vec![at];
    while let Some(up) = next_concat(tree, ups[ups.len() - 1], ax, rank, mid) {
        ups.push(up);
    }
    // A chain longer than `limit` has more than one kernel.
    let mut top = ups.len() - 1;
    while top > 0 {
        let Some(inputs) = inputs_of(tree, ups[top], ax, mid, limit) else {
            return false;
        };
        let Some(next) = ups[..top].iter().rposition(|u| inputs.contains(u)) else {
            return true;
        };
        top = next;
    }
    false
}

fn build_chain(tree: &Tree, at: T, out_kind: usize, max_cat: usize) -> Option<Chain> {
    let node = tree.node(at);
    let rank = node.shape.len();
    let limit = max_cat.clamp(2, MAX_INPUTS);
    let (ax, mid_form) = match &node.term {
        Term::Op(Op::View(View::Permute(_))) => {
            let (ax, form, ..) = match_axis(tree, at, None, None)?;
            (ax, form)
        }
        Term::Op(Op::View(View::Concat)) if limit >= 3 => (rank - 1, match_last(tree, at, None)?.0),
        _ => return None,
    };
    let mid_kind = elem_kind(mid_form)?;
    if (mid_kind == 2) != (out_kind == 2) {
        return None;
    }
    let leaves = inputs_of(tree, at, ax, mid_form.name(), limit)?;
    if in_larger(tree, at, ax, mid_form.name(), limit) {
        return None;
    }
    if ax == rank - 1 && leaves.len() < 3 {
        return None;
    }
    if leaves.len() < 2 || leaves.len() > MAX_INPUTS {
        return None;
    }
    let outer: usize = node.shape[..ax].iter().product();
    let inner: usize = node.shape[ax + 1..].iter().product();
    if outer == 0 || inner == 0 {
        return None;
    }
    let mut kinds = Vec::with_capacity(leaves.len());
    let mut widths = Vec::with_capacity(leaves.len());
    let mut dst_w = 0usize;
    for &leaf in &leaves {
        let ln = tree.node(leaf);
        if matches!(ln.term, Term::Op(Op::Append(_))) {
            return None;
        }
        let k = elem_kind(ln.form)?;
        if (k == 2) != (out_kind == 2) {
            return None;
        }
        if mid_kind != out_kind && k != mid_kind {
            return None;
        }
        let w = ln.shape[ax].checked_mul(inner)?;
        if w == 0 {
            return None;
        }
        kinds.push(k);
        widths.push(w);
        dst_w = dst_w.checked_add(w)?;
    }
    Some(Chain {
        reads: leaves,
        kinds,
        widths,
        outer,
        dst_w,
        out_kind,
    })
}

impl Chain {
    fn copy_kinds(&self) -> (Vec<usize>, usize) {
        let all_f32 = self.out_kind == 1 && self.kinds.iter().all(|&k| k == 1);
        if all_f32 {
            (vec![2; self.kinds.len()], 2)
        } else {
            (self.kinds.clone(), self.out_kind)
        }
    }

    fn chunks(&self, width: usize, cores: usize, split_w: bool) -> usize {
        self.widths
            .iter()
            .map(|&w| {
                let own_w = if split_w {
                    w.div_ceil(INNER_STEP).div_ceil(cores) * INNER_STEP
                } else {
                    w
                };
                own_w.div_ceil(width)
            })
            .sum()
    }

    fn row_cycles(
        &self,
        tune: &ViewTune,
        kinds: &[usize],
        out_k: usize,
        cores: usize,
        [width, bufs, rows]: [usize; 3],
    ) -> Option<usize> {
        let pure = kinds.iter().all(|&k| k == out_k);
        let max_w = self.widths.iter().copied().fold(0, usize::max);
        let pad = max_w.min(width).next_multiple_of(INNER_STEP);
        let slot = if pure {
            rows * pad * elem_bytes(out_k)
        } else {
            rows * pad * 6
        };
        if bufs * slot > OCM_BYTES {
            return None;
        }
        let own = self.outer.div_ceil(cores);
        let sub = self.chunks(width, cores, false);
        let out_b = elem_bytes(out_k);
        let mut load_c = 0usize;
        let mut store_c = 0usize;
        let mut bytes = 0usize;
        for (&w, &k) in self.widths.iter().zip(kinds) {
            let line = w.min(width);
            let cells = rows * line;
            let kb = elem_bytes(k);
            let blks = w.div_ceil(width);
            load_c += blks * load(cells * kb, line * kb);
            store_c += blks * store(1, cells * out_b, line * out_b);
            bytes += blks * cells * (kb + out_b);
        }
        let avg_cells = (rows * self.dst_w) / sub.max(1);
        let conv = usize::from(!pure);
        let tile = Tile {
            loads: 1,
            load: load_c / sub.max(1),
            stores: 1,
            store: store_c / sub.max(1),
            jobs: conv,
            beats: conv * avg_cells / 8,
            bytes: bytes / sub.max(1),
        };
        let costs = Costs {
            job: tune.job_cycles(),
            code: tune.code_cycles(),
            segment: tune.segment_cycles(),
            pass: tune.pass_cycles(),
        };
        let group = (bufs / sub).max(1);
        let blocks = own / rows;
        let passes = blocks / group;
        let loops = passes > 2;
        let total = own.div_ceil(rows) * sub;
        let unrolled = if loops {
            total - (passes - 1) * group * sub
        } else {
            total
        };
        Some(tile.cycles(costs, cores, [total, bufs, unrolled]))
    }

    fn build_table(
        &self,
        kinds: &[usize],
        out_k: usize,
        [cores, rows, group, passes]: [usize; 4],
        split_w: bool,
    ) -> Option<Vec<i32>> {
        let mut words = Vec::with_capacity((passes + 1) * ROW_WORDS);
        if split_w || passes <= 2 {
            words.resize((passes + 1) * ROW_WORDS, 0);
            return Some(words);
        }
        // Check signed 32-bit byte offset limit for all tensors.
        let check_i32 = |w: usize, k: usize| -> Option<usize> {
            let total = (self.outer as u64)
                .checked_mul(w as u64)?
                .checked_mul(elem_bytes(k) as u64)?;
            (total <= i32::MAX as u64).then_some(rows * w * elem_bytes(k))
        };
        let out_stride = check_i32(self.dst_w, out_k)?;
        let mut in_strides = [0usize; MAX_INPUTS];
        for i in 0..self.reads.len() {
            in_strides[i] = check_i32(self.widths[i], kinds[i])?;
        }
        for pass in 0..=passes {
            let blk = pass * group;
            words.push(i32::try_from(blk.checked_mul(out_stride)?).ok()?);
            for &st in &in_strides {
                words.push(i32::try_from(blk.checked_mul(st)?).ok()?);
            }
            words.push(i32::try_from((pass + 1) * ROW_BYTES).ok()?);
            words.push(0);
            words.push(0);
            for core in 0..4 {
                let own = if core < cores {
                    core_part(self.outer, cores, core) / rows / group
                } else {
                    0
                };
                words.push(i32::from(pass >= own));
            }
        }
        Some(words)
    }

    fn compile_many(
        &self,
        tree: &Tree,
        tune: &ViewTune,
        cores: usize,
        [split_w, pipelined]: [bool; 2],
        w_lim: usize,
    ) -> Option<(&'static str, Passes)> {
        let (kinds, out_k) = self.copy_kinds();
        let max_w = self.widths.iter().copied().fold(0, usize::max);
        let [width, own, max_bufs] =
            tune.tile_bounds(max_w, self.outer, cores, [split_w, pipelined], w_lim);
        let best_rows = |width: usize, bufs: usize| {
            tune.pick_tile_rows(
                own,
                bufs,
                [split_w, pipelined],
                || self.chunks(width, cores, false),
                |r| self.row_cycles(tune, &kinds, out_k, cores, [width, bufs, r]),
            )
        };
        largest_tiles(
            tree,
            [width, INNER_STEP],
            max_bufs,
            best_rows,
            |_range, [width, bufs, rows]| {
                let sub = self.chunks(width, cores, split_w);
                let group = (bufs / sub).max(1);
                let mut passes = 1usize;
                let mut core_passes = Vec::with_capacity(cores);
                for core in 0..cores {
                    let c_own = if split_w {
                        1
                    } else {
                        core_part(self.outer, cores, core)
                    };
                    let blocks = if split_w { 0 } else { c_own / rows };
                    let p = blocks / group;
                    let c_passes = if p > 2 { p } else { 1 };
                    passes = passes.max(c_passes);
                    core_passes.push(c_passes);
                }
                let table =
                    self.build_table(&kinds, out_k, [cores, rows, group, passes], split_w)?;
                let mut params = vec![
                    ("n_cores", cores),
                    ("n_in", self.reads.len()),
                    ("elem_out", out_k),
                    ("outer", self.outer),
                    ("dst_w", self.dst_w),
                    ("tile_r", rows),
                    ("tile_w", width),
                    ("split_w", usize::from(split_w)),
                    ("bufs", bufs),
                    ("group", group),
                ];
                let e_names = [
                    "elem0", "elem1", "elem2", "elem3", "elem4", "elem5", "elem6", "elem7",
                ];
                let w_names = ["w0", "w1", "w2", "w3", "w4", "w5", "w6", "w7"];
                for i in 0..MAX_INPUTS {
                    let k = kinds.get(i).copied().unwrap_or(out_k);
                    let w = self.widths.get(i).copied().unwrap_or(1);
                    params.push((e_names[i], k));
                    params.push((w_names[i], w));
                }
                let text =
                    CAT_MANY.exact_with(tree, &params, &[("step_tbl", Const::Words(table))])?;
                Some((text, core_passes.into()))
            },
        )
    }
}

/// Proposes non-last-axis or multi-input concat drafts.
pub(crate) fn propose_chain(tree: &Tree, at: T, out_kind: usize) -> Vec<Draft> {
    if tree.lanes != LANES {
        return Vec::new();
    }
    let node = tree.node(at);
    let out_len = tree.elements(at);
    let outer_hint = node.shape.first().copied().unwrap_or(1);
    let tune = ViewTune::at(&tree.knobs, plan_target(tree, outer_hint));
    let Some(chain) = build_chain(tree, at, out_kind, tune.max_cat()) else {
        return Vec::new();
    };
    let read_forms: Vec<_> = chain.reads.iter().map(|&t| tree.node(t).form).collect();
    if chain.reads.len() == 2 {
        let spec = Spec {
            mode: 1,
            name: "ax8860_concat",
            reads: chain.reads,
            b_kind: chain.kinds[1],
            outer: chain.outer,
            d0: chain.widths[1],
            inner: 1,
            src_w: chain.widths[0],
            dst_w: chain.dst_w,
            start_off: 0,
            work_w: chain.widths[0].max(chain.widths[1]),
        };
        let sizes = vec![1, spec.outer, spec.d0, 1, 1, spec.dst_w];
        return spec
            .compile_all(tree, [chain.kinds[0], out_kind])
            .into_iter()
            .enumerate()
            .map(|(i, (text, passes))| {
                let kernel = AxKernel {
                    name: "ax8860_concat",
                    text,
                    sizes: sizes.clone(),
                    work: out_len,
                    reads: read_forms.clone(),
                    writes: vec![node.form],
                };
                Draft::new(kernel.repeats(passes), spec.reads.clone(), out_len).choice(i + 8)
            })
            .collect();
    }
    let tune = ViewTune::at(&tree.knobs, plan_target(tree, chain.outer));
    let cores = pick_cores(chain.outer, tune.core_outer(), tune.max_cores());
    let mut built = Vec::new();
    let push = |out: &mut Vec<(&'static str, Passes)>, item: (&'static str, Passes)| {
        if !out.iter().any(|(t, _)| *t == item.0) {
            out.push(item);
        }
    };
    if let Some(b) = chain.compile_many(tree, &tune, cores, [false, false], tune.tile_w()) {
        push(&mut built, b);
    }
    if chain.outer.div_ceil(cores) >= tune.bufs()
        && let Some(b) = chain.compile_many(tree, &tune, cores, [false, true], tune.tile_w())
    {
        push(&mut built, b);
    }
    if chain.outer == 1 && chain.dst_w >= tune.core_width() && tune.max_cores() > 1 {
        let mc = tune.max_cores();
        if let Some(b) = chain.compile_many(tree, &tune, mc, [true, false], tune.tile_w()) {
            push(&mut built, b);
        }
        if tune.split_tile_w() != tune.tile_w()
            && let Some(b) = chain.compile_many(tree, &tune, mc, [true, false], tune.split_tile_w())
        {
            push(&mut built, b);
        }
    }
    let sizes = vec![1, chain.outer, chain.reads.len(), 1, 1, chain.dst_w];
    built
        .into_iter()
        .enumerate()
        .map(|(i, (text, passes))| {
            let kernel = AxKernel {
                name: "ax8860_concat",
                text,
                sizes: sizes.clone(),
                work: out_len,
                reads: read_forms.clone(),
                writes: vec![node.form],
            };
            Draft::new(kernel.repeats(passes), chain.reads.clone(), out_len).choice(i + 12)
        })
        .collect()
}
