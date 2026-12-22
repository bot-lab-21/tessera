//! Two-step RMS norm, scale multiply, and mix for small batches.

use super::rms_gather_mix::{Site, is_plain_float};
use tessera_codegen::prelude::*;
use tessera_graph::{Op, Select, Stage};
use tessera_lower::form::{F32_FORM, Load as Stored, named, plain, writable};
use tessera_lower::{
    Arg, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Term, ToArg, Tree,
};

const WIDE: u32 = 4;

tessera_lower::knob_table! {
    kernel "rms_scale_mix";
    scale_warps, knob 1..=32, dynamic;
    mix_warps = 2, knob 1..=16;
    max_rows, knob 0..=256, dynamic;
}

/// Computes `rsqrt(mean(x^2) + eps) * w` per expert row.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn rms_mix_scales(
    #[form(x_form)] x: Buf<Dyn>,
    #[form(w_form)] w: Buf<Dyn>,
    ids: Buf<U32>,
    mut out: BufMut<F32>,
    rows: u32,
    inner: u32,
    table_rows: u32,
    first: u32,
    eps: f32,
    #[build] lanes: u32,
    #[build] warps: u32,
    #[build] x_form: &'static dyn Stored,
    #[build] w_form: &'static dyn Stored,
    #[build] trips: u32,
    #[build] exact: bool,
) {
    let group_w = warps * lanes;
    let row = gid() / group_w;
    if row >= rows {
        return;
    }
    let tid = lid();
    let id = ids[row as u64];
    if id < first || id - first >= table_rows {
        if tid == 0 {
            out[row as u64] = 0.0f32;
        }
        return;
    }
    let base = row as u64 * inner as u64;
    let mut sq = 0.0f32;
    for t in (0..trips).unroll(trips) {
        let col = tid * WIDE + t * (group_w * WIDE);
        if exact || col < inner {
            let v = x.load4(base + col as u64);
            sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    }
    sq = sum32(sq);
    if warps > 1 {
        let mut red = shared::<f32>(warps);
        if lane() == 0 {
            red[tid / lanes] = sq;
        }
        barrier();
        if tid == 0 {
            let mut tot = 0.0f32;
            for wi in 0..warps {
                tot += red[wi];
            }
            out[row as u64] = rsqrt(tot / inner as f32 + eps) * w[row as u64];
        }
    } else {
        if tid == 0 {
            out[row as u64] = rsqrt(sq / inner as f32 + eps) * w[row as u64];
        }
    }
}

/// Applies row scales and gathered rows, skipping unowned slots.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn rms_scale_mix(
    #[form(x_read)] x: Buf<Dyn>,
    #[form(s_form)] table: Buf<Dyn>,
    ids: Buf<U32>,
    #[form(w_form)] row_scales: Buf<Dyn>,
    #[form(o_form)] mut out: BufMut<Dyn>,
    outer: u32,
    count: u32,
    inner: u32,
    bpr: u32,
    table_rows: u32,
    first: u32,
    #[build] group_w: u32,
    #[build] x_read: &'static dyn Stored,
    #[build] s_form: &'static dyn Stored,
    #[build] w_form: &'static dyn Stored,
    #[build] o_form: &'static dyn Stored,
    #[build] exact: bool,
) {
    let blk = gid() / group_w;
    let o = blk / bpr;
    if o >= outer {
        return;
    }
    let col = ((blk - o * bpr) * group_w + lid()) * WIDE;
    if !exact && col >= inner {
        return;
    }
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;
    for e in 0..count {
        let pick = (o * count + e) as u64;
        let id = ids[pick];
        if id >= first && id - first < table_rows {
            let local_id = id - first;
            let rs = row_scales[pick];
            let vx = x.load4(pick * inner as u64 + col as u64);
            let vs = table.load4(local_id as u64 * inner as u64 + col as u64);
            a0 += vx.x * vs.x * rs;
            a1 += vx.y * vs.y * rs;
            a2 += vx.z * vs.z * rs;
            a3 += vx.w * vs.w * rs;
        }
    }
    out.store4(
        o as u64 * inner as u64 + col as u64,
        F32x4::new(a0, a1, a2, a3),
    );
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "rms_mix_scales",
    sizes = [self.rows, self.inner],
    work = self.rows * self.inner * 2,
    accepts = scales_accepts,
    emits = form.name() == "f32",
    needs = scales_needs(self),
    source = made_source(self.body(), "plan_rms_mix_scales"),
    launches = scales_launches,
    load = scales_load,
    load_key = tessera_lower::load_key((
        self.rows,
        self.inner,
        self.eps.to_bits(),
        self.lanes,
        self.warps,
        self.table_rows,
        self.x_form.name(),
        self.w_form.name(),
    )),
)]
struct RmsMixScales {
    rows: usize,
    inner: usize,
    table_rows: usize,
    first: usize,
    eps: f32,
    lanes: usize,
    warps: u32,
    x_form: &'static dyn Stored,
    w_form: &'static dyn Stored,
}

impl RmsMixScales {
    fn trips(&self) -> u32 {
        let stride = self.warps as usize * self.lanes * WIDE as usize;
        self.inner.div_ceil(stride) as u32
    }

    fn exact(&self) -> bool {
        let stride = self.warps as usize * self.lanes * WIDE as usize;
        self.inner.is_multiple_of(stride)
    }

    fn body(&self) -> tessera_codegen::ir::Body {
        rms_mix_scales_ir(
            self.lanes as u32,
            self.warps,
            self.x_form,
            self.w_form,
            self.trips(),
            self.exact(),
        )
    }
}

fn made_source(mut body: tessera_codegen::ir::Body, prefix: &str) -> Source {
    body.entry = format!("{prefix}_{:x}", body.hash());
    Source::Made(body)
}

fn scales_accepts(k: &RmsMixScales, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == k.x_form.name(),
        1 => form.name() == k.w_form.name(),
        2 => form.name() == "u32",
        _ => false,
    }
}

fn scales_needs(k: &RmsMixScales) -> Needs {
    Needs {
        lanes: k.lanes.into(),
        group_bytes: if k.warps > 1 { 4 * k.warps as usize } else { 0 },
        group_threads: k.warps as usize * k.lanes,
        ..Needs::default()
    }
}

fn grid_launch(
    body: tessera_codegen::ir::Body,
    step: &Step,
    across: usize,
    threads: usize,
    scalars: &[(&str, Arg)],
) -> Vec<Launch> {
    let shape = Shape::Grid {
        across,
        down: 1,
        threads,
    };
    vec![Launch::of(
        &body,
        step,
        false,
        &|name| {
            scalars
                .iter()
                .find(|(k, _)| *k == name)
                .map(|(_, v)| v.clone())
                .unwrap_or_else(|| panic!("unexpected scalar `{name}`"))
        },
        shape,
    )]
}

fn scales_launches(k: &RmsMixScales, step: &Step) -> Vec<Launch> {
    let args = [
        ("rows", k.rows.arg()),
        ("inner", k.inner.arg()),
        ("table_rows", k.table_rows.arg()),
        ("first", k.first.arg()),
        ("eps", k.eps.arg()),
    ];
    grid_launch(k.body(), step, k.rows, k.warps as usize * k.lanes, &args)
}

fn scales_load(k: &RmsMixScales, _: usize) -> Option<Load> {
    let threads = k.warps as usize * k.lanes;
    Some(Load {
        threads: k.rows * threads,
        group: threads,
        group_bytes: if k.warps > 1 {
            (4 * k.warps) as f64
        } else {
            0.0
        },
        trips: 1.0,
        trip: k.body().trip(),
        reads: vec![
            k.x_form.bytes(k.rows * k.inner) as f64,
            k.w_form.bytes(k.rows) as f64,
            (4 * k.rows) as f64,
        ],
        written: (4 * k.rows) as f64,
        flight: k.x_form.element_bytes() * WIDE as f64,
    })
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "rms_scale_mix",
    sizes = [self.outer, self.count, self.inner],
    work = self.outer * self.count * self.inner * 3,
    accepts = mix_accepts,
    emits = form.name() == self.o_form.name(),
    needs = Needs { group_threads: self.group, ..Needs::default() },
    source = made_source(self.body(), "plan_rms_scale_mix"),
    launches = mix_launches,
    load = mix_load,
    load_key = tessera_lower::load_key((
        self.outer,
        self.count,
        self.inner,
        self.table_rows,
        self.group,
        self.x_form.name(),
        self.x_read.name(),
        self.s_form.name(),
        self.w_form.name(),
        self.o_form.name(),
    )),
)]
struct RmsScaleMix {
    outer: usize,
    count: usize,
    inner: usize,
    table_rows: usize,
    first: usize,
    group: usize,
    x_form: &'static dyn Stored,
    /// The stored form of `x` under a packing writer.
    x_read: &'static dyn Stored,
    s_form: &'static dyn Stored,
    w_form: &'static dyn Stored,
    o_form: &'static dyn Stored,
}

impl RmsScaleMix {
    fn bpr(&self) -> usize {
        self.inner.div_ceil(self.group * WIDE as usize)
    }

    fn body(&self) -> tessera_codegen::ir::Body {
        let exact = self.inner.is_multiple_of(self.group * WIDE as usize);
        rms_scale_mix_ir(
            self.group as u32,
            self.x_read,
            self.s_form,
            self.w_form,
            self.o_form,
            exact,
        )
    }
}

fn mix_accepts(k: &RmsScaleMix, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == k.x_form.name(),
        1 => form.name() == k.s_form.name(),
        2 => form.name() == "u32",
        3 => form.name() == k.w_form.name(),
        _ => false,
    }
}

fn mix_launches(k: &RmsScaleMix, step: &Step) -> Vec<Launch> {
    let bpr = k.bpr();
    let args = [
        ("outer", k.outer.arg()),
        ("count", k.count.arg()),
        ("inner", k.inner.arg()),
        ("bpr", bpr.arg()),
        ("table_rows", k.table_rows.arg()),
        ("first", k.first.arg()),
    ];
    grid_launch(k.body(), step, k.outer * bpr, k.group, &args)
}

fn mix_load(k: &RmsScaleMix, _: usize) -> Option<Load> {
    let elems = k.outer * k.count * k.inner;
    let tbl_rows = (k.outer * k.count).min(k.table_rows);
    Some(Load {
        threads: k.outer * k.bpr() * k.group,
        group: k.group,
        group_bytes: 0.0,
        trips: k.count as f64,
        trip: k.body().trip(),
        reads: vec![
            k.x_read.bytes(elems) as f64,
            k.s_form.bytes(tbl_rows * k.inner) as f64,
            (4 * k.outer * k.count) as f64,
            k.w_form.bytes(k.outer * k.count) as f64,
        ],
        written: k.o_form.bytes(k.outer * k.inner) as f64,
        flight: (k.x_read.element_bytes() + k.s_form.element_bytes()) * WIDE as f64,
    })
}

pub(super) fn propose_small(tree: &Tree, at: T, site: &Site) -> Option<Vec<Draft>> {
    let Site {
        reads: [x, table, ids, w],
        eps,
        outer,
        count,
        inner,
        table_rows,
    } = *site;
    let (xf, sf, wf) = (tree.node(x).form, tree.node(table).form, tree.node(w).form);
    let tune = Tune::at(&tree.knobs, crate::plan_target(tree, outer));
    let max_rows = tune.max_rows(|| count.saturating_sub(1));
    if max_rows == 0 || outer > max_rows {
        return None;
    }
    let max_warps = (1024 / tree.lanes).clamp(1, 32);
    let default_scale_warps = if inner >= 1024 { 8 } else { 4 }.min(max_warps);
    let scale_warps = tune.scale_warps(|| default_scale_warps).min(max_warps) as u32;
    let mix_group = (tune.mix_warps().min(max_warps) * tree.lanes).clamp(tree.lanes, 1024);
    let (x_form, s_form, w_form, o_form) = (
        plain(xf),
        plain(sf),
        plain(wf),
        writable(tree.node(at).form),
    );
    let first = tree.share(table).and_then(|s| s.first_axis0()).unwrap_or(0);
    let scales = RmsMixScales {
        rows: outer * count,
        inner,
        table_rows,
        first,
        eps,
        lanes: tree.lanes,
        warps: scale_warps,
        x_form,
        w_form,
    };
    let mix = RmsScaleMix {
        outer,
        count,
        inner,
        table_rows,
        first,
        group: mix_group,
        x_form,
        x_read: x_form,
        s_form,
        w_form: F32_FORM,
        o_form,
    };
    Some(vec![
        Draft::new(
            scales,
            [Read::Node(x), Read::Node(w), Read::Node(ids)],
            outer * count,
        ),
        Draft::new(
            mix,
            [
                Read::Node(x),
                Read::Node(table),
                Read::Node(ids),
                Read::Draft(0),
            ],
            outer * inner,
        ),
    ])
}

/// A gathered table multiply mixed by given pick scales.
fn propose_scaled(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let [scaled, w] = tree.node(at).args[..] else {
        return None;
    };
    if tree.lanes < 4 || tree.root(scaled) || tree.node(scaled).term != Term::Stage(Stage::Mul) {
        return None;
    }
    let [x, rows] = tree.node(scaled).args[..] else {
        return None;
    };
    let gathers = tree.node(rows).term == Term::Op(Op::Select(Select::Gather));
    // Owned scales cross a row gather first.
    let source = match tree.node(w).term {
        Term::Stage(Stage::GatherRows) => tree.node(w).args[0],
        _ => w,
    };
    // Scales the graph computes, on an `x` no norm made.
    let made = tree.node(source).term == Term::Stage(Stage::Mul);
    let normed = matches!(tree.node(x).term, Term::Stage(Stage::Rms { .. }));
    if normed || tree.root(rows) || !gathers || !made {
        return None;
    }
    let [table, ids] = tree.node(rows).args[..] else {
        return None;
    };
    let Site {
        reads,
        outer,
        count,
        inner,
        table_rows,
        ..
    } = Site::sized(tree, at, [x, table, ids, w], 0.0)?;
    let tune = Tune::at(&tree.knobs, crate::plan_target(tree, outer));
    let max_warps = (1024 / tree.lanes).clamp(1, 32);
    let mix = RmsScaleMix {
        outer,
        count,
        inner,
        table_rows,
        first: tree.share(table).and_then(|s| s.first_axis0()).unwrap_or(0),
        group: (tune.mix_warps().min(max_warps) * tree.lanes).clamp(tree.lanes, 1024),
        x_form: plain(tree.node(x).form),
        x_read: plain(tree.node(x).form),
        s_form: plain(tree.node(table).form),
        w_form: plain(tree.node(w).form),
        o_form: writable(tree.node(at).form),
    };
    let mut draft = Draft::new(mix, reads, outer * inner);
    if let Some((mean, mixed)) = tree.mean_and_mix(x)
        && tree.knobs.own_part8()
        && inner.is_multiple_of(128)
        && mixed == at
    {
        // Packed partial of a packing down launch.
        let x_read = named("int8_g128").expect("int8_g128 is a block form");
        let packed = RmsScaleMix { x_read, ..mix };
        draft = draft.when_chosen(mean, "picked_trellis_relu2_prefill_runs", packed);
    }
    Some(vec![draft])
}

tessera_lower::rule!("gather_scale_mix", propose_scaled);

/// Means of sign-turned runs, `quads * 4` values each.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn sign_block_mean(
    #[form(x_form)] x: Buf<Dyn>,
    #[form(s_form)] s: Buf<Dyn>,
    #[form(o_form)] mut out: BufMut<Dyn>,
    outs: u32,
    bpr: u32,
    #[build] quads: u32,
    #[build] x_form: &'static dyn Stored,
    #[build] s_form: &'static dyn Stored,
    #[build] o_form: &'static dyn Stored,
) {
    let at = gid();
    if at >= outs {
        return;
    }
    let run = quads * WIDE;
    let base = at as u64 * run as u64;
    let col = (at % bpr) as u64 * run as u64;
    let mut acc = 0.0f32;
    for q in (0..quads).unroll(quads) {
        let v = x.load4(base + (q * WIDE) as u64);
        let t = s.load4(col + (q * WIDE) as u64);
        acc += v.x * t.x + v.y * t.y + v.z * t.z + v.w * t.w;
    }
    out[at as u64] = acc / run as f32;
}

/// `outs` means, `bpr` to each sign row.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    sign_block_mean(self.quads, self.x_form, self.s_form, self.o_form),
    name = "sign_block_mean",
    threads = self.outs,
    work = self.outs * (self.quads * WIDE) as usize,
    accepts = block_accepts,
    emits = form.name() == self.o_form.name(),
    source = block_source,
    load = block_load,
)]
struct SignBlockMean {
    outs: usize,
    bpr: usize,
    quads: u32,
    x_form: &'static dyn Stored,
    s_form: &'static dyn Stored,
    o_form: &'static dyn Stored,
}

fn block_accepts(k: &SignBlockMean, input: usize, form: &dyn Stored) -> bool {
    [k.x_form.name(), k.s_form.name()]
        .get(input)
        .is_some_and(|&want| form.name() == want)
}

fn block_source(k: &SignBlockMean) -> Source {
    let body = sign_block_mean_ir(k.quads, k.x_form, k.s_form, k.o_form);
    made_source(body, "plan_sign_block_mean")
}

fn block_load(k: &SignBlockMean, _: usize) -> Option<Load> {
    let run = (k.quads * WIDE) as usize;
    Some(Load {
        threads: k.outs,
        group: 256,
        trips: 1.0,
        trip: sign_block_mean_ir(k.quads, k.x_form, k.s_form, k.o_form).trip(),
        reads: vec![
            k.x_form.bytes(k.outs * run) as f64,
            k.s_form.bytes(k.bpr * run) as f64,
        ],
        written: k.o_form.bytes(k.outs) as f64,
        flight: (k.x_form.element_bytes() + k.s_form.element_bytes()) * WIDE as f64,
        ..Load::default()
    })
}

/// A last-axis mean over runs of a sign-turned value.
fn propose_block_mean(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let Term::Op(Op::Mean(axis)) = tree.node(at).term else {
        return None;
    };
    let split = tree.node(at).args[0];
    let [.., bpr, block] = tree.node(split).shape[..] else {
        return None;
    };
    let [x, s] = tree.inner(tree.strip_reshapes(split), &Term::Stage(Stage::Mul))?[..] else {
        return None;
    };
    let outs = tree.elements(at);
    let sized = axis as usize + 1 == tree.node(split).shape.len()
        && (WIDE as usize..=64).contains(&block)
        && block.is_multiple_of(WIDE as usize)
        && tree.node(s).shape.as_slice() == [bpr * block]
        && tree.elements(x) == outs * block
        && u32::try_from(outs).is_ok();
    let (xf, sf, of) = (tree.node(x).form, tree.node(s).form, tree.node(at).form);
    if !sized || ![xf, sf, of].into_iter().all(is_plain_float) {
        return None;
    }
    let mean = SignBlockMean {
        outs,
        bpr,
        quads: (block / WIDE as usize) as u32,
        x_form: plain(xf),
        s_form: plain(sf),
        o_form: writable(of),
    };
    Some(vec![Draft::new(mean, [x, s], outs)])
}

tessera_lower::rule!("sign_block_mean", propose_block_mean);
