//! Fused multi-stream wide-residual CUDA and ROCm lowering rules.

use crate::{form_bf16, kernel_file, plan_target};
use tessera_composites::hyper::strip_broadcast_views;
use tessera_device::{Backend, cuda_prefixed, needs, rocm_rule};
use tessera_graph::{Act, Op, Order, Stage, View};
use tessera_lower::form::{Load as Stored, writable};
use tessera_lower::module::Ported;
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Shape, Source, Step, T, Term, Tree,
    knob_table, load_key,
};

const KERNEL: &str = include_str!("wide_residual.cu");
pub(crate) const MAX_STREAMS: usize = 8;
const THREADS: usize = 256;
const WIDE_THREADS: usize = 512;
const CACHE_SLOTS: usize = 3;
const MAX_CACHE_SLOTS: usize = 8;
pub(crate) const STREAM_MIN_BYTES: usize = 8 << 20;

tessera_device::device_module!(
    rocm_wr_source = Rocm(
        "wide_residual.kernel",
        KERNEL,
        &[("wide_common.cuh", include_str!("wide_common.cuh"))]
    )
);

knob_table! {
    kernel "wide_residual" as CudaTune;
    wide_threads = WIDE_THREADS, knob 32..=992;
}

knob_table! {
    kernel "rocm_wide_residual" as RocmTune;
    waves64 = 4, knob 1..=16;
    cache_slots = CACHE_SLOTS, knob 1..=8;
    waves_per_eu, knob 1..=16, unset;
}

fn cuda_cache_floats(threads: usize, cache_slots: usize, vec: usize) -> usize {
    if cache_slots <= 1 || (vec == 4 && cache_slots == 2) {
        0
    } else {
        cache_slots * vec * threads
    }
}

fn tu_smem_for(threads: usize, cache_slots: usize, vec: usize) -> usize {
    (threads / 32 + MAX_STREAMS * 3 + cuda_cache_floats(threads, cache_slots, vec)) * 4
}

fn rocm_smem_for(threads: usize, cache_slots: usize) -> usize {
    (threads / 32 + MAX_STREAMS * 3 + cache_slots * 4 * threads) * 4
}

fn dyn_smem2_for(threads: usize, cache_slots: usize, vec: usize) -> usize {
    (2 * cuda_cache_floats(threads, cache_slots, vec) + MAX_STREAMS * 4 + (threads / 32) * 2) * 4
}

pub(crate) fn wr_mask(flags: &[bool]) -> u16 {
    flags
        .iter()
        .enumerate()
        .fold(0u16, |m, (i, &b)| m | (u16::from(b) << i))
}

pub(crate) fn wr_bit(mask: u16, bit: u8) -> bool {
    ((mask >> bit) & 1) != 0
}

pub(crate) fn wr_bytes(mask: u16, bit: u8, elems: usize) -> f64 {
    (elems * if wr_bit(mask, bit) { 2 } else { 4 }) as f64
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct WriteGate {
    pub(crate) w_scale: f32,
    pub(crate) max_forget: f32,
}

#[derive(Clone, Copy, Debug)]
enum WideKind {
    Read,
    ReadNorm(f32),
    Write(WriteGate),
    WriteReadNorm(WriteGate, f32, bool),
    WriteReadNorm2(WriteGate, f32, f32, bool),
}

#[derive(Clone, Copy, Debug)]
struct WideSpec {
    kind: WideKind,
    rows: usize,
    streams: usize,
    dim: usize,
    bf16: u16,
    vec: usize,
    threads: usize,
    cache_slots: usize,
    stream: u8,
}

impl WideSpec {
    fn kind_idx(&self) -> usize {
        match self.kind {
            WideKind::Read => 0,
            WideKind::ReadNorm(_) => 1,
            WideKind::Write(_) => 2,
            WideKind::WriteReadNorm(..) => 3,
            WideKind::WriteReadNorm2(..) => 4,
        }
    }

    fn work(&self) -> usize {
        let base = self.rows * self.streams * self.dim;
        match self.kind {
            WideKind::Read => base * 2,
            WideKind::ReadNorm(_) => base * 2 + self.rows * self.dim * 3,
            WideKind::Write(_) => base * 3,
            WideKind::WriteReadNorm(..) => base * 5 + self.rows * self.dim * 3,
            WideKind::WriteReadNorm2(..) => base * 7 + self.rows * self.dim * 6,
        }
    }

    fn guess(&self) -> f64 {
        match self.kind {
            WideKind::WriteReadNorm(..) => GUESS * 0.04,
            WideKind::WriteReadNorm2(..) => GUESS * 0.05,
            _ => GUESS * 0.1,
        }
    }

    fn base(kind: WideKind, rows: usize, streams: usize, dim: usize, bf16: u16) -> Self {
        Self {
            kind,
            rows,
            streams,
            dim,
            bf16,
            vec: 4,
            threads: THREADS,
            cache_slots: CACHE_SLOTS,
            stream: 0,
        }
    }

    fn base_key(&self) -> (u8, usize, usize, usize, u16, bool, usize, usize, usize, u8) {
        (
            self.kind_idx() as u8,
            self.rows,
            self.streams,
            self.dim,
            self.bf16,
            self.emit_streams(),
            self.vec,
            self.threads,
            self.cache_slots,
            self.stream,
        )
    }

    fn rocm_smem(&self) -> usize {
        rocm_smem_for(self.threads, self.cache_slots)
    }

    fn smem(&self) -> usize {
        match self.kind {
            WideKind::Read => MAX_STREAMS * 4,
            WideKind::ReadNorm(_) => (self.threads / 32 + MAX_STREAMS) * 4,
            WideKind::Write(_) => MAX_STREAMS * 2 * 4,
            WideKind::WriteReadNorm(..) => (self.threads / 32 + MAX_STREAMS * 3) * 4,
            WideKind::WriteReadNorm2(..) => 0,
        }
    }

    fn dynamic_smem(&self) -> usize {
        match self.kind {
            WideKind::Read | WideKind::Write(_) => 0,
            WideKind::ReadNorm(_) | WideKind::WriteReadNorm(..) => {
                cuda_cache_floats(self.threads, self.cache_slots, self.vec) * 4
            }
            WideKind::WriteReadNorm2(..) => dyn_smem2_for(self.threads, self.cache_slots, self.vec),
        }
    }

    fn emit_streams(&self) -> bool {
        matches!(
            self.kind,
            WideKind::WriteReadNorm(_, _, true) | WideKind::WriteReadNorm2(_, _, _, true)
        )
    }

    fn use_vec8(&self) -> bool {
        if !self.dim.is_multiple_of(8) {
            return false;
        }
        let b = |bit| wr_bit(self.bf16, bit);
        match self.kind {
            WideKind::Read => b(0) && b(2),
            WideKind::ReadNorm(_) => b(0) && b(3),
            WideKind::Write(_) => b(0) && b(1) && b(4),
            WideKind::WriteReadNorm(_, _, emit) => b(0) && b(1) && b(6) && (!emit || b(7)),
            WideKind::WriteReadNorm2(_, _, _, emit) => {
                b(0) && b(1) && b(8) && b(9) && (!emit || b(10))
            }
        }
    }

    const IN_COUNT: [usize; 5] = [2, 3, 4, 6, 8];

    fn accepts(&self, input: usize, form: &dyn Stored) -> bool {
        let n = Self::IN_COUNT[self.kind_idx()];
        input < n && form_bf16(form) == Some(wr_bit(self.bf16, input as u8))
    }

    fn emits(&self, form: &dyn Stored) -> bool {
        let bit = Self::IN_COUNT[self.kind_idx()] as u8;
        form_bf16(form) == Some(wr_bit(self.bf16, bit))
    }

    fn emits_at(&self, output: usize, form: &dyn Stored) -> bool {
        match (self.kind, output) {
            (_, 0) => self.emits(form),
            (WideKind::WriteReadNorm(_, _, true), 1) => {
                form_bf16(form) == Some(wr_bit(self.bf16, 7))
            }
            (WideKind::WriteReadNorm2(..), 1) => form_bf16(form) == Some(wr_bit(self.bf16, 9)),
            (WideKind::WriteReadNorm2(_, _, _, true), 2) => {
                form_bf16(form) == Some(wr_bit(self.bf16, 10))
            }
            _ => false,
        }
    }

    fn launches(&self, step: &Step) -> Vec<Launch> {
        let (c, v) = (Arg::count, Arg::value::<f32>);
        let vec_blocks = (self.dim / self.vec).div_ceil(self.threads).max(1);
        let rd = |n| (0..n).map(|i| step.read(i));
        let mut args: Vec<Arg> = rd(Self::IN_COUNT[self.kind_idx()]).collect();
        let (grid, dims) = match self.kind {
            WideKind::Read => {
                args.push(step.out());
                ((vec_blocks, self.rows), vec![])
            }
            WideKind::ReadNorm(eps) => {
                args.push(step.out());
                ((self.rows, 1), vec![v(&eps)])
            }
            WideKind::Write(g) => {
                args.push(step.out());
                (
                    (vec_blocks, self.rows),
                    vec![v(&g.w_scale), v(&g.max_forget)],
                )
            }
            WideKind::WriteReadNorm(g, eps, emit) => {
                args.extend([step.out_at(0), step.out_at(usize::from(emit))]);
                (
                    (self.rows, 1),
                    vec![
                        v(&g.w_scale),
                        v(&g.max_forget),
                        v(&eps),
                        c(usize::from(emit)),
                    ],
                )
            }
            WideKind::WriteReadNorm2(g, eps_a, eps_b, emit) => {
                let s_out = if emit { step.out_at(2) } else { step.out_at(0) };
                args.extend([step.out_at(1), step.out_at(0), s_out]);
                (
                    (self.rows, 1),
                    vec![
                        v(&g.w_scale),
                        v(&g.max_forget),
                        v(&eps_a),
                        v(&eps_b),
                        c(usize::from(emit)),
                    ],
                )
            }
        };
        args.extend([c(self.rows), c(self.streams), c(self.dim)]);
        args.extend(dims);
        args.push(c(usize::from(self.bf16)));
        vec![Launch {
            args,
            shape: Shape::grid(grid, self.threads),
        }]
    }

    fn load(&self) -> Option<Load> {
        let (rows, dim) = (self.rows, self.dim);
        let (rd, rs) = (rows * dim, rows * self.streams * dim);
        let b = |bit, n| wr_bytes(self.bf16, bit, n);
        let vec_blocks = (dim / self.vec).div_ceil(self.threads).max(1);
        let rd_s = b(0, rs);
        let (reads, written, blocks) = match self.kind {
            WideKind::Read => (rd_s, b(2, rd), vec_blocks * rows),
            WideKind::ReadNorm(_) => (rd_s + b(2, dim), b(3, rd), rows),
            WideKind::Write(_) => (rd_s + b(1, rd), b(4, rs), vec_blocks * rows),
            WideKind::WriteReadNorm(_, _, emit) => {
                let wr_s = if emit { b(7, rs) } else { 0.0 };
                (rd_s + b(1, rd) + b(5, dim), b(6, rd) + wr_s, rows)
            }
            WideKind::WriteReadNorm2(_, _, _, emit) => {
                let wr_s = if emit { b(10, rs) } else { 0.0 };
                (
                    rd_s + b(1, rd) + b(5, dim) + b(7, dim),
                    b(8, rd) + b(9, rd) + wr_s,
                    rows,
                )
            }
        };
        Some(Load {
            threads: blocks * self.threads,
            group: self.threads,
            trips: vec_blocks as f64,
            trip: Ops {
                float: (self.streams * 8) as f64,
                loads: (self.streams + 1) as f64,
                stores: (self.streams + 1) as f64,
                ..Ops::default()
            },
            reads: vec![reads],
            written,
            flight: 8.0,
            group_bytes: (self.smem() + self.dynamic_smem()) as f64,
        })
    }
}

trait HasWideSpec {
    fn spec(&self) -> WideSpec;
}

fn spec_accepts<K: HasWideSpec>(k: &K, i: usize, f: &dyn Stored) -> bool {
    k.spec().accepts(i, f)
}
fn spec_emits<K: HasWideSpec>(k: &K, f: &dyn Stored) -> bool {
    k.spec().emits(f)
}
fn spec_emits_at<K: HasWideSpec>(k: &K, o: usize, f: &dyn Stored) -> bool {
    k.spec().emits_at(o, f)
}
fn spec_launches<K: HasWideSpec>(k: &K, s: &Step) -> Vec<Launch> {
    k.spec().launches(s)
}
fn spec_load<K: HasWideSpec>(k: &K, _: usize) -> Option<Load> {
    k.spec().load()
}

/// Fused CUDA wide-residual stream read, write, and RMSNorm kernel.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = WideResidual::META[self.0.spec.kind_idx()].0,
    sizes = [self.0.spec.rows, self.0.spec.streams, self.0.spec.dim],
    work = self.0.spec.work(),
    guess = self.0.spec.guess(),
    order = Order::PerConfig,
    accepts = spec_accepts,
    emits = spec_emits,
    emits_at = spec_emits_at,
    needs = Needs {
        dynamic_shared: self.0.spec.dynamic_smem(),
        ..needs(Backend::Cuda, self.0.spec.smem(), self.0.spec.threads)
    },
    source = self.source(),
    launches = spec_launches,
    load = spec_load,
    load_key = self.key(),
    pdl,
)]
struct WideResidual(Ported<WideSpec, base::Port, base::Tune>);

impl HasWideSpec for WideResidual {
    fn spec(&self) -> WideSpec {
        self.0.spec
    }
}

impl WideResidual {
    const META: [(&'static str, &'static str); 5] = [
        ("cuda_wide_read", "tessera_wide_read"),
        ("cuda_wide_read_norm", "tessera_wide_read_norm"),
        ("cuda_wide_write", "tessera_wide_write"),
        ("cuda_wide_write_read_norm", "tessera_wide_write_read_norm"),
        ("cuda_wide_wr2_norm", "tessera_wide_wr2_norm"),
    ];

    fn key(&self) -> u64 {
        load_key(self.0.spec.base_key())
    }

    fn source(&self) -> Source {
        let entry = Self::META[self.0.spec.kind_idx()].1;
        let spec = self.0.spec;
        if spec.vec == 8
            && spec.threads == self.0.tune.threads()
            && spec.cache_slots == self.0.tune.cache_slots()
            && usize::from(spec.stream) == self.0.tune.stream()
        {
            return self.0.port.source(self.0.tune, entry);
        }
        let mut defs = vec![
            ("WR_THREADS", spec.threads),
            ("WR_CACHE_SLOTS", spec.cache_slots),
            ("WR_STREAM", usize::from(spec.stream)),
        ];
        if spec.vec != 8 {
            defs.push(("WR_VEC", spec.vec));
        }
        Source::cuda(cuda_prefixed(self.0.port.module.text(), defs), entry)
    }
}

/// Fused ROCm wide-residual stream read, write, and RMSNorm kernel.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = RocmWideResidual::META[self.spec.kind_idx()].0,
    sizes = [self.spec.rows, self.spec.streams, self.spec.dim],
    work = self.spec.work(),
    guess = self.spec.guess(),
    order = Order::PerConfig,
    accepts = spec_accepts,
    emits = spec_emits,
    emits_at = spec_emits_at,
    needs = needs(Backend::Rocm, self.spec.rocm_smem(), self.spec.threads),
    source = self.source(),
    launches = spec_launches,
    load = spec_load,
    load_key = self.key(),
)]
struct RocmWideResidual {
    spec: WideSpec,
    waves_per_eu: Option<usize>,
}

impl HasWideSpec for RocmWideResidual {
    fn spec(&self) -> WideSpec {
        self.spec
    }
}

impl RocmWideResidual {
    const META: [(&'static str, &'static str); 4] = [
        ("rocm_wide_read", "rocm_wide_read"),
        ("rocm_wide_read_norm", "rocm_wide_read_norm"),
        ("rocm_wide_write", "rocm_wide_write"),
        ("rocm_wide_write_read_norm", "rocm_wide_wr_norm"),
    ];

    fn key(&self) -> u64 {
        load_key(("rocm", self.spec.base_key(), self.waves_per_eu))
    }

    fn source(&self) -> Source {
        let mut defs: Vec<(&'static str, usize)> = Vec::new();
        if self.spec.threads != THREADS {
            defs.push(("WR_THREADS", self.spec.threads));
        }
        if self.spec.cache_slots != CACHE_SLOTS {
            defs.push(("WR_CACHE_SLOTS", self.spec.cache_slots));
        }
        if let Some(w) = self.waves_per_eu {
            defs.push(("ROCM_WR_WAVES", w));
        }
        Source::rocm(
            cuda_prefixed(rocm_wr_source(), defs),
            Self::META[self.spec.kind_idx()].1,
        )
    }
}

fn valid_shape(shape: &[usize]) -> Option<(usize, usize, usize)> {
    let rank = shape.len();
    if rank < 2 {
        return None;
    }
    let (streams, dim) = (shape[rank - 2], shape[rank - 1]);
    let rows: usize = shape[..rank - 2].iter().product();
    let ok = (2..=MAX_STREAMS).contains(&streams)
        && dim > 0
        && dim.is_multiple_of(4)
        && rows > 0
        && u32::try_from(rows).is_ok()
        && u32::try_from(dim).is_ok();
    ok.then_some((rows, streams, dim))
}

/// Matches `expand_lead(sigmoid(read_logit))` over `[.., S, D]`.
pub(crate) struct WideReadMatch {
    pub(crate) streams_in: T,
    pub(crate) read_logit: T,
    pub(crate) rows: usize,
    pub(crate) streams: usize,
    pub(crate) dim: usize,
}

pub(crate) fn match_wide_read(tree: &Tree, at: T) -> Option<WideReadMatch> {
    let n = tree.node(at);
    let Term::Op(Op::Mix(axis)) = n.term else {
        return None;
    };
    let [streams_in, weights] = n.args[..] else {
        return None;
    };
    let sh = &tree.node(streams_in).shape;
    let (rows, streams, dim) = valid_shape(sh)?;
    if axis as usize != sh.len() - 2 || tree.root(weights) {
        return None;
    }
    let sig = strip_broadcast_views(tree, weights);
    if tree.root(sig) || tree.node(sig).shape != [streams] {
        return None;
    }
    let Term::Stage(Stage::Act(Act::Sigmoid)) = tree.node(sig).term else {
        return None;
    };
    let read_logit = tree.node(sig).args[0];
    (tree.node(read_logit).shape == [streams]).then_some(WideReadMatch {
        streams_in,
        read_logit,
        rows,
        streams,
        dim,
    })
}

/// Matched wide-residual write operands and gate scalars.
pub(crate) struct WideWriteMatch {
    pub(crate) streams_in: T,
    pub(crate) update: T,
    pub(crate) write_logit: T,
    pub(crate) retention_logit: T,
    pub(crate) rows: usize,
    pub(crate) streams: usize,
    pub(crate) dim: usize,
    pub(crate) w_scale: f32,
    pub(crate) max_forget: f32,
}

fn peel_retention(tree: &Tree, t: T, streams: usize) -> Option<(T, f32)> {
    let n0 = strip_broadcast_views(tree, t);
    if tree.root(n0) || tree.node(n0).shape != [streams] {
        return None;
    }
    let Term::Stage(Stage::Shift(one)) = tree.node(n0).term else {
        return None;
    };
    if (one - 1.0).abs() > 1e-6 {
        return None;
    }
    let n1 = tree.node(n0).args[0];
    if tree.root(n1) {
        return None;
    }
    let Term::Stage(Stage::Scale(neg_mf)) = tree.node(n1).term else {
        return None;
    };
    let n2 = tree.node(n1).args[0];
    if tree.root(n2) || tree.node(n2).term != Term::Stage(Stage::Act(Act::Sigmoid)) {
        return None;
    }
    let n3 = tree.node(n2).args[0];
    if tree.root(n3) {
        return None;
    }
    let Term::Stage(Stage::Scale(neg_one)) = tree.node(n3).term else {
        return None;
    };
    if (neg_one + 1.0).abs() > 1e-6 {
        return None;
    }
    let logit = tree.node(n3).args[0];
    (tree.node(logit).shape == [streams]).then_some((logit, -neg_mf))
}

fn peel_write_gate(tree: &Tree, t: T, streams: usize) -> Option<(T, f32)> {
    let n0 = strip_broadcast_views(tree, t);
    if tree.root(n0) || tree.node(n0).shape != [streams] {
        return None;
    }
    let Term::Stage(Stage::Scale(w_scale)) = tree.node(n0).term else {
        return None;
    };
    let n1 = tree.node(n0).args[0];
    if tree.root(n1) || tree.node(n1).term != Term::Stage(Stage::Act(Act::Sigmoid)) {
        return None;
    }
    let logit = tree.node(n1).args[0];
    (tree.node(logit).shape == [streams]).then_some((logit, w_scale))
}

fn peel_expanded_update(tree: &Tree, t: T, rank: usize, rows: usize, dim: usize) -> Option<T> {
    if tree.root(t) {
        return None;
    }
    let Term::Op(Op::View(View::Expand { axis, .. })) = tree.node(t).term else {
        return None;
    };
    if axis as usize != rank - 2 {
        return None;
    }
    let r = tree.node(t).args[0];
    if tree.root(r) {
        return None;
    }
    let Term::Op(Op::View(View::Reshape(_))) = tree.node(r).term else {
        return None;
    };
    let u = tree.node(r).args[0];
    (tree.elements(u) == rows * dim && tree.node(u).shape.last() == Some(&dim)).then_some(u)
}

pub(crate) fn match_wide_write(tree: &Tree, at: T) -> Option<WideWriteMatch> {
    let end = tree.node(at);
    if end.term != Term::Stage(Stage::Add) {
        return None;
    }
    let (rows, streams, dim) = valid_shape(&end.shape)?;
    let rank = end.shape.len();
    let parse_ret = |t: T| -> Option<(T, T, f32)> {
        if tree.root(t) || tree.node(t).term != Term::Stage(Stage::Mul) {
            return None;
        }
        let [a, b] = tree.node(t).args[..] else {
            return None;
        };
        let one = |s: T, r: T| {
            let (logit, mf) = peel_retention(tree, r, streams)?;
            (tree.node(s).shape == end.shape).then_some((s, logit, mf))
        };
        one(a, b).or_else(|| one(b, a))
    };
    let parse_upd = |t: T| -> Option<(T, T, f32)> {
        if tree.root(t) || tree.node(t).term != Term::Stage(Stage::Mul) {
            return None;
        }
        let [a, b] = tree.node(t).args[..] else {
            return None;
        };
        let one = |u: T, w: T| {
            let (logit, sc) = peel_write_gate(tree, w, streams)?;
            let upd = peel_expanded_update(tree, u, rank, rows, dim)?;
            Some((upd, logit, sc))
        };
        one(a, b).or_else(|| one(b, a))
    };
    let pair = |a: T, b: T| Some((parse_ret(a)?, parse_upd(b)?));
    let ((streams_in, retention_logit, max_forget), (update, write_logit, w_scale)) =
        pair(end.args[0], end.args[1]).or_else(|| pair(end.args[1], end.args[0]))?;
    Some(WideWriteMatch {
        streams_in,
        update,
        write_logit,
        retention_logit,
        rows,
        streams,
        dim,
        w_scale,
        max_forget,
    })
}

fn propose_wide_write<K: Kernel + 'static>(
    tree: &Tree,
    at: T,
    mk: &impl Fn(WideSpec) -> K,
) -> Option<Vec<Draft>> {
    let wm = match_wide_write(tree, at)?;
    let mask = wr_mask(&[
        form_bf16(tree.node(wm.streams_in).form)?,
        form_bf16(tree.node(wm.update).form)?,
        form_bf16(tree.node(wm.write_logit).form)?,
        form_bf16(tree.node(wm.retention_logit).form)?,
        form_bf16(writable(tree.node(at).form))?,
    ]);
    let gate = WriteGate {
        w_scale: wm.w_scale,
        max_forget: wm.max_forget,
    };
    let k = mk(WideSpec::base(
        WideKind::Write(gate),
        wm.rows,
        wm.streams,
        wm.dim,
        mask,
    ));
    let reads = [wm.streams_in, wm.update, wm.write_logit, wm.retention_logit];
    Some(vec![Draft::new(k, reads, wm.rows * wm.streams * wm.dim)])
}

pub(crate) fn prior_norm_read(
    tree: &Tree,
    at: T,
    mix_t: T,
    rm: &WideReadMatch,
) -> Option<(T, T, T, f32)> {
    let dims = (rm.rows, rm.streams, rm.dim);
    tree.users(rm.streams_in)
        .iter()
        .copied()
        .filter(|&u| u != mix_t && u.0 < at.0)
        .filter_map(|u| {
            let r = match_wide_read(tree, u)?;
            (r.streams_in == rm.streams_in && (r.rows, r.streams, r.dim) == dims)
                .then_some((u, r.read_logit))
        })
        .flat_map(|(u, logit)| {
            tree.users(u).iter().copied().filter_map(move |v| {
                let node = tree.node(v);
                let Term::Stage(Stage::RmsNorm { eps }) = node.term else {
                    return None;
                };
                if v.0 >= at.0 || node.args[0] != u {
                    return None;
                }
                let gain = strip_broadcast_views(tree, node.args[1]);
                (tree.node(gain).shape == [rm.dim]).then_some((v, logit, gain, eps))
            })
        })
        .max_by_key(|p| p.0.0)
}

fn propose_fused_norm<K: Kernel + 'static>(
    tree: &Tree,
    at: T,
    rm: &WideReadMatch,
    gain: T,
    eps: f32,
    sib: Option<(T, T, T, f32)>,
    mk: &impl Fn(WideSpec) -> K,
) -> Option<Draft> {
    let write_id = rm.streams_in;
    let wm = match_wide_write(tree, write_id)?;
    if (wm.rows, wm.streams, wm.dim) != (rm.rows, rm.streams, rm.dim) {
        return None;
    }
    let emit = tree.root(write_id);
    let s_bf16 = emit && form_bf16(writable(tree.node(write_id).form))?;
    let gate = WriteGate {
        w_scale: wm.w_scale,
        max_forget: wm.max_forget,
    };
    let mut reads = vec![wm.streams_in, wm.update, wm.write_logit, wm.retention_logit];
    if let Some((_, logit, g_a, _)) = sib {
        reads.extend([logit, g_a]);
    }
    reads.extend([rm.read_logit, gain]);
    let mut flags: Vec<bool> = reads
        .iter()
        .map(|&t| form_bf16(tree.node(t).form))
        .collect::<Option<_>>()?;
    flags.push(form_bf16(writable(tree.node(at).form))?);
    if let Some((norm_a, ..)) = sib {
        flags.push(form_bf16(writable(tree.node(norm_a).form))?);
    }
    flags.push(s_bf16);
    let kind = match sib {
        Some((_, _, _, eps_a)) => WideKind::WriteReadNorm2(gate, eps_a, eps, emit),
        None => WideKind::WriteReadNorm(gate, eps, emit),
    };
    let k = mk(WideSpec::base(
        kind,
        rm.rows,
        rm.streams,
        rm.dim,
        wr_mask(&flags),
    ));
    let mut draft =
        Draft::new(k, reads, rm.rows * rm.dim).choice(if sib.is_some() { 2 } else { 1 });
    if let Some((norm_a, ..)) = sib {
        draft = draft.also(norm_a, rm.rows * rm.dim);
    }
    if emit {
        draft = draft.also(write_id, rm.rows * rm.streams * rm.dim);
    }
    Some(draft)
}

fn propose_wide_read<K: Kernel + 'static>(
    tree: &Tree,
    at: T,
    dual: bool,
    mk: &impl Fn(WideSpec) -> K,
) -> Option<Vec<Draft>> {
    let end = tree.node(at);
    let (mix_t, norm) = match end.term {
        Term::Stage(Stage::RmsNorm { eps }) => {
            if tree.root(end.args[0]) {
                return None;
            }
            (
                end.args[0],
                Some((strip_broadcast_views(tree, end.args[1]), eps)),
            )
        }
        _ => (at, None),
    };
    let rm = match_wide_read(tree, mix_t)?;
    let mut drafts = Vec::with_capacity(3);
    if let Some((gain, eps)) = norm {
        if tree.node(gain).shape != [rm.dim] {
            return None;
        }
        if let Some(fused) = propose_fused_norm(tree, at, &rm, gain, eps, None, mk) {
            drafts.push(fused);
        }
        if dual
            && let Some(sib) = prior_norm_read(tree, at, mix_t, &rm)
            && let Some(fused2) = propose_fused_norm(tree, at, &rm, gain, eps, Some(sib), mk)
        {
            drafts.push(fused2);
        }
        let mask = wr_mask(&[
            form_bf16(tree.node(rm.streams_in).form)?,
            form_bf16(tree.node(rm.read_logit).form)?,
            form_bf16(tree.node(gain).form)?,
            form_bf16(writable(end.form))?,
        ]);
        let k = mk(WideSpec::base(
            WideKind::ReadNorm(eps),
            rm.rows,
            rm.streams,
            rm.dim,
            mask,
        ));
        drafts.push(Draft::new(
            k,
            [rm.streams_in, rm.read_logit, gain],
            rm.rows * rm.dim,
        ));
    } else {
        let mask = wr_mask(&[
            form_bf16(tree.node(rm.streams_in).form)?,
            form_bf16(tree.node(rm.read_logit).form)?,
            form_bf16(writable(end.form))?,
        ]);
        let k = mk(WideSpec::base(
            WideKind::Read,
            rm.rows,
            rm.streams,
            rm.dim,
            mask,
        ));
        drafts.push(Draft::new(
            k,
            [rm.streams_in, rm.read_logit],
            rm.rows * rm.dim,
        ));
    }
    Some(drafts)
}

fn propose_with<K: Kernel + 'static>(
    tree: &Tree,
    at: T,
    dual: bool,
    mk: impl Fn(WideSpec) -> K,
) -> Option<Vec<Draft>> {
    propose_wide_read(tree, at, dual, &mk).or_else(|| propose_wide_write(tree, at, &mk))
}

fn cuda_cfg(
    tree: &Tree,
    port: &'static base::Port,
    spec: WideSpec,
) -> (base::Tune, usize, usize, usize, u8) {
    let target = plan_target(tree, spec.rows);
    let tune = port.tune(&tree.knobs, &target);
    let vec = if spec.use_vec8() { 8 } else { 4 };
    let d_vec = spec.dim / vec;
    let knob = |k| tree.knobs.lookup_at("wide_residual", k, &target);
    let (user_t, user_wt, user_s, user_st) = (
        knob("threads"),
        knob("wide_threads"),
        knob("cache_slots"),
        knob("stream"),
    );
    let base_t = tune.threads();
    let threads = match (user_t, user_wt) {
        (Some(t), _) => t,
        (None, Some(wt)) if d_vec > base_t => wt.max(base_t),
        (None, None) if d_vec > base_t && d_vec <= 768 => d_vec.next_multiple_of(32),
        (None, None) if vec == 4 && d_vec > base_t && d_vec <= 1536 => {
            d_vec.div_ceil(2).next_multiple_of(32).max(base_t)
        }
        (None, None) if d_vec > base_t * CACHE_SLOTS => {
            CudaTune::at(&tree.knobs, target).wide_threads().max(base_t)
        }
        _ => base_t,
    };
    let cache_slots = match user_s {
        Some(s) => s,
        None => {
            let need = d_vec.div_ceil(threads.max(1));
            if need <= MAX_CACHE_SLOTS && tu_smem_for(threads, need, vec) <= tree.group_bytes {
                need
            } else {
                0
            }
        }
    };
    let stream = match user_st {
        Some(st) => st as u8,
        None => {
            let s_bytes = wr_bytes(spec.bf16, 0, spec.rows * spec.streams * spec.dim) as usize;
            let single_pass =
                cache_slots > 0 || matches!(spec.kind, WideKind::Read | WideKind::Write(_));
            if single_pass && s_bytes >= STREAM_MIN_BYTES {
                tune.stream() as u8
            } else {
                0
            }
        }
    };
    (tune, vec, threads, cache_slots, stream)
}

fn check(tree: &Tree, at: T, port: &'static base::Port) -> Option<Result<Vec<Draft>, String>> {
    let bad = std::cell::RefCell::new(None);
    let drafts = propose_with(tree, at, true, |mut spec| {
        let (tune, vec, threads, cache_slots, stream) = cuda_cfg(tree, port, spec);
        let tu = tu_smem_for(threads, cache_slots, vec);
        if !threads.is_multiple_of(32) {
            *bad.borrow_mut() = Some(format!("threads={threads} (requires a multiple of 32)"));
        } else if tu > tree.group_bytes {
            *bad.borrow_mut() = Some(format!("smem={tu} exceeds {}", tree.group_bytes));
        }
        spec.vec = vec;
        spec.threads = threads;
        spec.cache_slots = cache_slots;
        spec.stream = stream;
        WideResidual(Ported::new(spec, port, tune))
    })?;
    Some(match bad.into_inner() {
        Some(err) => Err(err),
        None => Ok(drafts),
    })
}

fn check_rocm(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose_with(tree, at, false, |mut spec| {
        let tune = RocmTune::at(&tree.knobs, plan_target(tree, spec.rows));
        spec.threads = tune.waves64() * 64;
        spec.cache_slots = tune.cache_slots();
        RocmWideResidual {
            spec,
            waves_per_eu: tune.waves_per_eu(),
        }
    })
}

kernel_file! {
    kernel = "wide_residual",
    file = "wide_residual.cu",
    rule = "cuda_wide_residual",
    check = check,
    concrete {
        threads: WR_THREADS = 256, knob 32..=992;
        cache_slots: WR_CACHE_SLOTS = 3, knob 0..=8;
        stream: WR_STREAM = 0, knob 0..=2;
    }
    entries {
        threads = 768, rows 1..=16, chip "sm_70";
        stream = 1, rows 256..=u64::MAX, chip "sm_121";
    }
}

rocm_rule!("rocm_wide_residual", check_rocm);
