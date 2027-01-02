//! Fused wide-residual RMSNorm and Blackwell MXFP8 activation prep.

use crate::wide_residual::{
    MAX_STREAMS, STREAM_MIN_BYTES, WideReadMatch, match_wide_read, match_wide_write,
    prior_norm_read, wr_bit, wr_bytes, wr_mask,
};
use crate::{form_bf16, plan_target};
use tessera_composites::hyper::strip_broadcast_views;
use tessera_device::{Backend, needs, sm_arch};
use tessera_graph::{Order, Stage};
use tessera_lower::form::{Load as Stored, writable};
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Shape, Source, Step, T, Term, Tree,
    knob_table, load_key,
};

tessera_device::device_module!(
    wide_mx8_cuda,
    wide_mx8_source_with = Cuda(
        "wide_mx8.kernel",
        include_str!("wide_mx8.cu"),
        &[("wide_common.cuh", include_str!("wide_common.cuh"))]
    )
);

knob_table! {
    kernel "wide_mx8" as WideMx8Tune;
    enabled = 1, knob 0..=1;
    skip_bf16 = 1, knob 0..=1;
    stream = 0, knob 0..=2;
    stream = 1, rows 256..=u64::MAX, chip "sm_121";
}

/// Fused wide-residual stream op writing TMA-swizzled MXFP8 prep.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.kname(),
    sizes = [self.rows, self.streams, self.dim],
    work = self.work(),
    guess = GUESS * 0.14,
    order = Order::PerConfig,
    accepts = self.accepts(input, form),
    emits = form.name() == "f32",
    emits_at = self.emits_at(output, form),
    needs = Needs {
        mxfp8_tile: true,
        ..needs(Backend::Cuda, self.smem(), self.threads)
    },
    source = self.source(),
    launches = self.launches(step),
    load = self.load(),
    load_key = self.key(),
    pdl,
)]
struct WideMx8 {
    kind: WideNormKind,
    rows: usize,
    streams: usize,
    dim: usize,
    mx8_words: usize,
    bf16: u16,
    keep_norm: bool,
    threads: usize,
    slots: usize,
    stream: u8,
}

impl WideMx8 {
    fn kname(&self) -> &'static str {
        match self.kind {
            WideNormKind::ReadNorm(_) => "cuda_wide_read_norm_mx8",
            WideNormKind::WriteReadNorm { .. } => "cuda_wide_wr_norm_mx8",
            WideNormKind::WriteReadNorm2 { .. } => "cuda_wide_wr2_norm_mx8",
        }
    }

    fn entry(&self) -> &'static str {
        match self.kind {
            WideNormKind::ReadNorm(_) => "tessera_wmx_read_norm",
            WideNormKind::WriteReadNorm { .. } => "tessera_wmx_wr_norm",
            WideNormKind::WriteReadNorm2 { .. } => "tessera_wmx_wr2_norm",
        }
    }

    fn work(&self) -> usize {
        let base = self.rows * self.streams * self.dim;
        match self.kind {
            WideNormKind::ReadNorm(_) => base * 2 + self.rows * self.dim * 4,
            WideNormKind::WriteReadNorm { .. } => base * 5 + self.rows * self.dim * 4,
            WideNormKind::WriteReadNorm2 { .. } => base * 7 + self.rows * self.dim * 7,
        }
    }

    fn smem(&self) -> usize {
        let nw = self.threads / 32;
        if self.kind.is_dual() {
            (2 * nw + 4 * MAX_STREAMS) * 4
        } else {
            (nw + 3 * MAX_STREAMS) * 4
        }
    }

    fn key(&self) -> u64 {
        load_key((
            self.kind.tag(),
            self.rows,
            self.streams,
            self.dim,
            self.mx8_words,
            self.bf16,
            self.keep_norm,
            self.threads,
            self.slots,
            self.stream,
        ))
    }

    fn source(&self) -> Source {
        wide_mx8_source_with(
            self.entry(),
            [
                ("WR_THREADS", self.threads),
                ("WR_STREAM", usize::from(self.stream)),
                ("WR_VEC", 8usize),
                ("WMX_SLOTS", self.slots),
                ("WMX_KEEP_NORM", usize::from(self.keep_norm)),
            ],
        )
    }

    fn accepts(&self, input: usize, form: &dyn Stored) -> bool {
        input < self.kind.input_count() && form_bf16(form) == Some(wr_bit(self.bf16, input as u8))
    }

    fn emits_at(&self, output: usize, form: &dyn Stored) -> bool {
        if output == 0 {
            return form.name() == "f32";
        }
        self.kind
            .output_bf16(output, self.keep_norm, self.bf16)
            .is_some_and(|bf| form_bf16(form) == Some(bf))
    }

    fn launches(&self, step: &Step) -> Vec<Launch> {
        let mut args: Vec<Arg> = (0..self.kind.input_count()).map(|i| step.read(i)).collect();
        let (c, v) = (Arg::count, Arg::value::<f32>);
        let mut slot = 1usize;
        let out_norm = if self.keep_norm {
            let a = step.out_at(slot);
            slot += 1;
            a
        } else {
            step.out_at(0)
        };
        let (emit, w_scale, max_forget, eps_a, eps_b) = self.kind.params();
        match self.kind {
            WideNormKind::ReadNorm(_) => {
                args.extend([
                    step.out_at(0),
                    out_norm,
                    c(self.rows),
                    c(self.streams),
                    c(self.dim),
                    v(&eps_a),
                ]);
            }
            WideNormKind::WriteReadNorm { .. } => {
                let s_out = if emit {
                    step.out_at(slot)
                } else {
                    step.out_at(0)
                };
                args.extend([
                    step.out_at(0),
                    out_norm,
                    s_out,
                    c(self.rows),
                    c(self.streams),
                    c(self.dim),
                    v(&w_scale),
                    v(&max_forget),
                    v(&eps_a),
                    c(usize::from(emit)),
                ]);
            }
            WideNormKind::WriteReadNorm2 { .. } => {
                let out_a = step.out_at(slot);
                slot += 1;
                let s_out = if emit {
                    step.out_at(slot)
                } else {
                    step.out_at(0)
                };
                args.extend([
                    step.out_at(0),
                    out_norm,
                    out_a,
                    s_out,
                    c(self.rows),
                    c(self.streams),
                    c(self.dim),
                    v(&w_scale),
                    v(&max_forget),
                    v(&eps_a),
                    v(&eps_b),
                    c(usize::from(emit)),
                ]);
            }
        }
        args.push(c(usize::from(self.bf16)));
        vec![Launch {
            args,
            shape: Shape::grid((self.rows, 1), self.threads),
        }]
    }

    fn load(&self) -> Option<Load> {
        let (rows, dim) = (self.rows, self.dim);
        let (rd, rs) = (rows * dim, rows * self.streams * dim);
        let b = |bit, n| wr_bytes(self.bf16, bit, n);
        let rd_s = b(0, rs);
        let wn = if self.keep_norm {
            b(self.kind.norm_bit(), rd)
        } else {
            0.0
        };
        let ws = self.kind.emit_bit().map_or(0.0, |bit| b(bit, rs));
        let (reads, written) = match self.kind {
            WideNormKind::ReadNorm(_) => (rd_s + b(2, dim), wn),
            WideNormKind::WriteReadNorm { .. } => (rd_s + b(1, rd) + b(5, dim), wn + ws),
            WideNormKind::WriteReadNorm2 { .. } => {
                (rd_s + b(1, rd) + b(5, dim) + b(7, dim), wn + b(9, rd) + ws)
            }
        };
        let trips = (dim / 8).div_ceil(self.threads).max(1) as f64;
        Some(Load {
            threads: rows * self.threads,
            group: self.threads,
            trips,
            trip: Ops {
                float: (self.streams * 8 + 12) as f64,
                loads: (self.streams + 1) as f64,
                stores: (self.streams + 1 + usize::from(self.keep_norm)) as f64,
                ..Ops::default()
            },
            reads: vec![reads],
            written,
            flight: 8.0,
            group_bytes: self.smem() as f64,
        })
    }
}

fn pick_launch(
    dim: usize,
    rows: usize,
    streams: usize,
    bf16: u16,
    stream_knob: usize,
) -> (usize, usize, u8) {
    let d_vec = dim / 8;
    let (threads, slots) = if d_vec <= 768 {
        (d_vec.next_multiple_of(32).max(256), 1)
    } else {
        (512, 0)
    };
    let s_bytes = wr_bytes(bf16, 0, rows * streams * dim) as usize;
    let stream = if slots > 0 && s_bytes >= STREAM_MIN_BYTES {
        stream_knob as u8
    } else {
        0
    };
    (threads, slots, stream)
}

/// Matched wide-residual stream norm geometry for activation-prep folds.
#[derive(Clone, Copy, Debug)]
enum WideNormKind {
    ReadNorm(f32),
    WriteReadNorm {
        w_scale: f32,
        max_forget: f32,
        eps: f32,
        write_id: T,
        emit: bool,
    },
    WriteReadNorm2 {
        w_scale: f32,
        max_forget: f32,
        eps_a: f32,
        eps_b: f32,
        norm_a: T,
        write_id: T,
        emit: bool,
    },
}

impl WideNormKind {
    fn tag(self) -> (u8, bool) {
        match self {
            Self::ReadNorm(_) => (0, false),
            Self::WriteReadNorm { emit, .. } => (1, emit),
            Self::WriteReadNorm2 { emit, .. } => (2, emit),
        }
    }

    fn input_count(self) -> usize {
        match self {
            Self::ReadNorm(_) => 3,
            Self::WriteReadNorm { .. } => 6,
            Self::WriteReadNorm2 { .. } => 8,
        }
    }

    fn norm_bit(self) -> u8 {
        match self {
            Self::ReadNorm(_) => 3,
            Self::WriteReadNorm { .. } => 6,
            Self::WriteReadNorm2 { .. } => 8,
        }
    }

    fn emit_bit(self) -> Option<u8> {
        match self {
            Self::WriteReadNorm { emit: true, .. } => Some(7),
            Self::WriteReadNorm2 { emit: true, .. } => Some(10),
            _ => None,
        }
    }

    fn is_dual(self) -> bool {
        matches!(self, Self::WriteReadNorm2 { .. })
    }

    fn extra_nodes(self) -> (Option<T>, Option<T>) {
        match self {
            Self::ReadNorm(_) => (None, None),
            Self::WriteReadNorm { write_id, emit, .. } => (None, emit.then_some(write_id)),
            Self::WriteReadNorm2 {
                norm_a,
                write_id,
                emit,
                ..
            } => (Some(norm_a), emit.then_some(write_id)),
        }
    }

    fn params(self) -> (bool, f32, f32, f32, f32) {
        match self {
            Self::ReadNorm(eps) => (false, 0.0, 0.0, eps, 0.0),
            Self::WriteReadNorm {
                w_scale,
                max_forget,
                eps,
                emit,
                ..
            } => (emit, w_scale, max_forget, eps, 0.0),
            Self::WriteReadNorm2 {
                w_scale,
                max_forget,
                eps_a,
                eps_b,
                emit,
                ..
            } => (emit, w_scale, max_forget, eps_a, eps_b),
        }
    }

    fn output_bf16(self, output: usize, keep_norm: bool, bf16: u16) -> Option<bool> {
        let mut slot = 1usize;
        if keep_norm {
            if output == slot {
                return Some(wr_bit(bf16, self.norm_bit()));
            }
            slot += 1;
        }
        if self.is_dual() {
            if output == slot {
                return Some(wr_bit(bf16, 9));
            }
            slot += 1;
        }
        self.emit_bit()
            .filter(|_| output == slot)
            .map(|b| wr_bit(bf16, b))
    }
}

/// Shared graph match for wide-residual RMSNorm fused into activation prep.
#[derive(Clone, Debug)]
struct WideNormMatch {
    kind: WideNormKind,
    rows: usize,
    streams: usize,
    dim: usize,
    reads: Vec<T>,
    bf16: u16,
}

/// Finds a sibling wide-read norm with no early users.
fn sibling_norm_read(
    tree: &Tree,
    at: T,
    outer_at: T,
    mix_t: T,
    rm: &WideReadMatch,
) -> Option<(T, T, T, f32)> {
    if let Some(sib) = prior_norm_read(tree, at, mix_t, rm) {
        return Some(sib);
    }
    let dims = (rm.rows, rm.streams, rm.dim);
    tree.users(rm.streams_in)
        .iter()
        .copied()
        .filter(|&u| u != mix_t && u.0 > at.0 && u.0 < outer_at.0)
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
                if v.0 <= at.0 || v.0 >= outer_at.0 || node.args[0] != u {
                    return None;
                }
                if tree.users(v).iter().any(|&usr| usr.0 < outer_at.0) {
                    return None;
                }
                let gain = strip_broadcast_views(tree, node.args[1]);
                (tree.node(gain).shape == [rm.dim]).then_some((v, logit, gain, eps))
            })
        })
        .max_by_key(|p| p.0.0)
}

/// Matches a wide-residual RMSNorm eligible for `outer_at`.
fn match_wide_norm(tree: &Tree, at: T, outer_at: T, m: usize, k: usize) -> Option<WideNormMatch> {
    let end = tree.node(at);
    let Term::Stage(Stage::RmsNorm { eps }) = end.term else {
        return None;
    };
    let mix_t = end.args[0];
    if tree.root(mix_t) {
        return None;
    }
    let rm = match_wide_read(tree, mix_t)?;
    if rm.rows != m || rm.dim != k {
        return None;
    }
    let gain = strip_broadcast_views(tree, end.args[1]);
    if tree.node(gain).shape != [k] {
        return None;
    }
    let try_write = |sib: Option<(T, T, T, f32)>| -> Option<WideNormMatch> {
        let write_id = rm.streams_in;
        let wm = match_wide_write(tree, write_id)?;
        if (wm.rows, wm.streams, wm.dim) != (rm.rows, rm.streams, rm.dim) {
            return None;
        }
        let emit = tree.root(write_id);
        let s_bf16 = emit && form_bf16(writable(tree.node(write_id).form))?;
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
            Some((norm_a, _, _, eps_a)) => WideNormKind::WriteReadNorm2 {
                w_scale: wm.w_scale,
                max_forget: wm.max_forget,
                eps_a,
                eps_b: eps,
                norm_a,
                write_id,
                emit,
            },
            None => WideNormKind::WriteReadNorm {
                w_scale: wm.w_scale,
                max_forget: wm.max_forget,
                eps,
                write_id,
                emit,
            },
        };
        Some(WideNormMatch {
            kind,
            rows: rm.rows,
            streams: rm.streams,
            dim: rm.dim,
            reads,
            bf16: wr_mask(&flags),
        })
    };
    if let Some(sib) = sibling_norm_read(tree, at, outer_at, mix_t, &rm)
        && let Some(hit) = try_write(Some(sib))
    {
        return Some(hit);
    }
    if let Some(hit) = try_write(None) {
        return Some(hit);
    }
    let bf16 = wr_mask(&[
        form_bf16(tree.node(rm.streams_in).form)?,
        form_bf16(tree.node(rm.read_logit).form)?,
        form_bf16(tree.node(gain).form)?,
        form_bf16(writable(end.form))?,
    ]);
    Some(WideNormMatch {
        kind: WideNormKind::ReadNorm(eps),
        rows: m,
        streams: rm.streams,
        dim: k,
        reads: vec![rm.streams_in, rm.read_logit, gain],
        bf16,
    })
}

/// Fuses wide-residual RMSNorm directly into TMA-swizzled MXFP8 prep.
pub fn wide_norm_fold(
    tree: &Tree,
    at: T,
    outer_at: T,
    (m, k, mx8_words): (usize, usize, usize),
    skip_bf16: bool,
) -> Option<Draft> {
    if !sm_arch(&tree.chip).is_some_and(|v| v >= 120) || m == 0 || !k.is_multiple_of(128) {
        return None;
    }
    let tune = WideMx8Tune::at(&tree.knobs, plan_target(tree, m));
    if tune.enabled() == 0 {
        return None;
    }
    let hit = match_wide_norm(tree, at, outer_at, m, k)?;
    let keep_norm = !(skip_bf16 && tune.skip_bf16() != 0);
    let (threads, slots, stream) = pick_launch(k, m, hit.streams, hit.bf16, tune.stream());
    let (extra_a, extra_s) = hit.kind.extra_nodes();
    let kernel = WideMx8 {
        kind: hit.kind,
        rows: hit.rows,
        streams: hit.streams,
        dim: hit.dim,
        mx8_words,
        bf16: hit.bf16,
        keep_norm,
        threads,
        slots,
        stream,
    };
    let mut draft = Draft::new(kernel, hit.reads, mx8_words);
    if keep_norm {
        draft = draft.also(at, m * k);
    }
    if let Some(norm_a) = extra_a {
        draft = draft.also(norm_a, m * k);
    }
    if let Some(write_id) = extra_s {
        draft = draft.also(write_id, m * hit.streams * k);
    }
    Some(draft)
}
