//! Vectorized CUDA ragged causal convolution span rule.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use tessera_device::{Backend, cuda_rule, form_bf16, needs};
use tessera_graph::{Act, Op, Order, Stage, View};
use tessera_lower::form::{F32_FORM, Load as Stored, plain};
use tessera_lower::{
    Arg, Draft, Extent, GUESS, Keeping, Kernel, Launch, Load, Read, Shape, Source, Step, T, Term,
    Tree, load_key,
};
use tessera_sites::match_conv_site as match_site;

const KERNEL: &str = include_str!("cuda_conv.cu");
const SPAN_ROWS: usize = 65;
const MAX_HIST: usize = 16;
const DEFAULT_WARPS: usize = 2;
const DEFAULT_SPAN_BLK: usize = 8;
const DEFAULT_V8_BLK: usize = 8;
const MAX_SM_THREADS: usize = 1024;
const ROWS_THREADS: usize = 32;
const RTILE: usize = 16;
const ROWS_SMEM: usize = 576;
const TRI_VEC: usize = 4;
const TRI_PEEK_RTILE: usize = 4;
const TRI_SPAN_RTILE: usize = 8;
const TRI_MAX_Y: usize = 16;
const TRI_SPAN_SMEM: usize = 40;

tessera_lower::knob_table! {
    kernel "conv_span_cuda" as SpanTune;
    span_rows = SPAN_ROWS, knob 1..=65;
    span_rows = 28, chip "sm_121";
    warps = DEFAULT_WARPS, knob 1..=16;
    rtile = RTILE, knob 4..=64;
    min_blocks, knob 1..=16, unset;
    fast_math = 1, knob 0..=1;
    tri = 1, knob 0..=1;
    tri_min_rows = 4, knob 1..=65;
    tri_min_rows = 2, chip "sm_89";
    tri_walk_rows = 256, knob 0..=65536;
    tri_walk_rows = 127, chip "sm_89";
    tri_rtile = TRI_SPAN_RTILE, knob 4..=64;
}

tessera_lower::knob_table! {
    kernel "conv_rows_cuda" as RowsTune;
    min_blocks, knob 1..=16, unset;
}

tessera_device::device_module!(
    pub cuda_conv_source,
    cuda_conv_source_with = Cuda("cuda_conv.kernel", KERNEL)
);

fn out_entry(span: bool, commit: bool, bf16: bool, dynamic: bool) -> &'static str {
    const E: [&str; 8] = [
        "cc_rows32_f32_s",
        "cc_rows32_f32_d",
        "cc_rows32_bf16_s",
        "cc_rows32_bf16_d",
        "cc_span64_f32_s",
        "cc_span64_f32_d",
        "cc_span64_bf16_s",
        "cc_span64_bf16_d",
    ];
    if !span && commit {
        "cc_commit32"
    } else {
        E[(usize::from(span) << 2) | (usize::from(bf16) << 1) | usize::from(dynamic)]
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.w_form.suffixed(if self.span { "conv_span_cuda" } else { "conv_rows_cuda" }),
    sizes = [
        self.seqs,
        self.rows.most(),
        self.width,
        self.taps,
        self.dilation,
        usize::from(self.dynamic),
        usize::from(self.post),
        usize::from(self.io_flags),
        self.rms_dim,
    ],
    work = self.rows.most() * self.width * self.taps,
    guess = GUESS * 0.25,
    order = Order::PerConfig,
    needs = needs(Backend::Cuda, self.smem(), self.threads()),
    accepts = conv_accepts,
    emits = form_bf16(form) == Some(self.bf16(2)),
    source = conv_source(self),
    launches = conv_launches,
    load = conv_load,
    load_key = load_key((
        self.span,
        (self.keeping == Keeping::Commits, self.keeping == Keeping::Peeks),
        self.seqs,
        self.rows,
        self.width,
        self.taps,
        self.dilation,
        self.dynamic,
        (self.post, self.rms_dim, self.eps.to_bits()),
        self.w_form.name(),
        self.io_flags,
        (
            self.warps,
            self.rtile,
            self.rmult,
            self.min_blocks,
            self.fast_math,
            self.early,
        ),
    )),
    commit = self.keeping.twin(|keeping| CudaConv { keeping, ..*self }),
    no_spare,
    pdl,
)]
struct CudaConv {
    span: bool,
    seqs: usize,
    rows: Extent,
    width: usize,
    taps: usize,
    dilation: usize,
    dynamic: bool,
    post: u8,
    rms_dim: usize,
    eps: f32,
    scale: f32,
    keeping: Keeping,
    w_form: &'static dyn Stored,
    /// Bitmask: bit0=x_bf16, bit1=res_bf16, bit2=out_bf16, bits3..5=mid_flags.
    io_flags: u8,
    warps: usize,
    rtile: usize,
    rmult: usize,
    min_blocks: Option<u32>,
    fast_math: bool,
    early: bool,
}

impl CudaConv {
    fn bf16(&self, bit: u8) -> bool {
        (self.io_flags & (1 << bit)) != 0
    }

    fn vec8(&self) -> bool {
        self.span
            && !self.dynamic
            && self.w_form.name() == "bf16"
            && self.bf16(0)
            && self.bf16(2)
            && self.width.is_multiple_of(8)
    }

    fn elem_vec(&self) -> usize {
        if self.vec8() { 8 } else { 4 }
    }

    fn r_step(&self) -> usize {
        self.rtile * self.rmult
    }

    fn threads(&self) -> usize {
        if self.span {
            self.warps * 32
        } else {
            ROWS_THREADS
        }
    }

    fn smem(&self) -> usize {
        if self.span {
            (self.rtile * (MAX_HIST + 3) + self.warps + 1) * 4
        } else {
            ROWS_SMEM
        }
    }
}

type SpanEntryMap = Mutex<HashMap<(&'static str, usize, usize, bool, bool, bool), &'static str>>;

fn custom_entry(
    base: &'static str,
    w: usize,
    r: usize,
    v8: bool,
    rms: bool,
    io: bool,
) -> &'static str {
    static NAMES: OnceLock<SpanEntryMap> = OnceLock::new();
    let mut map = NAMES.get_or_init(Default::default).lock().unwrap();
    map.entry((base, w, r, v8, rms, io)).or_insert_with(|| {
        let g = if w != 0 {
            format!("_w{w}_r{r}")
        } else {
            String::new()
        };
        let s = format!(
            "{base}{g}{}{}{}",
            if v8 { "_v8" } else { "" },
            if rms { "_rms" } else { "" },
            if io { "_io" } else { "" }
        );
        Box::leak(s.into_boxed_str())
    })
}

fn conv_source(k: &CudaConv) -> Source {
    let cm = !k.span && k.keeping == Keeping::Commits;
    let base = out_entry(k.span, cm, k.w_form.name() == "bf16", k.dynamic);
    let cg = k.span && (k.warps != DEFAULT_WARPS || k.rtile != RTILE);
    let v8 = k.vec8();
    let rms = k.span && k.post == 5;
    let io = if cm {
        k.bf16(0)
    } else {
        k.io_flags != 0 || k.post >= 3
    };
    let entry = if cg || v8 || rms || io {
        custom_entry(
            base,
            if cg { k.warps } else { 0 },
            if cg { k.rtile } else { 0 },
            v8,
            rms,
            io,
        )
    } else {
        base
    };
    let mut defs = Vec::new();
    if io {
        defs.push(("CC_IO_ABI", 1));
    }
    if v8 {
        defs.push(("CC_VEC8", 1));
    }
    if rms {
        defs.push(("CC_POST_RMS", 1));
    }
    if cg {
        defs.extend([
            ("CC_SPAN_CUSTOM", 1),
            ("CC_SPAN_WARPS", k.warps),
            ("CC_SPAN_RTILE", k.rtile),
        ]);
    }
    if let Some(mb) = k.min_blocks {
        defs.push((
            if k.span { "CC_SPAN_BLK" } else { "CC_ROWS_BLK" },
            mb as usize,
        ));
    }
    if !k.fast_math {
        defs.push(("CC_FAST_MATH", 0));
    }
    cuda_conv_source_with(entry, defs)
}

fn conv_accepts(k: &CudaConv, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form_bf16(form) == Some(k.bf16(0)),
        1 => form.name() == k.w_form.name(),
        2 | 3 => !form.narrow(),
        4 if k.post == 2 || k.post == 3 => form_bf16(form) == Some(k.bf16(1)),
        _ => form.name() == F32_FORM.name(),
    }
}

fn conv_load(k: &CudaConv, _: usize) -> Option<Load> {
    let (rows, threads, smem) = (k.rows.most().max(1), k.threads(), k.smem());
    let cb = k.width.div_ceil(threads * k.elem_vec());
    let r_step = k.r_step();
    let (groups, trips, in_rows) = if k.span {
        let h = (k.taps - 1) * k.dilation;
        (
            rows.div_ceil(r_step) * cb,
            r_step as f64,
            rows + h * rows.div_ceil(r_step),
        )
    } else if rows == 1 {
        (cb, 1.0, rows)
    } else {
        (k.seqs * cb, rows.div_ceil(k.seqs.max(1)) as f64, rows)
    };
    let bw = |bit, r| ((4 >> u8::from(k.bf16(bit))) * r * k.width) as f64;
    let wb = k
        .w_form
        .bytes(if k.dynamic { rows } else { 1 } * k.width * k.taps) as f64;
    let mut reads = vec![bw(0, in_rows), wb];
    if k.post == 2 || k.post == 3 {
        reads.push(bw(1, rows));
    }
    Some(Load {
        threads: groups * threads,
        group: threads,
        trips,
        reads,
        written: bw(2, rows),
        flight: 1024.0,
        group_bytes: smem as f64,
        ..Load::default()
    })
}

fn conv_launches(k: &CudaConv, step: &Step) -> Vec<Launch> {
    let (rows, state) = (k.keeping.rows(k.rows), step.read(step.reads.len() - 1));
    let grid = |a, t| Shape::grid((a, 1), t);
    let rd = |is: &[usize]| is.iter().map(|&i| step.read(i)).collect::<Vec<_>>();
    if !k.span && k.keeping == Keeping::Commits {
        let cb = k.width.div_ceil(ROWS_THREADS * 4);
        let across = cb * if rows.most() == 1 { 1 } else { k.seqs };
        let hist = ((k.taps - 1) * k.dilation) | (usize::from(k.bf16(0)) << 8);
        let mut args = rd(&[0, 2, 3]);
        args.extend([state, k.keeping.keep(step), Arg::size(rows)]);
        args.extend([k.seqs, k.width, hist].map(Arg::count));
        return vec![Launch {
            args,
            shape: grid(across, ROWS_THREADS),
        }];
    }
    let res = step.read(if k.post == 2 || k.post == 3 { 4 } else { 0 });
    let pa = usize::from(k.post)
        | (usize::from(k.io_flags) << 8)
        | (k.rms_dim << 16)
        | (usize::from(k.early) << 24)
        | ((k.rmult - 1) << 25);
    let mut base = rd(&[0, 1, 2, 3]);
    base.extend([
        res,
        state,
        step.out(),
        k.keeping.keep(step),
        Arg::value(&k.scale),
        Arg::size(rows),
    ]);
    base.extend([k.seqs, k.width, k.taps, k.dilation, pa].map(Arg::count));
    if !k.span {
        // Mode 1 skips state writes on Peeks.
        let cb = k.width.div_ceil(ROWS_THREADS * 4);
        base.push(Arg::count(usize::from(k.keeping == Keeping::Peeks)));
        return vec![Launch {
            args: base,
            shape: grid(cb * if rows.most() == 1 { 1 } else { k.seqs }, ROWS_THREADS),
        }];
    }
    let (threads, cb) = (k.threads(), k.width.div_ceil(k.threads() * k.elem_vec()));
    let mut st_args = base.clone();
    base.push(Arg::count(0));
    st_args.push(Arg::count(1));
    if k.post == 5 {
        base.push(Arg::value(&k.eps));
        st_args.push(Arg::value(&k.eps));
    }
    let out = Launch {
        args: base,
        shape: grid(rows.most().div_ceil(k.r_step()) * cb, threads),
    };
    let st = Launch {
        args: st_args,
        shape: grid(k.seqs * cb, threads),
    };
    match k.keeping {
        Keeping::Commits => vec![st],
        Keeping::Peeks => vec![out],
        Keeping::Stores => vec![out, st],
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.w_form.suffixed(if self.walk { "conv_walk_tri_cuda" } else { "conv_span_tri_cuda" }),
    sizes = [self.seqs, self.rows.most(), self.widths[0] + self.widths[1] + self.widths[2], 4, 1, usize::from(self.walk)],
    work = self.rows.most() * (self.widths[0] + self.widths[1] + self.widths[2]) * 4,
    guess = GUESS * 0.17,
    order = Order::PerConfig,
    needs = needs(Backend::Cuda, self.smem(), self.threads()),
    accepts = tri_accepts,
    emits = form_bf16(form) == Some(self.bf(0, 2)),
    emits_at = tri_emits_at,
    source = tri_source(self),
    launches = tri_launches,
    load = tri_load,
    load_key = load_key((
        (self.keeping == Keeping::Commits, self.keeping == Keeping::Peeks, self.walk),
        (self.seqs, self.rows, self.widths, self.rms_dims),
        (self.eps.map(f32::to_bits), self.scales.map(f32::to_bits)),
        (self.w_form.name(), self.io_flags, self.rtile, self.fast_math, self.early),
    )),
    commit = self.keeping.twin(|keeping| CudaConvTri { keeping, ..*self }),
    no_spare,
    pdl,
)]
struct CudaConvTri {
    walk: bool,
    seqs: usize,
    rows: Extent,
    widths: [usize; 3],
    rms_dims: [usize; 3],
    eps: [f32; 3],
    scales: [f32; 3],
    keeping: Keeping,
    w_form: &'static dyn Stored,
    io_flags: [u8; 3],
    rtile: usize,
    fast_math: bool,
    early: bool,
}

impl CudaConvTri {
    fn bf(&self, i: usize, bit: u8) -> bool {
        (self.io_flags[i] & (1 << bit)) != 0
    }
    fn peek_v8(&self) -> bool {
        self.walk
            && self.keeping == Keeping::Peeks
            && self.w_form.name() == "bf16"
            && self.io_flags.iter().all(|&f| (f & 5) == 5)
            && self.widths.iter().all(|w| w.is_multiple_of(8))
    }
    fn elem_vec(&self) -> usize {
        if self.peek_v8() { 8 } else { TRI_VEC }
    }
    fn threads(&self) -> usize {
        if self.walk { ROWS_THREADS } else { 64 }
    }
    fn smem(&self) -> usize {
        if self.walk { 0 } else { TRI_SPAN_SMEM }
    }
}

fn tri_source(k: &CudaConvTri) -> Source {
    const W: [&str; 4] = [
        "cc_tri_walk_f32",
        "cc_tri_walk_f32_peek",
        "cc_tri_walk_bf16",
        "cc_tri_walk_bf16_peek",
    ];
    let (bf, cm) = (
        usize::from(k.w_form.name() == "bf16"),
        k.keeping == Keeping::Commits,
    );
    let entry = if !k.walk {
        ["cc_tri_span_f32", "cc_tri_span_bf16"][bf]
    } else if cm {
        "cc_tri_walk_commit"
    } else {
        W[(bf << 1) | usize::from(k.keeping == Keeping::Peeks)]
    };
    let mut defs = Vec::new();
    if k.peek_v8() {
        defs.push(("CC_TRI_V8", 1));
    }
    if !k.walk && k.rtile != TRI_SPAN_RTILE {
        defs.push(("CC_TRI_RTILE", k.rtile));
    }
    if !k.fast_math && !cm {
        defs.push(("CC_FAST_MATH", 0));
    }
    cuda_conv_source_with(entry, defs)
}

fn tri_accepts(k: &CudaConvTri, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 | 1 => !form.narrow(),
        2 | 4 | 6 => form_bf16(form) == Some(k.bf((input - 2) / 2, 0)),
        3 | 5 | 7 => form.name() == k.w_form.name(),
        8..=10 => form.name() == F32_FORM.name(),
        _ => false,
    }
}

fn tri_emits_at(k: &CudaConvTri, out: usize, form: &dyn Stored) -> bool {
    out >= 3 || form_bf16(form) == Some(k.bf(out, 2))
}

fn tri_load(k: &CudaConvTri, _: usize) -> Option<Load> {
    let (rows, tot_w) = (k.rows.most().max(1), k.widths.iter().sum::<usize>());
    let in_r = if k.walk {
        rows
    } else {
        rows + 3 * rows.div_ceil(k.rtile)
    };
    let arm = |i, b, r| ((4 >> u8::from(k.bf(i, b))) * r * k.widths[i]) as f64;
    let wb = k.w_form.bytes(tot_w * 4) as f64;
    let sb = (12 * tot_w * rows.min(k.seqs)) as f64;
    let (reads, written) = if k.keeping == Keeping::Commits {
        ((0..3).map(|i| arm(i, 0, rows).min(sb)).collect(), sb)
    } else {
        let mut r: Vec<f64> = (0..3).map(|i| arm(i, 0, in_r)).collect();
        r.push(wb);
        (r, (0..3).map(|i| arm(i, 2, rows)).sum())
    };
    let blks: usize = k
        .widths
        .iter()
        .map(|w| w.div_ceil(k.threads() * k.elem_vec()))
        .sum();
    let ny = k.seqs.clamp(1, TRI_MAX_Y);
    let (groups, trips) = if k.walk && k.keeping == Keeping::Peeks {
        (blks * rows.div_ceil(TRI_PEEK_RTILE), TRI_PEEK_RTILE as f64)
    } else if k.keeping == Keeping::Commits {
        (blks * ny, 3.0)
    } else if k.walk {
        (blks * k.seqs, rows.div_ceil(k.seqs.max(1)) as f64)
    } else {
        (blks * rows.div_ceil(k.rtile), k.rtile as f64)
    };
    Some(Load {
        threads: groups * k.threads(),
        group: k.threads(),
        trips,
        reads,
        written,
        flight: 1024.0,
        group_bytes: k.smem() as f64,
        ..Load::default()
    })
}

fn tri_launches(k: &CudaConvTri, step: &Step) -> Vec<Launch> {
    let (rows, [w0, w1, w2], [r0, r1, r2]) = (k.keeping.rows(k.rows), k.widths, k.rms_dims);
    let io = usize::from(k.io_flags[0])
        | (usize::from(k.io_flags[1]) << 8)
        | (usize::from(k.io_flags[2]) << 16)
        | (usize::from(k.early) << 24);
    let rd = |is: &[usize]| is.iter().map(|&i| step.read(i)).collect::<Vec<_>>();
    let b = k.widths.map(|w| w.div_ceil(k.threads() * k.elem_vec()));
    let (b_tot, ny) = (b[0] + b[1] + b[2], k.seqs.clamp(1, TRI_MAX_Y));
    if k.walk && k.keeping == Keeping::Commits {
        let mut args = rd(&[0, 1, 2, 8, 4, 9, 6, 10]);
        args.push(Arg::size(rows));
        args.extend([k.seqs, w0, w1, w2, b[0], b[1], io].map(Arg::count));
        return vec![Launch {
            args,
            shape: Shape::grid((b_tot, ny), k.threads()),
        }];
    }
    let mut base = rd(&[0, 1, 2, 3, 8, 4, 5, 9, 6, 7, 10]);
    base.extend([step.out(), step.out_at(1), step.out_at(2)]);
    for i in 0..3 {
        base.extend([Arg::value(&k.eps[i]), Arg::value(&k.scales[i])]);
    }
    base.push(Arg::size(rows));
    base.extend([k.seqs, w0, w1, w2, r0, r1, r2, b[0], b[1], io].map(Arg::count));
    if k.walk {
        let gy = if k.keeping == Keeping::Peeks {
            rows.most().div_ceil(TRI_PEEK_RTILE)
        } else {
            k.seqs
        };
        return vec![Launch {
            args: base,
            shape: Shape::grid((b_tot, gy), ROWS_THREADS),
        }];
    }
    base.push(Arg::count(b_tot));
    let mut st_args = base.clone();
    base.push(Arg::count(0));
    st_args.push(Arg::count(1));
    let mk = |args, a| Launch {
        args,
        shape: Shape::grid((a * b_tot, 1), 64),
    };
    let (out, st) = (mk(base, rows.most().div_ceil(k.rtile)), mk(st_args, ny));
    match k.keeping {
        Keeping::Commits => vec![st],
        Keeping::Peeks => vec![out],
        Keeping::Stores => vec![out, st],
    }
}

struct TriArm {
    out: T,
    args: [T; 4],
    st: u32,
    seqs: usize,
    rows: Extent,
    width: usize,
    rms: (usize, f32, f32),
    w_form: &'static dyn Stored,
    io: u8,
}

fn match_tri_arm(tree: &Tree, at: T) -> Option<TriArm> {
    let site = match_site(tree, at).or_else(|| {
        let n = tree.node(at);
        let (Term::Op(Op::View(View::Reshape(_))), &[u]) = (&n.term, &n.args[..]) else {
            return None;
        };
        if tree.root(u) || form_bf16(tree.node(u).form) != Some(form_bf16(n.form)?) {
            return None;
        }
        let s = match_site(tree, u)?;
        (s.post == 4 && s.res.is_none() && tree.elements(at) == tree.elements(s.conv)).then_some(s)
    })?;
    let node = tree.node(site.conv);
    let Term::Op(Op::Conv(c)) = node.term else {
        return None;
    };
    let (Some(st), &[x, w, slots, pos]) = (c.state, &node.args[..]) else {
        return None;
    };
    let (rows, width, wn) = (tree.node(x).extents[0], *node.shape.last()?, tree.node(w));
    let w_form = plain(wn.form);
    if !matches!(site.post, 4 | 5)
        || site.res.is_some()
        || rows.most() == 0
        || node.shape.len() != 2
        || wn.shape != [width, 4]
        || c.dilation != 1
        || !matches!(w_form.name(), "f32" | "bf16")
        || !width.is_multiple_of(4)
        || (site.post == 5 && !width.is_multiple_of(128))
    {
        return None;
    }
    let io = u8::from(form_bf16(tree.node(x).form)?)
        | (u8::from(form_bf16(tree.node(at).form)?) << 2)
        | (site.mid_flags << 3);
    let seqs = *tree.fixed_kept(st)?.first()?;
    let c_end = width.div_ceil(256).checked_mul(256)?;
    for v in [seqs, width, site.rms_dim, c_end, rows.most()] {
        u32::try_from(v).ok()?;
    }
    seqs.checked_mul(3)?.checked_mul(width)?;
    rows.most().checked_mul(width)?;
    let rms = (site.rms_dim, site.eps, site.scale);
    Some(TriArm {
        out: at,
        args: [x, w, slots, pos],
        st,
        seqs,
        rows,
        width,
        rms,
        w_form,
        io,
    })
}

fn next_consumer(tree: &Tree, u: T) -> Option<T> {
    if tree.root(u) || tree.outputs.iter().any(|(o, _)| *o == u) {
        return None;
    }
    ((u.0 + 1)..tree.len() as u32)
        .map(T)
        .find(|&t| tree.node(t).args.contains(&u))
}

fn is_rms(tree: &Tree, u: T) -> bool {
    matches!(tree.node(u).term, Term::Stage(Stage::Rms { .. }))
}

fn has_outer_post(tree: &Tree, u: T) -> bool {
    let Some(c1) = next_consumer(tree, u) else {
        return false;
    };
    if is_rms(tree, c1) {
        return matches!(
            tree.node(u).term,
            Term::Stage(Stage::Act(Act::Silu) | Stage::Rms { .. })
                | Term::Op(Op::View(View::Reshape(_)))
        );
    }
    if is_rms(tree, u) {
        return matches!(tree.node(c1).term, Term::Stage(Stage::Scale(_)));
    }
    matches!(tree.node(u).term, Term::Stage(Stage::Act(Act::Silu)))
        && matches!(tree.node(c1).term, Term::Op(Op::View(View::Reshape(_))))
        && next_consumer(tree, c1).is_some_and(|c2| is_rms(tree, c2))
}

fn propose_tri(tree: &Tree, at: T) -> Option<Draft> {
    if !matches!(tree.keeping(), Keeping::Stores | Keeping::Peeks) || has_outer_post(tree, at) {
        return None;
    }
    let first = match_tri_arm(tree, at)?;
    let rows = first.rows.most();
    let tune = SpanTune::at(&tree.knobs, tessera_lower::plan_target(tree, rows));
    let min_rows = if first.seqs > 1 {
        tune.tri_min_rows()
    } else {
        tune.span_rows()
    };
    if rows < min_rows || tune.tri() == 0 {
        return None;
    }
    let floor = first.args[2]
        .0
        .max(first.args[3].0)
        .max(at.0.saturating_sub(256));
    let key = |a: &TriArm| (a.args[2], a.args[3], a.seqs, a.rows, a.w_form.name());
    let mut sibs = Vec::with_capacity(2);
    for i in ((floor + 1)..at.0).rev() {
        let t = T(i);
        let ok = matches!(
            tree.node(t).term,
            Term::Stage(Stage::Act(Act::Silu) | Stage::Rms { .. } | Stage::Scale(_))
                | Term::Op(Op::View(View::Reshape(_)))
        );
        let Some(info) = ok.then(|| match_tri_arm(tree, t)).flatten() else {
            continue;
        };
        let dup = info.st == first.st || sibs.iter().any(|s: &TriArm| s.st == info.st);
        let used = tree.outputs.iter().any(|(o, _)| *o == t)
            || ((t.0 + 1)..=at.0).any(|u| tree.node(T(u)).args.contains(&t));
        if key(&info) == key(&first) && !dup && !has_outer_post(tree, t) && !used {
            sibs.push(info);
            if sibs.len() == 2 {
                break;
            }
        }
    }
    let [s1, s2] = <[TriArm; 2]>::try_from(sibs).ok()?;
    let all = [&first, &s1, &s2];
    let k = CudaConvTri {
        walk: tune.tri_walk_rows() != 0 && rows <= tune.tri_walk_rows(),
        seqs: first.seqs,
        rows: first.rows,
        widths: all.map(|a| a.width),
        rms_dims: all.map(|a| a.rms.0),
        eps: all.map(|a| a.rms.1),
        scales: all.map(|a| a.rms.2),
        keeping: tree.keeping(),
        w_form: first.w_form,
        io_flags: all.map(|a| a.io),
        rtile: tune.tri_rtile(),
        fast_math: tune.fast_math() != 0,
        early: all.iter().all(|a| tree.weighed(a.args[1])),
    };
    let mut reads = vec![Read::Node(first.args[2]), Read::Node(first.args[3])];
    reads.extend(
        all.iter()
            .flat_map(|a| [Read::Node(a.args[0]), Read::Node(a.args[1])]),
    );
    reads.extend(all.iter().map(|a| Read::Kept(a.st)));
    let d = Draft::new(k, reads, rows * first.width);
    Some(
        d.also(s1.out, rows * s1.width)
            .also(s2.out, rows * s2.width),
    )
}

fn span_rmult(rows: usize, cb: usize, rtile: usize, units: usize, custom_rtile: bool) -> usize {
    if custom_rtile {
        return 1;
    }
    let min_ctas = units.max(1) * 12;
    for m in [8usize, 4, 2] {
        if cb.saturating_mul(rows.div_ceil(rtile * m)) >= min_ctas {
            return m;
        }
    }
    1
}

fn propose_single(tree: &Tree, at: T) -> Option<Draft> {
    let site = match_site(tree, at)?;
    let node = tree.node(site.conv);
    let Term::Op(Op::Conv(c)) = node.term else {
        return None;
    };
    let (Some(idx), &[x, w, slots, positions]) = (c.state, &node.args[..]) else {
        return None;
    };
    let (rows, width) = (tree.node(x).extents[0], *node.shape.last()?);
    let (taps, dilation) = (*tree.node(w).shape.last()?, c.dilation as usize);
    let (hist, w_form) = (taps.checked_sub(1)? * dilation, plain(tree.node(w).form));
    if rows.most() == 0
        || !matches!(w_form.name(), "f32" | "bf16")
        || !width.is_multiple_of(4)
        || !(1..=MAX_HIST).contains(&hist)
        || taps > MAX_HIST
    {
        return None;
    }
    let target = tessera_lower::plan_target(tree, rows.most());
    let span_tune = SpanTune::at(&tree.knobs, target);
    let span = rows.most() >= span_tune.span_rows();
    if site.post == 5 && (!span || !width.is_multiple_of(128)) {
        return None;
    }
    let res_bf16 = site
        .res
        .map_or(Some(false), |r| form_bf16(tree.node(r).form))?;
    let io_flags = u8::from(form_bf16(tree.node(x).form)?)
        | (u8::from(res_bf16) << 1)
        | (u8::from(form_bf16(tree.node(at).form)?) << 2)
        | (site.mid_flags << 3);
    let (seqs, dynamic) = (
        *tree.fixed_kept(idx)?.first()?,
        tree.node(w).shape.len() > 2,
    );
    // Yield single-row F32 static-weight silu(conv) to conv_silu_rms_cuda.
    if rows.most() == 1
        && site.post == 4
        && !dynamic
        && io_flags == 0
        && node.shape.len() == 2
        && tree.node(w).shape == [width, taps]
    {
        return None;
    }
    let mut reads = [x, w, slots, positions].map(Read::Node).to_vec();
    if let Some(res) = site.res {
        reads.push(Read::Node(res));
    }
    reads.push(Read::Kept(idx));
    let (warps, rtile) = if span {
        (span_tune.warps(), span_tune.rtile())
    } else {
        (1, RTILE)
    };
    let max_blk = (MAX_SM_THREADS / if span { warps * 32 } else { ROWS_THREADS }).max(1);
    let req_blk = if span {
        span_tune.min_blocks()
    } else {
        RowsTune::at(&tree.knobs, target).min_blocks()
    };
    if req_blk.is_some_and(|mb| mb > max_blk) {
        return None;
    }
    let fast_math = span_tune.fast_math() != 0;
    let vec8 = span
        && !dynamic
        && w_form.name() == "bf16"
        && (io_flags & 5) == 5
        && width.is_multiple_of(8);
    let def_blk = if vec8 && fast_math {
        DEFAULT_V8_BLK
    } else {
        DEFAULT_SPAN_BLK
    };
    let min_blocks = req_blk
        .map(|mb| mb as u32)
        .or_else(|| (span && def_blk > max_blk).then_some(max_blk as u32));
    let rmult = if vec8 {
        let cb = width.div_ceil(warps * 32 * 8);
        span_rmult(rows.most(), cb, rtile, tree.units, rtile != RTILE)
    } else {
        1
    };
    let k = CudaConv {
        span,
        seqs,
        rows,
        width,
        taps,
        dilation,
        dynamic,
        post: site.post,
        rms_dim: site.rms_dim,
        eps: site.eps,
        scale: site.scale,
        keeping: tree.keeping(),
        w_form,
        io_flags,
        warps,
        rtile,
        rmult,
        min_blocks,
        fast_math,
        early: !dynamic && tree.weighed(w),
    };
    Some(Draft::new(k, reads, rows.most() * width))
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    match (propose_tri(tree, at), propose_single(tree, at)) {
        (Some(t), Some(s)) => Some(vec![t, s.choice(1)]),
        (Some(t), None) => Some(vec![t]),
        (None, Some(s)) => Some(vec![s]),
        (None, None) => None,
    }
}

cuda_rule!("conv_span_cuda", propose);
