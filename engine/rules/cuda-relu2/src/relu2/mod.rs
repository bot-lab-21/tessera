//! Fused CUDA prefill 2-projection ReLU^2 rotated trellis MoE.

use tessera_cuda_rocm_trellis::{
    cast_kernel, coded_compute, down_two_phase, dtr_needs, match_mix, parse_trellis,
    prefill_min_rows,
};
use tessera_device::io::{BLOCK, THREADS, x_accepts};
use tessera_device::trellis_form::{is_k2_form, is_q7x, max_tiles, meta_len};
use tessera_device::{cuda_rule, f32_only, flag, sm_arch};
use tessera_graph::{Act, Op, Order, Select, Stage};
use tessera_lower::form::{ActDtype, Load as Stored};
use tessera_lower::sites::Coded;
use tessera_lower::{
    Arg, Compute, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Term, Tree,
    load_key,
};

mod group;
mod rows;
mod runs;
mod scales;
pub(crate) use group::group_draft;
pub(crate) use scales::Scales;
pub(crate) const MOE_RELU2_PF: &str = include_str!("prefill.cu");
const MX8_TILE_WORDS: usize = 272;

const R2_X_BF16: u32 = 1 << 1;
const R2_HAS_SIGNS_IN: u32 = 1 << 2;
const R2_SIGNS_IN_BF16: u32 = 1 << 3;
const R2_X_ROUND_BF16: u32 = 1 << 4;
const R2_UP_Y_BF16: u32 = 1 << 5;
const R2_RELU_BF16: u32 = 1 << 6;
const R2_INNER_BF16: u32 = 1 << 7;
const R2_CAP_SCALE_BF16: u32 = 1 << 9;
const R2_CAP_TANH_BF16: u32 = 1 << 10;

const R2_HAS_SIGNS_OUT: u32 = 1 << 1;
const R2_SIGNS_OUT_BF16: u32 = 1 << 2;
const R2_OUT_BF16: u32 = 1 << 3;
const R2_SKIP_ZERO: u32 = 1 << 4;
const R2_DN_SPLIT_HALF: u32 = 1 << 5;
const R2_MIX_W_BF16: u32 = 1 << 6;
const R2_ZERO_PHASE: u32 = 1 << 24;

const PF_PREP_SMEM: usize = 8 * MX8_TILE_WORDS * 4 + 512;
const PF_UP_SMEM: [usize; 3] = [21_248, 38_400, 42_496];
const PF16_UP_SMEM: [usize; 3] = [34_816, 40_960, 43_008];
const PF_DN_SMEM: [usize; 3] = [17_472, 38_464, 42_560];
const PF16_DN_SMEM: [usize; 3] = [34_880, 41_024, 43_072];
const PF_UP_GEN_EXTRA: usize = 64;

tessera_device::device_module!(
    pub(crate) moe_relu2_pf_source,
    pub(crate) moe_relu2_pf_source_with = Cuda(
        "moe_relu2_pf.kernel",
        MOE_RELU2_PF,
        crate::PREFILL_UTIL
    )
);

tessera_lower::knob_table! {
    kernel "picked_trellis_relu2_prefill" as PrefillRelu2Tune;
    dual_ob, knob 0..=1, unset;
    mx8_dual_ob = 1, knob 0..=1;
    bm, knob 32..=128, unset;
    bm128_rows_per_expert = 32, knob 1..=4096;
    a8_bm128_rpe, knob 1..=4096, dynamic;
    down_swizzle = 0, knob 0..=64;
    pre_cs = 0, knob 0..=1;
    skip_zero, knob 0..=1, unset;
    dn_split_half, knob 0..=1, unset;
    prep_warps = 8, knob 1..=8;
    prep_min_blocks, knob 1..=8, unset;
    group_min_blocks, knob 1..=8, unset;
    group_warps = 8, knob 1..=32;
    up8_k2_min_blocks, knob 1..=4, unset;
    up_min_blocks, knob 1..=3, unset;
    dn_min_blocks, knob 1..=3, unset;
    row_skip_tiles = 4, knob 0..=16;
    mx8_f16 = 0, knob 0..=1;
    fuse_mix = 1, knob 0..=1;
    bm128_rows_per_expert = 64, chip "sm_121";
    mx8_dual_ob = 0, chip "sm_121";
}

fn relu2_mx8_ok(k2: u32, book: u32, mx8_f16: bool) -> bool {
    !is_k2_form(k2, book)
        || (mx8_f16
            && ((book == 3 && matches!(k2, 3 | 4 | 5 | 6 | 8))
                || (book == 5 && matches!(k2, 4 | 6 | 8))))
}

fn pf_mx8_k2_smem(k2: u32, bm128: bool, is_up: bool, dual_ob: bool) -> usize {
    let k = if k2 <= 8 && !dual_ob { 0 } else { k2 as usize };
    let words = match (bm128, k) {
        (true, _) => 32 * MX8_TILE_WORDS + 256 * k,
        (false, 0) => 16 * MX8_TILE_WORDS,
        (false, _) => 24 * MX8_TILE_WORDS + 512 * k,
    };
    let ep = usize::from(is_up) * [PF_UP_SMEM[0], PF16_UP_SMEM[0]][usize::from(bm128)];
    (words * 4).max(ep)
}

fn pf_needs(mx8: bool, bytes: usize) -> Needs {
    Needs {
        mxfp8_tile: mx8,
        ..dtr_needs(bytes)
    }
}

fn pf_pre_len(d: PfDims, mx8: bool, a8: bool) -> Option<usize> {
    let words = match (mx8, a8) {
        (true, _) => (d.bm / 8) * MX8_TILE_WORDS,
        (_, true) => tessera_cuda_trellis_a8::slot_words(d.bm),
        _ => (d.bm / 8) * 512,
    };
    max_tiles(d.rows, d.count, d.bm)
        .checked_mul(d.k / BLOCK)?
        .checked_mul(words)
}

fn pf_prep_smem(mx8: bool) -> usize {
    if mx8 { PF_PREP_SMEM } else { 4 * 512 * 4 + 512 }
}

fn resolve_signs_in(
    tree: &Tree,
    x_t: T,
    hidden: usize,
    fallback: bool,
) -> (T, bool, Option<(T, bool)>) {
    let node = tree.node(x_t);
    if !tree.root(x_t)
        && node.term == Term::Stage(Stage::Mul)
        && let &[a, b] = node.args.as_slice()
    {
        let elems = tree.elements(x_t);
        for (src, vec) in [(a, b), (b, a)] {
            let (vn, sn) = (tree.node(vec), tree.node(src));
            let (vf, sf) = (vn.form.name(), sn.form.name());
            if tree.leaf(vec)
                && vn.shape == [hidden]
                && tree.elements(src) == elems
                && matches!(vf, "f32" | "bf16")
                && matches!(sf, "f32" | "bf16")
            {
                return (src, sf == "bf16", Some((vec, vf == "bf16")));
            }
        }
    }
    (x_t, fallback, None)
}

/// Matched 2-projection ReLU^2 rotated trellis MoE chain.
pub(crate) struct Relu2Chain {
    pub x_rows: usize,
    pub total_rows: usize,
    pub down: Coded,
    pub down_reads: Vec<T>,
    pub dk2: u32,
    pub dbook: u32,
    pub up: Coded,
    pub up_reads: Vec<T>,
    pub uk2: u32,
    pub ubook: u32,
    pub row_in: bool,
    pub x_in: T,
    pub x_bf16: bool,
    pub signs_in: Option<(T, bool)>,
    pub act_flags: u32,
    pub clamp_bits: u32,
    pub pre_min: usize,
}

/// Matches a rotated trellis `up -> relu^2 -> down` MoE chain.
pub(crate) fn match_relu2_chain(tree: &Tree, at: T, _prefill_only: bool) -> Option<Relu2Chain> {
    let (down, down_reads, [dk2, dbook], row_in) = crate::trellis_relu2::down_site(tree, at)?;
    let (inner_t, rows, count) = (down_reads[0], down.rows, down.count);
    // Leave room for the final u32 group scan stride.
    let lim = u32::MAX as usize - 1024;
    if [rows, count, down.n, down.k].contains(&0)
        || rows > lim
        || count > lim
        || [down.n, down.k, down.first]
            .into_iter()
            .any(|n| n > u32::MAX as usize)
    {
        return None;
    }
    u32::try_from(meta_len(rows, count, 4)).ok()?;
    let inner_n = tree.node(inner_t);
    let inner_ok = down.turned
        && matches!(down.post, 0 | 1)
        && down.repeat == 1
        && !tree.root(inner_t)
        && inner_n.term == Term::Stage(Stage::Mul);
    let &[r0, r1] = inner_ok.then_some(inner_n.args.as_slice())? else {
        return None;
    };
    let r_node = tree.node(r0);
    let r_ok =
        r0 == r1 && tree.joins_square(r0) && r_node.term == Term::Stage(Stage::Act(Act::Relu));
    let &[src] = r_ok.then_some(r_node.args.as_slice())? else {
        return None;
    };
    let is_bf16 = |t| tree.node(t).form.name() == "bf16";
    let (up_t, clamp_bits, cap_flags) = if let Some((x, c)) = Coded::softcap(tree, src) {
        let (th, inv) = (tree.node(src).args[0], (1.0f32 / c).to_bits());
        let sc = tree.node(th).args[0];
        matches!(tree.node(sc).term, Term::Stage(Stage::Scale(v)) if v.to_bits() == inv)
            .then_some(())?;
        let f = flag(is_bf16(sc), R2_CAP_SCALE_BF16)
            | flag(is_bf16(th), R2_CAP_TANH_BF16)
            | flag(is_bf16(src), R2_RELU_BF16);
        (x, c.to_bits(), f)
    } else {
        (src, 0, 0)
    };
    let (up, up_reads) = (!tree.root(up_t)).then(|| Coded::find_capped(tree, up_t, BLOCK))??;
    let (uk2, ubook) = parse_trellis(&up)?;
    let up_ok = up.turned
        && up.k > 0
        && u32::try_from(up.k).is_ok()
        && up.post == 0
        && up.repeat > 0
        && rows.is_multiple_of(up.repeat)
        && (up.rows, up.n, up.count, up.first, up_reads[2])
            == (rows, down.k, count, down.first, down_reads[2]);
    let dc = coded_compute(tree, at, down_reads.get(5).copied())?;
    let uc = coded_compute(tree, up_t, None)?;
    let ok = up_ok && !is_q7x(ubook) && !is_q7x(dbook) && uk2 != 9 && dk2 != 9;
    (ok && dc == Compute::Bf16 && uc == Compute::Bf16).then_some(())?;
    let (x_in, x_bf16, signs_in) = resolve_signs_in(tree, up_reads[0], up.k, up.x_bf16);
    let act_flags = cap_flags
        | flag(up.y_bf16, R2_UP_Y_BF16)
        | flag(is_bf16(r0) && (!up.y_bf16 || clamp_bits != 0), R2_RELU_BF16)
        | flag(down.x_bf16, R2_INNER_BF16);
    Some(Relu2Chain {
        x_rows: rows / up.repeat,
        total_rows: rows,
        down,
        down_reads,
        dk2,
        dbook,
        up,
        up_reads,
        uk2,
        ubook,
        row_in,
        x_in,
        x_bf16,
        signs_in,
        act_flags,
        clamp_bits,
        pre_min: prefill_min_rows(tree, rows, count),
    })
}

fn a8_def(a8: bool) -> Option<(&'static str, usize)> {
    a8.then_some(("R2_PF_A8", 1))
}

fn pf_source(
    entry: &'static str,
    kind: usize,
    force_fp16: bool,
    k2_spec: Option<(u32, u32)>,
    extra: impl IntoIterator<Item = (&'static str, usize)>,
) -> Source {
    let mut defs = vec![("R2_PF_KIND", kind)];
    defs.extend(force_fp16.then_some(("R2_PF_FORCE_FP16", 1)));
    if let Some((book, k2)) = k2_spec {
        defs.extend((book != 0).then_some(("R2_PF_K2_BOOK", book as usize)));
        defs.extend((k2 != 0).then_some(("R2_PF_K2_BITS", k2 as usize)));
    }
    defs.extend(extra);
    moe_relu2_pf_source_with(entry, defs)
}

fn pf_f16_smem(book: u32, k2: u32, extra: usize, a8: bool, bm: usize) -> usize {
    let fast = book != 0 && k2 != 0;
    let ww = if fast { 256 * k2 as usize } else { 2048 };
    let slot = [bm / 8 * 512, tessera_cuda_trellis_a8::slot_words(bm)][usize::from(a8)];
    let ws = 1 + usize::from(fast && ww <= 2048 && (2 * slot + 2 * ww) * 4 <= 49_152);
    (2 * slot + ws * ww) * 4 + extra
}

#[derive(Clone, Copy, Debug, Hash)]
struct PfDims {
    rows: usize,
    k: usize,
    n: usize,
    count: usize,
    whole: usize,
    first: usize,
    bm: usize,
}

fn est_rows(d: PfDims) -> usize {
    if d.whole > d.count {
        (d.rows * d.count).div_ceil(d.whole)
    } else {
        d.rows
    }
}

#[derive(Clone, Copy, Debug, Hash)]
struct PfMode {
    mx8: bool,
    a8: bool,
    flags: u32,
    scales: Scales,
    min_blocks: Option<u32>,
}

/// Rotates routed prefill inputs into MXFP8 or FP16 slots.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_trellis_r2_pf_prep",
    shared,
    unproven,
    pdl,
    order = Order::PerConfig,
    needs = Needs { group_threads: self.threads, ..pf_needs(self.m.mx8, pf_prep_smem(self.m.mx8)) },
    accepts = pf_prep_accepts,
    emits = f32_only,
    sizes = [self.d.rows, self.d.k, self.d.bm],
    work = self.d.rows * self.d.k,
    source = pf_prep_source(self),
    launches = pf_prep_launches,
    load = pf_prep_load,
    load_key = load_key((self.d, self.repeat, self.threads, self.m, self.pre_cs)),
)]
struct Relu2PfPrep {
    threads: usize,
    d: PfDims,
    m: PfMode,
    repeat: usize,
    su_first: usize,
    pre_cs: bool,
}

fn pf_prep_source(p: &Relu2PfPrep) -> Source {
    let base = match (p.m.mx8, p.m.a8) {
        (true, _) => "r2_pf_prep",
        (_, true) => "r2_pf_prep_a8",
        _ => "r2_pf_prep_f16",
    };
    let mut entry = p.m.scales.entry(base);
    let mut defs = Vec::new();
    defs.extend(p.m.min_blocks.map(|v| ("R2_PF_PREP_BLK", v as usize)));
    defs.extend(p.pre_cs.then_some(("R2_PF_PRE_CS", 1)));
    defs.extend(a8_def(p.m.a8));
    defs.extend(p.m.scales.def());
    if p.threads != THREADS {
        defs.push(("R2_THREADS", p.threads));
        entry = tessera_lower::prefixed(&format!("t{}_", p.threads), entry);
    }
    pf_source(entry, 1, !p.m.mx8, None, defs)
}

fn pf_prep_accepts(p: &Relu2PfPrep, input: usize, form: &dyn Stored) -> bool {
    let has_sg = (p.m.flags & R2_HAS_SIGNS_IN) != 0;
    match input {
        0 => x_accepts((p.m.flags & R2_X_BF16) != 0, form),
        1 => form.name() == "u32",
        2 => p.m.scales.accepts(0, form),
        3 if has_sg => x_accepts((p.m.flags & R2_SIGNS_IN_BF16) != 0, form),
        _ => false,
    }
}

fn count_args(mut args: Vec<Arg>, dims: &[usize]) -> Vec<Arg> {
    args.extend(dims.iter().map(|&d| Arg::count(d)));
    args
}

fn pf_prep_launches(p: &Relu2PfPrep, step: &Step) -> Vec<Launch> {
    let sg = usize::from((p.m.flags & R2_HAS_SIGNS_IN) != 0) * 3;
    let su = Arg::at(step.reads[2], p.su_first * p.d.k);
    let base = vec![step.read(0), step.read(1), su, step.read(sg), step.out()];
    let dims = [p.d.rows, p.d.k, p.d.count, p.repeat, p.d.first, p.d.bm];
    let mut args = count_args(base, &dims);
    args.push(Arg::value(&p.m.flags));
    let tiles = max_tiles(p.d.rows, p.d.count, p.d.bm);
    vec![Launch {
        args,
        shape: Shape::grid((tiles, p.d.k / BLOCK), p.threads),
    }]
}

fn pf_prep_load(p: &Relu2PfPrep, _: usize) -> Option<Load> {
    let tiles = max_tiles(est_rows(p.d), p.d.count, p.d.bm);
    let elem = |flag: u32| if (p.m.flags & flag) != 0 { 2 } else { 4 };
    let mut reads = vec![
        (elem(R2_X_BF16) * (p.d.rows / p.repeat) * p.d.k) as f64,
        (4 * meta_len(p.d.rows, p.d.count, p.d.bm)) as f64,
        p.m.scales.bytes(0, tiles.min(p.d.count) * p.d.k),
    ];
    if (p.m.flags & R2_HAS_SIGNS_IN) != 0 {
        reads.push((elem(R2_SIGNS_IN_BF16) * p.d.k) as f64);
    }
    Some(Load {
        reads,
        written: (if p.m.mx8 || p.m.a8 { 1 } else { 2 } * p.d.rows * p.d.k) as f64,
        threads: (p.d.k / BLOCK) * tiles * p.threads,
        group: p.threads,
        trips: 1.0,
        flight: 512.0,
        group_bytes: pf_prep_smem(p.m.mx8) as f64,
        ..Load::default()
    })
}

macro_rules! pf_names {
    ($id:ident, $p:literal) => {
        const $id: [&str; 6] = [
            concat!($p, "_k2_mul1"),
            concat!($p, "_k3_mul1"),
            concat!($p, "_k4_mul1"),
            concat!($p, "_k3_pmcgx"),
            concat!($p, "_k4_pmcgx"),
            concat!($p, "_gen"),
        ];
    };
}
pf_names!(UP8_NAMES, "r2_pf_up");
pf_names!(UP16_NAMES, "r2_pf16_up");
pf_names!(DN1_NAMES, "r2_pf_dn1");
pf_names!(DN2_NAMES, "r2_pf_dn2");
pf_names!(DN16_NAMES, "r2_pf16_dn1");

fn pf_variant(
    book: u32,
    k2: u32,
    names: [&'static str; 6],
    s: [usize; 3],
    gen_extra: usize,
    k3_reg: bool,
) -> (&'static str, usize) {
    let (i, si, extra) = match (book, k2) {
        (1, 4) => (0, 0, 0),
        (1, 6) => (1, if k3_reg { 0 } else { 1 }, 0),
        (1, 8) => (2, 2, 0),
        (2, 6) => (3, 1, 0),
        (2, 8) => (4, 2, 0),
        _ => (5, 2, gen_extra),
    };
    (names[i], s[si] + extra)
}

fn pf_up_entry(k: &Relu2PfUp) -> (&'static str, usize) {
    let bm128 = k.d.bm == 128;
    if !k.m.mx8 {
        let extra = usize::from(k.ubook == 0 || k.uk2 == 0) * PF_UP_GEN_EXTRA;
        if k.d.bm == 32 {
            let sm = pf_f16_smem(k.ubook, k.uk2, 0, false, 32).max((32 * 132 + 4 * 512) * 4);
            return ("r2_pf32_up_k2_f16", sm);
        }
        let name = match (k.m.a8, bm128) {
            (true, true) => "r2_pf16_up_k2_a8",
            (true, false) => "r2_pf_up_k2_a8",
            _ => "r2_pf_up_k2_f16",
        };
        return (name, pf_f16_smem(k.ubook, k.uk2, extra, k.m.a8, k.d.bm));
    }
    if is_k2_form(k.uk2, k.ubook) {
        let name = ["r2_pf_up_k2_mx8", "r2_pf16_up_k2_mx8"][usize::from(bm128)];
        return (name, pf_mx8_k2_smem(k.uk2, bm128, true, false));
    }
    let (names, smems) = [(UP8_NAMES, PF_UP_SMEM), (UP16_NAMES, PF16_UP_SMEM)][usize::from(bm128)];
    pf_variant(k.ubook, k.uk2, names, smems, PF_UP_GEN_EXTRA, bm128)
}

fn pf_up_source(k: &Relu2PfUp) -> Source {
    let opts = [
        k.m.min_blocks.map(|v| ("R2_PF_UP_BLK", v as usize)),
        k.k2_min_blocks.map(|v| ("R2_PF_UP8_K2_BLK", v as usize)),
        (k.clamp_bits != 0).then_some(("R2_CLAMP_BITS", k.clamp_bits as usize)),
        k.pre_cs.then_some(("R2_PF_PRE_CS", 1)),
        a8_def(k.m.a8),
        k.m.scales.def(),
        (k.d.bm == 32).then_some(("R2_PF_BM32", 1)),
    ];
    let k2 = (!k.m.mx8 || is_k2_form(k.uk2, k.ubook)).then_some((k.ubook, k.uk2));
    let kind = [2, 5][usize::from((k.m.mx8 || k.m.a8) && k.d.bm == 128)];
    let entry = k.m.scales.entry(pf_up_entry(k).0);
    pf_source(entry, kind, !k.m.mx8, k2, opts.into_iter().flatten())
}

/// Fused prefill up projection, ReLU^2, and down input rotation.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_trellis_r2_pf_up",
    unproven,
    pdl,
    order = Order::PerConfig,
    needs = pf_needs(self.m.mx8, pf_up_entry(self).1),
    accepts = pf_up_accepts,
    emits = f32_only,
    sizes = [self.d.rows, self.d.n, self.d.k, self.d.bm],
    work = self.d.rows * self.d.n * self.d.k,
    source = pf_up_source(self),
    launches = pf_up_launches,
    load = pf_up_load,
    load_key = load_key((self.d, self.m, self.clamp_bits, self.pre_cs, self.up_form.name(), self.k2_min_blocks)),
)]
struct Relu2PfUp {
    d: PfDims,
    m: PfMode,
    up_form: &'static dyn Stored,
    sv_first: usize,
    down_su_first: usize,
    uk2: u32,
    ubook: u32,
    clamp_bits: u32,
    pre_cs: bool,
    k2_min_blocks: Option<u32>,
}

fn pf_up_accepts(k: &Relu2PfUp, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == "f32",
        3 | 4 => k.m.scales.accepts(input - 3, form),
        1 => form.name() == "u32",
        2 => form.name() == k.up_form.name(),
        _ => false,
    }
}

fn pf_up_launches(k: &Relu2PfUp, step: &Step) -> Vec<Launch> {
    let tiles = max_tiles(k.d.rows, k.d.count, k.d.bm);
    let shape = Shape::grid((k.d.n / BLOCK, tiles), THREADS);
    let mut launch = Launch::plain(step, &[k.d.rows, k.d.k, k.d.n, k.d.count, k.d.first], shape);
    launch.args[3] = Arg::at(step.reads[3], k.sv_first * k.d.n);
    launch.args[4] = Arg::at(step.reads[4], k.down_su_first * k.d.n);
    let tail = [
        Arg::value(&k.uk2),
        Arg::value(&k.ubook),
        Arg::value(&k.m.flags),
    ];
    launch.args.extend(tail);
    vec![launch]
}

fn pf_tile_load(reads: Vec<f64>, written: f64, cfg: [usize; 5], fast8: bool) -> Option<Load> {
    let [blocks, k, smem, m, mult] = cfg;
    let mut load = Load {
        reads,
        written,
        threads: blocks * THREADS,
        group: THREADS,
        trips: (k / BLOCK) as f64,
        flight: 1024.0,
        group_bytes: smem as f64,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    let flops = (mult * m * BLOCK * BLOCK / THREADS) as f64;
    if fast8 {
        load.trip.fp8_flops = flops;
    } else {
        load.trip.bf16_flops = flops;
    }
    Some(load)
}

fn pf_up_load(k: &Relu2PfUp, _: usize) -> Option<Load> {
    let (rows, fast8) = (est_rows(k.d), k.m.mx8 || k.m.a8);
    let (tiles, elem) = (
        max_tiles(rows, k.d.count, k.d.bm),
        if fast8 { 1 } else { 2 },
    );
    let reads = vec![
        (elem * rows * k.d.k) as f64,
        (4 * meta_len(k.d.rows, k.d.count, k.d.bm)) as f64,
        k.up_form.bytes(tiles * k.d.n * k.d.k) as f64,
        k.m.scales.bytes(0, tiles * k.d.n),
        k.m.scales.bytes(1, tiles * k.d.n),
    ];
    let active = rows.div_ceil(tiles).next_multiple_of(8).min(k.d.bm);
    let cfg = [(k.d.n / BLOCK) * tiles, k.d.k, pf_up_entry(k).1, active, 2];
    pf_tile_load(reads, (elem * rows * k.d.n) as f64, cfg, fast8)
}

fn pf_dn_entry(k: &Relu2PfDown) -> (&'static str, usize) {
    let full = k.d.bm == 128 && (k.m.flags & R2_DN_SPLIT_HALF) == 0;
    if !k.m.mx8 {
        if k.d.bm == 32 {
            let name = ["r2_pf32_dn1_k2_f16", "r2_pf32_dn2_k2_f16"][usize::from(k.dual_ob)];
            return (name, pf_f16_smem(k.dbook, k.dk2, 0, false, 32));
        }
        let a8_full = k.m.a8 && full && !k.dual_ob;
        let extra = usize::from(k.dbook == 0 || k.dk2 == 0) * PF_UP_GEN_EXTRA;
        let name = match (a8_full, k.dual_ob, k.m.a8) {
            (true, _, _) => "r2_pf16_dn1_k2_a8",
            (_, false, false) => "r2_pf_dn1_k2_f16",
            (_, false, true) => "r2_pf_dn1_k2_a8",
            (_, true, false) => "r2_pf_dn2_k2_f16",
            (_, true, true) => "r2_pf_dn2_k2_a8",
        };
        let eff_bm = if a8_full { 128 } else { 64 };
        return (name, pf_f16_smem(k.dbook, k.dk2, extra, k.m.a8, eff_bm));
    }
    if is_k2_form(k.dk2, k.dbook) {
        let name = match (full, k.dual_ob) {
            (true, false) => "r2_pf16_dn1_k2_mx8",
            (_, true) => "r2_pf_dn2_k2_mx8",
            _ => "r2_pf_dn1_k2_mx8",
        };
        return (name, pf_mx8_k2_smem(k.dk2, full, false, k.dual_ob));
    }
    let (names, smems) = match (full, k.dual_ob) {
        (true, false) => (DN16_NAMES, PF16_DN_SMEM),
        (_, true) => (DN2_NAMES, PF_DN_SMEM),
        _ => (DN1_NAMES, PF_DN_SMEM),
    };
    pf_variant(k.dbook, k.dk2, names, smems, 0, full && !k.dual_ob)
}

fn pf_dn_source(k: &Relu2PfDown) -> Source {
    let full = (k.m.mx8 || k.m.a8) && k.d.bm == 128 && (k.m.flags & R2_DN_SPLIT_HALF) == 0;
    let kind = if full && !k.dual_ob {
        6
    } else {
        3 + usize::from(k.dual_ob)
    };
    let opts = [
        k.m.min_blocks.map(|v| ("R2_PF_DN_BLK", v as usize)),
        (k.down_swizzle > 0).then_some(("R2_PF_DN_SWIZZLE", k.down_swizzle as usize)),
        a8_def(k.m.a8),
        k.m.scales.def(),
        (k.d.bm == 32).then_some(("R2_PF_BM32", 1)),
        (k.mix_k > 0).then_some(("R2_PF_MIX", 1)),
    ];
    let k2 = (!k.m.mx8 || is_k2_form(k.dk2, k.dbook)).then_some((k.dbook, k.dk2));
    let base = pf_dn_entry(k).0;
    let name = if k.mix_k > 0 {
        tessera_lower::prefixed("m_", base)
    } else {
        base
    };
    let entry = k.m.scales.entry(name);
    pf_source(entry, kind, !k.m.mx8, k2, opts.into_iter().flatten())
}

/// Fused prefill down projection with direct output store.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_trellis_r2_pf_down",
    unproven,
    pdl,
    order = if self.mix_k > 0 { Order::Any } else { Order::PerConfig },
    needs = pf_needs(self.m.mx8, pf_dn_entry(self).1),
    accepts = pf_dn_accepts,
    emits = x_accepts(self.mix_k == 0 && (self.m.flags & R2_OUT_BF16) != 0, form),
    sizes = [self.d.rows, self.d.n, self.d.k, self.d.bm],
    work = self.d.rows * self.d.n * self.d.k,
    source = pf_dn_source(self),
    launches = pf_dn_launches,
    load = pf_dn_load,
    load_key = load_key((self.d, self.m, self.dual_ob, self.down_swizzle, self.down_form.name(), self.mix_k)),
)]
struct Relu2PfDown {
    d: PfDims,
    m: PfMode,
    down_form: &'static dyn Stored,
    sv_first: usize,
    dual_ob: bool,
    down_swizzle: u32,
    dk2: u32,
    dbook: u32,
    mix_k: u16,
}

fn pf_dn_accepts(k: &Relu2PfDown, input: usize, form: &dyn Stored) -> bool {
    let (f, has_sg) = (form.name(), (k.m.flags & R2_HAS_SIGNS_OUT) != 0);
    match input {
        0 => f == "f32",
        3 => k.m.scales.accepts(0, form),
        1 => f == "u32",
        2 => f == k.down_form.name(),
        4 if has_sg => x_accepts((k.m.flags & R2_SIGNS_OUT_BF16) != 0, form),
        i if k.mix_k > 0 && i == 4 + usize::from(has_sg) => {
            x_accepts((k.m.flags & R2_MIX_W_BF16) != 0, form)
        }
        _ => false,
    }
}

fn pf_dn_launches(k: &Relu2PfDown, step: &Step) -> Vec<Launch> {
    let has_sg = (k.m.flags & R2_HAS_SIGNS_OUT) != 0;
    let (sg, wt_i) = (usize::from(has_sg) * 4, 4 + usize::from(has_sg));
    let n_ob = k.d.n / BLOCK;
    let across = if k.dual_ob { n_ob.div_ceil(2) } else { n_ob };
    let split = usize::from((k.m.flags & R2_DN_SPLIT_HALF) != 0);
    let down = max_tiles(k.d.rows, k.d.count, k.d.bm) * (1 + split);
    let mk = |flags: u32| {
        let sv = Arg::at(step.reads[3], k.sv_first * k.d.n);
        let r = [
            step.read(0),
            step.read(1),
            step.read(2),
            sv,
            step.read(sg),
            step.out(),
        ];
        let mut a = count_args(r.into(), &[k.d.rows, k.d.n, k.d.k, k.d.count, k.d.first]);
        a.extend([Arg::value(&k.dk2), Arg::value(&k.dbook), Arg::value(&flags)]);
        if k.mix_k > 0 {
            a.extend([step.read(wt_i), Arg::count(k.mix_k as usize)]);
        }
        a
    };
    if k.mix_k > 0 {
        let m = k.d.rows / k.mix_k as usize;
        let (z, f) = (mk(k.m.flags | R2_ZERO_PHASE), mk(k.m.flags));
        return down_two_phase(m, k.d.n, down, k.dual_ob, z, f);
    }
    vec![Launch {
        args: mk(k.m.flags),
        shape: Shape::grid((across, down), THREADS),
    }]
}

fn pf_dn_load(k: &Relu2PfDown, _: usize) -> Option<Load> {
    let (rows, fast8) = (est_rows(k.d), k.m.mx8 || k.m.a8);
    let split = (k.m.flags & R2_DN_SPLIT_HALF) != 0;
    let tiles = max_tiles(rows, k.d.count, k.d.bm);
    let (grid_y, n_ob) = (tiles * (1 + usize::from(split)), k.d.n / BLOCK);
    let across = if k.dual_ob { n_ob.div_ceil(2) } else { n_ob };
    let elem = |flag: u32| if (k.m.flags & flag) != 0 { 2 } else { 4 };
    let out_rows = match (k.mix_k > 0, (k.m.flags & R2_SKIP_ZERO) != 0) {
        (true, _) => k.d.rows / k.mix_k as usize,
        (_, true) => rows,
        _ => k.d.rows,
    };
    let mut reads = vec![
        (if fast8 { 1 } else { 2 } * rows * k.d.k) as f64,
        (4 * meta_len(k.d.rows, k.d.count, k.d.bm)) as f64,
        k.down_form.bytes(tiles * k.d.n * k.d.k) as f64,
        k.m.scales.bytes(0, tiles * k.d.n),
    ];
    if (k.m.flags & R2_HAS_SIGNS_OUT) != 0 {
        reads.push((elem(R2_SIGNS_OUT_BF16) * k.d.n) as f64);
    }
    if k.mix_k > 0 {
        reads.push((elem(R2_MIX_W_BF16) * rows) as f64);
    }
    let cap = if split { 64 } else { k.d.bm };
    let active = rows.div_ceil(grid_y).next_multiple_of(8).min(cap);
    let out_bpe = if k.mix_k > 0 { 4 } else { elem(R2_OUT_BF16) };
    let mult = if k.dual_ob { 4 } else { 2 };
    let cfg = [across * grid_y, k.d.k, pf_dn_entry(k).1, active, mult];
    pf_tile_load(reads, (out_bpe * out_rows * k.d.n) as f64, cfg, fast8)
}

fn sole_reader(tree: &Tree, target: T) -> Option<T> {
    if tree.outputs.iter().any(|&(o, _)| o == target) {
        return None;
    }
    let mut it = ((target.0 as usize + 1)..tree.len())
        .map(|i| T(i as u32))
        .filter(|&t| tree.node(t).args.contains(&target));
    let first = it.next()?;
    it.next().is_none().then_some(first)
}

/// Sharded `rms_gather_mix` consumer when `at` feeds only it.
fn sharded_rgm_consumer(tree: &Tree, at: T, m: &Relu2Chain) -> Option<T> {
    let (ids, first, count) = (m.down_reads[2], m.down.first, m.down.count);
    let rms_t = (m.x_rows >= m.up.repeat).then(|| sole_reader(tree, at))??;
    let rms = tree.node(rms_t);
    let rms_ok = !tree.root(rms_t)
        && matches!(rms.term, Term::Stage(Stage::Rms { .. }))
        && rms.args.first() == Some(&at);
    let mul_t = rms_ok.then(|| sole_reader(tree, rms_t))??;
    let mul = tree.node(mul_t);
    let &[a, b] = mul.args.as_slice() else {
        return None;
    };
    let gather_t = if a == rms_t { b } else { a };
    let gather = tree.node(gather_t);
    let &[table, g_ids] = gather.args.as_slice() else {
        return None;
    };
    let ok = !tree.root(mul_t)
        && mul.term == Term::Stage(Stage::Mul)
        && !tree.root(gather_t)
        && gather.term == Term::Op(Op::Select(Select::Gather))
        && g_ids == ids
        && tree.node(table).shape.first() == Some(&count)
        && tree.share(table).and_then(|s| s.first_axis0()) == Some(first)
        && whole_experts(tree, table, count) > count;
    let mix_t = ok.then(|| sole_reader(tree, mul_t))??;
    let mix = tree.node(mix_t);
    (matches!(mix.term, Term::Op(Op::Mix(_))) && mix.args.first() == Some(&mul_t)).then_some(mix_t)
}

pub(crate) fn whole_experts(tree: &Tree, table: T, count: usize) -> usize {
    tree.share(table).map_or(count, |s| {
        if s.axis == 0 {
            s.whole
        } else {
            s.outer_axis.map_or(count, |[_, _, w]| w)
        }
    })
}

/// Fuses prefill rotated trellis 2-projection ReLU^2 MoE stages.
fn propose_relu2_prefill(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let mix = match_mix(tree, at);
    let m = match_relu2_chain(tree, mix.as_ref().map_or(at, |mx| mx.down_at), true)?;
    if let Some(mx) = &mix
        && (m.row_in || (m.down.n, m.down.rows) != (mx.out_dim, mx.rows * mx.k_top))
    {
        return None;
    }
    let out_rows = mix.as_ref().map_or(m.x_rows, |mx| mx.rows);
    let target = crate::plan_target(tree, out_rows);
    if m.total_rows <= m.up.repeat || crate::trellis_relu2::decode_allows(tree, &m, target) {
        return None;
    }
    let tune = PrefillRelu2Tune::at(&tree.knobs, target);
    if mix.is_some() && tune.fuse_mix() == 0 {
        return None;
    }
    let whole = whole_experts(tree, m.down_reads[1], m.down.count);
    let a8_ok = |k2, book, k| {
        tessera_cuda_trellis_a8::mode([1, 1], &tree.chip, [k2, book], [true, true], k) != 0
    };
    let (act, sm) = (
        rows::act(m.row_in, tree.act_dtypes.moe),
        sm_arch(&tree.chip),
    );
    let a8 =
        act == ActDtype::Int8 && a8_ok(m.uk2, m.ubook, m.up.k) && a8_ok(m.dk2, m.dbook, m.down.k);
    let mx8 = !a8
        && act != ActDtype::Fp16
        && sm.is_some_and(|v| v >= 120)
        && relu2_mx8_ok(m.uk2, m.ubook, tune.mx8_f16() != 0)
        && relu2_mx8_ok(m.dk2, m.dbook, tune.mx8_f16() != 0);
    let rpe = tune.bm128_rows_per_expert();
    let rpe128 = if a8 { tune.a8_bm128_rpe(|| rpe) } else { rpe };
    let bm = match (mx8 || a8, tune.bm()) {
        (false, Some(32)) if ![m.ubook, m.uk2, m.dbook, m.dk2].contains(&0) => 32,
        (true, Some(v)) if v >= 128 => 128,
        (true, None) if m.total_rows >= whole.saturating_mul(rpe128) => 128,
        _ => 64,
    };
    let (nr, dr) = (Read::Node, Read::Draft);
    let prep_flags = flag(m.x_bf16, R2_X_BF16)
        | m.signs_in.map_or(0, |(_, s)| {
            R2_HAS_SIGNS_IN | flag(s, R2_SIGNS_IN_BF16) | flag(m.up.x_bf16, R2_X_ROUND_BF16)
        });
    let mut prep_reads = vec![nr(m.x_in), dr(0), nr(m.up_reads[3])];
    prep_reads.extend(m.signs_in.map(|(v, _)| nr(v)));
    let up_flags = m.act_flags | flag(m.row_in, rows::ROW_IN);
    let dual_ob = tune
        .dual_ob()
        .map_or(bm <= 64 && (!mx8 || tune.mx8_dual_ob() != 0), |v| v != 0);
    let rgm_mix = (mix.is_none() && tune.skip_zero().is_none_or(|v| v != 0))
        .then(|| sharded_rgm_consumer(tree, at, &m))
        .flatten()
        .filter(|_| !m.row_in);
    let split_half = bm == 128 && (dual_ob || tune.dn_split_half().is_some_and(|v| v != 0));
    let mut down_flags = flag(m.down.y_bf16, R2_OUT_BF16) | flag(split_half, R2_DN_SPLIT_HALF);
    let mut down_reads = vec![dr(2), dr(0), nr(m.down_reads[1]), nr(m.down_reads[4])];
    if m.down.post == 1 {
        down_flags |= R2_HAS_SIGNS_OUT | flag(m.down.o_bf16, R2_SIGNS_OUT_BF16);
        down_reads.push(nr(m.down_reads[5]));
    }
    let (mix_k, out_len, cast_bf16) = match &mix {
        Some(mx) => {
            down_flags |= R2_SKIP_ZERO | flag(mx.w_bf16, R2_MIX_W_BF16);
            down_reads.push(nr(mx.w_t));
            (mx.k_top as u16, mx.rows * m.down.n, mx.out_bf16)
        }
        None => (0, m.total_rows * m.down.n, false),
    };
    let (pre_cs, opt) = (tune.pre_cs() != 0, |v: Option<usize>| v.map(|x| x as u32));
    let up_dims = PfDims {
        rows: m.total_rows,
        k: m.up.k,
        n: m.up.n,
        count: m.down.count,
        whole,
        first: m.down.first,
        bm,
    };
    let dn_dims = PfDims {
        k: m.down.k,
        n: m.down.n,
        ..up_dims
    };
    let tile_cap = [2, 3][usize::from(bm == 32 && sm.is_some_and(|v| v >= 80))];
    let tile_blocks = |v| opt(v).map(|b| b.min(tile_cap));
    let mode = |flags, scales, min_blocks| PfMode {
        mx8,
        a8,
        flags,
        scales,
        min_blocks,
    };
    let ps = Scales::of(tree, &[m.up_reads[3]])?;
    let us = Scales::of(tree, &[m.up_reads[4], m.down_reads[3]])?;
    let ds = Scales::of(tree, &[m.down_reads[4]])?;
    let prep = Relu2PfPrep {
        threads: tune.prep_warps() * 32,
        d: up_dims,
        m: mode(prep_flags, ps, opt(tune.prep_min_blocks())),
        repeat: m.up.repeat,
        su_first: m.up.su_first,
        pre_cs,
    };
    let k2_blk = (mx8 && bm == 64 && m.ubook == 1 && m.uk2 == 4)
        .then(|| opt(tune.up8_k2_min_blocks()))
        .flatten();
    let up = Relu2PfUp {
        d: up_dims,
        m: mode(up_flags, us, tile_blocks(tune.up_min_blocks())),
        up_form: m.up.form,
        sv_first: m.up.sv_first,
        down_su_first: m.down.su_first,
        uk2: m.uk2,
        ubook: m.ubook,
        clamp_bits: m.clamp_bits,
        pre_cs,
        k2_min_blocks: k2_blk,
    };
    let dn_m = mode(down_flags, ds, tile_blocks(tune.dn_min_blocks()));
    let down = Relu2PfDown {
        d: dn_dims,
        m: dn_m,
        down_form: m.down.form,
        sv_first: m.down.sv_first,
        dual_ob,
        down_swizzle: tune.down_swizzle() as u32,
        dk2: m.dk2,
        dbook: m.dbook,
        mix_k,
    };
    let (u, d) = (&m.up_reads, &m.down_reads);
    let up_r = [dr(1), dr(0), nr(u[1]), nr(u[4]), nr(d[3])];
    let gd = [m.total_rows, m.down.count, m.down.first, bm];
    let (gb, gw) = (tune.group_min_blocks(), tune.group_warps());
    let grp = group_draft(gd, nr(d[2]), gb, gw, &tree.chip);
    let mut dn_draft = rows::draft(m.row_in, tune, down, down_reads, out_len);
    if let Some(mix_t) = rgm_mix {
        let skip_m = PfMode {
            flags: down_flags | R2_SKIP_ZERO,
            ..dn_m
        };
        dn_draft = dn_draft.when_chosen(mix_t, "rms_gather_mix", Relu2PfDown { m: skip_m, ..down });
    }
    let (pl_u, pl_d) = (pf_pre_len(up_dims, mx8, a8)?, pf_pre_len(dn_dims, mx8, a8)?);
    let mut drafts = vec![
        grp,
        Draft::new(prep, prep_reads, pl_u),
        Draft::new(up, up_r, pl_d),
        dn_draft,
    ];
    if cast_bf16 {
        drafts.push(Draft::new(
            cast_kernel(tree, out_len, out_rows),
            [dr(3)],
            out_len,
        ));
    }
    Some(drafts)
}

cuda_rule!("picked_trellis_relu2_prefill", propose_relu2_prefill);
