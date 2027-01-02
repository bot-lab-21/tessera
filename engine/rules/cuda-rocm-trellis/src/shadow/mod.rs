//! Opt-in Blackwell boot-time NVFP4 shadow prefill rule for dense trellis.

use crate::{Backend, cuda_rule, dense_pick_cuda_pre, needs, plan_target, sm_arch};
use std::fmt;
use tessera_graph::{Op, Order};
use tessera_linear::io::x_accepts;
use tessera_linear::{Dense, Epi, match_trellis_site};
use tessera_lower::form::{ActDtype, Load as Stored, PrefillShadow};
use tessera_lower::{
    Arg, Compute, Draft, Fp4ShadowArg, GUESS, Kernel, Launch, Load, Needs, Read, ShadowFormat,
    Shape, SignSide, Source, Step, T, Term, Tree, load_key,
};

const LM_MIN_ROWS: usize = 257;
const LM_MIN_N: usize = 512;
const LM_MIN_TILES: usize = 16;
const LM_SMEM_STD: usize = 90_752;
const LM_SMEM_TAIL: usize = 47_232;
const LM_THREADS: usize = 384;
const LM_TAIL_THREADS: usize = 256;
const SM121_INT8_MIN_ROWS: usize = 1536;

tessera_lower::knob_table! {
    kernel "trellis_nvfp4_shadow" as ShadowDenseTune;
    enabled = 1, knob 0..=1;
    min_rows = 256, knob 65..=65536;
    a4 = 2, knob 0..=2;
}

/// Compact `Debug` wrapper for `nvfp4.cu` source text.
#[derive(Clone, Copy)]
struct Nv4Text(&'static str);

impl fmt::Debug for Nv4Text {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("nvfp4.cu")
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum MmKind {
    Bf16,
    A4Small,
    A4LargeM,
    A4Tail,
}

fn nvfp4_text() -> Option<Nv4Text> {
    let m = tessera_lower::module::MODULES
        .iter()
        .find(|m| m.krate == "cuda-matmul" && m.file == "nvfp4.cu")?;
    Some(Nv4Text(tessera_device::module_text(m)))
}

fn nv4_source(text: Nv4Text, entry: &'static str, mode: usize, a4: usize) -> Source {
    tessera_device::cuda_source_with(
        text.0,
        entry,
        [("NV4_MULTI", 0), ("NV4_A4", a4), ("NV4_MODE", mode)],
    )
}

fn pack_dyn_smem(k: usize, x_bf16: bool, a4: bool) -> usize {
    if !a4 {
        return 0;
    }
    if x_bf16 {
        if (4097..=8192).contains(&k) {
            k.div_ceil(8) * 16
        } else {
            0
        }
    } else if (2049..=8192).contains(&k) {
        k.div_ceil(4) * 16
    } else {
        0
    }
}

fn pick_mm_kind(m: usize, n: usize, units: usize, a4: bool) -> (MmKind, usize) {
    if !a4 {
        return (MmKind::Bf16, 0);
    }
    let large_tiles = m.div_ceil(256).saturating_mul(n.div_ceil(128));
    if m < LM_MIN_ROWS || n < LM_MIN_N || large_tiles < LM_MIN_TILES {
        return (MmKind::A4Small, 0);
    }
    let sms = units.max(1);
    let tail_tiles = m.div_ceil(128).saturating_mul(n.div_ceil(64));
    let large_work = 4usize.saturating_mul(large_tiles.div_ceil(sms));
    let tail_work = 2usize.saturating_mul(tail_tiles.div_ceil(sms.saturating_mul(2)));
    let use_tail = large_tiles < sms.saturating_mul(2)
        && tail_work.saturating_mul(4) <= large_work.saturating_mul(3);
    if use_tail {
        (MmKind::A4Tail, tail_tiles.min(sms.saturating_mul(2)))
    } else {
        (MmKind::A4LargeM, large_tiles.min(sms))
    }
}

fn scale_ok(form: &dyn Stored) -> bool {
    matches!(form.name(), "f32" | "f16" | "b128_f16")
}

/// Finds `Op::Matmul` for `weight` under `at`, skipping `skip`.
fn find_weight_matmul(tree: &Tree, at: T, weight: T, skip: Option<T>, depth: usize) -> Option<T> {
    if Some(at) == skip || depth == 0 {
        return None;
    }
    let node = tree.node(at);
    if node.term == Term::Op(Op::Matmul) {
        return (node.args.get(1) == Some(&weight)).then_some(at);
    }
    if tree.leaf(at) || matches!(node.term, Term::Op(Op::Select(_))) {
        return None;
    }
    for &arg in &node.args {
        if let Some(mm) = find_weight_matmul(tree, arg, weight, skip, depth - 1) {
            return Some(mm);
        }
    }
    None
}

fn shadow_words(m: usize, k: usize, a4: bool) -> Option<usize> {
    let w = if a4 {
        let ns = k.div_ceil(128);
        let m_blk = m.div_ceil(256).checked_mul(2)?;
        m_blk
            .checked_mul(ns)?
            .checked_mul(2304)?
            .checked_add(m_blk.checked_mul(128)?)?
    } else {
        let nc = k / 64;
        let m_blk = m.div_ceil(128);
        m_blk.checked_mul(nc)?.checked_mul(4096)?
    };
    w.checked_mul(4)?;
    Some(w)
}

fn pack_grid_x(m: usize, k: usize, a4: bool) -> Option<usize> {
    if a4 {
        m.div_ceil(256).checked_mul(256)
    } else {
        let nc = k / 64;
        let m_pad = m.div_ceil(128).checked_mul(128)?;
        Some(m_pad.checked_mul(nc)?.checked_mul(8)?.div_ceil(256))
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "trellis_nvfp4_shadow_pack",
    sizes = [self.m, self.k],
    work = self.m * self.k,
    guess = GUESS * 0.08,
    order = Order::PerConfig,
    needs = Needs {
        dynamic_shared: pack_dyn_smem(self.k, self.x_bf16, self.a4),
        ..needs(Backend::Cuda, if self.a4 { 32 } else { 0 }, 256)
    },
    accepts = x_accepts(self.x_bf16, form),
    emits = x_accepts(false, form),
    source = nv4_source(self.text, if self.a4 { "tessera_nvfp4_pack_dyn" } else { "tessera_nvfp4_pack_bf16" }, if self.a4 { 4 } else { 5 }, if self.a4 { 2 } else { 0 }),
    launches = pack_launches,
    load = Some(pack_load(self)),
    load_key = load_key((self.m, self.k, self.words, self.x_bf16, self.a4)),
    shared,
)]
struct Nv4ShadowPack {
    m: usize,
    k: usize,
    words: usize,
    x_bf16: bool,
    a4: bool,
    text: Nv4Text,
}

fn pack_launches(k: &Nv4ShadowPack, step: &Step) -> Vec<Launch> {
    let gx = pack_grid_x(k.m, k.k, k.a4).unwrap_or(1);
    vec![Launch::plain(
        step,
        &[k.m, k.k, usize::from(k.x_bf16)],
        Shape::grid((gx, 1), 256),
    )]
}

fn pack_load(k: &Nv4ShadowPack) -> Load {
    let ex = if k.x_bf16 { 2 } else { 4 };
    let ctas = pack_grid_x(k.m, k.k, k.a4).unwrap_or(1);
    let smem = if k.a4 {
        32 + pack_dyn_smem(k.k, k.x_bf16, true)
    } else {
        0
    };
    Load {
        group: 256,
        threads: ctas * 256,
        group_bytes: smem as f64,
        trips: 1.0,
        reads: vec![(k.m * k.k * ex) as f64],
        written: (k.words * 4) as f64,
        flight: 512.0,
        ..Load::default()
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "trellis_nvfp4_shadow_mm",
    sizes = [self.m, self.n, self.k],
    work = self.m as f64 * self.n as f64 * self.k as f64,
    guess = GUESS * 0.12,
    order = Order::PerConfig,
    needs = mm_needs(self),
    accepts = mm_accepts,
    emits = x_accepts(self.y_bf16, form),
    source = mm_source(self),
    launches = mm_launches,
    load = Some(mm_load(self)),
    load_key = load_key((self.m, self.n, self.k, self.x_bf16, self.y_bf16, self.kind, self.ctas, self.turned, self.form.name())),
)]
struct Nv4ShadowMm {
    m: usize,
    n: usize,
    k: usize,
    x_bf16: bool,
    y_bf16: bool,
    kind: MmKind,
    ctas: usize,
    turned: bool,
    form: &'static dyn Stored,
    text: Nv4Text,
}

fn mm_accepts(k: &Nv4ShadowMm, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == "f32",
        1 => form.name() == k.form.name(),
        2 | 3 if k.turned => scale_ok(form),
        _ => false,
    }
}

fn mm_source(k: &Nv4ShadowMm) -> Source {
    match k.kind {
        MmKind::Bf16 => nv4_source(k.text, "tessera_nvfp4_mma", 5, 0),
        MmKind::A4Small => nv4_source(k.text, "tessera_nvfp4_a4", 3, 2),
        MmKind::A4LargeM => tessera_device::cuda_source_with(
            k.text.0,
            "tessera_nvfp4_large_m",
            [("NV4_MODE", 7), ("NV4LM_MULTI", 0), ("NV4LM_STREAM_W", 0)],
        ),
        MmKind::A4Tail => tessera_device::cuda_source_with(
            k.text.0,
            "tessera_nvfp4_tail_128x64",
            [
                ("NV4_MODE", 7),
                ("NV4LM_MULTI", 0),
                ("NV4LM_STREAM_W", 0),
                ("NV4LM_TAIL", 1),
            ],
        ),
    }
}

fn mm_needs(k: &Nv4ShadowMm) -> Needs {
    match k.kind {
        MmKind::Bf16 => Needs {
            bf16_tile: true,
            ..needs(Backend::Cuda, 45_072, 256)
        },
        MmKind::A4Small => Needs {
            bf16_tile: true,
            mxfp8_tile: true,
            dynamic_shared: 84_096,
            ..needs(Backend::Cuda, 0, 256)
        },
        MmKind::A4LargeM => Needs {
            bf16_tile: true,
            mxfp8_tile: true,
            dynamic_shared: LM_SMEM_STD,
            ..needs(Backend::Cuda, 0, LM_THREADS)
        },
        MmKind::A4Tail => Needs {
            bf16_tile: true,
            mxfp8_tile: true,
            dynamic_shared: LM_SMEM_TAIL,
            ..needs(Backend::Cuda, 0, LM_TAIL_THREADS)
        },
    }
}

fn mm_launches(k: &Nv4ShadowMm, step: &Step) -> Vec<Launch> {
    let shadow = Arg::Fp4Shadow(Box::new(Fp4ShadowArg {
        format: ShadowFormat::Nvfp4,
        weight: step.reads[1],
        su: k.turned.then(|| step.reads[2]),
        sv: k.turned.then(|| step.reads[3]),
        signs: None,
        su_first: 0,
        sv_first: 0,
        sign_side: SignSide::None,
    }));
    let flags = u32::from(k.x_bf16) | (u32::from(k.y_bf16) << 1);
    let mut args = vec![
        step.read(0),
        shadow,
        step.out(),
        Arg::count(k.m),
        Arg::count(k.n),
        Arg::count(k.k),
        Arg::count(flags as usize),
    ];
    if k.kind != MmKind::Bf16 {
        args.push(Arg::value(&0.0f32));
    }
    let grid = match k.kind {
        MmKind::Bf16 => Shape::grid((k.n.div_ceil(128), k.m.div_ceil(128)), 256),
        MmKind::A4Small => Shape::grid((k.n.div_ceil(128), k.m.div_ceil(256)), 256),
        MmKind::A4LargeM => Shape::grid((k.ctas, 1), LM_THREADS),
        MmKind::A4Tail => Shape::grid((k.ctas, 1), LM_TAIL_THREADS),
    };
    vec![Launch { args, shape: grid }]
}

fn mm_load(k: &Nv4ShadowMm) -> Load {
    let (group, ctas, trips, smem, a4) = match k.kind {
        MmKind::Bf16 => (
            256,
            k.n.div_ceil(128) * k.m.div_ceil(128),
            k.k.div_ceil(64),
            45_072.0,
            false,
        ),
        MmKind::A4Small => (
            256,
            k.n.div_ceil(128) * k.m.div_ceil(256),
            k.k.div_ceil(128),
            84_096.0,
            true,
        ),
        MmKind::A4LargeM => {
            let tiles = k.m.div_ceil(256) * k.n.div_ceil(128);
            (
                LM_THREADS,
                k.ctas,
                tiles.div_ceil(k.ctas.max(1)) * k.k.div_ceil(128),
                LM_SMEM_STD as f64,
                true,
            )
        }
        MmKind::A4Tail => {
            let tiles = k.m.div_ceil(128) * k.n.div_ceil(64);
            (
                LM_TAIL_THREADS,
                k.ctas,
                tiles.div_ceil(k.ctas.max(1)) * k.k.div_ceil(128),
                LM_SMEM_TAIL as f64,
                true,
            )
        }
    };
    let w_bytes = 4 + k.n * (k.k / 16) * 9;
    let x_bytes = if a4 {
        k.m * (k.k / 16) * 9
    } else {
        k.m * k.k * 2
    };
    let y_bpe = if k.y_bf16 { 2 } else { 4 };
    Load {
        group,
        threads: ctas * group,
        group_bytes: smem,
        trips: trips as f64,
        reads: vec![w_bytes as f64, x_bytes as f64],
        written: (y_bpe * k.m * k.n) as f64,
        flight: 1024.0,
        ..Load::default()
    }
}

/// Checks whether `d` can run on NVFP4 shadows.
fn eligible_dense(
    tree: &Tree,
    at: T,
    d: &Dense,
    skip: Option<T>,
) -> Option<(Nv4Text, bool, usize)> {
    if tree.prefill_shadow != PrefillShadow::All
        || !sm_arch(&tree.chip).is_some_and(|v| v >= 120)
        || d.pre_rotated
        || !d.k.is_multiple_of(128)
        || !d.n.is_multiple_of(128)
        || d.m > u32::MAX as usize
        || d.n > u32::MAX as usize
        || d.k > u32::MAX as usize
    {
        return None;
    }
    let mm = find_weight_matmul(tree, at, d.w, skip, 12)?;
    if tree.compute_at(mm) != Compute::Bf16 {
        return None;
    }
    let tgt = plan_target(tree, d.m);
    let tune = ShadowDenseTune::at(&tree.knobs, tgt);
    let a4 = tune.a4() != 0;
    // Defer sm_121 INT8 dense shadows below 1536 rows.
    let no_min = tree
        .knobs
        .lookup_at("trellis_nvfp4_shadow", "min_rows", &tgt)
        .is_none();
    let min_rows = if sm_arch(&tree.chip) == Some(121)
        && tree.act_dtypes.dense == ActDtype::Int8
        && a4
        && no_min
    {
        tune.min_rows().max(SM121_INT8_MIN_ROWS)
    } else {
        tune.min_rows()
    };
    if tune.enabled() == 0 || d.m < min_rows {
        return None;
    }
    let gy = d.m.div_ceil(if a4 { 256 } else { 128 });
    let pack_gx = pack_grid_x(d.m, d.k, a4)?;
    if gy > 65_535 || pack_gx > i32::MAX as usize || d.n.div_ceil(128) > i32::MAX as usize {
        return None;
    }
    let words = shadow_words(d.m, d.k, a4)?;
    Some((nvfp4_text()?, a4, words))
}

fn shadow_barred(tree: &Tree) -> bool {
    tree.bars("trellis_nvfp4_shadow")
        || tree.bars("trellis_nvfp4_shadow_pack")
        || tree.bars("trellis_nvfp4_shadow_mm")
}

/// Yields dense trellis rules when `trellis_nvfp4_shadow` covers `d`.
pub(crate) fn yields(tree: &Tree, at: T, d: &Dense, epi: Epi, rule: &str) -> bool {
    if tree.favors(rule) || shadow_barred(tree) {
        return false;
    }
    eligible_dense(tree, at, d, epi.other).is_some()
}

/// Yields plain dense trellis rules when `trellis_nvfp4_shadow` covers `d`.
pub fn nvfp4_shadow_yields(tree: &Tree, at: T, d: &Dense, rule: &str) -> bool {
    yields(tree, at, d, Epi::default(), rule)
}

/// Lowers dense trellis prefill onto boot-time `nvfp4` shadows.
fn eval_shadow(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if shadow_barred(tree) {
        return None;
    }
    let (d, epi) = match_trellis_site(tree, at, dense_pick_cuda_pre)?;
    if epi.mode != 0 {
        return None;
    }
    let (text, a4, words) = eligible_dense(tree, at, &d, None)?;
    let (kind, ctas) = pick_mm_kind(d.m, d.n, tree.units, a4);
    let pack = Nv4ShadowPack {
        m: d.m,
        k: d.k,
        words,
        x_bf16: d.x_bf16,
        a4,
        text,
    };
    let mut reads = vec![Read::Draft(0), Read::Node(d.w)];
    if let Some([su, sv]) = d.turn {
        reads.extend([Read::Node(su), Read::Node(sv)]);
    }
    let mm_k = Nv4ShadowMm {
        m: d.m,
        n: d.n,
        k: d.k,
        x_bf16: d.x_bf16,
        y_bf16: d.y_bf16,
        kind,
        ctas,
        turned: d.turned(),
        form: d.form,
        text,
    };
    Some(vec![
        Draft::new(pack, [Read::Node(d.x)], words),
        Draft::new(mm_k, reads, d.m * d.n),
    ])
}

cuda_rule!("trellis_nvfp4_shadow", eval_shadow);

#[cfg(test)]
mod shadow_test;
