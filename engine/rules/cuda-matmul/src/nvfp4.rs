//! Dense NVFP4 weights with a shared FP32 scale.

use tessera_cuda_linear::check_grid;
use tessera_device::{Backend, MatmulSite, flag, match_matmul, needs};
use tessera_graph::{Act, Order, Stage};
use tessera_linear::Projections;
use tessera_linear::io::{weight_x_accepts, x_accepts};
use tessera_lower::form::Load as Stored;
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Compute, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Read, Shape, T, Term, Tree,
    load_key,
};

tessera_lower::rule::register! {
    [tessera_lower::module::HEADERS]: ByName<tessera_lower::module::Header>,
    "cuda-matmul/linear_util.cuh" => tessera_lower::module::Header {
        krate: tessera_lower::module::home(file!()),
        file: "linear_util.cuh",
        raw: tessera_cuda_linear::LINEAR_UTIL[0].1,
    }
}

pub(crate) const NVFP4_COMMON_CUH: &str = include_str!("nvfp4_common.cuh");

tessera_lower::kernel_header!("cuda-matmul", "nvfp4_common.cuh");
tessera_lower::kernel_header!("cuda-matmul", "nvfp4_core.cuh");
tessera_lower::kernel_header!("cuda-matmul", "nvfp4_mma.cuh");
tessera_lower::kernel_header!("cuda-matmul", "nvfp4_pack.cuh");
tessera_lower::kernel_header!("cuda-matmul", "nvfp4_a4.cuh");

const SK_MAX_SPLITS: usize = 8;
const SK_MAX_BYTES: usize = 8 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum FastMode {
    Legacy,
    A4M16,
    A4M32,
    A4M64,
    A4Pf,
    MmaM16,
    MmaM32,
    MmaM64,
    MmaPf,
    MmaPfTiled,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum PackMode {
    Legacy,
    Planar,
    Tiled,
    DynTiled,
    Bf16Tiled,
}

tessera_lower::knob_table! {
    kernel "nvfp4_route" as Route;
    mma_rows = 5, knob 1..=4294967295;
    mma_rows = 2, chip "sm_121";
    sk_target = 0, knob 0..=1024;
    sk_min_k = 2048, knob 512..=65536;
}

mod base {
    use super::*;

    tessera_lower::kernel_base! {
        kernel "nvfp4";
        abstract {}
        concrete {
            multi: NV4_MULTI = 0, knob 0..=1;
            a4: NV4_A4 = 0, knob 0..=2;
            warps: NV4_WARPS = 4, knob 1..=16;
            rows: NV4_ROWS = 1, knob 1..=4;
            tiles: NV4_TILES = 1, knob 1..=8;
            kwarps: NV4_KWARPS = 1, knob 1..=8;
            ntiles: NV4_NTILES = 1, knob 1..=4;
            evict: NV4_EVICT = 0, knob 0..=2;
        }
    }

    const fn required(_: &Port) -> &'static [&'static str] {
        &[
            "multi", "a4", "warps", "rows", "tiles", "kwarps", "ntiles", "evict",
        ]
    }

    pub(super) fn eff_kwarps(tune: Tune) -> usize {
        let (w, kw) = (tune.warps(), tune.kwarps());
        if w.is_multiple_of(kw) { kw } else { 1 }
    }

    pub(super) fn cols_cta(tune: Tune) -> usize {
        tune.warps() / eff_kwarps(tune)
    }

    pub(super) fn pick_sk(
        m: usize,
        n: usize,
        k: usize,
        cols: usize,
        kw: usize,
        target: usize,
        min_k: usize,
    ) -> usize {
        if target == 0 || k < min_k || !k.is_multiple_of(64) {
            return 1;
        }
        let base_ctas = n.div_ceil(cols);
        if base_ctas >= target {
            return 1;
        }
        let max_k = (k / 64) / (8 * kw).max(1);
        let max_mem = SK_MAX_BYTES / m.saturating_mul(n).saturating_mul(4).max(1);
        let cap = max_k.min(max_mem).min(SK_MAX_SPLITS);
        if cap < 2 {
            return 1;
        }
        target.div_ceil(base_ctas).clamp(1, cap)
    }

    pub fn check(tree: &Tree, at: T, port: &'static Port) -> Option<Result<Vec<Draft>, String>> {
        let site = match_matmul(tree, at, "nvfp4", 16)?;
        let (m, k) = (site.m, site.k);
        let target = Target {
            rows: m as u64,
            chip: &tree.chip,
        };
        let exact = tree.compute_at(at) == Compute::Exact;
        let mut tune = port.tune(&tree.knobs, &target);
        if exact {
            // Preserve base single-K-warp reduction order on Compute::Exact.
            (tune.0).0[5] = Some(1);
        }
        let route = Route::at(&tree.knobs, target);
        let blackwell = crate::nvfp4_large_m::is_blackwell(target.chip);
        let calibrated = tune.a4() != 0
            && tree.compute_at(at) == Compute::Bf16
            && k.is_multiple_of(64)
            && blackwell;
        let static_scale = calibrated
            .then(|| tree.input_scale(site.w_t))
            .flatten()
            .filter(|v| v.is_finite() && *v > 0.0);
        let dyn_a4 = static_scale.is_none()
            && blackwell
            && tune.a4() == 2
            && tree.compute_at(at) == Compute::Bf16
            && k.is_multiple_of(64)
            && m >= 65;
        let scale = if dyn_a4 { Some(0.0f32) } else { static_scale };
        let mma =
            scale.is_some() || (m >= route.mma_rows() && tree.compute_at(at) == Compute::Bf16);
        let mode = if blackwell && k.is_multiple_of(64) {
            if scale.is_some() {
                if m <= 16 {
                    FastMode::A4M16
                } else if m <= 32 {
                    FastMode::A4M32
                } else if m <= 64 {
                    FastMode::A4M64
                } else {
                    FastMode::A4Pf
                }
            } else if mma {
                if m <= 16 {
                    FastMode::MmaM16
                } else if m <= 32 {
                    FastMode::MmaM32
                } else if m <= 64 {
                    FastMode::MmaM64
                } else if m < 256 {
                    FastMode::MmaPf
                } else {
                    FastMode::MmaPfTiled
                }
            } else {
                FastMode::Legacy
            }
        } else {
            FastMode::Legacy
        };
        let align = match mode {
            FastMode::Legacy => {
                if mma {
                    8 * tune.ntiles()
                } else {
                    8
                }
            }
            FastMode::A4M16 | FastMode::A4M32 => 16,
            FastMode::A4M64 | FastMode::MmaM16 | FastMode::MmaM32 => 32,
            FastMode::MmaM64 => 64,
            FastMode::A4Pf | FastMode::MmaPf | FastMode::MmaPfTiled => 128,
        };
        let group = Projections::from_site(&site, tree, at, (tune.multi() != 0).then_some(align));
        let n = group.checked_width(m, k)?;
        let flags = flag(site.x_bf16, 1) | flag(site.y_bf16, 2);
        let widths = group.widths();
        if !exact && !mma && widths[1] == 0 {
            let sk = pick_sk(
                m,
                n,
                k,
                cols_cta(tune),
                eff_kwarps(tune),
                route.sk_target(),
                route.sk_min_k(),
            );
            if sk > 1
                && let Some(drafts) = try_sk(m, n, k, sk, flags, &site, tune)
            {
                return Some(Ok(drafts));
            }
        }
        let packed = scale.is_some() || mode == FastMode::MmaPfTiled;
        let kernel = Nv4 {
            widths,
            weight_bytes: group.weight_bytes(site.form, k),
            m,
            n,
            k,
            form: site.form,
            scale,
            packed,
            mma,
            flags,
            mode,
            tune,
        };
        check_grid(kernel.grid())?;
        if packed {
            let (pack_mode, words, pack_scale) = if mode == FastMode::MmaPfTiled {
                let words = m.div_ceil(128).checked_mul(k / 64)?.checked_mul(4096)?;
                words.checked_mul(4)?;
                (PackMode::Bf16Tiled, words, None)
            } else if dyn_a4 {
                crate::nvfp4_large_m::tiled_pack_layout(m, k, true, None)?
            } else {
                let s = scale?;
                match mode {
                    FastMode::A4M16 | FastMode::A4M32 | FastMode::A4M64 => {
                        (PackMode::Planar, m * k / 64 * 9, Some(s))
                    }
                    FastMode::A4Pf => {
                        crate::nvfp4_large_m::tiled_pack_layout(m, k, false, Some(s))?
                    }
                    _ => (PackMode::Legacy, m * k / 64 * 9, Some(s)),
                }
            };
            let layout = (pack_mode, words, pack_scale);
            let pack_d = pack_draft(site.x_t, site.x_bf16, (m, k), layout, tune)?;
            let make_mm = |src: Read| {
                scale
                    .filter(|_| mode == FastMode::A4Pf)
                    .and_then(|s| {
                        crate::nvfp4_large_m::try_draft(
                            target.chip,
                            tree.units,
                            &group,
                            src,
                            m,
                            n,
                            k,
                            flags,
                            tune.multi() != 0,
                            s,
                            site.form,
                        )
                    })
                    .unwrap_or_else(|| group.draft(kernel, src, m))
            };
            let mut drafts = vec![pack_d.choice(0), make_mm(Read::Draft(0)).choice(0)];
            if let Some(fused) = crate::nvfp4_fuse::try_fused_pack(
                tree, at, site.x_t, m, k, pack_mode, words, pack_scale,
            ) {
                drafts.push(fused.choice(1));
                drafts.push(make_mm(Read::Draft(0)).choice(1));
            }
            if pack_mode == PackMode::Tiled
                && widths[1] == 0
                && mode == FastMode::A4Pf
                && let Some(out_scale) = pack_scale
                && let Some(extra) = try_glu_pack_choices(
                    tree,
                    at,
                    site.x_t,
                    m,
                    k,
                    words,
                    out_scale,
                    target.chip,
                    tune,
                    &make_mm,
                )
            {
                drafts.extend(extra);
            }
            return Some(Ok(drafts));
        }
        Some(Ok(vec![group.draft(kernel, Read::Node(site.x_t), m)]))
    }
}

pub(crate) use base::Tune as Nv4Tune;

pub(crate) fn nv4_tune(tree: &Tree, m: usize) -> Nv4Tune {
    PORT.tune(
        &tree.knobs,
        &Target {
            rows: m as u64,
            chip: &tree.chip,
        },
    )
}

pub(crate) fn pack_draft(
    x_t: T,
    bf: bool,
    (m, k): (usize, usize),
    (mode, words, scale): (PackMode, usize, Option<f32>),
    tune: Nv4Tune,
) -> Option<Draft> {
    let groups = m * k / 16;
    u32::try_from(groups).ok()?;
    let pack = Pack {
        groups,
        m,
        k,
        words,
        scale,
        bf,
        mode,
        tune,
    };
    check_grid(pack.grid())?;
    Some(Draft::new(pack, [x_t], words))
}

#[allow(clippy::too_many_arguments)]
fn try_glu_pack_choices(
    tree: &Tree,
    at: T,
    mul_t: T,
    m: usize,
    k_mid: usize,
    out_words: usize,
    out_scale: f32,
    chip: &str,
    tune: base::Tune,
    make_mm: &impl Fn(Read) -> Draft,
) -> Option<Vec<Draft>> {
    let is_out = |t: T| tree.outputs.iter().any(|(o, _)| *o == t);
    if is_out(mul_t) || !tree.readers_of(mul_t).iter().all(|&u| u == at) {
        return None;
    }
    let mul_node = tree.node(mul_t);
    if mul_node.term != Term::Stage(Stage::Mul) || mul_node.args.len() != 2 {
        return None;
    }
    let [a, b] = [mul_node.args[0], mul_node.args[1]];
    for (act_t, val_t) in [(a, b), (b, a)] {
        if is_out(act_t) || !tree.readers_of(act_t).iter().all(|&u| u == mul_t) {
            continue;
        }
        let an = tree.node(act_t);
        let sigmoid = match an.term {
            Term::Stage(Stage::Act(Act::Silu)) => false,
            Term::Stage(Stage::Act(Act::Sigmoid)) => true,
            _ => continue,
        };
        let [gate_t] = an.args.as_slice() else {
            continue;
        };
        let gate_t = *gate_t;
        if gate_t == val_t
            || is_out(gate_t)
            || is_out(val_t)
            || !tree.readers_of(gate_t).iter().all(|&u| u == act_t)
            || !tree.readers_of(val_t).iter().all(|&u| u == mul_t)
        {
            continue;
        }
        let Some(g_site) = match_matmul(tree, gate_t, "nvfp4", 16) else {
            continue;
        };
        let Some(u_site) = match_matmul(tree, val_t, "nvfp4", 16) else {
            continue;
        };
        let h_t = g_site.x_t;
        if u_site.x_t != h_t
            || g_site.m != m
            || u_site.m != m
            || g_site.n != k_mid
            || u_site.n != k_mid
            || g_site.k != u_site.k
            || !g_site.k.is_multiple_of(64)
            || g_site.x_bf16 != u_site.x_bf16
            || tree.compute_at(gate_t) != Compute::Bf16
            || tree.compute_at(val_t) != Compute::Bf16
        {
            continue;
        }
        let k_in = g_site.k;
        let s_g = tree
            .input_scale(g_site.w_t)
            .filter(|v| v.is_finite() && *v > 0.0);
        let s_u = tree
            .input_scale(u_site.w_t)
            .filter(|v| v.is_finite() && *v > 0.0);
        let m_blk = m.div_ceil(256).checked_mul(2)?;
        let ns_h = k_in.div_ceil(128);
        let (h_mode, h_words, h_scale, in_scale) = if let Some(s) = s_g
            && s_u == Some(s)
        {
            let w = m_blk.checked_mul(ns_h)?.checked_mul(2304)?;
            w.checked_mul(4)?;
            (PackMode::Tiled, w, Some(s), s)
        } else if s_g.is_none()
            && s_u.is_none()
            && crate::nvfp4_large_m::is_blackwell(chip)
            && tune.a4() == 2
            && m >= 65
        {
            let w = m_blk
                .checked_mul(ns_h)?
                .checked_mul(2304)?
                .checked_add(m_blk.checked_mul(128)?)?;
            w.checked_mul(4)?;
            (PackMode::DynTiled, w, None, 0.0f32)
        } else {
            continue;
        };
        let groups_h = m.checked_mul(k_in)? / 16;
        u32::try_from(groups_h).ok()?;
        let h_pack = Pack {
            groups: groups_h,
            m,
            k: k_in,
            words: h_words,
            scale: h_scale,
            bf: g_site.x_bf16,
            mode: h_mode,
            tune,
        };
        check_grid(h_pack.grid())?;
        let make_glu = || {
            crate::nvfp4_large_m::try_glu_pack_draft(
                chip,
                tree.units,
                Read::Draft(0),
                g_site.w_t,
                u_site.w_t,
                m,
                k_mid,
                k_in,
                out_words,
                sigmoid,
                in_scale,
                out_scale,
                g_site.form,
            )
        };
        let glu2 = make_glu()?;
        let mut out = vec![
            Draft::new(h_pack, [h_t], h_words).choice(2),
            glu2.choice(2),
            make_mm(Read::Draft(1)).choice(2),
        ];
        if !is_out(h_t)
            && tree
                .readers_of(h_t)
                .iter()
                .all(|&u| u == gate_t || u == val_t)
            && let Some(fused_h) =
                crate::nvfp4_fuse::try_fused_pack(tree, at, h_t, m, k_in, h_mode, h_words, h_scale)
            && let Some(glu3) = make_glu()
        {
            out.push(fused_h.choice(3));
            out.push(glu3.choice(3));
            out.push(make_mm(Read::Draft(1)).choice(3));
        }
        return Some(out);
    }
    None
}

fn try_sk(
    m: usize,
    n: usize,
    k: usize,
    sk: usize,
    flags: u32,
    site: &MatmulSite,
    tune: base::Tune,
) -> Option<Vec<Draft>> {
    let mn = m.checked_mul(n)?;
    let part = mn.checked_mul(sk)?;
    u32::try_from(mn).ok()?;
    part.checked_mul(4)?;
    let stage = Sk {
        m,
        n,
        k,
        sk,
        flags,
        weight_bytes: site.form.bytes(n * k),
        form: site.form,
        tune,
    };
    let red = SkRed {
        mn,
        sk,
        flags,
        form: site.form,
        tune,
    };
    check_grid(stage.grid())?;
    check_grid(red.grid())?;
    Some(vec![
        Draft::new(stage, [site.x_t, site.w_t], part),
        Draft::new(red, [Read::Draft(0), Read::Node(site.w_t)], mn),
    ])
}

tessera_lower::kernel_module! {
    file = "nvfp4.cu",
    base = base,
    rule = "cuda_nvfp4_mm",
    over = [
        rows = 2, rows 2..=2;
        rows = 4, rows 3..=4294967295;
        tiles = 2, rows 17..=32;
        tiles = 4, rows 33..=64;
        tiles = 8, rows 65..=4294967295;
        evict = 1, rows 1..=1, chip "sm_121";
        kwarps = 4, rows 1..=1, chip "sm_121";
        warps = 8, rows 17..=4294967295, chip "sm_121";
        ntiles = 2, rows 5..=4294967295, chip "sm_121";
        tiles = 4, rows 65..=4294967295, chip "sm_121";
    ],
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_nvfp4_mm",
    sizes = [self.m, self.n, self.k],
    work = self.m as f64 * self.n as f64 * self.k as f64,
    guess = GUESS * 0.15,
    order = Order::PerConfig,
    needs = Needs { bf16_tile: self.mma, mxfp8_tile: self.scale.is_some(), dynamic_shared: self.dyn_smem(), ..needs(Backend::Cuda, self.smem(), self.threads()) },
    accepts = weight_x_accepts(input.min(1), !self.packed && self.flags & 1 != 0, self.form, form),
    emits = x_accepts(self.flags & 2 != 0, form),
    emits_at = x_accepts(self.flags & 2 != 0, form),
    source = PORT.source((self.tune, self.mode_def()), self.entry()),
    launches = launches(Projections::launch(step, [self.m, self.k], self.widths, self.flags, self.tune.multi() != 0, self.grid()), self.scale),
    shape = self.grid(),
    load = Some(self.traffic()),
    load_key = load_key((self.m, self.widths, self.k, self.flags, self.mma, self.scale.is_some(), self.packed, self.mode, self.tune)),
)]
struct Nv4 {
    widths: [usize; 4],
    weight_bytes: usize,
    m: usize,
    n: usize,
    k: usize,
    flags: u32,
    mma: bool,
    packed: bool,
    scale: Option<f32>,
    form: &'static dyn Stored,
    mode: FastMode,
    tune: base::Tune,
}

impl Nv4 {
    fn entry(&self) -> &'static str {
        if self.scale.is_some() {
            "tessera_nvfp4_a4"
        } else if self.mma {
            "tessera_nvfp4_mma"
        } else {
            "tessera_nvfp4_mm"
        }
    }

    fn mode_def(&self) -> Option<(&'static str, usize)> {
        match self.mode {
            FastMode::Legacy => None,
            FastMode::A4M16 | FastMode::MmaM16 => Some(("NV4_MODE", 1)),
            FastMode::A4M32 | FastMode::MmaM32 => Some(("NV4_MODE", 2)),
            FastMode::A4Pf | FastMode::MmaM64 => Some(("NV4_MODE", 3)),
            FastMode::A4M64 => Some(("NV4_MODE", 6)),
            FastMode::MmaPf => Some(("NV4_MODE", 4)),
            FastMode::MmaPfTiled => Some(("NV4_MODE", 5)),
        }
    }

    fn threads(&self) -> usize {
        match self.mode {
            FastMode::Legacy => self.tune.warps() * 32,
            FastMode::A4M16
            | FastMode::A4M32
            | FastMode::A4M64
            | FastMode::A4Pf
            | FastMode::MmaM16
            | FastMode::MmaM32
            | FastMode::MmaM64
            | FastMode::MmaPf
            | FastMode::MmaPfTiled => 256,
        }
    }

    fn dyn_smem(&self) -> usize {
        match self.mode {
            FastMode::A4Pf => 84_096,
            _ => 0,
        }
    }

    fn smem(&self) -> usize {
        match self.mode {
            FastMode::Legacy => {
                if self.scale.is_some() {
                    2 * 16 * self.tune.tiles() * 9 * 4
                } else if self.mma {
                    2 * 16 * self.tune.tiles() * 32 * 4
                } else if base::eff_kwarps(self.tune) > 1 {
                    self.tune.warps() * self.tune.rows() * 4
                } else {
                    0
                }
            }
            FastMode::A4M16 | FastMode::A4M32 => 28_160,
            FastMode::A4M64 => 37_888,
            FastMode::A4Pf => 0,
            FastMode::MmaM16 | FastMode::MmaM32 => 35_840,
            FastMode::MmaM64 => 36_864,
            FastMode::MmaPf | FastMode::MmaPfTiled => 45_072,
        }
    }

    fn grid_dims(&self) -> (usize, usize) {
        match self.mode {
            FastMode::Legacy => {
                let warps = self.tune.warps();
                if self.mma {
                    let rows = 16 * self.tune.tiles();
                    let cols = 8 * self.tune.ntiles();
                    (self.n.div_ceil(warps * cols), self.m.div_ceil(rows))
                } else {
                    (
                        self.n.div_ceil(base::cols_cta(self.tune)),
                        self.m.div_ceil(self.tune.rows()),
                    )
                }
            }
            FastMode::A4M16 => (self.n.div_ceil(16), self.m.div_ceil(16)),
            FastMode::A4M32 => (self.n.div_ceil(16), self.m.div_ceil(32)),
            FastMode::A4M64 => (self.n.div_ceil(32), self.m.div_ceil(64)),
            FastMode::A4Pf => (self.n.div_ceil(128), self.m.div_ceil(256)),
            FastMode::MmaM16 => (self.n.div_ceil(32), self.m.div_ceil(16)),
            FastMode::MmaM32 => (self.n.div_ceil(32), self.m.div_ceil(32)),
            FastMode::MmaM64 => (self.n.div_ceil(64), self.m.div_ceil(64)),
            FastMode::MmaPf | FastMode::MmaPfTiled => (self.n.div_ceil(128), self.m.div_ceil(128)),
        }
    }

    fn grid(&self) -> Shape {
        Shape::grid(self.grid_dims(), self.threads())
    }

    fn traffic(&self) -> Load {
        let group = self.threads();
        let x = if self.flags & 1 != 0 { 2 } else { 4 };
        let y = if self.flags & 2 != 0 { 2 } else { 4 };
        let tiles_m = self.tune.tiles();
        let ntiles = self.tune.ntiles();
        let rows = self.tune.rows();
        let kw = base::eff_kwarps(self.tune);
        let mut trip = Ops {
            fresh: 1.0,
            ..Ops::default()
        };
        let (stride, loads, bytes, ctas) = if self.scale.is_some() {
            trip.int = (12 * ntiles) as f64;
            let (gx, gy) = self.grid_dims();
            let ctas = gx * gy;
            (
                64,
                3 * ntiles + 3 * tiles_m,
                9 * ntiles + 12 * tiles_m,
                ctas,
            )
        } else if self.mma {
            trip.float = (4 * ntiles) as f64;
            trip.int = (12 * ntiles) as f64;
            trip.e4m3 = ntiles as f64;
            let (gx, gy) = self.grid_dims();
            let ctas = gx * gy;
            if self.k.is_multiple_of(64) {
                (
                    64,
                    3 * ntiles + 4 * tiles_m,
                    9 * ntiles + 16 * tiles_m,
                    ctas,
                )
            } else {
                (
                    16,
                    3 * ntiles + 4 * tiles_m,
                    3 * ntiles + 8 * x * tiles_m,
                    ctas,
                )
            }
        } else {
            trip.float = (16 + 16 * rows) as f64;
            trip.int = 8.0;
            trip.e4m3 = 1.0;
            let ctas = self.n.div_ceil(base::cols_cta(self.tune)) * self.m.div_ceil(rows);
            let x_loads = if self.flags & 1 != 0 {
                2 * rows
            } else {
                4 * rows
            };
            (512 * kw, 3 + x_loads, 9 + 16 * x * rows, ctas)
        };
        trip.loads = loads as f64;
        trip.width = bytes as f64 / trip.loads;
        if self.mma {
            let k_mul = if self.k.is_multiple_of(64) { 4 } else { 1 };
            trip.bf16_flops = (128 * tiles_m * ntiles * k_mul) as f64;
        }
        let bytes_per_group = if self.scale.is_some() { 9 } else { 16 * x };
        let bytes_x = self.m * self.k / 16 * bytes_per_group;
        Load {
            group,
            threads: ctas * group,
            trips: if !self.mma && kw > 1 {
                self.k as f64 / stride as f64
            } else {
                self.k.div_ceil(stride) as f64
            },
            trip,
            reads: vec![self.weight_bytes as f64, bytes_x as f64],
            written: (y * self.m * self.n) as f64,
            flight: bytes as f64,
            ..Load::default()
        }
    }
}

fn launches(mut launch: Launch, scale: Option<f32>) -> Vec<Launch> {
    if let Some(s) = scale {
        launch.args.push(Arg::value(&s));
    }
    vec![launch]
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_nvfp4_sk",
    sizes = [self.m, self.n, self.k],
    work = self.m as f64 * self.n as f64 * self.k as f64,
    guess = GUESS * 0.14,
    order = Order::PerConfig,
    needs = needs(Backend::Cuda, self.smem(), self.tune.warps() * 32),
    accepts = weight_x_accepts(input, self.flags & 1 != 0, self.form, form),
    emits = x_accepts(false, form),
    source = PORT.source(self.tune, "tessera_nvfp4_sk"),
    launches = vec![Launch::plain(step, &[self.m, self.n, self.k, self.flags as usize, self.sk], self.grid())],
    shape = self.grid(),
    load = Some(self.traffic()),
    load_key = load_key((self.m, self.n, self.k, self.sk, self.flags, self.tune)),
)]
struct Sk {
    m: usize,
    n: usize,
    k: usize,
    sk: usize,
    flags: u32,
    weight_bytes: usize,
    form: &'static dyn Stored,
    tune: base::Tune,
}

impl Sk {
    fn smem(&self) -> usize {
        if base::eff_kwarps(self.tune) > 1 {
            self.tune.warps() * self.tune.rows() * 4
        } else {
            0
        }
    }

    fn grid(&self) -> Shape {
        let grid = (
            self.n.div_ceil(base::cols_cta(self.tune)),
            self.m.div_ceil(self.tune.rows()) * self.sk,
        );
        Shape::grid(grid, self.tune.warps() * 32)
    }

    fn traffic(&self) -> Load {
        let group = self.tune.warps() * 32;
        let x = if self.flags & 1 != 0 { 2 } else { 4 };
        let rows = self.tune.rows();
        let kw = base::eff_kwarps(self.tune);
        let ctas = self.n.div_ceil(base::cols_cta(self.tune)) * self.m.div_ceil(rows) * self.sk;
        let x_loads = if self.flags & 1 != 0 {
            2 * rows
        } else {
            4 * rows
        };
        let loads = 3 + x_loads;
        let bytes = 9 + 16 * x * rows;
        let trip = Ops {
            fresh: 1.0,
            float: (16 + 16 * rows) as f64,
            int: 8.0,
            e4m3: 1.0,
            loads: loads as f64,
            width: bytes as f64 / loads as f64,
            ..Ops::default()
        };
        Load {
            group,
            threads: ctas * group,
            trips: self.k.div_ceil(512 * kw * self.sk) as f64,
            trip,
            reads: vec![self.weight_bytes as f64, (self.m * self.k * x) as f64],
            written: (4 * self.m * self.n * self.sk) as f64,
            flight: bytes as f64,
            ..Load::default()
        }
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_nvfp4_sk_red",
    sizes = [self.mn, self.sk],
    work = self.mn as f64 * self.sk as f64,
    guess = GUESS * 0.05,
    order = Order::PerConfig,
    needs = needs(Backend::Cuda, 0, self.tune.warps() * 32),
    accepts = weight_x_accepts(input, false, self.form, form),
    emits = x_accepts(self.flags & 2 != 0, form),
    source = PORT.source(self.tune, "tessera_nvfp4_red"),
    launches = vec![Launch::plain(step, &[self.mn, self.sk, self.flags as usize], self.grid())],
    shape = self.grid(),
)]
struct SkRed {
    mn: usize,
    sk: usize,
    flags: u32,
    form: &'static dyn Stored,
    tune: base::Tune,
}

impl SkRed {
    fn grid(&self) -> Shape {
        let threads = self.tune.warps() * 32;
        Shape::grid((self.mn.div_ceil(threads), 1), threads)
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_nvfp4_pack",
    sizes = [self.groups],
    work = self.groups as f64 * 16.0,
    guess = GUESS * 0.1,
    order = Order::PerConfig,
    needs = Needs { dynamic_shared: crate::nvfp4_large_m::pack_dyn_smem(self.mode, self.k, self.bf), ..needs(Backend::Cuda, self.smem(), self.threads()) },
    accepts = x_accepts(self.bf, form),
    emits = x_accepts(false, form),
    source = PORT.source((self.tune, self.mode_def()), self.entry()),
    launches = self.make_launches(step),
    shape = self.grid(),
    load = Some(self.traffic()),
    load_key = load_key((self.m, self.k, self.words, self.bf, self.mode, self.tune)),
)]
struct Pack {
    groups: usize,
    m: usize,
    k: usize,
    words: usize,
    scale: Option<f32>,
    bf: bool,
    mode: PackMode,
    tune: base::Tune,
}

impl Pack {
    fn entry(&self) -> &'static str {
        match self.mode {
            PackMode::Tiled => "tessera_nvfp4_pack_tiled",
            PackMode::DynTiled => "tessera_nvfp4_pack_dyn",
            PackMode::Bf16Tiled => "tessera_nvfp4_pack_bf16",
            PackMode::Legacy | PackMode::Planar => "tessera_nvfp4_pack",
        }
    }

    fn mode_def(&self) -> Option<(&'static str, usize)> {
        match self.mode {
            PackMode::Legacy => None,
            PackMode::Planar => Some(("NV4_MODE", 1)),
            PackMode::Tiled => Some(("NV4_MODE", 3)),
            PackMode::DynTiled => Some(("NV4_MODE", 4)),
            PackMode::Bf16Tiled => Some(("NV4_MODE", 5)),
        }
    }

    fn smem(&self) -> usize {
        if self.mode == PackMode::DynTiled {
            32
        } else {
            0
        }
    }

    fn threads(&self) -> usize {
        match self.mode {
            PackMode::Legacy => self.tune.warps() * 32,
            PackMode::Planar | PackMode::Tiled | PackMode::DynTiled | PackMode::Bf16Tiled => 256,
        }
    }

    fn grid(&self) -> Shape {
        let threads = self.threads();
        match self.mode {
            PackMode::Tiled => {
                let ns = self.k.div_ceil(128);
                let m_pad = self.m.div_ceil(256) * 256;
                let warps = m_pad * ns;
                Shape::grid((warps.div_ceil(8), 1), threads)
            }
            PackMode::DynTiled => {
                let m_pad = self.m.div_ceil(256) * 256;
                Shape::grid((m_pad, 1), threads)
            }
            PackMode::Bf16Tiled => {
                let nc = self.k / 64;
                let m_pad = self.m.div_ceil(128) * 128;
                Shape::grid(((m_pad * nc * 8).div_ceil(threads), 1), threads)
            }
            PackMode::Legacy | PackMode::Planar => {
                Shape::grid((self.groups.div_ceil(threads), 1), threads)
            }
        }
    }

    fn make_launches(&self, step: &tessera_lower::Step) -> Vec<Launch> {
        let launch = match self.mode {
            PackMode::Tiled | PackMode::DynTiled | PackMode::Bf16Tiled => {
                Launch::plain(step, &[self.m, self.k, usize::from(self.bf)], self.grid())
            }
            PackMode::Legacy | PackMode::Planar => {
                Launch::plain(step, &[self.groups, usize::from(self.bf)], self.grid())
            }
        };
        launches(launch, self.scale)
    }

    fn traffic(&self) -> Load {
        let ex = if self.bf { 2 } else { 4 };
        let ctas = match self.grid() {
            Shape::Grid { across, down, .. } => across * down,
            _ => 1,
        };
        let trip = Ops {
            float: 8.0,
            loads: 1.0,
            stores: 1.0,
            fresh: 1.0,
            width: 8.0,
            ..Ops::default()
        };
        Load {
            group: self.threads(),
            threads: ctas * self.threads(),
            group_bytes: (self.smem()
                + crate::nvfp4_large_m::pack_dyn_smem(self.mode, self.k, self.bf))
                as f64,
            trips: 1.0,
            trip,
            reads: vec![(self.m * self.k * ex) as f64],
            written: (self.words * 4) as f64,
            flight: (4 * ex) as f64,
        }
    }
}
