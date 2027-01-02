//! Fused 4-stream mHC post-mix + RMSNorm + 24-col BF16 projection CUDA rule.

use crate::mhc::{MhcPort, MhcPortTune, PostMixMatch, match_post_mix, peel_scaled_slice};
use crate::{bf16_mask, flag_bf16, flag_bytes, form_bf16, plan_target, with_cuda_define};
use tessera_composites::hyper::{scale_bias, strip_broadcast_views};
use tessera_device::{Backend, needs};
use tessera_graph::{Act, Op, Order, Stage, View};
use tessera_lower::form::{Load as Stored, writable};
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Shape, Source, Step, T, Term, Tree,
    load_key,
};

const THREADS: usize = 128;
const THREADS_BK128: usize = 256;
const SMEM: usize = (32 * 16 + 32 * 4 + 4 * 32 * 32 + 4 * 24 * 32) * 4;
const PRE_SMEM: usize = SMEM + 32 * 4 * 4;
const PRE_SMEM_16: usize = (16 * 16 + 16 * 4 + 16 * 4 + 4 * 16 * 32 + 4 * 24 * 32) * 4;
const PRE_SMEM_16_BK128: usize =
    (16 * 16 + 16 * 4 + 16 * 4 + 16 + 16 + 8 * 16 * 32 + 8 * 24 * 32 + 1) * 4;
const POST_SMEM_16_BK128: usize = (16 * 16 + 16 * 4 + 16 + 8 * 16 * 32 + 8 * 24 * 32 + 1) * 4;
const BK128_SRC: &str = include_str!("mhc_pre_bk128.cu");
const BK128_LOCAL: &[(&str, &str)] = &[("mhc_common.cuh", include_str!("mhc_common.cuh"))];

tessera_device::device_module!(
    mhc_pre_bk128_mod = Cuda("mhc_pre_bk128.cu", BK128_SRC, BK128_LOCAL)
);

tessera_lower::knob_table! {
    kernel "mhc_post_rms" as PostRmsTune;
    enable = 1, knob 0..=1;
    enable = 0, rows 1..=7, chip "sm_120";
    enable = 0, rows 1..=7, chip "sm_121";
    min_blocks, knob 1..=3, unset;
    stream = 0, knob 0..=2;
    stream = 1, rows 128..=u64::MAX, chip "sm_121";
    stream = 1, rows 256..=u64::MAX, chip "sm_120";
    split_k, knob 1..=48, unset;
}

tessera_lower::knob_table! {
    kernel "mhc_post_rms_pre" as PostRmsPreTune;
    enable = 0, knob 0..=1;
    enable = 1, chip "sm_120";
    enable = 1, chip "sm_121";
    min_rows = 129, knob 1..=4096;
    min_rows = 1, chip "sm_120";
    min_rows = 1, chip "sm_121";
    min_blocks = 1, knob 1..=3;
    stream = 1, knob 0..=2;
    stream = 0, rows 1..=1024, chip "sm_120";
    stream = 0, rows 8193..=u64::MAX, chip "sm_120";
    stream = 0, rows 1..=128, chip "sm_121";
    max_ctas = 0, knob 0..=256;
    rows16 = 0, knob 0..=2;
    rows16 = 2, chip "sm_120";
    rows16 = 2, chip "sm_121";
    split_k, knob 1..=48, unset;
    split_p2, knob 0..=1, unset;
}

/// Picks split-K factor so row tiles saturate device SMs cleanly.
pub(crate) fn auto_split_k(rtiles: usize, chunks: usize) -> usize {
    const GOAL: usize = 96;
    if rtiles >= GOAL || chunks < 4 {
        return 1;
    }
    let max_ks = (chunks / 4).clamp(1, 48);
    GOAL.div_ceil(rtiles).clamp(1, max_ks)
}

fn bk128_ks(rows: usize, chunks: usize, sm120: bool, pre: bool, max_ctas: usize) -> usize {
    if max_ctas > 0 || chunks <= 1 {
        return 1;
    }
    let want = if sm120 {
        match rows {
            0..=64 => 40,
            65..=128 => 12,
            129..=256 => 6,
            257..=512 => 3,
            513..=1024 => 2,
            1025..=2560 => 6,
            _ => 8,
        }
    } else {
        match rows {
            0..=16 => 40,
            17..=32 => 24,
            33..=48 => 16,
            49..=64 => 12,
            65..=128 => 6,
            129..=256 => {
                if pre {
                    1
                } else {
                    3
                }
            }
            257..=512 => {
                if pre {
                    1
                } else {
                    2
                }
            }
            513..=1024 => {
                if pre {
                    4
                } else {
                    2
                }
            }
            _ => {
                if pre {
                    8
                } else {
                    4
                }
            }
        }
    };
    want.clamp(1, chunks)
}

fn bk128_p2(rows: usize, ks: usize, sm120: bool) -> bool {
    ks > 1 && rows <= if sm120 { 1024 } else { 128 }
}

#[derive(Clone, Copy, Debug)]
struct PreCfg {
    row_off: usize,
    stride: usize,
    hc_eps: f32,
    norm_eps: f32,
    max_ctas: usize,
    rows16: bool,
    /// Bitmask: 0=pre_scaled, 1=pre_gain.
    bf16: u8,
}

fn post_rms_threads(bk128: bool) -> usize {
    if bk128 { THREADS_BK128 } else { THREADS }
}

fn post_rms_smem(pre: Option<PreCfg>, bk128: bool) -> usize {
    match (pre, bk128) {
        (Some(_), true) => PRE_SMEM_16_BK128,
        (None, true) => POST_SMEM_16_BK128,
        (Some(p), false) if p.rows16 => PRE_SMEM_16,
        (Some(_), false) => PRE_SMEM,
        (None, false) => SMEM,
    }
}

fn post_rms_grid_x(rows: usize, pre: Option<PreCfg>, bk128: bool) -> (usize, usize) {
    let row_tile = if bk128 || pre.is_some_and(|p| p.rows16) {
        16
    } else {
        32
    };
    let n_tiles = rows.div_ceil(row_tile).max(1);
    let max_ctas = pre.map_or(0, |p| p.max_ctas);
    let grid_x = if max_ctas > 0 {
        n_tiles.min(max_ctas)
    } else {
        n_tiles
    };
    (n_tiles, grid_x)
}

/// Fused 4-stream post-mix and RMSNorm 24-col BF16 projection kernel.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.pre.is_some() { "cuda_mhc_post_rms_pre" } else { "cuda_mhc_post_rms" },
    sizes = [self.rows, self.dim],
    work = self.rows * 4 * self.dim * if self.pre.is_some() { 27 } else { 25 },
    guess = GUESS * if self.pre.is_some() { 0.02 } else { 0.04 },
    order = Order::PerConfig,
    accepts = post_rms_accepts,
    emits = post_rms_emits,
    emits_at = post_rms_emits_at,
    needs = Needs {
        bf16_tile: true,
        ..needs(Backend::Cuda, post_rms_smem(self.pre, self.bk128), post_rms_threads(self.bk128))
    },
    source = post_rms_source(self),
    launches = post_rms_launches,
    load = post_rms_load,
    load_key = load_key((
        (
            self.rows,
            self.row_off,
            self.dim,
            self.fused,
            self.sh_iters,
            self.sh_stride,
            self.sh_off,
        ),
        (
            self.bf16,
            self.w_bf16,
            self.tune,
            self.min_blocks,
            self.stream,
            self.split_k,
            self.bk128,
            self.split_p2,
            self.pre.map(|p| (p.max_ctas, p.rows16)),
        ),
    )),
    pdl,
)]
struct MhcPostRms {
    rows: usize,
    row_off: usize,
    dim: usize,
    scale_post: f32,
    fused: bool,
    sh_iters: usize,
    sh_eps: f32,
    sh_stride: usize,
    sh_off: usize,
    rms_eps: f32,
    /// Bitmask: 0=hyper(1), 1=y(1), 2=post, 3=comb, 4=scale, 5=base, 6=out_proj.
    bf16: u8,
    w_bf16: bool,
    port: &'static MhcPort,
    tune: MhcPortTune,
    min_blocks: Option<usize>,
    stream: u8,
    split_k: usize,
    bk128: bool,
    split_p2: bool,
    pre: Option<PreCfg>,
}

fn post_rms_source(k: &MhcPostRms) -> Source {
    let mut src = if k.bk128 {
        let entry = match (k.pre.is_some(), k.split_k > 1, k.split_p2) {
            (true, true, true) => "tessera_mhc_pre_2l",
            (true, true, false) => "tessera_mhc_pre_sk",
            (true, false, _) => "tessera_mhc_prms_pre",
            (false, true, _) => "tessera_mhc_p128_sk",
            (false, false, _) => "tessera_mhc_p128",
        };
        Source::cuda(mhc_pre_bk128_mod(), entry)
    } else {
        let entry = if k.pre.is_some() {
            "tessera_mhc_prms_pre"
        } else if k.split_k > 1 {
            "tessera_mhc_prms_sk"
        } else {
            "tessera_mhc_post_rms"
        };
        let mut s = k.port.source(k.tune, entry);
        s = with_cuda_define(s, "MHC_POST_RMS", 1);
        if let Some(p) = k.pre {
            s = with_cuda_define(s, "MHC_POST_PRE", 1);
            if p.rows16 {
                s = with_cuda_define(s, "MHC_PRE_R16", 1);
            }
        }
        s
    };
    if !k.w_bf16 {
        src = with_cuda_define(src, "MHC_W_F32", 1);
    }
    if k.stream > 0 {
        src = with_cuda_define(src, "MHC_STREAM", usize::from(k.stream));
    }
    if let Some(mb) = k.min_blocks {
        src = with_cuda_define(src, "MHC_POST_RMS_MIN_BLOCKS", mb);
    }
    src
}

fn post_rms_accepts(k: &MhcPostRms, input: usize, form: &dyn Stored) -> bool {
    let want = match input {
        0 | 1 => true,
        2 => flag_bf16(k.bf16, 2),
        3 => flag_bf16(k.bf16, 3),
        4 => k.w_bf16,
        5 => flag_bf16(k.bf16, 4),
        6 => flag_bf16(k.bf16, 5),
        7 => match k.pre {
            Some(p) => flag_bf16(p.bf16, 0),
            None => return false,
        },
        8 => match k.pre {
            Some(p) => flag_bf16(p.bf16, 1),
            None => return false,
        },
        _ => return false,
    };
    form_bf16(form) == Some(want)
}

fn post_rms_emits(k: &MhcPostRms, form: &dyn Stored) -> bool {
    form_bf16(form) == Some(k.pre.is_some() || flag_bf16(k.bf16, 6))
}

fn post_rms_emits_at(k: &MhcPostRms, output: usize, form: &dyn Stored) -> bool {
    match (k.pre.is_some(), output) {
        (true, 0 | 2) | (false, 1) => form_bf16(form) == Some(true),
        (true, 1) | (false, 0) => form_bf16(form) == Some(flag_bf16(k.bf16, 6)),
        _ => false,
    }
}

fn peel_axis0_slice(tree: &Tree, t: T, rows: usize, trail: usize) -> Option<(T, usize, usize)> {
    if tree.root(t) {
        return None;
    }
    let n = tree.node(t);
    let rank = n.shape.len();
    if rank <= trail {
        return None;
    }
    let Term::Op(Op::View(View::Slice {
        axis: 0, ref start, ..
    })) = n.term
    else {
        return None;
    };
    let off = usize::try_from(tree.eval(start)?).ok()?;
    let inner = n.args[0];
    let in_sh = &tree.node(inner).shape;
    if in_sh.len() != rank || in_sh[1..] != n.shape[1..] {
        return None;
    }
    let lead_rest: usize = n.shape[1..rank - trail].iter().product();
    let whole0 = in_sh[0];
    (n.shape[0] * lead_rest == rows && whole0 > n.shape[0] && off + n.shape[0] <= whole0)
        .then_some((inner, off * lead_rest, whole0 * lead_rest))
}

/// Peels a leading-axis row slice inserted by row-owned sharding.
pub(crate) fn peel_row_slice(
    tree: &Tree,
    t: T,
    rows: usize,
    rank: usize,
) -> Option<(T, usize, usize)> {
    (rank >= 3)
        .then(|| peel_axis0_slice(tree, t, rows, 2))
        .flatten()
}

/// Builds offset read args for a row-sliced post-mix launch.
pub(crate) fn post_read_args(
    step: &Step,
    dim: usize,
    fused: bool,
    sh_iters: usize,
    sh_stride: usize,
    row_off: usize,
) -> [Arg; 4] {
    if row_off == 0 {
        return [step.read(0), step.read(1), step.read(2), step.read(3)];
    }
    let post_st = if fused { 24 } else { 4 };
    let comb_st = if sh_iters > 0 { sh_stride } else { 16 };
    [
        Arg::at(step.reads[0], row_off * 4 * dim),
        step.read(1),
        Arg::at(step.reads[2], row_off * post_st),
        Arg::at(step.reads[3], row_off * comb_st),
    ]
}

fn build_args(k: &MhcPostRms, step: &Step, ks: usize, part_off: Option<usize>) -> Vec<Arg> {
    let (c, v) = (Arg::count, Arg::value::<f32>);
    let mut args = Vec::with_capacity(28);
    args.extend(post_read_args(
        step,
        k.dim,
        k.fused,
        k.sh_iters,
        k.sh_stride,
        k.row_off,
    ));
    args.extend((4..7).map(|i| step.read(i)));
    if let Some(p) = k.pre {
        let sc = if p.row_off == 0 {
            step.read(7)
        } else {
            Arg::at(step.reads[7], p.row_off * p.stride)
        };
        args.extend([
            sc,
            step.read(8),
            step.out_at(0),
            step.out_at(1),
            step.out_at(2),
        ]);
        if k.split_k > 1 {
            let part = match part_off {
                Some(off) => Arg::at(step.also[2], off),
                None => step.out_at(3),
            };
            args.extend([part, step.out_at(4)]);
        }
    } else {
        args.extend([step.out_at(0), step.out_at(1)]);
        if k.split_k > 1 {
            args.extend([step.out_at(2), step.out_at(3)]);
        }
    }
    args.extend([c(k.rows), c(k.dim)]);
    if k.split_k > 1 {
        args.push(c(ks));
    }
    let mask = usize::from(k.bf16) | k.pre.map_or(0, |p| usize::from(p.bf16) << 7);
    args.extend([
        v(&k.scale_post),
        c(usize::from(k.fused)),
        c(k.sh_iters),
        v(&k.sh_eps),
        c(k.sh_stride),
        c(k.sh_off),
        v(&k.rms_eps),
    ]);
    if let Some(p) = k.pre {
        args.extend([v(&p.hc_eps), v(&p.norm_eps), c(p.stride)]);
    }
    args.push(c(mask));
    args
}

fn post_rms_launches(k: &MhcPostRms, step: &Step) -> Vec<Launch> {
    let (n_tiles, grid_x) = post_rms_grid_x(k.rows, k.pre, k.bk128);
    let thr = post_rms_threads(k.bk128);
    let grid = if k.bk128 && k.split_k > 1 {
        (k.split_k, n_tiles)
    } else {
        (grid_x, k.split_k)
    };
    let main = Launch {
        args: build_args(k, step, k.split_k, None),
        shape: Shape::grid(grid, thr),
    };
    if !(k.bk128 && k.split_k > 1 && k.split_p2 && k.pre.is_some()) {
        return vec![main];
    }
    let inv_off = n_tiles * k.split_k * 448;
    let p2_blks = (k.rows * (k.dim >> 3)).div_ceil(THREADS_BK128).max(1);
    let p2 = Launch {
        args: build_args(k, step, 0, Some(inv_off)),
        shape: Shape::grid((p2_blks, 1), THREADS_BK128),
    };
    vec![main, p2]
}

fn post_rms_load(k: &MhcPostRms, _: usize) -> Option<Load> {
    let (r, dim, depth, ks) = (k.rows, k.dim, k.dim * 4, k.split_k);
    let (n_tiles, grid_x) = post_rms_grid_x(r, k.pre, k.bk128);
    let threads = post_rms_threads(k.bk128);
    let loops = if k.bk128 && ks > 1 {
        1
    } else {
        n_tiles.div_ceil(grid_x)
    };
    let mut trip = Ops::default();
    (
        trip.loads,
        trip.stores,
        trip.bf16_flops,
        trip.float,
        trip.width,
    ) = (4.5, 1.0, 1536.0, 16.0, 8.0);
    let wb = if k.w_bf16 { 2 } else { 4 };
    let pre_wr = k.pre.map_or(0, |_| 2 * r * dim);
    let wr = (2 * r * depth + pre_wr) as f64 + flag_bytes(k.bf16, 6, r * 24);
    let (reads, trips, blks, flight) = if k.bk128 {
        let mut rds = vec![
            (2 * r * depth) as f64,
            (2 * r * dim) as f64,
            (wb * 24 * depth) as f64,
        ];
        if let Some(p) = k.pre {
            rds.push(flag_bytes(p.bf16, 1, dim));
        }
        let b = if ks > 1 { n_tiles * ks } else { grid_x * ks };
        (
            rds,
            ((dim / 128).div_ceil(ks).max(1) * loops) as f64,
            b,
            80.0,
        )
    } else {
        let pre_rd = k.pre.map_or(0, |p| flag_bytes(p.bf16, 1, dim) as usize);
        let rd = (2 * r * depth + 2 * r * dim + wb * 24 * depth + pre_rd) as f64;
        (
            vec![rd],
            ((depth / 64).div_ceil(ks).max(1) * loops) as f64,
            grid_x * ks,
            24.0,
        )
    };
    Some(Load {
        threads: blks * threads,
        group: threads,
        trips,
        trip,
        reads,
        written: wr,
        flight,
        group_bytes: post_rms_smem(k.pre, k.bk128) as f64,
    })
}

/// Matches a 24-column mHC scale+bias node `at`.
pub(crate) fn match_scale_bias_site(tree: &Tree, at: T) -> Option<(T, T, T, usize)> {
    let m = scale_bias(tree, at)?;
    let fits = m.span == 4 && tree.node(m.base).shape == [24] && tree.node(m.scale).shape == [3];
    fits.then(|| (m.mixes, m.scale, m.base, tree.elements(at) / 24))
}

struct PostRmsSite {
    post_id: T,
    pm: PostMixMatch,
    w_id: T,
    scale: T,
    base: T,
    rows: usize,
    depth: usize,
    rms_eps: f32,
    w_bf16: bool,
    bf16: u8,
}

fn match_post_rms_site(tree: &Tree, at: T, want_post: Option<T>) -> Option<PostRmsSite> {
    let (proj, scale, base, rows) = match_scale_bias_site(tree, at)?;
    if rows == 0 || u32::try_from(rows).is_err() || tree.root(proj) {
        return None;
    }
    let mm = tree.node(proj);
    if mm.term != Term::Op(Op::Matmul) {
        return None;
    }
    let [rms_id, w_id] = mm.args[..] else {
        return None;
    };
    if !tree.leaf(w_id) || tree.root(rms_id) {
        return None;
    }
    let w_bf16 = form_bf16(tree.node(w_id).form)?;
    let [24, depth] = tree.node(w_id).shape[..] else {
        return None;
    };
    let Term::Stage(Stage::Rms { eps: rms_eps }) = tree.node(rms_id).term else {
        return None;
    };
    let post_id = tree.strip_reshapes(tree.node(rms_id).args[0]);
    if want_post.is_some_and(|w| w != post_id)
        || !tree.root(post_id)
        || tree.elements(post_id) != rows * depth
    {
        return None;
    }
    let pm = match_post_mix(tree, post_id)?;
    if pm.rows != rows
        || pm.dim * 4 != depth
        || !pm.dim.is_multiple_of(64)
        || u32::try_from(depth).is_err()
        || form_bf16(tree.node(pm.hyper).form) != Some(true)
        || form_bf16(tree.node(pm.y).form) != Some(true)
        || form_bf16(writable(tree.node(post_id).form)) != Some(true)
    {
        return None;
    }
    let bf16 = bf16_mask(&[
        true,
        true,
        form_bf16(tree.node(pm.post).form)?,
        form_bf16(tree.node(pm.comb_in).form)?,
        form_bf16(tree.node(scale).form)?,
        form_bf16(tree.node(base).form)?,
        form_bf16(writable(tree.node(at).form))?,
    ]);
    Some(PostRmsSite {
        post_id,
        pm,
        w_id,
        scale,
        base,
        rows,
        depth,
        rms_eps,
        w_bf16,
        bf16,
    })
}

#[derive(Clone, Copy)]
struct BuildOpts {
    min_blocks: Option<usize>,
    stream: u8,
    split_k: usize,
    bk128: bool,
    split_p2: bool,
    pre: Option<PreCfg>,
}

fn build_kernel(
    s: &PostRmsSite,
    port: &'static MhcPort,
    tune: MhcPortTune,
    o: BuildOpts,
) -> MhcPostRms {
    MhcPostRms {
        rows: s.rows,
        row_off: s.pm.row_off,
        dim: s.pm.dim,
        scale_post: s.pm.scale,
        fused: s.pm.fused,
        sh_iters: s.pm.sh_it,
        sh_eps: s.pm.sh_eps,
        sh_stride: s.pm.sh_st,
        sh_off: s.pm.sh_off,
        rms_eps: s.rms_eps,
        bf16: s.bf16,
        w_bf16: s.w_bf16,
        port,
        tune,
        min_blocks: o.min_blocks,
        stream: o.stream,
        split_k: o.split_k,
        bk128: o.bk128,
        split_p2: o.split_p2,
        pre: o.pre,
    }
}

pub(crate) fn propose_post_rms(tree: &Tree, at: T, port: &'static MhcPort) -> Option<Vec<Draft>> {
    let s = match_post_rms_site(tree, at, None)?;
    let tgt = plan_target(tree, s.rows);
    let tune_k = PostRmsTune::at(&tree.knobs, tgt);
    if tune_k.enable() == 0 {
        return None;
    }
    let sm120 = tree.chip == "sm_120";
    let sm121 = tree.chip == "sm_121";
    let blackwell = sm120 || sm121;
    if !blackwell && s.rows < 16 {
        return None;
    }
    let bk128 = blackwell && s.pm.dim.is_multiple_of(128);
    let legacy_off = (sm120 && s.rows <= 1024) || (sm121 && s.rows <= 128);
    if !bk128 && legacy_off && tree.knobs.at("mhc_post_rms", "enable", &tgt).is_none() {
        return None;
    }
    let (rtiles, chunks) = if bk128 {
        (s.rows.div_ceil(16).max(1), s.pm.dim / 128)
    } else {
        (s.rows.div_ceil(32).max(1), s.pm.dim / 64)
    };
    let split_k = tune_k.split_k().map_or_else(
        || {
            if bk128 {
                bk128_ks(s.rows, chunks, sm120, false, 0)
            } else {
                auto_split_k(rtiles, chunks)
            }
        },
        |v| v.clamp(1, chunks.max(1)),
    );
    let stream = if !bk128 && tree.knobs.at("mhc_post_rms", "stream", &tgt).is_none() {
        u8::from(sm121 && s.rows >= 256)
    } else {
        tune_k.stream() as u8
    };
    let opts = BuildOpts {
        min_blocks: tune_k.min_blocks(),
        stream,
        split_k,
        bk128,
        split_p2: false,
        pre: None,
    };
    let kernel = build_kernel(&s, port, port.tune(&tree.knobs, &tgt), opts);
    let reads = [
        s.pm.hyper,
        s.pm.y,
        s.pm.post,
        s.pm.comb_in,
        s.w_id,
        s.scale,
        s.base,
    ];
    let mut draft = Draft::new(kernel, reads, s.rows * 24)
        .also(s.post_id, s.rows * s.depth)
        .choice(2);
    if split_k > 1 {
        let per = if bk128 { 448 } else { 896 };
        draft = draft.scratch(rtiles * split_k * per).counters(rtiles);
    }
    Some(vec![draft])
}

fn match_pre_sliced(tree: &Tree, mix_t: T) -> Option<(T, T, usize, usize, usize, f32, usize)> {
    let n = tree.node(mix_t);
    let Term::Op(Op::Mix(axis)) = n.term else {
        return None;
    };
    let (hyper, pre) = (n.args[0], n.args[1]);
    let hs = &tree.node(hyper).shape;
    let rank = hs.len();
    if rank < 2 || axis as usize != rank - 2 || hs[rank - 2] != 4 {
        return None;
    }
    let (dim, rows): (usize, usize) = (hs[rank - 1], hs[..rank - 2].iter().product());
    if rows == 0 || !dim.is_multiple_of(64) {
        return None;
    }
    let (pre_in, mut row_off, mut whole) =
        peel_axis0_slice(tree, pre, rows, 1).unwrap_or((pre, 0, rows));
    if tree.root(pre_in) {
        return None;
    }
    let Term::Stage(Stage::Shift(hc_eps)) = tree.node(pre_in).term else {
        return None;
    };
    let sl0 = tree.inner(
        tree.node(pre_in).args[0],
        &Term::Stage(Stage::Act(Act::Sigmoid)),
    )?[0];
    let sl = if whole == rows {
        match peel_axis0_slice(tree, sl0, rows, 1) {
            Some((inner, o, w)) => {
                (row_off, whole) = (o, w);
                inner
            }
            None => sl0,
        }
    } else {
        sl0
    };
    let (mut scaled, stride) = peel_scaled_slice(tree, sl, whole, 0, 4).map_or_else(
        || (tree.elements(sl) == whole * 4).then_some((sl, 4)),
        |s| Some((s, 24)),
    )?;
    if whole == rows
        && let Some((inner, o, _)) = peel_axis0_slice(tree, scaled, rows, 1)
    {
        (scaled, row_off) = (inner, o);
    }
    Some((hyper, scaled, rows, dim, row_off, hc_eps, stride))
}

/// Whether `from` reaches `target` along tree argument edges.
fn depends_on(tree: &Tree, from: T, target: T) -> bool {
    if from.0 < target.0 {
        return false;
    }
    let (mut stack, mut seen) = (vec![from], Vec::new());
    while let Some(n) = stack.pop() {
        if n == target {
            return true;
        }
        if n.0 > target.0 && !seen.contains(&n) {
            seen.push(n);
            stack.extend(tree.node(n).args.iter().copied());
        }
    }
    false
}

pub(crate) fn propose_post_rms_pre(
    tree: &Tree,
    at: T,
    port: &'static MhcPort,
) -> Option<Vec<Draft>> {
    let end = tree.node(at);
    let Term::Stage(Stage::RmsNorm { eps: norm_eps }) = end.term else {
        return None;
    };
    if tree.root(end.args[0]) || form_bf16(writable(end.form)) != Some(true) {
        return None;
    }
    let (post_id, pre_sc, rows, dim, pre_off, hc_eps, stride) =
        match_pre_sliced(tree, end.args[0])?;
    if !tree.root(post_id) || depends_on(tree, pre_sc, post_id) {
        return None;
    }
    let gain = strip_broadcast_views(tree, end.args[1]);
    if tree.node(gain).shape != [dim] || depends_on(tree, gain, post_id) {
        return None;
    }
    let sm120 = tree.chip == "sm_120";
    let sm121 = tree.chip == "sm_121";
    let blackwell = sm120 || sm121;
    if !blackwell && rows < 16 {
        return None;
    }
    let tgt = plan_target(tree, rows);
    let tune_k = PostRmsPreTune::at(&tree.knobs, tgt);
    let r16_mode = tune_k.rows16();
    let bk128 = blackwell && r16_mode >= 2 && dim.is_multiple_of(128);
    if !bk128 && tree.knobs.at("mhc_post_rms_pre", "enable", &tgt).is_none() {
        return None;
    }
    let min_rows = if !bk128
        && tree
            .knobs
            .at("mhc_post_rms_pre", "min_rows", &tgt)
            .is_none()
    {
        129
    } else {
        tune_k.min_rows()
    };
    if tune_k.enable() == 0 || rows < min_rows {
        return None;
    }
    let pre_bf16 = bf16_mask(&[
        form_bf16(tree.node(pre_sc).form)?,
        form_bf16(tree.node(gain).form)?,
    ]);
    let mut found = None;
    for idx in (post_id.0 + 1)..at.0 {
        let cand = T(idx);
        if let Some(s) = match_post_rms_site(tree, cand, Some(post_id))
            && s.rows == rows
            && s.pm.dim == dim
        {
            found = Some((cand, s));
            break;
        }
    }
    let (proj_id, s) = found?;
    let max_ctas = tune_k.max_ctas();
    let chunks = (dim / 128).max(1);
    let split_k = if bk128 {
        tune_k.split_k().map_or_else(
            || bk128_ks(rows, chunks, sm120, true, max_ctas),
            |v| v.clamp(1, chunks),
        )
    } else {
        1
    };
    let split_p2 = if bk128 && split_k > 1 {
        tune_k
            .split_p2()
            .map_or_else(|| bk128_p2(rows, split_k, sm120), |v| v != 0)
    } else {
        false
    };
    let stream = if !bk128 && tree.knobs.at("mhc_post_rms_pre", "stream", &tgt).is_none() {
        1
    } else {
        tune_k.stream() as u8
    };
    let pre = PreCfg {
        row_off: pre_off,
        stride,
        hc_eps,
        norm_eps,
        max_ctas,
        rows16: r16_mode != 0,
        bf16: pre_bf16,
    };
    let opts = BuildOpts {
        min_blocks: Some(tune_k.min_blocks()),
        stream,
        split_k,
        bk128,
        split_p2,
        pre: Some(pre),
    };
    let kernel = build_kernel(&s, port, port.tune(&tree.knobs, &tgt), opts);
    let reads = [
        s.pm.hyper,
        s.pm.y,
        s.pm.post,
        s.pm.comb_in,
        s.w_id,
        s.scale,
        s.base,
        pre_sc,
        gain,
    ];
    let mut draft = Draft::new(kernel, reads, rows * dim)
        .also(proj_id, rows * 24)
        .also(s.post_id, rows * s.depth)
        .choice(3);
    if split_k > 1 {
        let n_tiles = rows.div_ceil(16).max(1);
        let sc = n_tiles * split_k * 448 + if split_p2 { rows } else { 0 };
        draft = draft.scratch(sc).counters(n_tiles);
    }
    Some(vec![draft])
}
