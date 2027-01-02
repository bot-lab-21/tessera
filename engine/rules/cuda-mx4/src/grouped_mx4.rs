//! Blackwell MXFP4 grouped MoE Tensor-Core rule with clamped SwiGLU.

use crate::grouped_mx4_prep::{
    BK, BM_LARGE, BM_SMALL, BN_GU96, BN_WIDE, BN_WIDE384, MAX_EXPERTS, Relu2Site, SMEM_GU96,
    SMEM_GU96_P, SMEM_GU96_P64, SMEM_GU96_S3, SMEM_GU128_64, SMEM_HQ64, SMEM_RES128, SMEM_RES256,
    SORT_BLOCKS, THREADS, THREADS_96, THREADS_RES256, TILE, dmres_entry, dmw_entry, gemm_entry,
    gu_entry, match_clamped_relu2_pick, match_mx4_pick_any, mx4_smem, mx4_source, plain_float,
    planar_dmix_cfg, planar_dmix_ok, prep_drafts_raw, use_dmix_res_raw, use_dmr_bm64, use_dmw,
    use_r2w, wide_smem,
};
use crate::grouped_mx4_prep::{MixMatch, PickSite, match_mix, match_mx4_pick, match_swiglu_pair};
use crate::grouped_mx4_slab::{
    SMEM_GU_TMA, THREADS_TMA, gu_tma_ok, mx4_launches, mx4_load, slab_scratch, slab_window,
};
use crate::grouped_mx4_w4a4::{
    build_w4a4_dmix, build_w4a4_routed, push_routed_drafts, w4a4_dm_ok, w4a4_dm_on, w4a4_n_tile,
    w4a4_needs, w4a4_source, w4a4_threads,
};
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::{Op, Order, Stage};
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Compute, Draft, Kernel, L2Policy, Launch, Load, Needs, Read, Slot, Source, Step, T, Term, Tree,
    load_key, plan_target,
};

tessera_lower::knob_table! {
    kernel "cuda_grouped_mx4" as Mx4Tune;
    enabled = 1, knob 0..=1;
    min_rows = 16, knob 1..=1024;
    min_rows = 32, chip "sm_121";
    min_rpe = 4, knob 0..=4096;
    min_rpe = 6, chip "sm_121";
    sort_blocks = SORT_BLOCKS, knob 1..=1024;
    min_blocks, knob 1..=16, unset;
    group_m, knob 1..=64, unset;
    bm, knob 64..=256, unset;
    bm128_rpe, knob 0..=4096, unset;
    bm128_rpe = 49, chip "sm_121";
    bm256_rpe = 0, knob 0..=4096;
    down_mix = 1, knob 0..=1;
    routed_ffn = 1, knob 0..=1;
    dmix_gn, knob 0..=64, unset;
    dmix_evict, knob 0..=2, unset;
    gu_bn96 = 0, knob 0..=2;
    gu_bn96 = 1, chip "sm_121";
    gu_bn128 = 0, knob 0..=2;
    gu_bn128 = 1, chip "sm_121";
    gu_bm64_rpe = 49, knob 0..=4096;
    gu_bm64_rpe = 0, chip "sm_121";
    gu_tma = 1, knob 0..=1;
    gu_tma_rows = 1024, knob 0..=usize::MAX as u64;
    gu_tma_rpe = 0, knob 0..=4096;
    gu_tma_rpe = 384, chip "sm_121";
    dmix_bn256 = 0, knob 0..=2;
    dmix_bn256 = 1, chip "sm_121";
    dmix_res = 0, knob 0..=3;
    dmix_res = 1, rows 1..=2048, chip "sm_121";
    dmix_res_f32, knob 0..=3, unset;
    dmix_res_f32 = 2, rows 1..=2048, chip "sm_121";
    dmix_hq = 512, knob 0..=5120;
    dmhq_max_rpe = 96, knob 0..=4096;
    dmhq_max_rpe = 0, rows 128..=u64::MAX, chip "sm_121";
    dmix_gn_max_rpe = 144, knob 0..=4096;
    dmix_gn_max_rpe = 0, chip "sm_121";
    dmix_l2_mib = 0, knob 0..=usize::MAX as u64;
    dmix_l2_mib = 12, rows 4096..=u64::MAX, chip "sm_121";
    dmix_slab_n = 0, knob 0..=usize::MAX as u64;
    dmix_chunk_m = 0, knob 0..=usize::MAX as u64;
    fuse_add = 1, knob 0..=2;
    share_prep = 0, knob 0..=1;
    w4a8_wide = 0, knob 0..=3;
    w4a8_wide = 2, chip "sm_121";
    w4a8_wide = 2, rows 256..=u64::MAX, chip "sm_120";
    w4a4 = 0, knob 0..=6;
}

fn gemm_source(k: &GroupedMx4) -> Source {
    if k.w4a4 != 0 {
        return w4a4_source(k);
    }
    let entry = if k.gu_q {
        gu_entry(k.tile_m, k.r2w, k.relu2, k.planar, k.gu_bn96)
    } else if k.dmix_res != 0 {
        dmres_entry(k.dmix_res, k.sorted_x, k.planar, k.out_form.name() == "f32")
    } else if k.dmw != 0 {
        dmw_entry(k.dmw, k.sorted_x, k.out_form.name() == "f32", k.tile_m)
    } else {
        let mode = match (k.fused, k.relu2, k.dmix_topk > 0, k.dmix_bn256, k.sorted_x) {
            (true, ..) => 1,
            (_, true, ..) => 6,
            (_, _, true, true, true) => 5,
            (_, _, true, true, false) => 4,
            (_, _, true, false, true) => 3,
            (_, _, true, false, false) => 2,
            _ => 0,
        };
        gemm_entry(k.out_form.name() == "f32", mode, k.tile_m)
    };
    let gm_def = ["DS41_MX4_GM", "DS41_MX4_RES_GM"][usize::from(entry == "ds41_mx4_r2q_bm64")];
    let dmr_f32 = matches!(k.dmix_res, 2 | 3) && k.out_form.name() == "f32";
    let out_rows = k.rows.checked_div(k.dmix_topk).unwrap_or(k.rows);
    let mchunk = k.dmix_slab > 0 && k.dmix_chunk_m > 0 && k.dmix_chunk_m < out_rows;
    let defs = [
        k.min_blocks.map(|mb| ("DS41_MX4_MIN_BLOCKS", mb as usize)),
        k.group_m.map(|gm| (gm_def, gm as usize)),
        (k.dmix_gn > 0).then_some(("DS41_MX4_DMIX_GN", k.dmix_gn as usize)),
        (k.dmix_evict != 0).then_some(("DS41_MX4_DMIX_EVICT", k.dmix_evict as usize)),
        mchunk.then_some(("DS41_MX4_DMR_MCHUNK", 1)),
        (matches!(k.dmix_res, 2 | 3) && k.dmr_bm64).then_some(("DS41_MX4_DMR_BM", BM_SMALL)),
        (k.dmix_res == 4 && k.tile_m == TILE).then_some(("DS41_MX4_DMHQ_SPLIT", 1)),
        (k.gu_q && (k.planar || k.gu_bn96 == 3) && k.tile_m == BM_SMALL)
            .then_some(("DS41_MX4_GU_BM", BM_SMALL)),
        (k.gu_bn96 != 3).then_some(("DS41_MX4_NO_BN128", 1)),
        (k.gu_bn96 == 3).then_some(("DS41_MX4_ONLY_BN128", 1)),
        (k.gu_bn96 == 3).then_some(("DS41_MX4_BN128_PLANAR", usize::from(k.planar))),
        (k.gu_bn96 != 4).then_some(("DS41_MX4_NO_TMA", 1)),
        (k.gu_bn96 == 4).then_some(("DS41_MX4_ONLY_TMA", 1)),
        (!dmr_f32).then_some(("DS41_MX4_NO_DMR_F32", 1)),
        dmr_f32.then_some(("DS41_MX4_ONLY_DMR_F32", 1)),
        (k.x_mode == 1).then_some(("DS41_MX4_TILED_X", 1)),
        (k.x_mode == 2).then_some(("DS41_MX4_FLAT_ROW", 1)),
        Some(("DS41_MX4_NO_W4A4", 1)),
    ]
    .into_iter()
    .flatten();
    tessera_device::cuda_source_with(mx4_source(), entry, defs)
}

pub(crate) fn gemm_threads(k: &GroupedMx4) -> usize {
    if k.w4a4 != 0 {
        return w4a4_threads(k);
    }
    if k.gu_bn96 == 4 {
        THREADS_TMA
    } else if k.r2w || k.dmw != 0 || k.dmix_res == 2 || k.gu_bn96 == 3 {
        THREADS_RES256
    } else if k.gu_bn96 != 0 && !(k.planar && k.tile_m == BM_SMALL) {
        THREADS_96
    } else {
        THREADS
    }
}

fn gemm_needs(k: &GroupedMx4) -> Needs {
    if k.w4a4 != 0 {
        return w4a4_needs(k);
    }
    let wsm = wide_smem(k.r2w, k.dmw, k.tile_m);
    let dyn_smem = match (k.gu_bn96, k.planar && k.gu_q, k.tile_m, k.dmix_res) {
        (4, ..) => SMEM_GU_TMA,
        (3, _, BM_SMALL, _) => SMEM_GU128_64,
        (_, true, BM_SMALL, _) => SMEM_GU96_P64,
        (3, ..) | (_, true, ..) => SMEM_GU96_P,
        _ if wsm != 0 => wsm,
        (2.., ..) => SMEM_GU96_S3,
        (1, ..) => SMEM_GU96,
        (.., 4) => SMEM_HQ64,
        (.., 3) => SMEM_RES128,
        (.., 2..) => SMEM_RES256,
        _ => 0,
    };
    let sf = k.sorted_x && k.out_form.name() == "f32";
    let smem = if dyn_smem != 0 {
        0
    } else {
        mx4_smem(k.tile_m, k.gu_q, k.relu2, k.dmix_bn256, sf, k.dmix_res == 1)
    };
    Needs {
        mxfp8_tile: true,
        dynamic_shared: dyn_smem,
        ..needs(Backend::Cuda, smem, gemm_threads(k))
    }
}

pub(crate) fn gemm_n_tile(k: &GroupedMx4) -> usize {
    if k.w4a4 != 0 {
        return w4a4_n_tile(k);
    }
    if k.dmix_res >= 4 {
        k.dmix_stripe
    } else if k.dmw == 2 {
        BN_WIDE384
    } else if k.r2w || k.dmw == 1 || k.dmix_bn256 || k.dmix_res == 2 {
        BN_WIDE
    } else if k.gu_q && k.tile_m == BM_LARGE {
        32
    } else if k.gu_bn96 == 3 {
        TILE
    } else if k.gu_bn96 != 0 {
        BN_GU96
    } else if k.fused {
        64
    } else {
        TILE
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.fused { "ds41_mx4_gu" } else if self.relu2 { "ds41_mx4_r2" } else if self.dmix_topk > 0 { "ds41_mx4_dmix" } else { "ds41_mx4_gemm" },
    sizes = [self.rows, self.n, self.k],
    work = self.rows * self.n * self.k * if self.fused { 2 } else { 1 },
    accepts = gemm_accepts,
    emits = gemm_emits,
    needs = gemm_needs(self),
    order = if self.dmix_topk > 0 { Order::Any } else { Order::PerConfig },
    source = gemm_source(self),
    launches = gemm_launches,
    load = gemm_load,
    l2_window = gemm_l2_window,
    l2_bytes = gemm_l2_bytes,
    load_key = load_key((
        (self.rows, self.n, self.k, self.count, self.stride, self.offset, self.repeat),
        (self.tile_m, self.max_tiles, self.sort_blocks, self.min_blocks, self.group_m, self.dmix_gn, self.dmix_evict, self.x_mode, if self.gu_bn96 == 4 { self.units } else { 0 }),
        (self.fused, self.relu2, self.relu2_flags, self.gu_q, self.gu_bn96, self.r2w, self.sorted_x, self.w4a4, self.dmix_bn256, self.dmix_slab, self.dmix_chunk_m, self.dmix_l2),
        (self.dmix_res, self.dmr_bm64, self.dmix_stripe, self.dmw, self.shared, self.planar, self.swiglu_lim, self.dmix_topk, self.g_bf16, self.bias_mode, self.out_form.name()),
    )),
    pdl = gemm_pdl(self),
    unproven,
)]
pub(crate) struct GroupedMx4 {
    pub(crate) out_form: &'static dyn Stored,
    pub(crate) fused: bool,
    pub(crate) relu2: bool,
    pub(crate) relu2_flags: u8,
    pub(crate) gu_q: bool,
    pub(crate) gu_bn96: u8,
    pub(crate) planar: bool,
    pub(crate) r2w: bool,
    pub(crate) sorted_x: bool,
    pub(crate) x_mode: u8,
    pub(crate) w4a4: u8,
    pub(crate) dmix_bn256: bool,
    pub(crate) dmix_res: u8,
    pub(crate) dmr_bm64: bool,
    pub(crate) dmix_stripe: usize,
    pub(crate) dmix_slab: usize,
    pub(crate) dmix_chunk_m: usize,
    pub(crate) dmix_l2: usize,
    pub(crate) dmw: u8,
    pub(crate) shared: bool,
    pub(crate) g_bf16: bool,
    pub(crate) bias_mode: u8,
    pub(crate) swiglu_lim: u32,
    pub(crate) dmix_topk: usize,
    pub(crate) dmix_gn: u32,
    pub(crate) dmix_evict: u32,
    pub(crate) tile_m: usize,
    pub(crate) max_tiles: usize,
    pub(crate) units: usize,
    pub(crate) sort_blocks: usize,
    pub(crate) min_blocks: Option<u32>,
    pub(crate) group_m: Option<u32>,
    pub(crate) rows: usize,
    pub(crate) n: usize,
    pub(crate) k: usize,
    pub(crate) count: usize,
    pub(crate) stride: usize,
    pub(crate) offset: usize,
    pub(crate) repeat: usize,
}

fn gemm_accepts(k: &GroupedMx4, input: usize, form: &dyn Stored) -> bool {
    let sort_idx = if k.fused || k.dmix_topk > 0 { 3 } else { 2 };
    if input == 0 {
        form.name() == if k.x_mode != 0 { "f32" } else { "u32" }
    } else if input == 2 && k.dmix_topk > 0 {
        form.name() == if k.g_bf16 { "bf16" } else { "f32" }
    } else if input == 5 && k.bias_mode > 0 {
        form.name() == if k.bias_mode == 2 { "bf16" } else { "f32" }
    } else if input < sort_idx {
        form.name() == if k.planar { "mxfp4p" } else { "mxfp4" }
    } else {
        form.name() == "u32"
    }
}

fn gemm_emits(k: &GroupedMx4, form: &dyn Stored) -> bool {
    if k.gu_q {
        form.name() == "u32"
    } else {
        form.name() == k.out_form.name()
    }
}

fn gemm_load(k: &GroupedMx4, _: usize) -> Option<Load> {
    mx4_load(k)
}

fn gemm_launches(k: &GroupedMx4, step: &Step) -> Vec<Launch> {
    mx4_launches(k, step, false)
}
fn gemm_l2_window(k: &GroupedMx4, step: &Step, launch: usize) -> Option<(Slot, usize, L2Policy)> {
    slab_window(k, step, launch)
}
fn gemm_l2_bytes(k: &GroupedMx4, _: &Step) -> usize {
    k.dmix_l2
}
fn gemm_pdl(k: &GroupedMx4) -> bool {
    k.w4a4 == 0
        && ((k.gu_q && !k.r2w && !k.relu2 && (k.gu_bn96 == 4 || (k.planar && k.gu_bn96 != 3)))
            || (!k.gu_q && k.dmix_res == 4))
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "ds41_mx4_dmix",
    sizes = [self.0.rows, self.0.n, self.0.k],
    work = self.0.rows * self.0.n * self.0.k,
    accepts = gemm_ip_accepts,
    emits = gemm_ip_emits,
    needs = gemm_needs(&self.0),
    order = Order::Any,
    source = gemm_source(&self.0),
    launches = gemm_ip_launches,
    load = gemm_ip_load,
    l2_window = ip_l2_window,
    l2_bytes = ip_l2_bytes,
    load_key = load_key((
        (self.0.rows, self.0.n, self.0.k, self.0.count, self.0.stride, self.0.offset, self.0.repeat),
        (self.0.tile_m, self.0.max_tiles, self.0.sort_blocks, self.0.min_blocks, self.0.group_m, self.0.dmix_gn, self.0.dmix_evict, self.0.dmix_slab, self.0.dmix_chunk_m, self.0.dmix_l2, self.0.w4a4),
        (self.0.sorted_x, self.0.x_mode, self.0.dmix_bn256, self.0.dmix_res, self.0.dmr_bm64, self.0.dmix_stripe, self.0.dmw, self.0.shared, self.0.planar, self.0.dmix_topk, self.0.g_bf16, self.0.out_form.name()),
    )),
    overwrites,
    pdl = gemm_pdl(&self.0),
    unproven,
)]
struct GroupedMx4Ip(GroupedMx4);

fn gemm_ip_accepts(k: &GroupedMx4Ip, input: usize, form: &dyn Stored) -> bool {
    if input == 0 {
        form.name() == k.0.out_form.name()
    } else {
        gemm_accepts(&k.0, input - 1, form)
    }
}
fn gemm_ip_emits(k: &GroupedMx4Ip, form: &dyn Stored) -> bool {
    gemm_emits(&k.0, form)
}
fn gemm_ip_launches(k: &GroupedMx4Ip, step: &Step) -> Vec<Launch> {
    mx4_launches(&k.0, step, true)
}
fn gemm_ip_load(k: &GroupedMx4Ip, s: usize) -> Option<Load> {
    gemm_load(&k.0, s)
}
fn ip_l2_window(k: &GroupedMx4Ip, step: &Step, launch: usize) -> Option<(Slot, usize, L2Policy)> {
    gemm_l2_window(&k.0, step, launch)
}
fn ip_l2_bytes(k: &GroupedMx4Ip, step: &Step) -> usize {
    gemm_l2_bytes(&k.0, step)
}

fn inplace_bias(tree: &Tree, bias: Option<(T, u8)>, out: &dyn Stored, tune: &Mx4Tune) -> bool {
    let Some((b, mode)) = bias else {
        return false;
    };
    let same = mode == if out.name() == "bf16" { 2 } else { 1 };
    let is_out = tree.outputs.iter().any(|&(o, _)| o == b);
    tune.fuse_add() == 2
        && same
        && !is_out
        && !tree.root(b)
        && !tree.leaf(b)
        && !matches!(tree.node(b).term, Term::Op(Op::View(_)))
        && tree.readers_of(b).len() == 1
}

pub(crate) fn dmix_draft(
    tree: &Tree,
    mut k: GroupedMx4,
    mut reads: Vec<Read>,
    out_elems: usize,
    bias: Option<(T, u8)>,
    tune: &Mx4Tune,
) -> Draft {
    let rows_slab = if k.dmix_chunk_m > 0 {
        k.dmix_chunk_m
    } else {
        out_elems / k.n
    };
    let sc = slab_scratch(rows_slab, k.dmix_slab, k.out_form.name() == "f32");
    let mut draft = if let Some((b, _)) = bias {
        if inplace_bias(tree, bias, k.out_form, tune) {
            k.bias_mode = 0;
            reads.insert(0, Read::Node(b));
            Draft::new(GroupedMx4Ip(k), reads, out_elems)
        } else {
            reads.push(Read::Node(b));
            Draft::new(k, reads, out_elems)
        }
    } else {
        Draft::new(k, reads, out_elems)
    };
    if sc > 0 {
        draft = draft.scratch(sc);
    }
    draft
}

fn site_active(site: &PickSite, tune: &Mx4Tune) -> bool {
    tune.enabled() != 0
        && site.grid_fits_u32()
        && site.rows >= tune.min_rows()
        && site.rows >= site.count().saturating_mul(tune.min_rpe())
}

fn match_pick(tree: &Tree, mat: T, n_align: usize) -> Option<PickSite> {
    if !tessera_device::sm_arch(&tree.chip).is_some_and(|v| v >= 120)
        || tree.compute_at(mat) != Compute::Bf16
    {
        return None;
    }
    let site = match_mx4_pick(tree, mat, n_align, Some(MAX_EXPERTS))?;
    let tune = Mx4Tune::at(&tree.knobs, plan_target(tree, site.rows / site.repeat));
    site_active(&site, &tune).then_some(site)
}

fn pick_tile_m(tune: &Mx4Tune, rows: usize, count: usize, can_bm256: bool) -> usize {
    match (tune.bm(), tune.bm128_rpe()) {
        (Some(v), _) if v >= BM_LARGE && can_bm256 => BM_LARGE,
        (Some(v), _) if v >= TILE => TILE,
        (Some(_), _) => BM_SMALL,
        (None, _) if can_bm256 && tune.bm256_rpe() > 0 && rows >= count * tune.bm256_rpe() => {
            BM_LARGE
        }
        (None, Some(r)) if rows < count.saturating_mul(r) => BM_SMALL,
        (None, _) => TILE,
    }
}

fn prep_drafts(
    tree: &Tree,
    site: &PickSite,
    in_rows: usize,
    tune: &Mx4Tune,
    tile_m: usize,
    (can_tile, can_flat_row, need_cap): (bool, bool, bool),
) -> (Vec<Draft>, usize, u8) {
    let dims = (
        site.rows,
        in_rows,
        site.k(),
        site.count(),
        site.first(),
        site.x_f32,
    );
    let cfg = (
        tune.sort_blocks(),
        tile_m,
        can_tile && tune.share_prep() != 0,
        can_flat_row,
        need_cap,
    );
    prep_drafts_raw(tree, (site.x, site.ids), dims, cfg)
}

type DmixSpec = (T, bool, usize, Option<(T, u8)>);

pub(crate) fn eff_dmix_res(tune: &Mx4Tune, out: &dyn Stored) -> usize {
    if out.name() == "f32" && tune.dmix_res() == 1 {
        tune.dmix_res_f32().unwrap_or(1)
    } else {
        tune.dmix_res()
    }
}

pub(crate) fn base_gemm(
    site: &PickSite,
    out_form: &'static dyn Stored,
    tune: &Mx4Tune,
    (tile_m, max_tiles, units, x_mode, w4a4): (usize, usize, usize, u8, u8),
) -> GroupedMx4 {
    GroupedMx4 {
        rows: site.rows,
        n: site.n(),
        k: site.k(),
        count: site.count(),
        stride: site.n(),
        offset: 0,
        repeat: site.repeat,
        tile_m,
        max_tiles,
        units,
        sort_blocks: tune.sort_blocks(),
        min_blocks: tune.min_blocks().map(|v| v as u32),
        group_m: tune.group_m().map(|v| v as u32),
        fused: false,
        relu2: false,
        relu2_flags: 0,
        gu_q: false,
        gu_bn96: 0,
        planar: site.planar,
        r2w: false,
        sorted_x: false,
        x_mode,
        w4a4,
        dmix_bn256: false,
        dmix_res: 0,
        dmr_bm64: false,
        dmix_stripe: BN_WIDE,
        dmix_slab: 0,
        dmix_chunk_m: 0,
        dmix_l2: 0,
        dmix_gn: 0,
        dmix_evict: 0,
        dmw: 0,
        shared: site.shared(),
        g_bf16: false,
        bias_mode: 0,
        swiglu_lim: 0,
        dmix_topk: 0,
        out_form,
    }
}

fn build_drafts(
    tree: &Tree,
    site: &PickSite,
    out_form: &'static dyn Stored,
    w_up: Option<T>,
    swiglu_lim: f32,
    relu2: Option<(u32, u8)>,
    dmix: Option<DmixSpec>,
) -> Vec<Draft> {
    let x_rows = dmix.map_or(site.rows / site.repeat, |(_, _, tk, _)| site.rows / tk);
    let target = plan_target(tree, x_rows);
    let sm121 = tessera_device::sm_arch(&tree.chip) == Some(121);
    let tune = Mx4Tune::at(&tree.knobs, target);
    let tile_m = pick_tile_m(&tune, site.rows, site.count(), false);
    let (g_bf16, dmix_topk, bias) = dmix.map_or((false, 0, None), |(_, gb, tk, b)| (gb, tk, b));
    let dm_bm64 = use_dmr_bm64(tune.bm(), tune.bm128_rpe(), site.rows, site.count());
    let req_res = eff_dmix_res(&tune, out_form);
    let (dmix_res, dmix_stripe) = if dmix_topk == 0 {
        (0, BN_WIDE)
    } else if site.planar {
        planar_dmix_cfg(
            site,
            out_form.name() == "bf16",
            req_res,
            tune.dmix_hq(),
            tune.dmhq_max_rpe(),
        )
    } else {
        (
            use_dmix_res_raw(req_res, out_form, site.n(), site.k(), tile_m),
            BN_WIDE,
        )
    };
    let (mut drafts, max_tiles, x_mode) = prep_drafts(
        tree,
        site,
        site.rows / site.repeat,
        &tune,
        tile_m,
        (
            dmix.is_none(),
            dmix.is_none(),
            matches!(dmix_res, 2 | 3) && site.rows > tile_m,
        ),
    );
    let sh = usize::from(x_mode == 2);
    let can_mix = dmix_res == 0 && dmix_topk > 0;
    let dmw = use_dmw(can_mix, tune.w4a8_wide(), x_rows, site, tile_m);
    let (is_relu2, clamp_bits, r2_flags) =
        relu2.map_or((false, swiglu_lim.to_bits(), 0), |(c, f)| (true, c, f));
    let mut gemm = base_gemm(
        site,
        out_form,
        &tune,
        (tile_m, max_tiles, tree.units, x_mode, 0),
    );
    gemm.fused = w_up.is_some();
    gemm.relu2 = is_relu2;
    gemm.relu2_flags = r2_flags;
    gemm.swiglu_lim = clamp_bits;
    gemm.apply_dmix(
        &tune,
        site,
        sm121,
        (dmix_res, dm_bm64, dmix_stripe, dmw),
        (
            x_rows,
            target.rows,
            dmix_topk,
            g_bf16,
            bias.map_or(0, |(_, m)| m),
        ),
    );
    let mut gemm_reads = vec![Read::Draft(sh), Read::Node(site.w)];
    if let Some(wu) = w_up {
        gemm_reads.push(Read::Node(wu));
    } else if let Some((g, _, _, _)) = dmix {
        gemm_reads.push(Read::Node(g));
    }
    gemm_reads.extend([Read::Draft(2 + sh), Read::Draft(3 + sh)]);
    let out_elems = if dmix_topk > 0 {
        x_rows * site.n()
    } else {
        site.rows * site.n()
    };
    drafts.push(dmix_draft(tree, gemm, gemm_reads, out_elems, bias, &tune));
    drafts
}

fn match_fused(tree: &Tree, at: T, out_form: &'static dyn Stored) -> Option<Vec<Draft>> {
    let (gs, w_up, lim) = match_swiglu_pair(tree, at)?;
    if gs.planar
        || !tessera_device::sm_arch(&tree.chip).is_some_and(|v| v >= 120)
        || !gs.n().is_multiple_of(64)
        || tree.compute_at(at) != Compute::Bf16
    {
        return None;
    }
    let tune = Mx4Tune::at(&tree.knobs, plan_target(tree, gs.rows / gs.repeat));
    if !site_active(&gs, &tune) {
        return None;
    }
    Some(build_drafts(
        tree,
        &gs,
        out_form,
        Some(w_up),
        lim,
        None,
        None,
    ))
}

fn match_relu2(tree: &Tree, at: T, out_form: &'static dyn Stored) -> Option<Vec<Draft>> {
    if !tessera_device::sm_arch(&tree.chip).is_some_and(|v| v >= 120)
        || tree.compute_at(at) != Compute::Bf16
    {
        return None;
    }
    let Relu2Site {
        pick,
        mat,
        clamp_bits,
        flags,
    } = match_clamped_relu2_pick(tree, at, 64)?;
    if pick.planar || tree.compute_at(mat) != Compute::Bf16 {
        return None;
    }
    let tune = Mx4Tune::at(&tree.knobs, plan_target(tree, pick.rows / pick.repeat));
    if !site_active(&pick, &tune) {
        return None;
    }
    Some(build_drafts(
        tree,
        &pick,
        out_form,
        None,
        0.0,
        Some((clamp_bits, (flags & 1) as u8)),
        None,
    ))
}

fn mix_site(tree: &Tree, at: T) -> Option<(PickSite, MixMatch)> {
    if !tessera_device::sm_arch(&tree.chip).is_some_and(|v| v >= 120)
        || tree.compute_at(at) != Compute::Bf16
    {
        return None;
    }
    let m = match_mix(tree, at)?;
    if tree.compute_at(m.down) != Compute::Bf16 {
        return None;
    }
    let site = match_mx4_pick_any(tree, m.down, 64, Some(MAX_EXPERTS))?;
    (site.grid_fits_u32() && site.repeat == 1 && site.rows == m.x_rows * m.top_k && site.n() == m.n)
        .then_some((site, m))
}

fn match_down_mix(
    tree: &Tree,
    at: T,
    out_form: &'static dyn Stored,
    bias: Option<(T, u8)>,
) -> Option<Vec<Draft>> {
    let (site, m) = mix_site(tree, at)?;
    let tune = Mx4Tune::at(&tree.knobs, plan_target(tree, m.x_rows));
    if !site_active(&site, &tune)
        || tune.down_mix() == 0
        || (bias.is_some() && tune.fuse_add() == 0)
    {
        return None;
    }
    if w4a4_dm_on(tune.w4a4() as u8) && w4a4_dm_ok(&site) {
        return Some(build_w4a4_dmix(
            tree,
            &site,
            out_form,
            (m.gates, m.g_bf16, m.top_k, bias),
            &tune,
        ));
    }
    let req_res = eff_dmix_res(&tune, out_form);
    if site.planar
        && !planar_dmix_ok(
            &site,
            out_form,
            req_res,
            tune.dmix_hq(),
            tune.dmhq_max_rpe(),
        )
    {
        return None;
    }
    Some(build_drafts(
        tree,
        &site,
        out_form,
        None,
        0.0,
        None,
        Some((m.gates, m.g_bf16, m.top_k, bias)),
    ))
}

pub(crate) enum UpStage {
    Swiglu(PickSite, T, f32),
    Relu2(Relu2Site),
}

impl UpStage {
    pub(crate) fn pick(&self) -> &PickSite {
        match self {
            Self::Swiglu(s, _, _) => s,
            Self::Relu2(r) => &r.pick,
        }
    }
}

fn match_routed_ffn(
    tree: &Tree,
    at: T,
    out_form: &'static dyn Stored,
    bias: Option<(T, u8)>,
) -> Option<Vec<Draft>> {
    let (ds, m) = mix_site(tree, at)?;
    if tree.root(ds.x) {
        return None;
    }
    let up = if let Some((gs, w_up, lim)) = match_swiglu_pair(tree, ds.x) {
        UpStage::Swiglu(gs, w_up, lim)
    } else {
        let r = match_clamped_relu2_pick(tree, ds.x, 64)?;
        if tree.compute_at(r.mat) != Compute::Bf16 {
            return None;
        }
        UpStage::Relu2(r)
    };
    let gs = up.pick();
    if gs.n() != ds.k()
        || !gs.grid_fits_u32()
        || !gs.n().is_multiple_of(64)
        || gs.ids != ds.ids
        || gs.count() != ds.count()
        || gs.share != ds.share
        || gs.rows != ds.rows
        || gs.repeat != m.top_k
    {
        return None;
    }
    let target = plan_target(tree, m.x_rows);
    let sm121 = tessera_device::sm_arch(&tree.chip) == Some(121);
    let tune = Mx4Tune::at(&tree.knobs, target);
    if !site_active(gs, &tune)
        || tune.down_mix() == 0
        || tune.routed_ffn() == 0
        || (bias.is_some() && tune.fuse_add() == 0)
    {
        return None;
    }
    if let Some(d) = build_w4a4_routed(
        tree,
        &up,
        (&ds, &m),
        out_form,
        bias,
        (&tune, sm121, target.rows),
    ) {
        return Some(d);
    }
    let u = |v: Option<usize>| v.map(|x| x as u32);
    let sort_blocks = tune.sort_blocks();
    let req_res = eff_dmix_res(&tune, out_form);
    let raw_res = use_dmix_res_raw(req_res, out_form, ds.n(), ds.k(), 64);
    let is_swiglu = matches!(up, UpStage::Swiglu(..));
    let planar = gs.planar;
    let bn128_ok = is_swiglu
        && tune.gu_bn128() != 0
        && gs.n().is_multiple_of(TILE)
        && gs.k().is_multiple_of(512)
        && (tune.gu_bn128() >= 2 || !gs.n().is_multiple_of(BN_GU96));
    if (planar
        && (!is_swiglu
            || (!bn128_ok && !gs.n().is_multiple_of(BN_GU96))
            || !gs.k().is_multiple_of(512)))
        || (ds.planar
            && !planar_dmix_ok(&ds, out_form, req_res, tune.dmix_hq(), tune.dmhq_max_rpe()))
    {
        return None;
    }
    let tile_m = if bn128_ok {
        [TILE, BM_SMALL][usize::from(tune.bm().is_some_and(|v| v < TILE))]
    } else if planar {
        let small = use_dmr_bm64(tune.bm(), Some(tune.gu_bm64_rpe()), gs.rows, gs.count());
        [TILE, BM_SMALL][usize::from(small)]
    } else {
        let can256 = is_swiglu && raw_res == 1 && gs.n().is_multiple_of(32);
        pick_tile_m(&tune, gs.rows, gs.count(), can256)
    };
    let dm_bm64 = use_dmr_bm64(tune.bm(), tune.bm128_rpe(), ds.rows, ds.count());
    let (dmix_res, dmix_stripe) = if ds.planar {
        planar_dmix_cfg(
            &ds,
            out_form.name() == "bf16",
            req_res,
            tune.dmix_hq(),
            tune.dmhq_max_rpe(),
        )
    } else if raw_res >= 2 && !tile_m.is_multiple_of(64) {
        (1, BN_WIDE)
    } else {
        (raw_res, BN_WIDE)
    };
    let cap_ok = matches!(dmix_res, 2 | 3) && gs.rows > tile_m;
    let (mut drafts, max_tiles, x_mode) =
        prep_drafts(tree, gs, m.x_rows, &tune, tile_m, (!planar, true, cap_ok));
    let sh = usize::from(x_mode == 2);
    let mid_words = gs.rows * (gs.n() / 4) + (gs.rows * (gs.n() / BK)).div_ceil(4);
    let gu_bn96 = if bn128_ok {
        3
    } else if gu_tma_ok(&tune, gs, m.x_rows, is_swiglu, tile_m, x_mode) {
        4
    } else if planar {
        1
    } else if !is_swiglu || tile_m != TILE || !gs.n().is_multiple_of(BN_GU96) {
        0
    } else if tune.gu_bn96() >= 2 && gs.k().is_multiple_of(512) {
        2
    } else {
        u8::from(tune.gu_bn96() != 0 && gs.k().is_multiple_of(128))
    };
    let (lim_bits, relu2_flags) = match &up {
        UpStage::Swiglu(_, _, lim) => (lim.to_bits(), 0u8),
        UpStage::Relu2(r) => (r.clamp_bits, r.flags as u8),
    };
    let dmw = use_dmw(dmix_res == 0, tune.w4a8_wide(), m.x_rows, &ds, tile_m);
    let gu_gm = u(tune.group_m()).or_else(|| {
        if gu_bn96 == 4 {
            let n_tiles = (gs.n() / BN_GU96).max(1);
            Some(if sm121 && gs.n() < 576 {
                (40 / n_tiles).clamp(6, 16) as u32
            } else if sm121 && gs.rows >= 65_536 {
                (72 / n_tiles).clamp(6, 12) as u32
            } else {
                6
            })
        } else {
            ((planar || bn128_ok) && sm121 && tile_m == TILE).then_some(6)
        }
    });
    let gu = GroupedMx4 {
        out_form,
        fused: is_swiglu,
        relu2: !is_swiglu,
        relu2_flags,
        gu_q: true,
        gu_bn96,
        planar,
        r2w: !is_swiglu && use_r2w(tune.w4a8_wide(), m.x_rows, gs.n(), gs.k(), tile_m),
        sorted_x: false,
        x_mode,
        w4a4: 0,
        dmix_bn256: false,
        dmix_res: 0,
        dmr_bm64: false,
        dmix_stripe: BN_WIDE,
        dmix_slab: 0,
        dmix_chunk_m: 0,
        dmix_l2: 0,
        dmw: 0,
        shared: gs.shared(),
        g_bf16: false,
        bias_mode: 0,
        swiglu_lim: lim_bits,
        dmix_topk: 0,
        dmix_gn: 0,
        dmix_evict: 0,
        tile_m,
        max_tiles,
        units: tree.units,
        sort_blocks,
        min_blocks: u(tune.min_blocks()),
        group_m: gu_gm,
        rows: gs.rows,
        n: gs.n(),
        k: gs.k(),
        count: gs.count(),
        stride: gs.n(),
        offset: 0,
        repeat: gs.repeat,
    };
    let mut dmix = GroupedMx4 {
        fused: false,
        relu2: false,
        relu2_flags: 0,
        gu_q: false,
        gu_bn96: 0,
        planar: ds.planar,
        r2w: false,
        sorted_x: true,
        x_mode: 0,
        swiglu_lim: 0,
        group_m: u(tune.group_m()),
        n: ds.n(),
        k: ds.k(),
        stride: ds.n(),
        repeat: 1,
        ..gu
    };
    dmix.apply_dmix(
        &tune,
        &ds,
        sm121,
        (dmix_res, dm_bm64, dmix_stripe, dmw),
        (
            m.x_rows,
            target.rows,
            m.top_k,
            m.g_bf16,
            bias.map_or(0, |(_, b)| b),
        ),
    );
    push_routed_drafts(
        tree,
        &mut drafts,
        (&up, &ds, &m),
        (gu, dmix),
        (sh, mid_words),
        (bias, &tune),
    );
    Some(drafts)
}

fn match_add_mix(tree: &Tree, at: T, out_form: &'static dyn Stored) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    if node.term != Term::Stage(Stage::Add) || node.args.len() != 2 {
        return None;
    }
    let (a, b, elems) = (node.args[0], node.args[1], tree.elements(at));
    for (mix, other) in [(a, b), (b, a)] {
        let oform = tree.node(other).form;
        if mix == other || tree.root(mix) || !plain_float(oform) || tree.elements(other) != elems {
            continue;
        }
        let bias = Some((other, if oform.name() == "bf16" { 2 } else { 1 }));
        if let Some(d) = match_routed_ffn(tree, mix, out_form, bias)
            .or_else(|| match_down_mix(tree, mix, out_form, bias))
        {
            return Some(d);
        }
    }
    None
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let out_form = tree.node(at).form;
    if !plain_float(out_form) {
        return None;
    }
    if let Some(d) = match_add_mix(tree, at, out_form)
        .or_else(|| match_routed_ffn(tree, at, out_form, None))
        .or_else(|| match_fused(tree, at, out_form))
        .or_else(|| match_relu2(tree, at, out_form))
        .or_else(|| match_down_mix(tree, at, out_form, None))
    {
        return Some(d);
    }
    let site = match_pick(tree, at, 64)?;
    Some(build_drafts(tree, &site, out_form, None, 0.0, None, None))
}

cuda_rule!("cuda_grouped_mx4", propose);
