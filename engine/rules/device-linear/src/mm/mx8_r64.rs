//! Small-batch 32x64 and 64x64 native MXFP8 lowering and dispatch.

use super::mx8::{Mx8SkTune, Mx8Tune, draft_mx8};
use super::*;

/// The r64 MX8 split, then its wide variant.
pub(super) const R64_KS: SplitK = SplitK::new(32, 0, [4, 4], 48);
pub(super) const R64_WIDE_KS: SplitK = SplitK::new(128, 32, [6, 9], 160);

pub(super) fn r64_smem(m: usize, use_k128: bool) -> usize {
    let bm = if m <= 32 { 32 } else { 64 };
    let sw = if use_k128 { 2 * 64 * 36 } else { 64 * 132 };
    (sw + 2 * bm * 32 + 2 * bm) * 4
}

pub(super) fn r64_is_k512(k: usize, ks: usize) -> bool {
    k.is_multiple_of(512) && ((k / 256) / ks).is_multiple_of(2)
}

pub(super) fn mx8_mm_entry(
    planar: bool,
    r64: bool,
    bm32: bool,
    sk: bool,
    k512: bool,
) -> &'static str {
    macro_rules! pfx {
        ($p:literal; $($s:literal),+) => {[$(concat!($p, $s)),+]};
    }
    const TAB: [[&str; 10]; 2] = [
        pfx!("tessera_mm_mxfp8_"; "mx8", "mx8_sk", "r64_mx8_k256", "r64_mx8",
             "r64_mx8_k256_sk", "r64_mx8_sk", "r32_mx8_k256", "r32_mx8",
             "r32_mx8_k256_sk", "r32_mx8_sk"),
        pfx!("tessera_mm_mxfp8p_"; "mx8", "mx8_sk", "r64_mx8_k256", "r64_mx8",
             "r64_mx8_k256_sk", "r64_mx8_sk", "r32_mx8_k256", "r32_mx8",
             "r32_mx8_k256_sk", "r32_mx8_sk"),
    ];
    let idx = if !r64 {
        usize::from(sk)
    } else {
        2 + usize::from(bm32) * 4 + usize::from(sk) * 2 + usize::from(k512)
    };
    TAB[usize::from(planar)][idx]
}

pub(super) fn r64_eligible(tree: &Tree, at: T, site: &MmSite, epi: &Epi) -> bool {
    !site.x_mx8
        && tree.compute_at(at) == Compute::Bf16
        && site.m > 16
        && site.m <= 64
        && site.n >= 256
        && site.k.is_multiple_of(256)
        && !epi.y_mx8
        && !epi.o_mx8
        && !has_bias2(epi.mode)
        && epilogue::code(epi.mode) != EPI_BIAS_ADD
}

fn mx8_planar_site(tree: &Tree, mat: T) -> Option<MmSite> {
    let MatmulBase {
        x,
        w,
        m,
        n,
        k,
        x_bf16,
        x_f16,
        x_mx8,
        form,
    } = check_mm_base_f16(tree, mat, false, 1)?.ok()?;
    if m < 2
        || x_f16
        || form.name() != "mxfp8p"
        || !n.is_multiple_of(16)
        || !k.is_multiple_of(256)
        || super::flat_gather_yield(tree, mat, m)
    {
        return None;
    }
    Some(MmSite {
        x,
        w,
        m,
        n,
        k,
        ks: 1,
        kind: MmKind::Mxfp8,
        min_blocks: None,
        prep_min_blocks: None,
        reduce_min_blocks: None,
        evict: None,
        rms_eps: None,
        x_bf16,
        x_f16,
        x_mx8,
        w8a16: false,
        i4_n64: false,
        form,
        x_pairs: false,
        exact_f32_x: false,
        sliced_exact: tree.node(mat).args[1] != w && tree.compute_at(mat) == Compute::Exact,
    })
}

fn mx8_r64_site<const WIDE: bool>(tree: &Tree, mat: T) -> Option<MmSite> {
    let mut site = mm_site(tree, mat).or_else(|| mx8_planar_site(tree, mat))?;
    if !matches!(site.form.name(), "mxfp8" | "mxfp8p")
        || site.x_mx8
        || tree.compute_at(mat) != Compute::Bf16
        || !(17..=64).contains(&site.m)
        || site.n < 256
        || !site.k.is_multiple_of(256)
    {
        return None;
    }
    let target = crate::plan_target(tree, site.m);
    let mx = Mx8Tune::at(&tree.knobs, target);
    let chunks = site.k / 256;
    let base = site.n.div_ceil(64) * site.m.div_ceil(64);
    let ks = R64_KS.ks(chunks, base);
    site.ks = if WIDE {
        let w = R64_WIDE_KS.ks(chunks, base);
        (w > ks).then_some(w)?
    } else {
        ks
    };
    site.min_blocks = mx.r64_min_blocks().map(|v| v as u32);
    site.prep_min_blocks = mx.prep_min_blocks().map(|v| v as u32);
    site.reduce_min_blocks = Mx8SkTune::at(&tree.knobs, target)
        .reduce_min_blocks()
        .map(|v| v as u32);
    site.evict = mx.evict().map(|v| v as u32);
    Some(site)
}

fn draft_r64_mx8<const WIDE: bool>(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, epi) = match_cuda_site(tree, at, mx8_r64_site::<WIDE>)?;
    if epi.y_mx8 || epi.o_mx8 || has_bias2(epi.mode) || epilogue::code(epi.mode) == EPI_BIAS_ADD {
        return None;
    }
    let mx = Mx8Tune::at(&tree.knobs, crate::plan_target(tree, site.m));
    Some(draft_mx8(
        site,
        epi,
        true,
        mx.r64_s512_odd() != 0,
        mx.r64_smem_epi() != 0,
    ))
}

pub(crate) fn propose_r64_mx8(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    draft_r64_mx8::<false>(tree, at)
}

pub(crate) fn propose_r64_mx8_wide(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    draft_r64_mx8::<true>(tree, at)
}
