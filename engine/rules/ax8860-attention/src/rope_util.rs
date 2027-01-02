//! Shared RoPE tables and loop helpers.

use tessera_ax8860_axk::{AxKernel, Axk, Const, KeptKernel, KeptOut};
use tessera_lower::form::Load as Stored;
use tessera_lower::{Draft, T, Tree};

/// Active cores in `1..=4` and launch core count.
pub(crate) fn core_split(rows: usize, core_rows: usize, max_cores: usize) -> (usize, usize) {
    let active = if rows >= core_rows {
        rows.min(max_cores).clamp(1, 4)
    } else {
        1
    };
    let n_cores = if active > 1 { 4 } else { 1 };
    (active, n_cores)
}

/// Checks if byte offsets fit exact fp32 integers.
pub(crate) fn exact_offset(rows: usize, stride: usize) -> bool {
    let Some(bytes) = rows.checked_mul(stride) else {
        return false;
    };
    let odd = stride >> stride.trailing_zeros();
    bytes <= i32::MAX as usize && rows.saturating_mul(odd) < (1 << 23)
}

/// Shared `.axk` RoPE trig and swap helpers (`include "rope_common.axk"`).
pub(crate) const ROPE_COMMON_AXK: &str = include_str!("rope_common.axk");

/// Base-256 RoPE turn constants for adjacent or halves pairs.
pub(crate) fn turn_words(
    rope: usize,
    pad: usize,
    turned: usize,
    theta: f32,
    halves: bool,
) -> Vec<i32> {
    if rope == 0 {
        return vec![0; 8];
    }
    let half = rope / 2;
    let mut words = vec![0i32; 6 * pad];
    for p in 0..half.min(turned) {
        let freq = f64::from(1.0f32 / theta.powf((2 * p) as f32 / rope as f32));
        let half_turn = freq / std::f64::consts::TAU;
        let (c0, c1) = if halves {
            (p, p + half)
        } else {
            (2 * p, 2 * p + 1)
        };
        for d in 0..3 {
            let scaled = half_turn * f64::from(1u32 << (8 * d));
            let hi = (scaled.fract() as f32) as f64;
            let lo = (scaled.fract() - hi) as f32;
            let (b_hi, b_lo) = ((hi as f32).to_bits() as i32, lo.to_bits() as i32);
            words[d * pad + c0] = b_hi;
            words[d * pad + c1] = b_hi;
            words[(3 + d) * pad + c0] = b_lo;
            words[(3 + d) * pad + c1] = b_lo;
        }
    }
    words
}

/// Packs a 128-row bf16 swap matrix for RoPE pairs.
pub(crate) fn swap_words(rope: usize, pad: usize, halves: bool) -> Vec<i32> {
    if rope == 0 {
        return vec![0; 8];
    }
    let half = rope / 2;
    let mut bf16s = vec![0u16; 128 * pad];
    let pos_one = (1.0f32.to_bits() >> 16) as u16;
    let neg_one = ((-1.0f32).to_bits() >> 16) as u16;
    for p in 0..half {
        let (c0, c1) = if halves {
            (p, p + half)
        } else {
            (2 * p, 2 * p + 1)
        };
        bf16s[c0 * pad + c1] = neg_one;
        bf16s[c1 * pad + c0] = pos_one;
    }
    pack_bf16_words(&bf16s)
}

/// Packs a 128-row bf16 matrix that duplicates each column twice.
pub(crate) fn dup_words(half: usize) -> Vec<i32> {
    let mut bf16s = vec![0u16; 128 * half];
    let one = (1.0f32.to_bits() >> 16) as u16;
    for p in 0..half {
        bf16s[(2 * p) * half + p] = one;
        bf16s[(2 * p + 1) * half + p] = one;
    }
    pack_bf16_words(&bf16s)
}

fn pack_bf16_words(bf16s: &[u16]) -> Vec<i32> {
    let mut words = Vec::with_capacity(bf16s.len() / 2);
    for &[a, b] in bf16s.as_chunks::<2>().0 {
        words.push((u32::from(a) | (u32::from(b) << 16)) as i32);
    }
    words
}

/// Packed bf16 lookup table for unsigned bytes 0..256.
pub(crate) fn byte_bf16_words() -> Vec<i32> {
    let mut bf16s = [0u16; 256];
    for (i, slot) in bf16s.iter_mut().enumerate() {
        *slot = ((i as f32).to_bits() >> 16) as u16;
    }
    pack_bf16_words(&bf16s)
}

/// Step table `[cores, max_passes + 1, 8]` for RoPE loops.
pub(crate) fn rope_step_table(
    cores: usize,
    batch: usize,
    row_tile: usize,
    strides: [usize; 3],
) -> Option<(Vec<i32>, usize)> {
    let max_passes = batch.div_ceil(cores) / row_tile;
    let stride_entries = max_passes + 1;
    let mut out = vec![0i32; cores.checked_mul(stride_entries)?.checked_mul(8)?];
    for c in 0..cores {
        let start = c * batch / cores;
        let own = (c + 1) * batch / cores - start;
        let passes = own / row_tile;
        for p in 0..passes {
            let idx = c * stride_entries + p;
            let base = idx * 8;
            let row = start + p * row_tile;
            for (k, &st) in strides.iter().enumerate() {
                out[base + k] = i32::try_from(row.checked_mul(st)?).ok()?;
            }
            out[base + 3] = i32::try_from((idx + 1).checked_mul(32)?).ok()?;
        }
        out[(c * stride_entries + passes) * 8 + 7] = 1;
    }
    Some((out, max_passes))
}

/// Compiles a RoPE kernel with optional `segment until` block loop.
pub(crate) fn compile_rope_loop(
    kernel: &Axk,
    tree: &Tree,
    base: &[(&'static str, usize)],
    consts: &[(&'static str, Const)],
    tile_param: &'static str,
    [cores, batch, row_tile, loop_blocks]: [usize; 4],
    strides: [usize; 3],
) -> Option<(&'static str, usize)> {
    let own = batch.div_ceil(cores);
    let mut cap = own.min(row_tile).max(1);
    loop {
        let passes = own.div_ceil(cap);
        let tile = own.div_ceil(passes);
        let use_loop = own / tile >= loop_blocks;
        let step_data = if use_loop {
            rope_step_table(cores, batch, tile, strides)
        } else {
            None
        };
        let (loop_flag, max_passes, steps) = match step_data {
            Some((words, mp)) => (1usize, mp, words),
            None => (0usize, 1usize, vec![0i32; 8]),
        };
        let mut c = consts.to_vec();
        c.push(("step_words", Const::Words(steps)));
        let mut p = base.to_vec();
        p.extend([
            ("use_loop", loop_flag),
            ("max_passes", max_passes),
            (tile_param, tile),
        ]);
        if let Some(text) = kernel.exact_with(tree, &p, &c) {
            return Some((text, if loop_flag == 1 { max_passes } else { 1 }));
        }
        if tile == 1 {
            return None;
        }
        cap = tile / 2;
    }
}

/// Parameters for lowering a looped RoPE kernel.
pub(crate) struct RopeSpec<'a> {
    pub(crate) name: &'static str,
    pub(crate) base: &'a [(&'static str, usize)],
    pub(crate) consts: &'a [(&'static str, Const)],
    pub(crate) tile_param: &'static str,
    pub(crate) shape: [usize; 3],
    pub(crate) loop_cfg: [usize; 4],
    pub(crate) reads: Vec<&'static dyn Stored>,
    pub(crate) out_form: &'static dyn Stored,
    pub(crate) from: Vec<T>,
}

/// Compiles a RoPE kernel and builds its lowered draft.
pub(crate) fn build_rope_draft(kernel: &Axk, tree: &Tree, spec: RopeSpec<'_>) -> Option<Draft> {
    let [batch, heads, width] = spec.shape;
    let hw = heads.checked_mul(width)?;
    let strides = [spec.reads[0].bytes(hw), 4, spec.out_form.bytes(hw)];
    let (text, passes) = compile_rope_loop(
        kernel,
        tree,
        spec.base,
        spec.consts,
        spec.tile_param,
        spec.loop_cfg,
        strides,
    )?;
    let len = batch.checked_mul(hw)?;
    let base_k = AxKernel {
        name: spec.name,
        text,
        sizes: vec![batch, heads, width],
        work: len,
        reads: spec.reads,
        writes: vec![spec.out_form],
    };
    if passes > 1 {
        let wrapped = KeptKernel {
            base: base_k,
            kept_out: KeptOut::None,
            skip_tail: 0,
            passes,
            commit_text: None,
        };
        Some(Draft::new(wrapped, spec.from, len))
    } else {
        Some(Draft::new(base_k, spec.from, len))
    }
}
