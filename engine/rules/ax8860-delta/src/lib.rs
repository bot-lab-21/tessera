//! NPU rules for causal depthwise conv, gated delta, and SSM.

mod conv;
mod delta;
mod ssm;

use tessera_ax8860_axk::{AxKernel, Const, KeptKernel, KeptOut, fp32_flag, pick_cores};
use tessera_lower::form::{F32_FORM, Load as Stored};
use tessera_lower::{Draft, Keeping, Read, T, Tree};

pub(crate) const BEAT_BYTES: usize = 32;
pub(crate) const WIDTH_STEP: usize = 16;
pub(crate) const MAX_SLOTS: usize = 1 << 23;
pub(crate) const SCAN_LOOP_AXK: &str = include_str!("scan_loop.axk");

pub(crate) fn f32_word(v: f32) -> i32 {
    v.to_bits().cast_signed()
}

/// Largest chunk size leaving under 16 tail rows.
pub(crate) fn pick_chunk(batch: usize, max_chunk: usize) -> Option<usize> {
    [64usize, 32, 16]
        .into_iter()
        .find(|&c| c <= max_chunk && c <= batch && batch % c < 16)
}

/// 16-word step descriptor table for `segment until` loops.
pub(crate) fn step_table(
    seqs: usize,
    batch: usize,
    step_rows: usize,
    strides: [usize; 7],
) -> Option<Vec<i32>> {
    let passes = batch / step_rows;
    let total = seqs.checked_mul(passes + 1)?;
    let mut out = vec![0i32; total * 16];
    for s in 0..seqs {
        for p in 0..passes {
            let idx = s * (passes + 1) + p;
            let base = idx * 16;
            let row = s * batch + p * step_rows;
            for (k, &st) in strides.iter().enumerate() {
                out[base + k] = i32::try_from(row.checked_mul(st)?).ok()?;
            }
            out[base + 7] = i32::try_from((idx + 1).checked_mul(64)?).ok()?;
            out[base + 8] = f32_word(row as f32);
            let next_row = (p * step_rows + step_rows).min(batch - 1);
            out[base + 9] = i32::try_from((s * batch + next_row).checked_mul(4)?).ok()?;
        }
        out[(s * (passes + 1) + passes) * 16 + 15] = 1;
    }
    Some(out)
}

/// Shared slot, row, and byte-mask tables for `segment until`.
pub(crate) fn scan_loop_consts(
    seqs: usize,
    slot_stride: usize,
    batch: usize,
    out_stride: usize,
    ragged: bool,
    gen_loop: bool,
) -> Option<Vec<(&'static str, Const)>> {
    let mut slot_offs = Vec::with_capacity(seqs * 8);
    let mut slot_nums = Vec::with_capacity(seqs * 8);
    if ragged {
        for s in 0..seqs {
            let off = s.checked_mul(slot_stride)?;
            slot_offs.push(i32::try_from(off).ok()?);
            slot_offs.extend([0; 7]);
            if gen_loop {
                slot_nums.extend([f32_word(s as f32); 8]);
            }
        }
    } else {
        slot_offs.extend([0; 8]);
    }
    if slot_nums.is_empty() {
        slot_nums.extend([0; 8]);
    }
    let mut out_offs = Vec::with_capacity(if gen_loop { batch * 8 } else { 8 });
    if ragged && gen_loop && batch >= 2 {
        for r in 0..batch {
            let off = r.checked_mul(out_stride)?;
            out_offs.push(i32::try_from(off).ok()?);
            out_offs.extend([0; 7]);
        }
    } else {
        out_offs.extend([0; 8]);
    }
    // Offset 0 zeroes bytes. Offset 512 preserves bytes.
    let mut mask_tbl = vec![0i32; 256];
    for k in 0..128i32 {
        mask_tbl[128 + k as usize] = (2 * k) | ((2 * k + 1) << 16);
    }
    let mut bit_off_tbl = vec![0i32; 128];
    bit_off_tbl[0] = 512 << 16;
    let mut byte_bf16 = vec![0i32; 128];
    for (k, word) in byte_bf16.iter_mut().enumerate() {
        let lo = ((2 * k) as f32).to_bits() >> 16;
        let hi = ((2 * k + 1) as f32).to_bits() >> 16;
        *word = (lo | (hi << 16)).cast_signed();
    }
    Some(vec![
        ("slot_offs", Const::Words(slot_offs)),
        ("slot_nums", Const::Words(slot_nums)),
        ("out_offs", Const::Words(out_offs)),
        ("mask_tbl", Const::Words(mask_tbl)),
        ("bit_off_tbl", Const::Words(bit_off_tbl)),
        ("byte_bf16", Const::Words(byte_bf16)),
    ])
}

/// Validated I/O forms and state metadata for scan rules.
pub(crate) struct ScanSetup {
    pub flags: [usize; 6],
    pub ragged: bool,
    pub keeping: Option<Keeping>,
    pub copy_state: usize,
    pub cores: usize,
    pub rows_total: usize,
}

pub(crate) fn scan_setup(
    tree: &Tree,
    reads: [T; 5],
    out: T,
    state: Option<(u32, [T; 2])>,
    [seqs, batch, heads, core_heads, max_cores]: [usize; 5],
) -> Option<ScanSetup> {
    let forms = reads.map(|t| tree.node(t).form);
    let flags = [
        fp32_flag(forms[0])?,
        fp32_flag(forms[1])?,
        fp32_flag(forms[2])?,
        fp32_flag(forms[3])?,
        fp32_flag(forms[4])?,
        fp32_flag(tree.node(out).form)?,
    ];
    if let Some((_, [sl, pos])) = state
        && (seqs >= MAX_SLOTS
            || tree.node(sl).form.name() != "u32"
            || tree.node(pos).form.name() != "u32")
    {
        return None;
    }
    let ragged = state.is_some();
    let keeping = state.map(|_| tree.keeping());
    let copy_state = usize::from(keeping == Some(Keeping::Peeks));
    let cores = pick_cores(heads, core_heads, max_cores);
    let rows_total = if ragged { batch } else { seqs * batch };
    Some(ScanSetup {
        flags,
        ragged,
        keeping,
        copy_state,
        cores,
        rows_total,
    })
}

/// Compiles the commit variant when `keeping == Some(Keeping::Peeks)`.
pub(crate) fn compile_commit<const N: usize>(
    base: [(&'static str, usize); N],
    copy_idx: usize,
    keeping: Option<Keeping>,
    mut compile: impl FnMut(&[(&'static str, usize)]) -> Option<&'static str>,
) -> Option<Option<&'static str>> {
    if keeping != Some(Keeping::Peeks) {
        return Some(None);
    }
    let mut commit_p = base;
    commit_p[copy_idx].1 = 0;
    Some(Some(compile(&commit_p)?))
}

/// Rejects infeasible tiles at `rt=1`, then halves `row_tile` down.
pub(crate) fn fit_row_tile<R>(
    row_tile: usize,
    batch: usize,
    mut try_rt: impl FnMut(usize) -> Option<R>,
) -> Option<R> {
    let fallback = try_rt(1)?;
    let mut rt = row_tile.min(batch).max(1);
    while rt > 1 {
        if let Some(built) = try_rt(rt) {
            return Some(built);
        }
        rt /= 2;
    }
    Some(fallback)
}

/// Computes per-row tensor strides and state slot size in bytes.
pub(crate) fn scan_strides(
    counts: [usize; 6],
    flags: [usize; 6],
    slot_elems: [usize; 3],
) -> Option<([usize; 7], usize)> {
    let mut strides = [4usize; 7];
    for i in 0..6 {
        let elem = if flags[i] == 1 { 4 } else { 2 };
        strides[i] = counts[i].checked_mul(elem)?;
    }
    let slot = slot_elems[0]
        .checked_mul(slot_elems[1])?
        .checked_mul(slot_elems[2])?
        .checked_mul(4)?;
    Some((strides, slot))
}

/// Halves tile and segment sizes until `fit` builds.
pub(crate) fn shrink_fit<R>(
    tile: usize,
    seg: usize,
    mut fit: impl FnMut(usize, usize) -> Option<R>,
) -> Option<R> {
    let mut t = tile.next_multiple_of(WIDTH_STEP);
    while t >= WIDTH_STEP {
        let mut s = seg.max(1);
        loop {
            if let Some(text) = fit(t, s) {
                return Some(text);
            }
            if s == 1 {
                break;
            }
            s /= 2;
        }
        t = (t / 2 / WIDTH_STEP) * WIDTH_STEP;
    }
    None
}

/// A streaming kernel with optional ragged kept state.
pub(crate) struct Stream {
    pub name: &'static str,
    pub text: &'static str,
    pub commit_text: Option<&'static str>,
    pub keeping: Option<Keeping>,
    pub sizes: Vec<usize>,
    pub work: usize,
    /// Times that each segment with `until` runs.
    pub passes: usize,
    pub inputs: Vec<T>,
    /// Kept state index with its slot and position nodes.
    pub state: Option<(u32, [T; 2])>,
    pub out: &'static dyn Stored,
    pub out_len: usize,
}

pub(crate) fn stream_draft(tree: &Tree, s: Stream) -> Vec<Draft> {
    let mut reads: Vec<Read> = s.inputs.iter().copied().map(Read::Node).collect();
    let mut read_forms: Vec<&'static dyn Stored> =
        s.inputs.iter().map(|&t| tree.node(t).form).collect();
    let mut writes = vec![s.out];
    if let Some((idx, [sl, pos])) = s.state {
        reads.extend([Read::Node(sl), Read::Node(pos), Read::Kept(idx)]);
        read_forms.extend([tree.node(sl).form, tree.node(pos).form, F32_FORM]);
        writes.push(F32_FORM);
    }
    let base = AxKernel {
        name: s.name,
        text: s.text,
        sizes: s.sizes,
        work: s.work,
        reads: read_forms,
        writes,
    };
    let kernel = KeptKernel {
        base,
        kept_out: s.keeping.map_or(KeptOut::None, KeptOut::Single),
        skip_tail: 0,
        passes: s.passes.into(),
        commit_text: s.commit_text,
    };
    vec![Draft::new(kernel, reads, s.out_len)]
}
