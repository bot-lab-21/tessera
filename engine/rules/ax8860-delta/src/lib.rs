//! NPU rules for causal depthwise conv, gated delta, and SSM.

mod conv;
mod delta;
mod ssm;

use tessera_ax8860_axk::{AxKernel, KeptKernel, KeptOut, fp32_flag, pick_cores};
use tessera_lower::form::{F32_FORM, Load as Stored};
use tessera_lower::{Draft, Keeping, Read, T, Tree};

pub(crate) const BEAT_BYTES: usize = 32;
pub(crate) const WIDTH_STEP: usize = 16;
pub(crate) const MAX_SLOTS: usize = 1 << 23;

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
        passes: s.passes,
        commit_text: s.commit_text,
    };
    vec![Draft::new(kernel, reads, s.out_len)]
}
