//! Compressed KV cache append (`Op::CacheComp`) rule for the NPU.

use crate::{ATTEND_INCLUDES, BEAT_BYTES};
use tessera_ax8860_axk::{AxKernel, Axk, Const, KeptKernel, KeptOut, LACKS, fp32_flag, pick_cores};
use tessera_graph::Op;
use tessera_lower::form::{kv_read, plain};
use tessera_lower::{Draft, Keeping, Read, T, Term, Tree, plan_target};

static KERNEL: Axk = Axk::including(include_str!("cache_comp.axk"), ATTEND_INCLUDES);

tessera_lower::knob_table! {
    kernel "ax8860_cache_comp" as CacheCompTune;
    // Rows of one pass per core.
    row_tile = 64, knob 1..=u32::MAX as u64;
    // Minimum rows to split across cores.
    core_rows = 8, knob 1..=1024;
    // Maximum cores for one launch.
    max_cores = 4, knob 1..=4;
}

/// Builds a beat-aligned fp32 ramp `0..n` for `sdma.words`.
pub(crate) fn ramp_words(n: usize) -> Vec<i32> {
    let len = n.max(8).div_ceil(8) * 8;
    let mut words = vec![0i32; len * 8];
    for i in 0..len {
        words[i * 8] = (i as f32).to_bits() as i32;
    }
    words
}

fn compile_tile(
    tree: &Tree,
    base: &[(&'static str, usize)],
    max_tile: usize,
) -> Option<(&'static str, usize)> {
    let mut tile = max_tile.max(1);
    while tile > 0 {
        let ramp_n = tile.max(8).div_ceil(8) * 8;
        let mut params = base.to_vec();
        params.push(("ramp_n", ramp_n));
        let consts = [("ramp_words", Const::Words(ramp_words(ramp_n)))];
        if let Some(hit) = KERNEL.largest_with(tree, &params, &consts, "row_tile", tile) {
            return Some(hit);
        }
        tile /= 2;
    }
    None
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let Term::Op(Op::CacheComp(cfg)) = &node.term else {
        return None;
    };
    let [src, slots, pos] = node.args[..] else {
        return None;
    };
    if tree.node(slots).form.name() != "u32" || tree.node(pos).form.name() != "u32" {
        return None;
    }
    let src_n = tree.node(src);
    let &[batch, dim] = &src_n.shape[..] else {
        return None;
    };
    let ratio = cfg.ratio as usize;
    if batch == 0 || dim == 0 || ratio == 0 || !dim.is_multiple_of(ratio) {
        return None;
    }
    let (_, layout, context) = tree.kept_layout(cfg.kept)?;
    if layout.name() != "dense" || context == 0 || !context.is_multiple_of(ratio) {
        return None;
    }
    let seqs = *tree.fixed_kept(cfg.kept)?.first()?;
    if seqs == 0 {
        return None;
    }
    let src_form = plain(src_n.form);
    let kept_form = kv_read(tree.kept_row_form(cfg.kept));
    let (fs, fk, ft) = (
        fp32_flag(src_form)?,
        fp32_flag(kept_form)?,
        fp32_flag(node.form)?,
    );
    if !src_form.bytes(dim).is_multiple_of(BEAT_BYTES)
        || !kept_form.bytes(dim).is_multiple_of(BEAT_BYTES)
    {
        return None;
    }
    let tune = CacheCompTune::at(&tree.knobs, plan_target(tree, batch));
    let mut cores = if batch < 4 {
        1
    } else {
        pick_cores(batch, tune.core_rows(), tune.max_cores())
    };
    let make_params = |nc: usize| {
        [
            ("n_cores", nc),
            ("slots", seqs),
            ("context", context),
            ("batch", batch),
            ("dim", dim),
            ("ratio", ratio),
            ("fp32_src", fs),
            ("fp32_kept", fk),
            ("fp32_tok", ft),
        ]
    };
    let max_tile = tune.row_tile().min(batch.div_ceil(cores)).max(1);
    let text = if let Some((t, _)) = compile_tile(tree, &make_params(cores), max_tile) {
        t
    } else if cores > 1 {
        cores = 1;
        compile_tile(tree, &make_params(1), tune.row_tile().min(batch))?.0
    } else {
        return None;
    };
    let elems = batch * dim;
    let kernel = KeptKernel {
        base: AxKernel {
            name: "ax8860_cache_comp",
            text,
            sizes: vec![seqs, batch, dim, ratio, cores],
            work: elems,
            reads: vec![
                src_form,
                tree.node(slots).form,
                tree.node(pos).form,
                kept_form,
            ],
            writes: vec![node.form, kept_form],
        },
        kept_out: KeptOut::Single(Keeping::Stores),
        skip_tail: 0,
        passes: 1.into(),
        commit_text: None,
    };
    let reads = [
        Read::Node(src),
        Read::Node(slots),
        Read::Node(pos),
        Read::Kept(cfg.kept),
    ];
    Some(vec![Draft::new(kernel, reads, 1)])
}

tessera_lower::rule!("ax8860_cache_comp", propose, lacks = LACKS);
