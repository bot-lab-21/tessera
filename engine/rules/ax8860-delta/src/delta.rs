//! Gated DeltaNet lowering rule for AX8860P.

use crate::{Stream, WIDTH_STEP, compile_commit, scan_setup, shrink_fit, stream_draft};
use tessera_ax8860_axk::{Axk, Const, IDS_AXK, LACKS};
use tessera_graph::Op;
use tessera_lower::{Draft, T, Term, Tree, plan_target};
use tessera_sites::Delta;

static KERNEL: Axk = Axk::including(include_str!("delta.axk"), &[("ids.axk", IDS_AXK)]);

tessera_lower::knob_table! {
    kernel "ax8860_delta" as DeltaTune;
    tile_dv = 128, knob 16..=1024;
    row_tile = 16, knob 1..=1024;
    seg_heads = 4, knob 1..=1024;
    chunk_t = 64, knob 16..=64;
    core_heads = 4, knob 1..=1024;
    max_cores = 4, knob 1..=4;
}

fn compile_wy(
    tree: &Tree,
    params: &[(&'static str, usize)],
    consts: &[(&'static str, Const)],
    batch: usize,
    max_chunk: usize,
) -> Option<&'static str> {
    for c in [64usize, 32, 16] {
        if c <= max_chunk && batch.is_multiple_of(c) {
            let mut p = params.to_vec();
            p.extend([
                ("wy", 1),
                ("tile_dv", 128),
                ("seg_heads", 1),
                ("chunk_t", c),
            ]);
            if let Some((text, _)) = KERNEL.largest_with(tree, &p, consts, "row_tile", 1) {
                return Some(text);
            }
        }
    }
    None
}

fn compile_delta(
    tree: &Tree,
    params: &[(&'static str, usize)],
    consts: &[(&'static str, Const)],
    tile_dv: usize,
    row_tile: usize,
    seg_heads: usize,
) -> Option<&'static str> {
    shrink_fit(tile_dv, seg_heads, |dv, sh| {
        let mut p = params.to_vec();
        p.extend([
            ("wy", 0),
            ("tile_dv", dv),
            ("seg_heads", sh),
            ("chunk_t", 16),
        ]);
        KERNEL
            .largest_with(tree, &p, consts, "row_tile", row_tile)
            .map(|(text, _)| text)
    })
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let Term::Op(Op::Delta(cfg)) = &node.term else {
        return None;
    };
    if cfg.tree {
        return None;
    }
    let site: Delta = tree.site(at)?;
    let batch = site.rows.most();
    if site.seqs == 0
        || batch == 0
        || site.heads == 0
        || site.kv_heads == 0
        || site.key_width == 0
        || site.width == 0
        || site.householder == 0
        || !site.heads.is_multiple_of(site.kv_heads)
        || !site.scale.is_finite()
    {
        return None;
    }
    let tune = DeltaTune::at(&tree.knobs, plan_target(tree, batch));
    let setup = scan_setup(
        tree,
        site.reads,
        at,
        site.state,
        [
            site.seqs,
            batch,
            site.heads,
            tune.core_heads(),
            tune.max_cores(),
        ],
    )?;
    let consts = [("scale", Const::Value(site.scale))];
    let base = [
        ("n_cores", setup.cores),
        ("ragged", usize::from(setup.ragged)),
        ("slots", site.seqs),
        ("batch", batch),
        ("heads", site.heads),
        ("kv_heads", site.kv_heads),
        ("dk", site.key_width),
        ("dv", site.width),
        ("hh", site.householder),
        ("vec_decay", usize::from(site.vector_decay)),
        ("fp32_q", setup.flags[0]),
        ("fp32_k", setup.flags[1]),
        ("fp32_v", setup.flags[2]),
        ("fp32_g", setup.flags[3]),
        ("fp32_b", setup.flags[4]),
        ("fp32_out", setup.flags[5]),
        ("copy_state", setup.copy_state),
    ];

    let wy_ok = !setup.ragged
        && !site.vector_decay
        && site.householder == 1
        && site.key_width == 128
        && site.width == 128
        && batch >= 16;
    let tile_dv = tune.tile_dv().min(site.width.next_multiple_of(WIDTH_STEP));
    let row_tile = tune.row_tile().min(batch);
    let h_own = site.heads.div_ceil(setup.cores);
    let seg_heads = tune.seg_heads().min(h_own).max(1);

    let text = if wy_ok {
        compile_wy(tree, &base, &consts, batch, tune.chunk_t())
            .or_else(|| compile_delta(tree, &base, &consts, tile_dv, row_tile, seg_heads))?
    } else {
        compile_delta(tree, &base, &consts, tile_dv, row_tile, seg_heads)?
    };
    let commit_text = compile_commit(base, 16, setup.keeping, |p| {
        compile_delta(tree, p, &consts, tile_dv, row_tile, seg_heads)
    })?;

    let work =
        setup.rows_total * site.heads * site.key_width * site.width * (2 + 4 * site.householder);
    Some(stream_draft(
        tree,
        Stream {
            name: "ax8860_delta",
            text,
            commit_text,
            keeping: setup.keeping,
            sizes: vec![site.seqs, batch, site.heads, site.key_width, site.width],
            work,
            passes: 1,
            inputs: site.reads.to_vec(),
            state: site.state,
            out: node.form,
            out_len: site.out(),
        },
    ))
}

tessera_lower::rule!("ax8860_delta", propose, lacks = LACKS);
