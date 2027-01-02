//! Gated delta lowering rule for the NPU.

use crate::{
    MAX_SLOTS, SCAN_LOOP_AXK, Stream, WIDTH_STEP, f32_word, fit_row_tile, pick_chunk,
    scan_loop_consts, scan_setup, scan_strides, shrink_fit, step_table, stream_draft,
};
use tessera_ax8860_axk::{Axk, Const, IDS_AXK, INT_MATH_AXK, LACKS};
use tessera_graph::Op;
use tessera_lower::{Draft, Keeping, T, Term, Tree, plan_target};
use tessera_sites::Delta;

static KERNEL: Axk = Axk::including(
    include_str!("delta.axk"),
    &[
        ("ids.axk", IDS_AXK),
        ("int_math.axk", INT_MATH_AXK),
        ("scan_loop.axk", SCAN_LOOP_AXK),
        ("delta_fast.axk", include_str!("delta_fast.axk")),
        ("delta_wy.axk", include_str!("delta_wy.axk")),
        ("delta_multi.axk", include_str!("delta_multi.axk")),
    ],
);

tessera_lower::knob_table! {
    kernel "ax8860_delta" as DeltaTune;
    tile_dv = 128, knob 16..=1024;
    row_tile = 16, knob 1..=1024;
    seg_heads = 4, knob 1..=1024;
    ring_heads = 8, knob 1..=8;
    chunk_t = 64, knob 16..=64;
    wy_heads = 4, knob 1..=4;
    core_heads = 4, knob 1..=1024;
    max_cores = 4, knob 1..=4;
    fast_seq_max = 5, knob 1..=16;
    dist_batch_max = 128, knob 1..=u32::MAX as u64;
    unroll_fallback = 1, knob 0..=1;
}

struct DeltaBuild {
    ragged: bool,
    seqs: usize,
    batch: usize,
    scale: f32,
    slot_stride: usize,
    strides: [usize; 7],
    dv: usize,
    rows: usize,
    seg_heads: usize,
    ring_heads: usize,
    wy_heads: usize,
    fast_seq: bool,
    dist_one: bool,
    unroll_fallback: bool,
}

impl DeltaBuild {
    fn from_site(tree: &Tree, at: T, site: &Delta) -> Option<(Self, crate::ScanSetup)> {
        let batch = site.rows.most();
        let dims = [
            site.seqs,
            batch,
            site.heads,
            site.kv_heads,
            site.key_width,
            site.width,
            site.householder,
        ];
        if dims.contains(&0)
            || !site.heads.is_multiple_of(site.kv_heads)
            || !site.scale.is_finite()
            || (site.state.is_some() && batch >= MAX_SLOTS)
        {
            return None;
        }
        let tune = DeltaTune::at(&tree.knobs, plan_target(tree, batch));
        let core_cfg = [
            site.seqs,
            batch,
            site.heads,
            tune.core_heads(),
            tune.max_cores(),
        ];
        let setup = scan_setup(tree, site.reads, at, site.state, core_cfg)?;
        let g_cols = if site.vector_decay { site.key_width } else { 1 };
        let (strides, slot_stride) = scan_strides(
            [
                site.kv_heads.checked_mul(site.key_width)?,
                site.kv_heads
                    .checked_mul(site.householder)?
                    .checked_mul(site.key_width)?,
                site.heads
                    .checked_mul(site.householder)?
                    .checked_mul(site.width)?,
                site.heads.checked_mul(g_cols)?,
                site.heads.checked_mul(site.householder)?,
                site.heads.checked_mul(site.width)?,
            ],
            setup.flags,
            [site.heads, site.key_width, site.width],
        )?;
        let h_own = site.heads.div_ceil(setup.cores);
        let wy_heads = [4usize, 2, 1]
            .into_iter()
            .find(|&w| w <= tune.wy_heads().min(h_own).max(1))
            .unwrap_or(1);
        let bf16_io = setup.flags[0] == 0 && setup.flags[1] == 0 && setup.flags[2] == 0;
        let conv_shape = bf16_io
            && site.householder == 1
            && site.key_width <= 128
            && site.width <= 128
            && site.key_width.is_multiple_of(WIDTH_STEP)
            && site.width.is_multiple_of(WIDTH_STEP);
        let dv = tune.tile_dv().min(site.width.next_multiple_of(WIDTH_STEP));
        let full_dv = dv >= site.width;
        let fast_seq = setup.ragged
            && conv_shape
            && full_dv
            && !site.vector_decay
            && batch >= 2
            && batch <= tune.fast_seq_max();
        let dist_one = setup.ragged
            && conv_shape
            && full_dv
            && site.seqs >= 2
            && batch >= 2
            && batch <= site.seqs
            && batch <= tune.dist_batch_max();
        let build = Self {
            ragged: setup.ragged,
            seqs: site.seqs,
            batch,
            scale: site.scale,
            slot_stride,
            strides,
            dv,
            rows: tune.row_tile().min(batch),
            seg_heads: tune.seg_heads().min(h_own).max(1),
            ring_heads: tune.ring_heads().min(h_own).max(1),
            wy_heads,
            fast_seq,
            dist_one,
            unroll_fallback: tune.unroll_fallback() != 0,
        };
        Some((build, setup))
    }
}

fn wy_block_tables(chunk: usize) -> (Vec<i32>, Vec<i32>) {
    let stages = chunk.trailing_zeros() as usize;
    let mut blk = Vec::with_capacity(stages * chunk * 8);
    let mut odd = Vec::with_capacity(stages * chunk * 8);
    for k in 0..stages {
        let s = 1usize << k;
        for i in 0..chunk {
            blk.push(f32_word((i / s) as f32));
            blk.extend([0; 7]);
            odd.push(f32_word(((i / s) % 2) as f32));
            odd.extend([0; 7]);
        }
    }
    (blk, odd)
}

fn delta_consts(
    b: &DeltaBuild,
    fast_step: usize,
    wy_chunk: Option<usize>,
    gen_loop: bool,
) -> Option<Vec<(&'static str, Const)>> {
    let mut consts = scan_loop_consts(
        b.seqs,
        b.slot_stride,
        b.batch,
        b.strides[5],
        b.ragged,
        gen_loop,
    )?;
    consts.push(("scale", Const::Value(b.scale)));
    let fast_seqs = if b.ragged { 1 } else { b.seqs };
    let fast_steps = if b.ragged && b.batch == 1 {
        vec![0; 16]
    } else {
        step_table(fast_seqs, b.batch, fast_step, b.strides)?
    };
    let gen_steps = if b.ragged && (gen_loop || b.dist_one) && b.batch > 1 {
        step_table(1, b.batch, 1, b.strides)?
    } else {
        vec![0; 16]
    };
    let (wy_blk, wy_odd) = match wy_chunk {
        Some(c) => wy_block_tables(c),
        None => (vec![0; 8], vec![0; 8]),
    };
    consts.extend([
        ("fast_steps", Const::Words(fast_steps)),
        ("gen_steps", Const::Words(gen_steps)),
        ("wy_blk", Const::Words(wy_blk)),
        ("wy_odd", Const::Words(wy_odd)),
    ]);
    Some(consts)
}

fn compile_wy_fwd(
    tree: &Tree,
    params: &[(&'static str, usize)],
    b: &DeltaBuild,
    chunk: usize,
) -> Option<(&'static str, usize)> {
    let consts = delta_consts(b, chunk, Some(chunk), false)?;
    for wh in [4usize, 2, 1] {
        if wh > b.wy_heads {
            continue;
        }
        let mut p = params.to_vec();
        p.extend([
            ("wy", 1),
            ("wy_ragged", 0),
            ("fast_seq", 0),
            ("dist_one", 0),
            ("loop_gen", 0),
            ("tile_dv", b.dv),
            ("seg_heads", 1),
            ("ring_heads", 1),
            ("chunk_t", chunk),
            ("wy_heads", wh),
        ]);
        if let Some((text, _)) = KERNEL.largest_with(tree, &p, &consts, "row_tile", 1) {
            return Some((text, b.batch / chunk));
        }
    }
    None
}

fn compile_wy_ragged(
    tree: &Tree,
    params: &[(&'static str, usize)],
    b: &DeltaBuild,
    chunk: usize,
    gen_loop: bool,
) -> Option<(&'static str, usize)> {
    let consts = delta_consts(b, chunk, Some(chunk), gen_loop)?;
    let rt = if gen_loop { 1 } else { b.rows };
    for wh in [4usize, 2, 1] {
        if wh > b.wy_heads {
            continue;
        }
        let mut p = params.to_vec();
        p.extend([
            ("wy", 0),
            ("wy_ragged", 1),
            ("fast_seq", 0),
            ("dist_one", usize::from(b.dist_one)),
            ("loop_gen", usize::from(gen_loop)),
            ("tile_dv", b.dv),
            ("seg_heads", b.seg_heads),
            ("ring_heads", b.ring_heads),
            ("chunk_t", chunk),
            ("wy_heads", wh),
            ("row_tile", rt),
        ]);
        if let Some(text) = KERNEL.exact_with(tree, &p, &consts) {
            return Some((text, b.batch / chunk));
        }
        if !gen_loop {
            break;
        }
    }
    None
}

fn compile_seq(
    tree: &Tree,
    params: &[(&'static str, usize)],
    b: &DeltaBuild,
    gen_loop: bool,
) -> Option<(&'static str, usize)> {
    let mut rings = vec![b.ring_heads];
    for r in [4usize, 2, 1] {
        if r < b.ring_heads {
            rings.push(r);
        }
    }
    for rh in rings {
        if let Some(hit) = shrink_fit(b.dv, b.seg_heads, |dv, sh| {
            let full_dv = dv >= b.dv;
            let mut p = params.to_vec();
            p.extend([
                ("wy", 0),
                ("wy_ragged", 0),
                ("fast_seq", usize::from(b.fast_seq && full_dv)),
                ("dist_one", usize::from(b.dist_one && full_dv)),
                ("loop_gen", usize::from(gen_loop)),
                ("tile_dv", dv),
                ("seg_heads", sh),
                ("ring_heads", rh),
                ("chunk_t", 16),
                ("wy_heads", 1),
            ]);
            fit_row_tile(b.rows, b.batch, |rt| {
                let consts = delta_consts(b, rt, None, gen_loop)?;
                let (text, got) = KERNEL.largest_with(tree, &p, &consts, "row_tile", rt)?;
                (got == rt).then_some((text, b.batch.div_ceil(rt)))
            })
        }) {
            return Some(hit);
        }
    }
    None
}

fn compile_delta(
    tree: &Tree,
    params: &[(&'static str, usize)],
    b: &DeltaBuild,
    wy_chunk: Option<usize>,
    force_loop: bool,
) -> Option<(&'static str, usize, bool)> {
    let try_unroll = !force_loop && b.unroll_fallback;
    if let Some(c) = wy_chunk {
        if !b.ragged {
            if let Some((text, passes)) = compile_wy_fwd(tree, params, b, c) {
                return Some((text, passes, false));
            }
        } else {
            if try_unroll && let Some((text, passes)) = compile_wy_ragged(tree, params, b, c, false)
            {
                return Some((text, passes, false));
            }
            if let Some((text, passes)) = compile_wy_ragged(tree, params, b, c, true) {
                return Some((text, passes, true));
            }
        }
    }
    if b.ragged
        && b.batch > 1
        && try_unroll
        && let Some((text, passes)) = compile_seq(tree, params, b, false)
    {
        return Some((text, passes, false));
    }
    let (text, passes) = compile_seq(tree, params, b, true)?;
    Some((text, passes, true))
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if tree.lanes != 16 {
        return None;
    }
    let node = tree.node(at);
    let Term::Op(Op::Delta(cfg)) = &node.term else {
        return None;
    };
    if cfg.tree {
        return None;
    }
    let site: Delta = tree.site(at)?;
    let (build, setup) = DeltaBuild::from_site(tree, at, &site)?;
    let batch = build.batch;
    let tune = DeltaTune::at(&tree.knobs, plan_target(tree, batch));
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

    let bf16_io = setup.flags[0] == 0 && setup.flags[1] == 0 && setup.flags[2] == 0;
    let wy_shape = bf16_io
        && site.householder == 1
        && site.key_width <= 128
        && site.width <= 128
        && site.key_width.is_multiple_of(WIDTH_STEP)
        && site.width.is_multiple_of(WIDTH_STEP)
        && batch >= 16;
    let wy_chunk = wy_shape
        .then(|| pick_chunk(batch, tune.chunk_t()))
        .flatten();

    let (text, passes, gen_loop) = compile_delta(tree, &base, &build, wy_chunk, false)?;
    let commit_text = if setup.keeping == Some(Keeping::Peeks) {
        let mut commit = base;
        commit[16].1 = 0;
        Some(compile_delta(tree, &commit, &build, wy_chunk, gen_loop)?.0)
    } else {
        None
    };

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
            passes,
            inputs: site.reads.to_vec(),
            state: site.state,
            out: node.form,
            out_len: site.out(),
        },
    ))
}

tessera_lower::rule!("ax8860_delta", propose, lacks = LACKS);
