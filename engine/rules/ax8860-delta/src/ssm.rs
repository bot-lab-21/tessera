//! Selective state-space lowering rule for the NPU.

use crate::{MAX_SLOTS, Stream, WIDTH_STEP, compile_commit, scan_setup, shrink_fit, stream_draft};
use tessera_ax8860_axk::{Axk, Const, IDS_AXK, LACKS};
use tessera_lower::{Draft, T, Tree, plan_target};
use tessera_sites::Ssm;

static KERNEL: Axk = Axk::including(include_str!("ssm.axk"), &[("ids.axk", IDS_AXK)]);

tessera_lower::knob_table! {
    kernel "ax8860_ssm" as SsmTune;
    tile_hd = 64, knob 16..=1024;
    seg_heads = 16, knob 1..=1024;
    row_tile = 8, knob 1..=1024;
    core_heads = 4, knob 1..=1024;
    max_cores = 4, knob 1..=4;
}

fn f32_word(v: f32) -> i32 {
    v.to_bits().cast_signed()
}

fn build_step_table(
    seqs: usize,
    batch: usize,
    step_rows: usize,
    strides: [usize; 7],
) -> Option<Vec<i32>> {
    let passes = batch / step_rows;
    let total_rows = seqs.checked_mul(passes + 1)?;
    let mut words = Vec::with_capacity(total_rows * 16);
    for s in 0..seqs {
        for p in 0..passes {
            let r = s * batch + p * step_rows;
            let next_off = (s * (passes + 1) + p + 1).checked_mul(64)?;
            for &st in &strides {
                let off = r.checked_mul(st)?;
                words.push(i32::try_from(off).ok()?);
            }
            words.push(i32::try_from(next_off).ok()?);
            words.push(f32_word(r as f32));
            words.extend([0; 7]);
        }
        words.extend([0; 15]);
        words.push(1);
    }
    Some(words)
}

fn build_consts(
    ragged: bool,
    seqs: usize,
    batch: usize,
    chunk_t: usize,
    strides: [usize; 7],
    state_slot_bytes: usize,
) -> Option<Vec<(&'static str, Const)>> {
    let fast_seqs = if ragged { 1 } else { seqs };
    let fast_steps = if ragged && batch == 1 {
        vec![0; 16]
    } else {
        build_step_table(fast_seqs, batch, chunk_t, strides)?
    };
    let gen_steps = if ragged && batch >= 2 {
        build_step_table(1, batch, 1, strides)?
    } else {
        vec![0; 16]
    };
    let mut slot_offs = Vec::with_capacity(seqs * 8);
    let mut slot_nums = Vec::with_capacity(seqs * 8);
    if ragged {
        for s in 0..seqs {
            let off = s.checked_mul(state_slot_bytes)?;
            slot_offs.push(i32::try_from(off).ok()?);
            slot_offs.extend([0; 7]);
            slot_nums.push(f32_word(s as f32));
            slot_nums.extend([0; 7]);
        }
    } else {
        slot_offs.extend([0; 8]);
        slot_nums.extend([0; 8]);
    }
    let mut out_offs = Vec::with_capacity(batch * 8);
    if ragged && batch >= 2 {
        for r in 0..batch {
            let off = r.checked_mul(strides[5])?;
            out_offs.push(i32::try_from(off).ok()?);
            out_offs.extend([0; 7]);
        }
    } else {
        out_offs.extend([0; 8]);
    }
    let all_b = batch.next_multiple_of(16);
    let (mut pad_ramp, mut prev_ramp, mut nz_mask) =
        (vec![0i32; all_b], vec![0i32; all_b], vec![0i32; all_b]);
    if ragged && batch >= 2 {
        prev_ramp[0] = f32_word(-1.0);
        nz_mask[0] = f32_word(1.0);
        for r in batch..all_b {
            pad_ramp[r] = f32_word((r - batch + 1) as f32);
            prev_ramp[r] = f32_word((r - batch) as f32);
        }
    }
    // Offset 0 zeroes bytes. Offset 512 preserves bytes.
    let mut mask_tbl = vec![0i32; 256];
    for k in 0..128i32 {
        mask_tbl[128 + k as usize] = (2 * k) | ((2 * k + 1) << 16);
    }
    let mut bit_off_tbl = vec![0i32; 128];
    bit_off_tbl[0] = 512 << 16;
    let m0 = vec![f32_word(1.0), 0, 0, 0, 0, 0, 0, 0];
    let m1 = vec![0, f32_word(1.0), 0, 0, 0, 0, 0, 0];
    let m2 = vec![0, 0, f32_word(1.0), 0, 0, 0, 0, 0];
    Some(vec![
        ("fast_steps", Const::Words(fast_steps)),
        ("gen_steps", Const::Words(gen_steps)),
        ("slot_offs", Const::Words(slot_offs)),
        ("out_offs", Const::Words(out_offs)),
        ("slots_lim", Const::Value(seqs as f32)),
        ("slot_nums", Const::Words(slot_nums)),
        ("pad_ramp", Const::Words(pad_ramp)),
        ("prev_ramp", Const::Words(prev_ramp)),
        ("nz_mask", Const::Words(nz_mask)),
        ("mask_tbl", Const::Words(mask_tbl)),
        ("bit_off_tbl", Const::Words(bit_off_tbl)),
        ("lane0_mask", Const::Words(m0)),
        ("lane1_mask", Const::Words(m1)),
        ("lane2_mask", Const::Words(m2)),
    ])
}

struct SsmBuild {
    ragged: bool,
    seqs: usize,
    batch: usize,
    strides: [usize; 7],
    state_slot_bytes: usize,
    tile_hd: usize,
    row_tile: usize,
    seg_heads: usize,
}

/// The kernel, and its passes for each sequence.
fn compile_ssm(
    tree: &Tree,
    params: &[(&'static str, usize)],
    b: &SsmBuild,
) -> Option<(&'static str, usize)> {
    shrink_fit(b.tile_hd, b.seg_heads, |hd, sh| {
        let mut p = params.to_vec();
        p.extend([("tile_hd", hd), ("seg_heads", sh)]);
        let try_rt = |rt: usize| {
            let consts =
                build_consts(b.ragged, b.seqs, b.batch, rt, b.strides, b.state_slot_bytes)?;
            let (text, got) = KERNEL.largest_with(tree, &p, &consts, "row_tile", rt)?;
            (got == rt).then_some((text, b.batch / rt))
        };
        // Reject infeasible tile pairs in one compile.
        let fallback = try_rt(1)?;
        let mut rt = b.row_tile.min(b.batch).max(1);
        while rt > 1 {
            if let Some(built) = try_rt(rt) {
                return Some(built);
            }
            rt /= 2;
        }
        Some(fallback)
    })
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if tree.lanes != 16 {
        return None;
    }
    let site: Ssm = tree.site(at)?;
    let batch = site.rows.most();
    if site.seqs == 0
        || batch == 0
        || site.heads == 0
        || site.groups == 0
        || site.state_dim == 0
        || site.head_dim == 0
        || !site.heads.is_multiple_of(site.groups)
        || (site.state.is_some() && batch >= MAX_SLOTS)
    {
        return None;
    }
    let tune = SsmTune::at(&tree.knobs, plan_target(tree, batch));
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
    let elem = |flag: usize| if flag == 1 { 4 } else { 2 };
    let strides = [
        site.heads
            .checked_mul(site.head_dim)?
            .checked_mul(elem(setup.flags[0]))?,
        site.groups
            .checked_mul(site.state_dim)?
            .checked_mul(elem(setup.flags[1]))?,
        site.groups
            .checked_mul(site.state_dim)?
            .checked_mul(elem(setup.flags[2]))?,
        site.heads.checked_mul(elem(setup.flags[3]))?,
        site.heads.checked_mul(elem(setup.flags[4]))?,
        site.heads
            .checked_mul(site.head_dim)?
            .checked_mul(elem(setup.flags[5]))?,
        4,
    ];
    let state_slot_bytes = site
        .heads
        .checked_mul(site.state_dim)?
        .checked_mul(site.head_dim)?
        .checked_mul(4)?;

    let base = [
        ("n_cores", setup.cores),
        ("ragged", usize::from(setup.ragged)),
        ("slots", site.seqs),
        ("batch", batch),
        ("heads", site.heads),
        ("groups", site.groups),
        ("ns", site.state_dim),
        ("hd", site.head_dim),
        ("fp32_x", setup.flags[0]),
        ("fp32_b", setup.flags[1]),
        ("fp32_c", setup.flags[2]),
        ("fp32_dec", setup.flags[3]),
        ("fp32_dt", setup.flags[4]),
        ("fp32_out", setup.flags[5]),
        ("copy_state", setup.copy_state),
    ];
    let build = SsmBuild {
        ragged: setup.ragged,
        seqs: site.seqs,
        batch,
        strides,
        state_slot_bytes,
        tile_hd: tune
            .tile_hd()
            .min(site.head_dim.next_multiple_of(WIDTH_STEP)),
        row_tile: tune.row_tile().min(batch),
        seg_heads: tune
            .seg_heads()
            .min(site.heads.div_ceil(setup.cores))
            .max(1),
    };
    let (text, passes) = compile_ssm(tree, &base, &build)?;
    let commit_text = compile_commit(base, 14, setup.keeping, |p| {
        compile_ssm(tree, p, &build).map(|(text, _)| text)
    })?;

    let out_len = setup.rows_total * site.heads * site.head_dim;
    let work = setup.rows_total * site.heads * site.state_dim * site.head_dim * 5;
    Some(stream_draft(
        tree,
        Stream {
            name: "ax8860_ssm",
            text,
            commit_text,
            keeping: setup.keeping,
            sizes: vec![
                site.seqs,
                batch,
                site.heads,
                site.groups,
                site.state_dim,
                site.head_dim,
            ],
            work,
            passes,
            inputs: site.reads.to_vec(),
            state: site.state,
            out: tree.node(at).form,
            out_len,
        },
    ))
}

tessera_lower::rule!("ax8860_ssm", propose, lacks = LACKS);
