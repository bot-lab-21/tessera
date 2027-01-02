//! Fused CUDA decode 2-projection ReLU^2 rotated trellis MoE.

mod down;
mod tune;

use crate::relu2::{Scales, group_draft, match_relu2_chain, whole_experts};
use down::Relu2DecDown;
use tessera_cuda_rocm_trellis::{
    dtr_needs, match_mix, parse_rows, parse_trellis, prefill_min_rows,
};
use tessera_cuda_trellis_moe::relu2_defers;
use tessera_device::io::{BLOCK, THREADS, x_accepts};
use tessera_device::trellis_form::{global_experts, is_k2_form, max_tiles, meta_len};
use tessera_device::{cuda_rule, f32_only, sm_arch};
use tessera_graph::Order;
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Draft, Kernel, Launch, Load, Platform, Read, Shape, Source, Step, T, Tree,
    form::Load as Stored,
};
use tessera_sites::Coded;

const MOE_RELU2: &str = include_str!("decode.cu");
/// Headers the decode kernel files include.
pub(crate) const DEC_LOCAL: &[(&str, &str)] = &[
    crate::RELU2_COMMON,
    ("dispatch.cuh", include_str!("dispatch.cuh")),
    ("shared.cuh", include_str!("shared.cuh")),
    ROWSET,
];
/// The row-set layout header.
pub(crate) const ROWSET: (&str, &str) = ("rowset.cuh", include_str!("rowset.cuh"));
const ROWS: &str = include_str!("rows.cu");
pub(super) const DEC_BM: usize = 8;
/// A row chunk's words: 128 activations, then their live map.
const ROW_REC: usize = 132;
/// Output columns a thread block of the row kernel finishes.
pub(super) const ROW_SPAN: usize = 2048;

const DEC_UP_K2_SMEM_12K: usize = (1024 + 2 * 1024) * 4;
const DEC_UP_K2_SMEM: usize = (2048 + 2 * 1024) * 4;
const DEC_UP2_K2_SMEM: usize = (2048 + 4 * 1024) * 4;
const DEC_UP_K3_SMEM: usize = (1024 + 2 * 1536) * 4 + 48;
const DEC_UP_GEN_SMEM: usize = (1024 + 2 * 2048) * 4 + 48;
pub(super) const DEC_DN_K2_SMEM: usize = (2 * 1024 + 1024) * 4;
pub(super) const DEC_DN2_K2_SMEM: usize = (4 * 1024 + 2048) * 4;
pub(super) const DEC_DN_K3_SMEM: usize = (2 * 1536 + 2 * 512) * 4 + 32;
pub(super) const DEC_DN_GEN_SMEM: usize = (2 * 2048 + 2 * 512) * 4 + 32;

pub(super) const R2_GROUPED: u32 = 1 << 0;
const R2_X_BF16: u32 = 1 << 1;
const R2_HAS_SIGNS_IN: u32 = 1 << 2;
const R2_SIGNS_IN_BF16: u32 = 1 << 3;
const R2_X_ROUND_BF16: u32 = 1 << 4;
pub(super) const R2_BM4: u32 = 1 << 8;
pub(super) const R2_ROW_DOWN: u32 = 1 << 11;
const R2_ROW_ALL: u32 = 1 << 12;

pub(super) const R2_HAS_SIGNS_OUT: u32 = 1 << 1;
pub(super) const R2_SIGNS_OUT_BF16: u32 = 1 << 2;
pub(super) const R2_OUT_BF16: u32 = 1 << 3;
pub(super) const R2_MIX_W_BF16: u32 = 1 << 6;
const R2_DOWN_Y_BF16: u32 = 1 << 7;

tessera_device::device_module!(
    pub(crate) moe_relu2_source,
    pub(crate) moe_relu2_source_with = Cuda(
        "moe_relu2.kernel",
        MOE_RELU2,
        DEC_LOCAL
    )
);

tessera_device::device_module!(
    row_source,
    pub(super) row_source_with = Cuda("moe_relu2_rows.kernel", ROWS, DEC_LOCAL)
);

use tune::DecodeRelu2Tune;

/// True when `m` fits the decode row cap.
pub(crate) fn decode_allows(tree: &Tree, m: &crate::relu2::Relu2Chain, target: Target<'_>) -> bool {
    let tune = DecodeRelu2Tune::at(&tree.knobs, target);
    if m.row_in {
        return m.x_rows <= tune.row_max_rows();
    }
    let explicit_max = tree
        .knobs
        .lookup_at("picked_trellis_relu2_decode", "max_rows", &target)
        .is_some();
    let is_k2 = m.ubook == 1 && m.uk2 == 4 && m.dbook == 1 && m.dk2 == 4;
    let k2_rpe = tune.k2_max_rows_per_expert();
    if !explicit_max && is_k2 && k2_rpe > 0 {
        let whole = whole_experts(tree, m.down_reads[1], m.down.count);
        let pre_min = prefill_min_rows(tree, m.total_rows, whole);
        return m.total_rows <= whole.saturating_mul(k2_rpe) && m.total_rows < pre_min;
    }
    let cap = if !explicit_max && !is_k2 {
        tune.max_rows().min(tune.gen_max_rows())
    } else {
        tune.max_rows()
    };
    m.x_rows <= cap && m.total_rows < m.pre_min
}

fn active_slot_count(tree: &Tree, weight: T, count: usize, max_slots: usize) -> usize {
    tree.share(weight)
        .map(|share| {
            let whole = if share.axis == 0 {
                share.whole
            } else {
                share.outer_axis.map_or(count, |[_, _, w]| w)
            };
            if whole > count {
                (max_slots * count).div_ceil(whole)
            } else {
                max_slots
            }
        })
        .unwrap_or(max_slots)
}

fn split_k_choices(
    hidden: usize,
    chunks: usize,
    active_slots: usize,
    total_rows: usize,
    grouped: bool,
    knob_sk: usize,
) -> Vec<usize> {
    let blk_per = hidden / BLOCK;
    if blk_per <= 1 {
        return vec![1];
    }
    if knob_sk > 0 {
        return vec![knob_sk.min(blk_per)];
    }
    let active_base = chunks * active_slots;
    if grouped {
        if total_rows > 192 || blk_per < 8 {
            return vec![1];
        }
        let sk = if active_base <= 1024 && blk_per >= 12 {
            3
        } else if total_rows <= 160 && active_base * 2 <= 2560 {
            2
        } else {
            1
        };
        return vec![sk.min(blk_per)];
    }
    if active_base <= 256 && blk_per >= 12 {
        return vec![3usize.min(blk_per)];
    }
    let mut ways = vec![1usize];
    for sk in [2usize, 3, 4, 6, 8] {
        if sk <= blk_per && active_base * sk <= 1024 {
            ways.push(sk);
        }
    }
    ways
}

/// Down site at `at`: width, book, and row-read flag.
pub(crate) fn down_site(tree: &Tree, at: T) -> Option<(Coded, Vec<T>, [u32; 2], bool)> {
    if let Some((down, reads)) = Coded::find_capped(tree, at, BLOCK) {
        let (k2, book) = parse_trellis(&down)?;
        return Some((down, reads, [k2, book], false));
    }
    let (down, reads) = Coded::find_rows(tree, at, BLOCK)?;
    let book = parse_rows(down.form.name())?;
    Some((down, reads, [0, book], true))
}

pub(super) fn btab_words(flags: u32, bm: usize) -> usize {
    if (flags & R2_ROW_DOWN) != 0 {
        ROW_REC
    } else if (flags & R2_GROUPED) == 0 {
        64
    } else if bm == 4 {
        256
    } else {
        512
    }
}

fn dec_blk_macro(book: u32, k2: u32) -> &'static str {
    if is_k2_form(k2, book) {
        return "R2_DEC_GEN_BLK";
    }
    match (book, k2) {
        (1, 4) => "R2_DEC_K2_BLK",
        (1 | 2, 6) => "R2_DEC_K3_BLK",
        _ => "R2_DEC_GEN_BLK",
    }
}

fn read_min_blocks(tune: &DecodeRelu2Tune, book: u32, k2: u32) -> Option<usize> {
    if is_k2_form(k2, book)
        && let Some(v) = tune.k2_gen_min_blocks()
    {
        return Some(v);
    }
    match dec_blk_macro(book, k2) {
        "R2_DEC_K2_BLK" => tune.k2_min_blocks(),
        "R2_DEC_K3_BLK" => tune.k3_min_blocks(),
        _ => tune.gen_min_blocks(),
    }
}

#[derive(Clone, Copy, Debug, Hash)]
pub(super) struct DecOpts {
    pub(super) k2: u32,
    pub(super) book: u32,
    evict: Option<usize>,
    min_blocks: Option<usize>,
}

pub(super) fn push_tune_defs(defs: &mut Vec<(&'static str, usize)>, opts: DecOpts) {
    let spec_k2 = is_k2_form(opts.k2, opts.book) && matches!(opts.k2, 3 | 4 | 5 | 6 | 8 | 10 | 12);
    if spec_k2 {
        defs.extend([
            ("R2_ONLY_K2", opts.k2 as usize),
            ("R2_ONLY_BOOK", opts.book as usize),
        ]);
    }
    if let Some(v) = opts.evict {
        defs.push(("R2_DEC_EVICT", v));
    }
    if let Some(v) = opts.min_blocks {
        let val = if is_k2_form(opts.k2, opts.book) && !spec_k2 {
            v.min(2)
        } else {
            v
        };
        defs.push((dec_blk_macro(opts.book, opts.k2), val));
    }
}

pub(super) fn elem_bytes(bf16: bool) -> usize {
    if bf16 { 2 } else { 4 }
}

pub(super) fn ids_read_bytes(grouped: bool, total_rows: usize, count: usize, bm: usize) -> f64 {
    let words = if grouped {
        meta_len(total_rows, count, bm)
    } else {
        total_rows
    };
    (4 * words) as f64
}

pub(super) fn grid_launch(
    args: Vec<Arg>,
    across: usize,
    down: usize,
    threads: usize,
) -> Vec<Launch> {
    vec![Launch {
        args,
        shape: Shape::Grid {
            across,
            down,
            threads,
        },
    }]
}

pub(super) fn apply_r2_trip(factor: f64, load: &mut Load) {
    load.trip.fresh = 1.0;
    load.trip.shared = factor * 2.0;
    load.trip.held = 64.0;
}

const UP1_NAMES: [&str; 7] = [
    "r2c_dec_up_k2_mul1",
    "r2c_dec_up_k3_mul1",
    "r2c_dec_up_k4_mul1",
    "r2c_dec_up_k3_pmcgx",
    "r2c_dec_up_k4_pmcgx",
    "r2c_dec_up_gen",
    "r2c_dec_up_k2_gen",
];
const UP2_NAMES: [&str; 7] = [
    "r2c_dec_up2_k2_mul1",
    "r2c_dec_up2_k3_mul1",
    "r2c_dec_up2_k4_mul1",
    "r2c_dec_up2_k3_pmcgx",
    "r2c_dec_up2_k4_pmcgx",
    "r2c_dec_up2_gen",
    "r2c_dec_up2_k2_gen",
];
pub(super) fn dec_entry(
    book: u32,
    k2: u32,
    names: &[&'static str; 7],
    smems: [usize; 3],
) -> (&'static str, bool, usize) {
    if is_k2_form(k2, book) {
        return (names[6], true, smems[2]);
    }
    let (idx, smem) = match (book, k2) {
        (1, 4) => (0, smems[0]),
        (1, 6) => (1, smems[1]),
        (1, 8) => (2, smems[2]),
        (2, 6) => (3, smems[1]),
        (2, 8) => (4, smems[2]),
        _ => (5, smems[2]),
    };
    (names[idx], false, smem)
}

pub(super) fn k2_gen_smem(k2: u32, dual: bool) -> usize {
    if matches!(k2, 8 | 10 | 12) {
        return (1024 + 2 * 256 * k2 as usize) * 4;
    }
    if !matches!(k2, 3..=6) {
        return 20_480;
    }
    let wt = 256 * k2 as usize;
    let (btab, wbufs) = if dual { (2048, 4) } else { (1024, 2) };
    (btab + wbufs * wt) * 4
}

fn dec_up_entry(k: &Relu2DecUp) -> (&'static str, bool, usize) {
    let names = if k.dual_up { &UP2_NAMES } else { &UP1_NAMES };
    let grouped = (k.flags & R2_GROUPED) != 0;
    let k2_smem = if k.dual_up {
        DEC_UP2_K2_SMEM
    } else if !grouped {
        DEC_UP_K2_SMEM_12K
    } else {
        DEC_UP_K2_SMEM
    };
    let gen_smem = if is_k2_form(k.opts.k2, k.opts.book) {
        k2_gen_smem(k.opts.k2, k.dual_up)
    } else {
        DEC_UP_GEN_SMEM
    };
    dec_entry(
        k.opts.book,
        k.opts.k2,
        names,
        [k2_smem, DEC_UP_K3_SMEM, gen_smem],
    )
}

fn dec_up_source(k: &Relu2DecUp) -> Source {
    let (entry, k2_gen, _) = dec_up_entry(k);
    let mut defs = vec![("R2_ONLY_KIND", if k.dual_up { 4 } else { 1 })];
    let ungrouped = !k.dual_up && (k.flags & R2_GROUPED) == 0;
    if k2_gen {
        defs.push(("R2_ONLY_K2_GEN", 1));
    } else if ungrouped && k.opts.book == 1 && k.opts.k2 == 4 {
        defs.push(("R2_UP_BTAB", 1024));
    }
    if k.clamp_bits != 0 {
        defs.push(("R2_CLAMP_BITS", k.clamp_bits as usize));
    }
    push_tune_defs(&mut defs, k.opts);
    defs.extend(k.scales.def());
    moe_relu2_source_with(k.scales.entry(entry), defs)
}

/// Shared token, width, expert, and slot dimensions for decode stages.
#[derive(Clone, Copy, Debug, Hash)]
pub(super) struct DecDims {
    pub(super) rows: usize,
    pub(super) total_rows: usize,
    pub(super) ffn: usize,
    pub(super) count: usize,
    pub(super) max_slots: usize,
    pub(super) active_slots: usize,
}

/// Fused decode rotated trellis up projection, ReLU^2, and down prep.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_trellis_r2_dec_up",
    order = Order::PerConfig,
    source = dec_up_source(self),
    launches = dec_up_launches,
    load = dec_up_load,
    load_key = tessera_lower::load_key((
        self.dims,
        (self.hidden, self.repeat, self.split_k, self.dual_up, self.flags, self.clamp_bits, self.up_form.name(), self.opts, self.scales),
    )),
    sizes = [self.dims.rows, self.hidden, self.dims.ffn, self.split_k],
    work = self.dims.max_slots * self.hidden * self.dims.ffn,
    accepts = dec_up_accepts,
    emits = f32_only,
    needs = dtr_needs(dec_up_entry(self).2),
    unproven, pdl,
)]
struct Relu2DecUp {
    dims: DecDims,
    hidden: usize,
    repeat: usize,
    first: usize,
    split_k: usize,
    dual_up: bool,
    flags: u32,
    clamp_bits: u32,
    opts: DecOpts,
    scales: Scales,
    up_form: &'static dyn Stored,
    scale_firsts: [usize; 3],
}

fn dec_up_accepts(k: &Relu2DecUp, input: usize, form: &dyn Stored) -> bool {
    let has_sg = (k.flags & R2_HAS_SIGNS_IN) != 0;
    match input {
        0 => x_accepts((k.flags & R2_X_BF16) != 0, form),
        1 => form.name() == "u32",
        2 => form.name() == k.up_form.name(),
        3..=5 => k.scales.accepts(input - 3, form),
        6 if has_sg => x_accepts((k.flags & R2_SIGNS_IN_BF16) != 0, form),
        _ => false,
    }
}

fn dec_up_launches(k: &Relu2DecUp, step: &Step) -> Vec<Launch> {
    let has_sg = (k.flags & R2_HAS_SIGNS_IN) != 0;
    let chunks = k.dims.ffn / BLOCK;
    let across = if k.dual_up {
        chunks.div_ceil(2)
    } else {
        chunks * k.split_k
    };
    let part = if k.split_k > 1 {
        step.out_at(1)
    } else {
        step.out()
    };
    let cnt = if k.split_k > 1 {
        step.out_at(2)
    } else {
        step.out()
    };
    grid_launch(
        vec![
            step.read(0),
            step.read(1),
            step.read(2),
            Arg::at(step.reads[3], k.scale_firsts[0] * k.hidden),
            Arg::at(step.reads[4], k.scale_firsts[1] * k.dims.ffn),
            Arg::at(step.reads[5], k.scale_firsts[2] * k.dims.ffn),
            step.read(if has_sg { 6 } else { 0 }),
            step.out(),
            part,
            cnt,
            Arg::count(k.dims.total_rows),
            Arg::count(k.hidden),
            Arg::count(k.dims.ffn),
            Arg::count(k.dims.count),
            Arg::count(k.repeat),
            Arg::count(k.first),
            Arg::count(k.split_k),
            Arg::value(&k.opts.k2),
            Arg::value(&k.opts.book),
            Arg::value(&k.flags),
        ],
        across,
        k.dims.max_slots,
        THREADS,
    )
}

fn dec_up_load(k: &Relu2DecUp, _: usize) -> Option<Load> {
    let x_rows = k.dims.total_rows / k.repeat;
    let grouped = (k.flags & R2_GROUPED) != 0;
    let bm = if (k.flags & R2_BM4) != 0 { 4 } else { DEC_BM };
    let chunks = k.dims.ffn / BLOCK;
    let across = if k.dual_up {
        chunks.div_ceil(2)
    } else {
        chunks * k.split_k
    };
    let slots = k.dims.active_slots;
    let btab_bytes = (4 * slots * chunks * btab_words(k.flags, bm)) as f64;
    let mid_bytes = if k.split_k > 1 {
        (4 * k.split_k * slots * k.dims.ffn) as f64
    } else {
        0.0
    };
    let mut reads = vec![
        k.up_form.bytes(slots * k.hidden * k.dims.ffn) as f64,
        (elem_bytes((k.flags & R2_X_BF16) != 0) * x_rows * k.hidden) as f64,
        ids_read_bytes(grouped, k.dims.total_rows, k.dims.count, bm),
        k.scales.bytes(0, slots * k.hidden),
        k.scales.bytes(1, slots * k.dims.ffn),
        k.scales.bytes(2, slots * k.dims.ffn),
    ];
    if mid_bytes > 0.0 {
        reads.push(mid_bytes);
    }
    if (k.flags & R2_HAS_SIGNS_IN) != 0 {
        reads.push((elem_bytes((k.flags & R2_SIGNS_IN_BF16) != 0) * k.hidden) as f64);
    }
    let mut load = Load {
        threads: across * slots * THREADS,
        group: THREADS,
        trips: (k.hidden / BLOCK).div_ceil(k.split_k) as f64,
        reads,
        written: btab_bytes + mid_bytes,
        flight: 1024.0,
        group_bytes: dec_up_entry(k).2 as f64,
        ..Load::default()
    };
    apply_r2_trip(if k.dual_up { 1.5 } else { 1.0 }, &mut load);
    Some(load)
}

/// Fuses decode rotated trellis 2-projection ReLU^2 MoE stages.
fn propose_relu2_decode(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let mix = match_mix(tree, at);
    let m = match_relu2_chain(tree, mix.as_ref().map_or(at, |mx| mx.down_at), false)?;
    if let Some(mx) = &mix
        && (m.row_in || (m.down.n, m.down.rows) != (mx.out_dim, mx.rows * mx.k_top))
    {
        return None;
    }
    let out_rows = mix.as_ref().map_or(m.x_rows, |mx| mx.rows);
    let target = crate::plan_target(tree, out_rows);
    let tune = DecodeRelu2Tune::at(&tree.knobs, target);
    if mix.is_some() && tune.fuse_mix() == 0 {
        return None;
    }
    let k2_plain = m.clamp_bits == 0
        && (is_k2_form(m.uk2, m.ubook) || is_k2_form(m.dk2, m.dbook))
        && m.up.repeat > 1;
    let ex = global_experts(tree, m.down_reads[1], m.down.count);
    // A larger row chain goes to the dense row reader.
    if !decode_allows(tree, &m, target)
        || (mix.is_none()
            && !m.row_in
            && k2_plain
            && relu2_defers(tree, m.x_rows, m.total_rows, ex))
    {
        return None;
    }
    let tiles = m.x_rows >= tune.group_min_rows() && m.total_rows >= 4;
    let grouped = !m.row_in && tiles;
    // A row-form down keeps its own slots.
    let up_grouped = tiles && (!m.row_in || tune.row_group() > 0);
    let bm = match (up_grouped, tune.bm()) {
        (true, Some(4)) => 4,
        (true, Some(DEC_BM)) | (false, _) => DEC_BM,
        (true, _)
            if m.x_rows <= 4
                && max_tiles(m.total_rows, m.down.count, 4)
                    <= max_tiles(m.total_rows, m.down.count, DEC_BM) =>
        {
            4
        }
        _ => DEC_BM,
    };
    let evict = tune.evict();
    let dual_ob = !m.row_in && m.x_rows >= tune.dual_ob_min_rows();
    let smem_budget = if sm_arch(&tree.chip).is_some_and(|v| v < 80) {
        65_536
    } else {
        tree.group_bytes.max(98_304)
    };
    let blk_cap = |k2: u32, book: u32, dual: bool, v: Option<usize>| {
        v.map(|b| {
            if is_k2_form(k2, book) {
                b.min((smem_budget / k2_gen_smem(k2, dual)).max(1))
            } else {
                b
            }
        })
    };

    let flag = |on: bool, bit: u32| if on { bit } else { 0 };
    let mut base_up_flags = flag(m.x_bf16, R2_X_BF16) | m.act_flags;
    if let Some((_, sg_bf16)) = m.signs_in {
        base_up_flags |=
            R2_HAS_SIGNS_IN | flag(sg_bf16, R2_SIGNS_IN_BF16) | flag(m.up.x_bf16, R2_X_ROUND_BF16);
    }
    let (mix_k, out_bf16, out_len) = match &mix {
        Some(mx) => (mx.k_top as u16, mx.out_bf16, mx.rows * m.down.n),
        None => (0, m.down.y_bf16, m.total_rows * m.down.n),
    };
    let base_down_flags = flag(m.down.post == 1, R2_HAS_SIGNS_OUT)
        | flag(m.down.post == 1 && m.down.o_bf16, R2_SIGNS_OUT_BF16)
        | flag(out_bf16, R2_OUT_BF16)
        | flag(mix.as_ref().is_some_and(|mx| mx.w_bf16), R2_MIX_W_BF16)
        | flag(mix.is_some() && m.down.y_bf16, R2_DOWN_Y_BF16);

    let chunks = m.up.n / BLOCK;
    let raw_len = m.total_rows.checked_mul(m.down.n)?;
    let slots_of = |on: bool| {
        if on {
            max_tiles(m.total_rows, m.down.count, bm)
        } else {
            m.total_rows
        }
    };
    let (max_slots, dn_slots) = (slots_of(up_grouped), slots_of(grouped));
    let active_of = |n: usize| active_slot_count(tree, m.up_reads[1], m.down.count, n);
    let (active_slots, dn_active) = (active_of(max_slots), active_of(dn_slots));
    let grp_of = |on: bool| flag(on, R2_GROUPED | if bm == 4 { R2_BM4 } else { 0 });
    let row_flag = flag(m.row_in, R2_ROW_DOWN);
    let skips = m.row_in && m.x_rows <= tune.live_max_rows();
    let up_flags =
        base_up_flags | grp_of(up_grouped) | row_flag | flag(m.row_in && !skips, R2_ROW_ALL);
    let down_flags = base_down_flags | grp_of(grouped) | row_flag;
    let counters = max_slots.checked_mul(chunks)?;
    u32::try_from(counters).ok()?;
    // Row records stay one per slot.
    let btab_len = dn_slots
        .max(max_slots)
        .checked_mul(chunks)?
        .checked_mul(btab_words(up_flags, bm))?;

    let sm120_k3_nano_m1 = sm_arch(&tree.chip) == Some(120)
        && (m.x_rows, m.total_rows, m.down.count) == (1, 10, 512)
        && (m.up.k, m.up.n, m.uk2, m.ubook) == (768, 4096, 6, 3)
        && (m.down.n, m.dk2, m.dbook) == (768, 6, 3);
    let sm70_units = (sm_arch(&tree.chip) == Some(70))
        .then(|| Platform::preset("cuda", &tree.chip).map(|p| p.units))
        .flatten();
    let sm70_k2_split = sm70_units.is_some_and(|u| {
        (m.dk2, m.dbook) == (4, 3) && (m.down.n / BLOCK).saturating_mul(active_slots) < u
    });
    let mut up_split = tune.up_split_k();
    if (sm120_k3_nano_m1
        || sm70_units.is_some_and(|u| {
            !grouped && (m.uk2, m.ubook) == (4, 3) && chunks.saturating_mul(active_slots) >= 4 * u
        }))
        && up_split == 0
    {
        up_split = 1;
    }
    let dn_split = if !grouped && !dual_ob && matches!((m.dk2, m.dbook), (4 | 6, 3)) {
        let mut dn_split_log2 = tune.dn_split_n_log2();
        if (sm120_k3_nano_m1 || sm70_k2_split)
            && tree
                .knobs
                .lookup_at("picked_trellis_relu2_decode", "dn_split_n_log2", &target)
                .is_none()
        {
            dn_split_log2 = 3;
        }
        1 << dn_split_log2
    } else {
        1
    };
    let sk_ways = split_k_choices(
        m.up.k,
        chunks,
        active_slots,
        m.total_rows,
        up_grouped,
        up_split,
    );
    let dual_up = match tune.dual_up() {
        Some(v) => v != 0 && grouped && chunks >= 2,
        None => grouped && chunks >= 2 && (chunks >= 16 || (chunks / 2) * active_slots >= 96),
    };
    let raw_up_min_blocks = read_min_blocks(&tune, m.ubook, m.uk2);
    let dn_min_blocks = blk_cap(
        m.dk2,
        m.dbook,
        dual_ob,
        read_min_blocks(&tune, m.dbook, m.dk2),
    );
    let ways: Vec<(usize, bool)> = sk_ways
        .into_iter()
        .map(|sk| (sk, sk == 1 && dual_up))
        .collect();
    let multi = ways.len() > 1;
    let mut drafts = Vec::with_capacity(3 * ways.len());
    for (way, (sk, dual_up)) in ways.into_iter().enumerate() {
        let up_min_blocks = blk_cap(m.uk2, m.ubook, dual_up, raw_up_min_blocks);
        let mut local = 0usize;
        let ids_read = if up_grouped {
            let mut g = group_draft(
                [m.total_rows, m.down.count, m.down.first, bm],
                Read::Node(m.down_reads[2]),
                tune.group_min_blocks(),
                tune.group_warps(),
                &tree.chip,
            );
            if multi {
                g = g.choice(way);
            }
            drafts.push(g);
            local += 1;
            Read::Draft(0)
        } else {
            Read::Node(m.down_reads[2])
        };

        let up_idx = local;
        let mut up_reads = vec![
            Read::Node(m.x_in),
            ids_read,
            Read::Node(m.up_reads[1]),
            Read::Node(m.up_reads[3]),
            Read::Node(m.up_reads[4]),
            Read::Node(m.down_reads[3]),
        ];
        if let Some((sg_t, _)) = m.signs_in {
            up_reads.push(Read::Node(sg_t));
        }
        let up_dims = DecDims {
            rows: m.x_rows,
            total_rows: m.total_rows,
            ffn: m.up.n,
            count: m.down.count,
            max_slots,
            active_slots,
        };
        let mut up_draft = Draft::new(
            Relu2DecUp {
                dims: up_dims,
                hidden: m.up.k,
                repeat: m.up.repeat,
                first: m.down.first,
                scales: Scales::of(tree, &[m.up_reads[3], m.up_reads[4], m.down_reads[3]])?,
                scale_firsts: [m.up.su_first, m.up.sv_first, m.down.su_first],
                split_k: sk,
                dual_up,
                flags: up_flags,
                clamp_bits: m.clamp_bits,
                opts: DecOpts {
                    k2: m.uk2,
                    book: m.ubook,
                    evict,
                    min_blocks: up_min_blocks,
                },
                up_form: m.up.form,
            },
            up_reads,
            btab_len,
        );
        if sk > 1 {
            up_draft = up_draft
                .scratch(sk.checked_mul(m.total_rows)?.checked_mul(m.up.n)?)
                .counters(counters);
        }
        if multi {
            up_draft = up_draft.choice(way);
        }
        drafts.push(up_draft);

        let dn_ids = if grouped {
            ids_read
        } else {
            Read::Node(m.down_reads[2])
        };
        let mut down_reads = vec![
            Read::Draft(up_idx),
            dn_ids,
            Read::Node(m.down_reads[1]),
            Read::Node(m.down_reads[4]),
        ];
        if m.down.post == 1 {
            down_reads.push(Read::Node(m.down_reads[5]));
        }
        if let Some(mx) = &mix {
            down_reads.push(Read::Node(mx.w_t));
        }
        let dn_dims = DecDims {
            rows: out_rows,
            ffn: m.down.k,
            max_slots: dn_slots,
            active_slots: dn_active,
            ..up_dims
        };
        let mut dn_draft = Draft::new(
            Relu2DecDown {
                dims: dn_dims,
                out_dim: m.down.n,
                first: m.down.first,
                scales: Scales::of(tree, &[m.down_reads[4]])?,
                sv_first: m.down.sv_first,
                dual_ob,
                split_n: dn_split,
                parts: if m.row_in { tune.row_parts() } else { 1 },
                flags: down_flags,
                opts: DecOpts {
                    k2: m.dk2,
                    book: m.dbook,
                    evict,
                    min_blocks: dn_min_blocks,
                },
                down_form: m.down.form,
                mix_k,
            },
            down_reads,
            out_len,
        );
        if dn_split > 1 || mix_k > 0 {
            let scratch_len = if dn_split == 1 && m.down.y_bf16 {
                raw_len.div_ceil(2)
            } else {
                raw_len
            };
            let cnt_rows =
                usize::from(dn_split > 1) * m.total_rows + usize::from(mix_k > 0) * out_rows;
            let dn_cnt = cnt_rows.checked_mul(m.down.n / BLOCK)?;
            u32::try_from(dn_cnt).ok()?;
            dn_draft = dn_draft.scratch(scratch_len).counters(dn_cnt);
        }
        if multi {
            dn_draft = dn_draft.choice(way);
        }
        drafts.push(dn_draft);
    }
    Some(drafts)
}

cuda_rule!("picked_trellis_relu2_decode", propose_relu2_decode);
