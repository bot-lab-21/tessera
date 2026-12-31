//! Picked trellis prefill on Metal 4 tensor ops (`matmul2d`).

use crate::dense::{MetalTurnIn, TrellisTune};
use crate::fast_tx::{sg_entry, sg_mode, sg_smem, sg_threads};
use crate::trellis_metal::{
    GUESS, ScaleForm, book_slot, fixed, group_draft, grouped_accepts, grouped_load, lut_smem,
    picked_scale_args,
};
use tessera_graph::Order;
use tessera_linear::io::{BLOCK, THREADS};
use tessera_linear::trellis_form::max_tiles;
use tessera_lower::form::Load as Stored;
use tessera_lower::names;
use tessera_lower::sites::Coded;
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T};
use tessera_mem::trellis::{MUL1_F16_BOOK, Q7X_BOOK};

/// Trellis sources plus the tensor-op kernels, compiled as MSL 4.0.
const SOURCE: &str = concat!(
    include_str!("trellis_decode.metal"),
    "\n",
    include_str!("trellis_metal.metal"),
    "\n",
    include_str!("trellis_metal_picked.metal"),
    "\n",
    include_str!("trellis_tensor.metal"),
    "\n",
    include_str!("trellis_fast_tx.metal")
);
/// Rows of one tile, as `TM_TX_ROWS` in the kernel.
pub(crate) const ROWS: usize = 64;
/// Group memory for dense tensor-op prefill (weights/output union only).
pub(crate) const DENSE_SMEM: usize = 128 * 72 * 2;
/// Group memory for double-buffered `KC=32, WS=32` tensor-op prefill.
pub(crate) const DB32_SMEM: usize = 2 * 128 * 32 * 2;
/// Group memory for coalesced half weight dequant.
pub(crate) const DEQ_SMEM: usize = 4 * 16 * 72 * 2;
/// Group memory for `tm_densetx_deq128` epilogue rotation.
pub(crate) const DEQ_TX_SMEM: usize = 16 * 128 * 4;
const DEQ_THREADS: usize = 128;
/// Group memory for pipelined dense tensor-op prefill.
const DENSE_PIPE_SMEM: usize = 128 * 40 * 2;

pub(crate) const TX_THREADS: usize = THREADS;
/// Tensor-op picked entries by tile height and book.
const TX_ENTRIES: [[&str; 7]; 3] = [
    book_row!("picktx16"),
    book_row!("picktx32"),
    book_row!("picktx"),
];

macro_rules! fixed_tx_row {
    ($book:literal, $k:literal) => {
        [
            concat!("tm_picktx16_", $book, "_", $k, "_t"),
            concat!("tm_picktx32_", $book, "_", $k, "_t"),
            concat!("tm_picktx_", $book, "_", $k, "_t"),
        ]
    };
}

fn tx_fixed_entry(bm: usize, book: u32, bits: u32) -> Option<&'static str> {
    if book == 1 && bm != ROWS {
        return None;
    }
    const SET: &[(u32, u32, [&str; 3])] = &[
        (1, 4, fixed_tx_row!("mul1", "k2")),
        (1, 6, fixed_tx_row!("mul1", "k3")),
        (1, 8, fixed_tx_row!("mul1", "k4")),
        (3, 4, fixed_tx_row!("pmul1xf16", "k2")),
        (3, 5, fixed_tx_row!("pmul1xf16", "k2p5")),
        (3, 6, fixed_tx_row!("pmul1xf16", "k3")),
        (3, 8, fixed_tx_row!("pmul1xf16", "k4")),
        (MUL1_F16_BOOK, 12, fixed_tx_row!("mul1f16", "k6")),
        (Q7X_BOOK, 4, fixed_tx_row!("q7x", "k1")),
        (Q7X_BOOK, 5, fixed_tx_row!("q7x", "k1p25")),
    ];
    let tier = match bm {
        16 => 0,
        32 => 1,
        64 => 2,
        _ => return None,
    };
    SET.iter()
        .find(|&&(b, k, _)| b == book && k == bits)
        .map(|s| s.2[tier])
}

fn tx_entry(bm: usize, book: u32, bits: u32) -> &'static str {
    if let Some(entry) = tx_fixed_entry(bm, book, bits) {
        return entry;
    }
    let tier = match bm {
        16 => 0,
        32 => 1,
        64 => 2,
        _ => panic!("unsupported tx bm {bm}"),
    };
    TX_ENTRIES[tier][book_slot(book)]
}

/// Picked tile height from per-expert occupancy.
pub(crate) fn tier_bm(rows: usize, count: usize, bm32: usize, bm64: usize, bm128: usize) -> usize {
    let per = |n: usize| count.saturating_mul(n);
    if bm128 > 0 && rows > per(bm128) {
        128
    } else if rows > per(bm64) {
        ROWS
    } else if rows > per(bm32) {
        32
    } else {
        16
    }
}

/// Whether dense dequant-once tensor-op prefill applies.
pub(crate) fn use_tx_deq(m: usize, book: u32, bits: u32, tune: TrellisTune<'_>, a8: u32) -> bool {
    let min_m = tune.tx_deq_min_rows();
    a8 == 0
        && min_m > 0
        && m >= tune.tx_min_rows()
        && m >= min_m
        && book == 3
        && matches!(bits, 6 | 8)
}

fn is_pipe_dense(book: u32, bits: u32, a8: u32) -> bool {
    a8 == 0 && dense_fixed_entry(book, bits, 0).is_some()
}

fn is_pipe_picked(book: u32, bits: u32) -> bool {
    book != 1 && tx_fixed_entry(ROWS, book, bits).is_some()
}

/// Dense tensor-op tile rows, or 0 when off.
pub(crate) fn dense_tx_bm(
    m: usize,
    n: usize,
    book: u32,
    bits: u32,
    tune: TrellisTune<'_>,
    a8: u32,
) -> usize {
    if m < tune.tx_min_rows() {
        return 0;
    }
    let deq = use_tx_deq(m, book, bits, tune, a8);
    if deq {
        return 128;
    }
    let sg = sg_mode(m, book, bits, tune, a8, deq);
    if sg != 0 {
        let sub_bm = (2..=4).contains(&sg);
        return if m <= 8 {
            8
        } else if m <= 16 {
            16
        } else if sub_bm && m <= 24 {
            24
        } else if m <= 32 {
            32
        } else if sub_bm && m <= 40 {
            40
        } else if m <= 48 || (m > ROWS && m.div_ceil(48) == m.div_ceil(ROWS)) {
            48
        } else {
            ROWS
        };
    }
    if a8 == 2 {
        return tessera_metal_trellis_a8::tile_rows(a8);
    }
    let (nb, goal) = (n / BLOCK, tune.tx_tile_goal());
    let has_128 = dense_fixed_entry(book, bits, 3).is_some();
    let can_128 = a8 == 1
        || (!dense_fast_active(book, bits, a8, tune.tx_mode())
            && ((book == MUL1_F16_BOOK && bits == 12)
                || (has_128 && nb * m.div_ceil(128) >= goal)));
    if can_128 && tune.tx_bm128() > 0 && m >= tune.tx_bm128() {
        128
    } else if m <= 16 || (m <= ROWS && nb * m.div_ceil(32) < goal) {
        16
    } else if m <= tune.pf32_max_rows() || (m <= ROWS && nb * m.div_ceil(ROWS) < goal) {
        32
    } else {
        ROWS
    }
}

/// `SOURCE` and the A8 kernels, as one library.
pub(crate) fn a8_text() -> &'static str {
    static TEXT: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    TEXT.get_or_init(|| [SOURCE, tessera_metal_trellis_a8::A8_METAL].join("\n"))
}

macro_rules! fixed_dense_row {
    ($book:literal, $k:literal) => {
        [
            concat!("tm_densetx16_", $book, "_", $k),
            concat!("tm_densetx32_", $book, "_", $k),
            concat!("tm_densetx_", $book, "_", $k),
            concat!("tm_densetx128_", $book, "_", $k),
        ]
    };
}

fn dense_fixed_entry(book: u32, bits: u32, row: usize) -> Option<&'static str> {
    const SET: &[(u32, u32, [&str; 4])] = &[
        (MUL1_F16_BOOK, 10, fixed_dense_row!("mul1f16", "k5")),
        (MUL1_F16_BOOK, 12, fixed_dense_row!("mul1f16", "k6")),
        (2, 8, fixed_dense_row!("pmcgx", "k4")),
        (3, 4, fixed_dense_row!("pmul1xf16", "k2")),
        (3, 5, fixed_dense_row!("pmul1xf16", "k2p5")),
        (3, 6, fixed_dense_row!("pmul1xf16", "k3")),
        (3, 8, fixed_dense_row!("pmul1xf16", "k4")),
        (3, 9, fixed_dense_row!("pmul1xf16", "k4p5")),
    ];
    SET.iter()
        .find(|&&(b, k, _)| b == book && k == bits)
        .map(|s| s.2[row])
}

/// Group memory for dense KC=32 sub-16KB tensor-op prefill.
pub(crate) const DENSE_FAST_SMEM: usize = 128 * 40 * 2;

pub(crate) fn dense_fast_active(book: u32, bits: u32, a8: u32, tx_mode: usize) -> bool {
    a8 == 0 && (1..=6).contains(&tx_mode) && book == MUL1_F16_BOOK && bits == 12
}

pub(crate) fn dense_tx_threads(book: u32, bits: u32, a8: u32, tx_mode: usize, tx_sg: u8) -> usize {
    if tx_sg >= 2 && book == 3 && bits == 8 {
        sg_threads(tx_sg)
    } else if dense_fast_active(book, bits, a8, tx_mode) && matches!(tx_mode, 1 | 4 | 5) {
        128
    } else {
        TX_THREADS
    }
}

pub(crate) fn dense_source(
    book: u32,
    bits: u32,
    bm: usize,
    a8: u32,
    deq: bool,
    tx_sg: u8,
    tx_mode: usize,
) -> Source {
    const SET: [[&str; 6]; 3] = [
        names!(["tm_densetx16_"] "mcg" "mul1" "pmcgx" "pmul1xf16" "pmul1x" "mul1f16"),
        names!(["tm_densetx32_"] "mcg" "mul1" "pmcgx" "pmul1xf16" "pmul1x" "mul1f16"),
        names!(["tm_densetx_"] "mcg" "mul1" "pmcgx" "pmul1xf16" "pmul1x" "mul1f16"),
    ];
    const FAST_K6: [[&str; 3]; 6] = [
        [
            "tm_densetx16_m1_mul1f16_k6",
            "tm_densetx32_m1_mul1f16_k6",
            "tm_densetx_m1_mul1f16_k6",
        ],
        [
            "tm_densetx16_m2_mul1f16_k6",
            "tm_densetx32_m2_mul1f16_k6",
            "tm_densetx_m2_mul1f16_k6",
        ],
        [
            "tm_densetx16_m3_mul1f16_k6",
            "tm_densetx32_m3_mul1f16_k6",
            "tm_densetx_m3_mul1f16_k6",
        ],
        [
            "tm_densetx16_m4_mul1f16_k6",
            "tm_densetx32_m4_mul1f16_k6",
            "tm_densetx_m4_mul1f16_k6",
        ],
        [
            "tm_densetx16_m5_mul1f16_k6",
            "tm_densetx32_m5_mul1f16_k6",
            "tm_densetx_m5_mul1f16_k6",
        ],
        [
            "tm_densetx16_m6_mul1f16_k6",
            "tm_densetx32_m6_mul1f16_k6",
            "tm_densetx_m6_mul1f16_k6",
        ],
    ];
    if a8 != 0 {
        return Source::metal(
            a8_text(),
            tessera_metal_trellis_a8::dense_entry(bm, book, bits, a8),
        );
    }
    if deq {
        return source("tm_densetx_deq128");
    }
    if tx_sg != 0 && book == 3 && matches!(bits, 6 | 8) {
        return source(sg_entry(bits, tx_sg, bm, false));
    }
    let row = match bm {
        16 => 0,
        32 => 1,
        128 => 3,
        _ => 2,
    };
    if dense_fast_active(book, bits, a8, tx_mode) {
        return source(FAST_K6[tx_mode - 1][row.min(2)]);
    }
    if let Some(entry) = dense_fixed_entry(book, bits, row) {
        return source(entry);
    }
    let Some(&entry) = SET[row.min(2)].get(book as usize) else {
        panic!("no dense tensor-op entry for trellis book {book}");
    };
    source(entry)
}

pub(crate) fn source(entry: &'static str) -> Source {
    Source::metal(SOURCE, entry)
}

/// Rotates each tile's rows once into half for prefill.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_metal_turn_x",
    sizes = [self.rows, self.k, self.count, self.repeat, self.bm],
    work = self.rows * self.k,
    guess = GUESS,
    accepts = turn_accepts,
    emits = tessera_linear::f32_only,
    needs = Needs::metal(THREADS, 0),
    order = Order::PerConfig,
    source = fixed("tm_pick_turn_x"),
    launches = turn_launches,
    load = turn_load,
    shared,
)]
struct PickTurn {
    rows: usize,
    k: usize,
    count: usize,
    repeat: usize,
    bm: usize,
    su_first: usize,
    su: ScaleForm,
}

fn turn_accepts(t: &PickTurn, input: usize, form: &dyn Stored) -> bool {
    if input == 2 {
        t.su.matches(form)
    } else {
        form.name() == "f32"
    }
}

fn turn_load(t: &PickTurn, _: usize) -> Option<Load> {
    let tiles = max_tiles(t.rows, t.count, t.bm);
    Some(Load {
        threads: (t.k / BLOCK) * tiles * THREADS,
        group: THREADS,
        trips: 1.0,
        reads: vec![
            (4 * (t.rows / t.repeat) * t.k) as f64,
            (4 * (1 + 3 * tiles + t.rows)) as f64,
            t.su.bytes(t.count * t.k),
        ],
        written: (2 * tiles * t.bm * t.k) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn turn_launches(t: &PickTurn, step: &Step) -> Vec<Launch> {
    let tiles = max_tiles(t.rows, t.count, t.bm);
    let mut args = vec![
        step.read(0),
        step.read(1),
        Arg::at(step.reads[2], t.su_first * t.k),
        step.out(),
    ];
    for c in [t.rows, t.k, t.count, t.repeat, t.bm] {
        args.push(Arg::count(c));
    }
    let su = t.su.code();
    args.push(Arg::value(&su));
    let shape = Shape::grid((t.k / BLOCK, tiles), THREADS);
    vec![Launch { args, shape }]
}

/// Coalesced pmul1xf16 trellis weight dequantizer to row-major half.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.form.suffixed("trellis_dequant_f16"),
    sizes = [self.n, self.k],
    work = self.n * self.k,
    guess = GUESS,
    accepts = form.name() == self.form.name(),
    emits = tessera_linear::f32_only,
    needs = Needs {
        tensor_ops: true,
        ..Needs::metal(DEQ_THREADS, DEQ_SMEM)
    },
    order = Order::PerConfig,
    source = source("tm_dequant_f16"),
    launches = deq_launches,
    load = deq_load,
    load_key = tessera_lower::load_key((self.n, self.k, self.bits, self.form.name())),
)]
struct TrellisDequant {
    n: usize,
    k: usize,
    bits: u32,
    form: &'static dyn Stored,
}

fn deq_load(d: &TrellisDequant, _: usize) -> Option<Load> {
    let groups = (d.n / 64) * (d.k / BLOCK);
    let mut load = Load {
        threads: groups * DEQ_THREADS,
        group: DEQ_THREADS,
        trips: 2.0,
        reads: vec![d.form.bytes(d.n * d.k) as f64],
        written: (2 * d.n * d.k) as f64,
        flight: 512.0,
        ..Load::default()
    };
    load.trip.shared = (16 * 64 / 2 / DEQ_THREADS) as f64;
    Some(load)
}

fn deq_launches(d: &TrellisDequant, step: &Step) -> Vec<Launch> {
    let shape = Shape::grid((d.n / 64, d.k / BLOCK), DEQ_THREADS);
    let args = vec![
        step.read(0),
        step.out(),
        Arg::count(d.n),
        Arg::count(d.k),
        Arg::value(&d.bits),
    ];
    vec![Launch { args, shape }]
}

/// Dequantizes packed pmul1xf16 trellis weights to row-major half.
pub(crate) fn deq_draft(n: usize, k: usize, bits: u32, form: &'static dyn Stored, w: T) -> Draft {
    Draft::new(TrellisDequant { n, k, bits, form }, [w], (n * k) / 2)
}

/// Tensor-op matmul group memory.
pub(crate) fn tx_smem(
    book: u32,
    bits: u32,
    a8: u32,
    bm: usize,
    deq: bool,
    tx_sg: u8,
    tx_mode: usize,
) -> usize {
    if a8 != 0 {
        tessera_metal_trellis_a8::dense_smem(bm, a8)
    } else if deq {
        DEQ_TX_SMEM
    } else if tx_sg != 0 && book == 3 && matches!(bits, 6 | 8) {
        sg_smem(tx_sg, bm)
    } else if dense_fast_active(book, bits, a8, tx_mode) {
        match tx_mode {
            5 => 2 * 128 * 32 * 2,
            6 => 2 * 128 * 24 * 2,
            _ => DENSE_FAST_SMEM,
        }
    } else if is_pipe_dense(book, bits, a8) {
        DENSE_PIPE_SMEM
    } else {
        DENSE_SMEM
    }
}

/// Tensor-op matmul input bytes for tiles of `bm` rows.
pub(crate) fn tx_in_bytes(m: usize, k: usize, bm: usize, a8: u32) -> usize {
    if a8 != 0 {
        4 * tessera_metal_trellis_a8::prep_words(m, k, a8, bm)
    } else {
        2 * m.next_multiple_of(bm) * k
    }
}

/// Tensor-op rows: padded half, or int8 and scales for `a8`.
pub(crate) fn tx_rows(turn_in: MetalTurnIn, reads: Vec<Read>, a8: u32) -> Draft {
    use tessera_metal_trellis_a8::{A8Prep, prep_words};
    let [m, k] = turn_in.shape;
    if a8 != 0 {
        let pad = turn_in.pad;
        let text = a8_text();
        let prep = A8Prep {
            m,
            k,
            pad,
            mode: a8,
            text,
        };
        return Draft::new(prep, reads, prep_words(m, k, a8, pad)).choice(1);
    }
    let padded = m.next_multiple_of(turn_in.pad);
    Draft::new(turn_in, reads, (padded * k) / 2).choice(1)
}

/// Hoisted rotation draft for grouped prefill tiles of height `bm`.
pub(crate) fn pick_turn_draft(site: Coded, su: ScaleForm, reads: &[Read], bm: usize) -> Draft {
    let tiles = max_tiles(site.rows, site.count, bm);
    let turn = PickTurn {
        rows: site.rows,
        k: site.k,
        count: site.count,
        repeat: site.repeat,
        bm,
        su_first: site.su_first,
        su,
    };
    // Rotated rows: two halves to each f32 element.
    Draft::new(
        turn,
        [reads[0], Read::Draft(0), reads[3]],
        tiles * bm * site.k / 2,
    )
}

/// Rotated PMCGX picked prefill, multiplied on tensor ops.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.site.form.suffixed(if self.a8 != 0 { "picked_metal_a8_t" } else { "picked_metal_tx_t" }),
    // Timing keys take logarithms, so `post` counts from one.
    sizes = [
        self.site.rows,
        self.site.n,
        self.site.k,
        self.site.count,
        self.site.post as usize + 1,
        self.bm
    ],
    work = self.site.rows * self.site.n * self.site.k,
    guess = GUESS,
    accepts = tx_accepts,
    emits = tessera_linear::f32_only,
    needs = tx_needs(self.bm, self.book, self.bits, self.a8),
    order = Order::PerConfig,
    source = tx_source(self.bm, self.book, self.bits, self.a8),
    launches = tx_launches,
    load = tx_load,
)]
struct PickedTrellisTx {
    site: Coded,
    bits: u32,
    book: u32,
    bm: usize,
    a8: u32,
    scales: [ScaleForm; 2],
    /// The read holding the rotated rows.
    turned_at: usize,
}

fn tx_source(bm: usize, book: u32, bits: u32, a8: u32) -> Source {
    if a8 != 0 {
        return Source::metal(
            a8_text(),
            tessera_metal_trellis_a8::pick_entry(bm, book, bits, a8),
        );
    }
    source(tx_entry(bm, book, bits))
}

fn tx_accepts(p: &PickedTrellisTx, input: usize, form: &dyn Stored) -> bool {
    grouped_accepts(&p.site, p.scales, Some(p.turned_at), input, form)
}

fn tx_needs(bm: usize, book: u32, bits: u32, a8: u32) -> Needs {
    let smem = if a8 != 0 {
        tessera_metal_trellis_a8::pick_smem(bm, a8)
    } else if is_pipe_picked(book, bits) {
        DENSE_PIPE_SMEM + bm * 4
    } else {
        DENSE_SMEM + bm * 4 + lut_smem(book)
    };
    Needs {
        tensor_ops: true,
        ..Needs::metal(THREADS, smem)
    }
}

fn tx_load(p: &PickedTrellisTx, _: usize) -> Option<Load> {
    let mut load = grouped_load(&p.site, p.scales, p.bm, true);
    load.trip.tensor_flops = mma_flops(&p.site, p.bm, 16, &load);
    Some(load)
}

/// Matrix flops per thread and trip, over the multiplied rows.
pub(crate) fn mma_flops(s: &Coded, bm: usize, step: usize, load: &Load) -> f64 {
    // Rows spread evenly, each tail rounded to `step`.
    let count = s.count.max(1);
    let (q, extra) = (s.rows / count, s.rows % count);
    let padded = |per: usize| per / bm * bm + (per % bm).next_multiple_of(step);
    let rows = extra * padded(q + 1) + (count - extra) * padded(q);
    2.0 * (rows * s.n * s.k) as f64 / (load.threads as f64 * load.trips)
}

fn tx_launches(p: &PickedTrellisTx, step: &Step) -> Vec<Launch> {
    let tiles = max_tiles(p.site.rows, p.site.count, p.bm);
    let mut args = picked_scale_args(&p.site, p.scales, step, p.bits, p.book);
    args.push(Arg::value(&p.site.cap));
    args.push(step.read(p.turned_at));
    let shape = Shape::grid((p.site.n / BLOCK, tiles), THREADS);
    vec![Launch { args, shape }]
}

/// The tensor-op way: grouping, one rotation, then the multiply.
pub(crate) fn tensor_way(
    site: Coded,
    scales: [ScaleForm; 2],
    reads: &[Read],
    (bits, book): (u32, u32),
    bm: usize,
    a8: u32,
) -> Vec<Draft> {
    // Tensor offsets within a tile are 32-bit signed.
    if i32::try_from(bm * site.k).is_err() {
        return Vec::new();
    }
    let group = group_draft(site.rows, site.count, site.first, bm, reads[2]);
    let mut tx_reads = reads.to_vec();
    tx_reads[2] = Read::Draft(0);
    tx_reads.push(Read::Draft(1));
    let prep = if a8 != 0 {
        let tiles = max_tiles(site.rows, site.count, bm);
        let p = tessera_metal_trellis_a8::PickA8Prep {
            rows: site.rows,
            k: site.k,
            count: site.count,
            repeat: site.repeat,
            bm,
            tiles,
            su_first: site.su_first,
            su_code: scales[0].code(),
            su_form: scales[0].name(),
            su_bytes_per_elem: if scales[0] == ScaleForm::F16 { 2 } else { 4 },
            mode: a8,
            indirect_offset: None,
            text: a8_text(),
        };
        let words = tessera_metal_trellis_a8::pick_prep_words(tiles, bm, site.k, a8);
        Draft::new(p, [reads[0], Read::Draft(0), reads[3]], words).choice(1)
    } else {
        pick_turn_draft(site, scales[0], reads, bm).choice(1)
    };
    let tx = PickedTrellisTx {
        site,
        bits,
        book,
        bm,
        a8,
        scales,
        turned_at: tx_reads.len() - 1,
    };
    vec![
        group.choice(1),
        prep,
        Draft::new(tx, tx_reads, site.rows * site.n).choice(1),
    ]
}
