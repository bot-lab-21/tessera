//! Prefill down projection that reads stored input rows.

use super::*;

/// Up flag: the down takes unrotated activations.
pub(super) const ROW_IN: u32 = 1 << 11;
const ROWS_PF: &str = include_str!("prefill_rows.cu");
const LOCAL: &[(&str, &str)] = &[
    ("a8.cuh", tessera_cuda_trellis_a8::A8_CUH),
    crate::RELU2_COMMON,
    ("relu2/prefill.cu", MOE_RELU2_PF),
    crate::trellis_relu2::ROWSET,
];

tessera_device::device_module!(
    rows_source,
    rows_source_with = Cuda("moe_relu2_pf_rows.kernel", ROWS_PF, LOCAL)
);

/// Row chains read f16 activations in place of int8.
pub(super) fn act(row_in: bool, act: ActDtype) -> ActDtype {
    if row_in && act == ActDtype::Int8 {
        ActDtype::Fp16
    } else {
        act
    }
}

/// Threads of a block: one half per output block.
const PAIR: usize = 2 * THREADS;

/// Token tiles a block multiplies at once.
fn tiles(d: &Relu2PfDown) -> usize {
    if d.m.mx8 && d.d.bm == 128 && (d.m.flags & R2_DN_SPLIT_HALF) == 0 {
        16
    } else {
        8
    }
}

/// The entry name and a block's opt-in shared bytes.
fn entry(d: &Relu2PfDown) -> (&'static str, usize) {
    let (rows, tail) = (1024 * 4, 4096 * 4 + 128 * 4);
    if !d.m.mx8 {
        return (
            "r2_pf_dn1_rows_f16",
            2 * (2 * 8 * 512 * 4 + 2 * rows) + 2 * 128 * 8,
        );
    }
    if tiles(d) == 16 {
        let half = 2 * 16 * MX8_TILE_WORDS * 4 + rows;
        ("r2_pf16_dn1_rows_mx8", 2 * half + tail)
    } else {
        let half = 3 * 8 * MX8_TILE_WORDS * 4 + 2 * rows;
        ("r2_pf_dn1_rows_mx8", 2 * half + tail)
    }
}

/// The down draft: the row reader for a row chain.
pub(super) fn draft(
    row_in: bool,
    tune: PrefillRelu2Tune<'_>,
    down: Relu2PfDown,
    reads: Vec<Read>,
    len: usize,
) -> Draft {
    if !row_in {
        return Draft::new(down, reads, len);
    }
    // A thread block reads both output blocks of a pair.
    let down = Relu2PfDown {
        dual_ob: true,
        ..down
    };
    let skip_tiles = tune.row_skip_tiles();
    Draft::new(Relu2PfRows { down, skip_tiles }, reads, len)
}

/// Fused prefill down projection reading stored rows densely.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_trellis_r2_pf_rows",
    unproven,
    pdl,
    order = Order::PerConfig,
    needs = rows_needs(&self.down),
    accepts = rows_accepts,
    emits = x_accepts(self.down.m.flags & R2_OUT_BF16 != 0, form),
    sizes = [self.down.d.rows, self.down.d.n, self.down.d.k, self.down.d.bm],
    work = self.down.d.rows * self.down.d.n * self.down.d.k,
    source = rows_src(self),
    launches = rows_launches,
    load = rows_load,
    load_key = load_key((entry(&self.down).0, self.down.d, self.down.m, self.down.down_form.name(), self.skip_tiles)),
)]
struct Relu2PfRows {
    down: Relu2PfDown,
    /// Token tiles of the largest slot that skips dead rows.
    skip_tiles: usize,
}

fn rows_accepts(k: &Relu2PfRows, input: usize, form: &dyn Stored) -> bool {
    pf_dn_accepts(&k.down, input, form)
}

fn rows_needs(d: &Relu2PfDown) -> Needs {
    Needs {
        group_threads: PAIR,
        dynamic_shared: entry(d).1,
        ..pf_needs(d.m.mx8, 0)
    }
}

fn rows_launches(k: &Relu2PfRows, step: &Step) -> Vec<Launch> {
    let mut launches = pf_dn_launches(&k.down, step);
    for launch in &mut launches {
        if let Shape::Grid { threads, .. } = &mut launch.shape {
            *threads = PAIR;
        }
    }
    launches
}

fn rows_load(k: &Relu2PfRows, len: usize) -> Option<Load> {
    pf_dn_load(&k.down, len)
}

fn rows_src(k: &Relu2PfRows) -> Source {
    let d = &k.down;
    // The down frame of the prefill file, without its entries.
    let defs = [("R2_PF_KIND", 7), ("R2_ROW_BOOK", d.dbook as usize)]
        .into_iter()
        .chain([("R2_ROW_DYN", entry(d).1), ("R2_ROW_NT", tiles(d))])
        .chain([("R2_ROW_SKIP_TI", k.skip_tiles)])
        .chain((!d.m.mx8).then_some(("R2_PF_FORCE_FP16", 1)))
        .chain(d.m.min_blocks.map(|v| ("R2_PF_DN_BLK", v as usize)))
        .chain(d.m.scales.def());
    rows_source_with(d.m.scales.entry(entry(d).0), defs)
}
