//! Shared-KV FP8 listed GQA-256 prep and attend lowering.

use super::{FastGqa256Reduce, GQA256_STRIDE, GQA256_THREADS, GQA256_WIDTH, LOCAL};
use tessera_cuda_attention::{io_match, page_shift};
use tessera_device::{Backend, cuda_prefixed, io_defs, needs};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::kept::Layout;
use tessera_lower::{
    Arg, ByBackend, Draft, Extent, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T,
    load_key,
};

const SHARE_PREP_SMEM: usize = 33_024;
const SHARE2_ATTEND_SMEM: usize = 18_432;
const SHARE4_ATTEND_SMEM: usize = 31_488;
const SHARE8_ATTEND_SMEM: usize = 33_792;
const SHARE8_THREADS: usize = 128;
/// The 8-row prep keeps 29 bits of block index.
const SHARE8_MAX_KEYS: usize = 4 << 29;

tessera_device::device_module!(
    gqa256_share_source = Cuda("gqa256_share.cu", include_str!("gqa256_share.cu"), LOCAL)
);

fn share_attend_entry(share_rows: usize, x_bf16: bool, y_bf16: bool) -> Option<&'static str> {
    let base = match share_rows {
        2 => "tessera_gqa256_attend_fp8_share2",
        4 => "tessera_gqa256_attend_fp8_share4",
        8 => "tessera_gqa256_attend_fp8_share8",
        _ => return None,
    };
    Some(super::io_prefixed(base, x_bf16, y_bf16))
}

fn share_prep_entry(share_rows: usize) -> Option<&'static str> {
    match share_rows {
        2 => Some("tessera_gqa256_share2_prep"),
        4 => Some("tessera_gqa256_share4_prep"),
        8 => Some("tessera_gqa256_share8_prep"),
        _ => None,
    }
}

/// Builds sorted 4-key block unions per row group.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_gqa256_share_prep",
    sizes = [self.rows.most(), self.picks, self.share_rows, self.group_cap],
    work = self.rows.most() * self.picks,
    accepts = prep_accepts,
    emits = prep_emits,
    needs = prep_needs(),
    order = Order::PerConfig,
    source = prep_source(self),
    launches = prep_launches,
    load = prep_load,
    load_key = load_key((self.rows, self.queries, self.keys, self.picks, self.ragged, self.window, self.share_rows, self.entries_off, self.group_cap)),
    unproven, pdl,
)]
struct FastGqa256SharePrep {
    rows: Extent,
    queries: usize,
    keys: Extent,
    picks: usize,
    ragged: bool,
    window: (usize, usize),
    share_rows: usize,
    entries_off: usize,
    group_cap: usize,
    entry: &'static str,
}

fn prep_accepts(k: &FastGqa256SharePrep, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == "u32",
        1 | 2 => !k.ragged || form.name() == "u32",
        _ => false,
    }
}

fn prep_emits(_: &FastGqa256SharePrep, form: &dyn Stored) -> bool {
    matches!(form.name(), "f32" | "u32")
}

fn prep_needs() -> Needs {
    needs(Backend::Cuda, SHARE_PREP_SMEM, GQA256_THREADS)
}

fn prep_source(k: &FastGqa256SharePrep) -> Source {
    let text = gqa256_share_source();
    Source::Fixed {
        text: ByBackend::from_fn(|_| text),
        entry: k.entry,
    }
}

fn prep_load(k: &FastGqa256SharePrep, _: usize) -> Option<Load> {
    let groups = k.rows.most().div_ceil(k.share_rows);
    let in_bytes = (4 * k.rows.most() * k.picks) as f64;
    let out_bytes = (8 * groups * (k.picks / 2).max(1)) as f64;
    Some(Load {
        threads: groups * GQA256_THREADS,
        group: GQA256_THREADS,
        trips: k.picks.div_ceil(GQA256_THREADS).max(1) as f64,
        reads: vec![in_bytes],
        written: out_bytes,
        flight: 512.0,
        ..Load::default()
    })
}

fn prep_launches(k: &FastGqa256SharePrep, step: &Step) -> Vec<Launch> {
    let max_groups = k.rows.most().div_ceil(k.share_rows);
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.out(),
        Arg::size(k.rows),
        Arg::count(k.queries),
        Arg::size(k.keys),
        Arg::count(k.picks),
        Arg::count(usize::from(k.ragged)),
        Arg::count(k.window.0),
        Arg::count(k.window.1),
        Arg::count(k.entries_off),
        Arg::count(k.group_cap),
    ];
    vec![Launch {
        args,
        shape: Shape::Grid {
            across: max_groups,
            down: 1,
            threads: GQA256_THREADS,
        },
    }]
}

/// Shared-KV FP8 listed GQA-256 attend kernel.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_gqa256_attend",
    sizes = [self.rows.most(), self.heads, self.kv_heads, self.keys.most(), self.picks, self.splits],
    work = self.rows.most() * self.heads * self.picks * GQA256_WIDTH,
    accepts = attend_accepts,
    emits = attend_emits,
    needs = attend_needs(self),
    order = Order::PerConfig,
    source = attend_source(self),
    launches = attend_launches,
    load = attend_load,
    load_key = load_key(((self.rows, self.queries, self.heads, self.kv_heads, self.keys, self.context), (self.kept.name(), self.is_index, self.picks, self.ragged, self.scale.to_bits()), (self.share_rows, self.splits, self.entries_off, self.group_cap, self.min_blocks, self.x_bf16, self.y_bf16, self.entry))),
    unproven, pdl,
)]
struct FastGqa256ShareAttend {
    rows: Extent,
    queries: usize,
    heads: usize,
    kv_heads: usize,
    keys: Extent,
    context: usize,
    kept: &'static dyn Layout,
    is_index: bool,
    picks: usize,
    ragged: bool,
    scale: f32,
    share_rows: usize,
    splits: usize,
    entries_off: usize,
    group_cap: usize,
    min_blocks: Option<u32>,
    need_mxfp8: bool,
    x_bf16: bool,
    y_bf16: bool,
    entry: &'static str,
}

impl FastGqa256ShareAttend {
    fn hgroups(&self) -> usize {
        self.kv_heads * (self.heads / self.kv_heads).div_ceil(8)
    }

    fn smem(&self) -> usize {
        match self.share_rows {
            8 => SHARE8_ATTEND_SMEM,
            4 => SHARE4_ATTEND_SMEM,
            _ => SHARE2_ATTEND_SMEM,
        }
    }

    fn threads(&self) -> usize {
        if self.share_rows == 8 {
            SHARE8_THREADS
        } else {
            GQA256_THREADS
        }
    }
}

fn attend_accepts(k: &FastGqa256ShareAttend, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => io_match(k.x_bf16, form),
        1 | 2 => form.name() == "fp8",
        3 => matches!(form.name(), "f32" | "u32"),
        4 => !k.ragged || form.name() == "u32",
        _ => false,
    }
}

fn attend_emits(k: &FastGqa256ShareAttend, form: &dyn Stored) -> bool {
    io_match(k.y_bf16, form)
}

fn attend_needs(k: &FastGqa256ShareAttend) -> Needs {
    Needs {
        fp16_tile: true,
        mxfp8_tile: k.need_mxfp8,
        ..needs(Backend::Cuda, k.smem(), k.threads())
    }
}

fn attend_source(k: &FastGqa256ShareAttend) -> Source {
    let def_name = match k.share_rows {
        8 => "GQA256_FP8_SHARE8_MIN_BLOCKS",
        4 => "GQA256_FP8_SHARE4_MIN_BLOCKS",
        _ => "GQA256_FP8_SHARE2_MIN_BLOCKS",
    };
    let def = k.min_blocks.map(|v| (def_name, v as usize));
    let text = cuda_prefixed(
        gqa256_share_source(),
        io_defs(def, k.x_bf16, k.y_bf16, false),
    );
    Source::Fixed {
        text: ByBackend::from_fn(|_| text),
        entry: k.entry,
    }
}

fn attend_load(k: &FastGqa256ShareAttend, _: usize) -> Option<Load> {
    let rows = k.rows.most();
    let groups = rows.div_ceil(k.share_rows) * k.hgroups() * k.splits;
    let seen = k.picks.min(k.keys.most()).max(1);
    let q_elem = if k.x_bf16 { 2 } else { 4 };
    let y_elem = if k.y_bf16 { 2 } else { 4 };
    let q_bytes = (q_elem * rows * k.heads * GQA256_WIDTH) as f64;
    let kv_bytes = (2 * rows.div_ceil(k.share_rows) * k.hgroups() * seen * GQA256_WIDTH) as f64;
    let out_stride = match k.splits {
        1 => GQA256_WIDTH,
        s => s * GQA256_STRIDE,
    };
    let out_bytes = (y_elem * rows * k.heads * out_stride) as f64;
    Some(Load {
        threads: groups * k.threads(),
        group: k.threads(),
        trips: seen.div_ceil(32 * k.splits) as f64,
        reads: vec![kv_bytes, q_bytes],
        written: out_bytes,
        flight: 1024.0,
        ..Load::default()
    })
}

fn attend_launches(k: &FastGqa256ShareAttend, step: &Step) -> Vec<Launch> {
    let table = step
        .kept_for(k.kept, k.is_index)
        .unwrap_or_else(|| step.read(3));
    let max_groups = k.rows.most().div_ceil(k.share_rows);
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        step.read(4),
        step.out(),
        Arg::value(&k.scale),
        Arg::size(k.rows),
        Arg::count(k.queries),
        Arg::size(k.keys),
        Arg::count(k.context),
        Arg::count(k.heads),
        Arg::count(k.kv_heads),
        Arg::count(usize::from(k.ragged)),
        Arg::count(k.splits),
        Arg::count(k.entries_off),
        Arg::count(k.group_cap),
        table,
        Arg::count(page_shift(k.kept)),
        Arg::KeptHost(step.reads[1]),
        Arg::KeptHost(step.reads[2]),
    ];
    vec![Launch {
        args,
        shape: Shape::Grid {
            across: k.splits,
            down: max_groups * k.hgroups(),
            threads: k.threads(),
        },
    }]
}

pub(super) struct SharePlan {
    pub(super) q: T,
    pub(super) k: T,
    pub(super) v: T,
    pub(super) ids: T,
    pub(super) slots: T,
    pub(super) positions: T,
    pub(super) rows: Extent,
    pub(super) queries: usize,
    pub(super) heads: usize,
    pub(super) kv_heads: usize,
    pub(super) keys: Extent,
    pub(super) context: usize,
    pub(super) kept: &'static dyn Layout,
    pub(super) is_index: bool,
    pub(super) picks: usize,
    pub(super) max_blks_per_row: usize,
    pub(super) ragged: bool,
    pub(super) scale: f32,
    pub(super) window: (usize, usize),
    pub(super) share_rows: usize,
    pub(super) splits: usize,
    pub(super) min_blocks: Option<u32>,
    pub(super) reduce_min_blocks: Option<u32>,
    pub(super) need_mxfp8: bool,
    pub(super) x_bf16: bool,
    pub(super) y_bf16: bool,
}

/// Plans shared-KV prep, attend, and optional split-K reduce.
pub(super) fn plan_share(p: SharePlan) -> Option<Vec<Draft>> {
    if p.splits == 0 {
        return None;
    }
    let prep_entry = share_prep_entry(p.share_rows)?;
    let attend_y_bf16 = p.splits == 1 && p.y_bf16;
    let attend_entry = share_attend_entry(p.share_rows, p.x_bf16, attend_y_bf16)?;
    let rows = p.rows.most();
    if rows < p.share_rows {
        return None;
    }
    if p.kept.page().is_some_and(|pg| pg < 4) {
        return None;
    }
    if p.share_rows == 8 && p.keys.most() > SHARE8_MAX_KEYS {
        return None;
    }
    if p.kept.name() == "ring" && !p.context.is_multiple_of(4) {
        return None;
    }
    let max_blks_per_row = p
        .max_blks_per_row
        .min(p.picks.min(p.keys.most().div_ceil(4)));
    if max_blks_per_row == 0 {
        return None;
    }
    let max_groups = rows.div_ceil(p.share_rows);
    let group_cap = p.share_rows.checked_mul(max_blks_per_row)?;
    let entries_off = max_groups.next_multiple_of(4);
    let total_entries = max_groups.checked_mul(group_cap)?;
    let prep_words = entries_off.checked_add(total_entries.checked_mul(2)?)?;
    let hgroups = p.kv_heads * (p.heads / p.kv_heads).div_ceil(8);
    let grid_down = max_groups.checked_mul(hgroups)?;
    let lists = rows.checked_mul(p.heads)?;
    let u32_max = u32::MAX as usize;
    if grid_down > u32_max || entries_off > u32_max || group_cap > u32_max || p.splits > u32_max {
        return None;
    }
    let attend_out = if p.splits == 1 {
        lists.checked_mul(GQA256_WIDTH)?
    } else {
        lists.checked_mul(p.splits)?.checked_mul(GQA256_STRIDE)?
    };

    let prep = FastGqa256SharePrep {
        rows: p.rows,
        queries: p.queries,
        keys: p.keys,
        picks: p.picks,
        ragged: p.ragged,
        window: p.window,
        share_rows: p.share_rows,
        entries_off,
        group_cap,
        entry: prep_entry,
    };
    let attend = FastGqa256ShareAttend {
        rows: p.rows,
        queries: p.queries,
        heads: p.heads,
        kv_heads: p.kv_heads,
        keys: p.keys,
        context: p.context,
        kept: p.kept,
        is_index: p.is_index,
        picks: p.picks,
        ragged: p.ragged,
        scale: p.scale,
        share_rows: p.share_rows,
        splits: p.splits,
        entries_off,
        group_cap,
        min_blocks: p.min_blocks,
        need_mxfp8: p.need_mxfp8,
        x_bf16: p.x_bf16,
        y_bf16: attend_y_bf16,
        entry: attend_entry,
    };
    let mut drafts = vec![
        Draft::new(
            prep,
            [
                Read::Node(p.ids),
                Read::Node(p.slots),
                Read::Node(p.positions),
            ],
            prep_words,
        ),
        Draft::new(
            attend,
            [
                Read::Node(p.q),
                Read::Node(p.k),
                Read::Node(p.v),
                Read::Draft(0),
                Read::Node(p.slots),
            ],
            attend_out,
        ),
    ];
    if p.splits > 1 {
        let reduce = FastGqa256Reduce {
            lists: p.rows.times(p.heads),
            splits: p.splits,
            min_blocks: p.reduce_min_blocks,
            y_bf16: p.y_bf16,
        };
        drafts.push(Draft::new(
            reduce,
            [Read::Draft(1)],
            lists.checked_mul(GQA256_WIDTH)?,
        ));
    }
    Some(drafts)
}
