//! Intel Xe2 XMX FlashAttention-2 prefill and split-KV decode rules.

use tessera_attention::ragged_f32;
use tessera_device::f32_only;
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::kept::{Layout, RowMap};
use tessera_lower::{
    Arg, Backend, Draft, Extent, Kernel, Lanes, Launch, Load, Needs, Read, Shape, Source, Step, T,
    Tree,
};

const COMMON: &str = include_str!("common.kernel");
const SOURCE: &str = include_str!("attend.kernel");
const INTEL_LACKS: &[Backend] = Backend::Intel.others();
const GUESS: f64 = 1.0e-12;
const THREADS: usize = 128;
const BQ: usize = 16;
const BK: usize = 64;

tessera_lower::knob_table! {
    kernel "intel_attn";
    splits, knob 1..=64, unset;
    split_goal, knob 1..=256, dynamic;
    split_min_keys = 256, knob 64..=4096;
    prefill_min_rows = 16, knob 1..=64;
    kpf = 0, knob 0..=4;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KvFmt {
    F32,
    Bf16,
    F16,
    Fp8,
}

impl KvFmt {
    fn from_name(name: &str) -> Option<Self> {
        match name {
            "f32" => Some(Self::F32),
            "bf16" => Some(Self::Bf16),
            "f16" => Some(Self::F16),
            "fp8" => Some(Self::Fp8),
            _ => None,
        }
    }

    fn tag(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Bf16 => "bf16",
            Self::F16 => "f16",
            Self::Fp8 => "fp8",
        }
    }
}

fn row_map(layout: &'static dyn Layout, context: usize) -> Option<RowMap> {
    let (mode, param) = if let Some(page) = layout.page() {
        (1, context.div_ceil(page))
    } else if layout.name() == "dense" {
        (0, context)
    } else {
        return None;
    };
    RowMap::new(layout, mode, param)
}

type AttnCache = std::sync::Mutex<
    std::collections::HashMap<(bool, usize, u8, usize), (&'static str, &'static str)>,
>;

fn attn_source(prefill: bool, width: usize, fmt: KvFmt, kpf: usize) -> Source {
    // Cache one specialized source per (mode, width, kv_fmt, kpf).
    static CACHE: std::sync::OnceLock<AttnCache> = std::sync::OnceLock::new();
    let map = CACHE.get_or_init(Default::default);
    let kpf = if prefill { 0 } else { kpf.min(4) };
    let key = (prefill, width, fmt as u8, kpf);
    let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
    let (text, entry) = *guard.entry(key).or_insert_with(|| {
        let kind = if prefill { "pf" } else { "dec" };
        let suffix = if prefill { String::new() } else { format!("_k{kpf}") };
        let entry: &'static str = Box::leak(
            format!("intel_attn_{kind}_{width}_{}{suffix}", fmt.tag()).into_boxed_str(),
        );
        let mode_def = if prefill { "IA_PREFILL" } else { "IA_DECODE" };
        let kpf_def = if prefill { String::new() } else { format!("#define IA_KPF {kpf}u\n") };
        let prefix = format!(
            "#define {mode_def} 1\n#define IA_D {width}u\n#define IA_FMT {}u\n{kpf_def}#define INTEL_ATTN_ENTRY {entry}\n",
            fmt as u8,
        );
        let full = Box::leak(format!("{prefix}{COMMON}{SOURCE}").into_boxed_str());
        (full, entry)
    });
    Source::only(Backend::Intel, text, entry)
}

fn reduce_source() -> Source {
    static TEXT: std::sync::OnceLock<&'static str> = std::sync::OnceLock::new();
    let full = *TEXT.get_or_init(|| {
        Box::leak(format!("#define IA_REDUCE 1\n{COMMON}{SOURCE}").into_boxed_str())
    });
    Source::only(Backend::Intel, full, "intel_attn_reduce")
}

fn choose_splits(tune: Tune<'_>, base_groups: usize, max_keys: usize) -> usize {
    let cap = (max_keys / 128).clamp(1, 64);
    if let Some(forced) = tune.splits() {
        return forced.clamp(1, cap);
    }
    if max_keys < tune.split_min_keys() {
        return 1;
    }
    let want = tune.split_goal(|| if max_keys >= 4096 { 128 } else { 64 });
    want.div_ceil(base_groups.max(1)).clamp(1, cap)
}

fn smem_bytes(prefill: bool, width: usize) -> usize {
    if prefill {
        (BQ * width + BK * width + BQ * BK) * 2 + BQ * BK * 4 + BQ * 16
    } else {
        8 * width * 4 + 64
    }
}

#[derive(Clone, Copy, Debug)]
struct AttnSpec {
    seqs: usize,
    rows: usize,
    rows_ext: Extent,
    keys: Extent,
    heads: usize,
    kv_heads: usize,
    width: usize,
    scale: f32,
    kept: RowMap,
    kv_form: &'static dyn Stored,
    fmt: KvFmt,
    prefill: bool,
    splits: usize,
    groups: usize,
    kpf: usize,
}

/// Intel Xe2 FlashAttention-2 prefill and split-KV decode kernel.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.0.prefill { "intel_attn_pf" } else { "intel_attn_dec" },
    sizes = [self.0.rows, self.0.keys.most(), self.0.heads, self.0.width],
    work = self.0.rows * self.0.heads * self.0.keys.most() * self.0.width,
    guess = GUESS,
    accepts = attn_accepts,
    emits = f32_only,
    needs = attn_needs(&self.0),
    order = Order::PerConfig,
    source = attn_source(self.0.prefill, self.0.width, self.0.fmt, self.0.kpf),
    launches = attn_launches,
    load = attn_load,
)]
struct IntelAttn(AttnSpec);

fn attn_accepts(k: &IntelAttn, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == "f32",
        1 | 2 => form.name() == k.0.kv_form.name(),
        _ => !form.narrow(),
    }
}

fn attn_needs(s: &AttnSpec) -> Needs {
    Needs {
        lanes: Lanes::Any,
        group_bytes: smem_bytes(s.prefill, s.width),
        group_threads: THREADS,
        compiler: true,
        lacks: INTEL_LACKS,
        bf16_tile: s.prefill,
        ..Needs::default()
    }
}

fn attn_load(k: &IntelAttn, _: usize) -> Option<Load> {
    let s = &k.0;
    let keys = s.keys.most().max(1) as f64;
    let kv_eb = s.kv_form.element_bytes();
    let out_bytes = 4.0 * s.rows as f64 * s.heads as f64 * s.width as f64;
    let kv_bytes = 2.0
        * kv_eb
        * keys
        * s.kv_heads as f64
        * s.width as f64
        * if s.prefill {
            s.rows.div_ceil(BQ) as f64
        } else {
            s.rows as f64
        };
    if s.prefill {
        Some(Load {
            threads: s.groups.checked_mul(THREADS)?,
            group: THREADS,
            trips: (keys / BK as f64).max(1.0),
            reads: vec![out_bytes, kv_bytes],
            written: out_bytes,
            flight: 256.0,
            group_bytes: smem_bytes(true, s.width) as f64,
            ..Load::default()
        })
    } else {
        let part_bytes =
            4.0 * s.rows as f64 * s.heads as f64 * s.splits as f64 * (s.width + 2) as f64;
        Some(Load {
            threads: s.groups.checked_mul(THREADS)?,
            group: THREADS,
            trips: (keys / (8 * s.splits) as f64).max(1.0),
            reads: vec![out_bytes, kv_bytes],
            written: part_bytes,
            flight: 256.0,
            group_bytes: smem_bytes(false, s.width) as f64,
            ..Load::default()
        })
    }
}

fn attn_launches(k: &IntelAttn, step: &Step) -> Vec<Launch> {
    let s = &k.0;
    let kept = &s.kept;
    let mut args = Vec::with_capacity(18);
    for i in 0..5 {
        args.push(step.read(i));
    }
    let table = step.kept(kept.layout).into_iter().next();
    args.push(table.unwrap_or_else(|| step.read(3)));
    args.push(step.out());
    args.push(Arg::value(&s.scale));
    args.push(Arg::size(s.rows_ext));
    args.push(Arg::size(s.keys));
    for v in [
        s.heads, s.kv_heads, s.splits, kept.mode, kept.param, kept.shift, kept.mask, s.seqs,
    ] {
        args.push(Arg::count(v));
    }
    vec![Launch {
        args,
        shape: Shape::grid((s.groups, 1), THREADS),
    }]
}

/// Merge split-KV partial softmax outputs on Intel Xe2.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "intel_attn_reduce",
    source = reduce_source(),
    order = Order::PerConfig,
    sizes = [self.lists, self.splits, self.width],
    work = self.lists * self.splits * self.width,
    guess = GUESS,
    emits = f32_only,
    accepts = reduce_accepts,
    needs = Needs {
        lacks: INTEL_LACKS,
        compiler: true,
        group_threads: THREADS,
        ..Needs::default()
    },
    load = reduce_load,
    launches = reduce_launches,
)]
struct IntelAttnReduce {
    rows_ext: Extent,
    heads: usize,
    lists: usize,
    splits: usize,
    width: usize,
}

fn reduce_accepts(_: &IntelAttnReduce, _: usize, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

fn reduce_load(r: &IntelAttnReduce, _: usize) -> Option<Load> {
    let lists = r.lists as f64;
    Some(Load {
        threads: r.lists.checked_mul(THREADS)?,
        group: THREADS,
        trips: r.splits as f64,
        reads: vec![4.0 * lists * r.splits as f64 * (r.width + 2) as f64],
        written: 4.0 * lists * r.width as f64,
        flight: 128.0,
        ..Load::default()
    })
}

fn reduce_launches(r: &IntelAttnReduce, step: &Step) -> Vec<Launch> {
    vec![Launch {
        args: vec![
            step.read(0),
            step.out(),
            Arg::size(r.rows_ext),
            Arg::count(r.heads),
            Arg::count(r.splits),
            Arg::count(r.width),
        ],
        shape: Shape::grid((r.lists, 1), THREADS),
    }]
}

fn propose_intel_attn(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let r = ragged_f32(tree, at)?;
    let (q, k, v, slots, positions) = (r.q, r.k, r.v, r.slots, r.positions);
    let (rows, heads, width, seqs, kv_heads, kv_form) =
        (r.rows, r.heads, r.width, r.seqs, r.kv_heads, r.kv_form);
    let rows_ext = tree.node(q).extents.first().copied()?;
    let keys = tree.node(k).extents.get(1).copied()?;
    if rows == 0
        || heads == 0
        || seqs == 0
        || r.context == 0
        || keys.most() == 0
        || !matches!(width, 64 | 128 | 256)
    {
        return None;
    }
    let out_len = rows.checked_mul(heads)?.checked_mul(width)?;
    let lists = rows.checked_mul(heads)?;
    let work = lists.checked_mul(keys.most())?.checked_mul(width)?;
    if work == 0 || out_len.checked_mul(4).is_none() {
        return None;
    }
    let fmt = KvFmt::from_name(kv_form.name())?;
    let kept = row_map(r.kept, r.context)?;
    let tune = Tune::at(&tree.knobs, tessera_lower::plan_target(tree, rows));
    let prefill = rows >= tune.prefill_min_rows();
    let splits = if prefill {
        1
    } else {
        let base_groups = rows.checked_mul(kv_heads)?;
        choose_splits(tune, base_groups, keys.most())
    };
    let groups = if prefill {
        rows.div_ceil(BQ).checked_mul(heads)?
    } else {
        rows.checked_mul(kv_heads)?.checked_mul(splits)?
    };
    let counts = [
        rows,
        keys.most(),
        heads,
        kv_heads,
        splits,
        kept.mode,
        kept.param,
        kept.shift,
        kept.mask,
        seqs,
        width,
        lists,
        groups,
    ];
    if groups == 0
        || groups.checked_mul(THREADS).is_none()
        || counts.into_iter().any(|n| u32::try_from(n).is_err())
    {
        return None;
    }
    let kpf = if prefill { 0 } else { tune.kpf().min(4) };
    let spec = AttnSpec {
        seqs,
        rows,
        rows_ext,
        keys,
        heads,
        kv_heads,
        width,
        scale: r.scale,
        kept,
        kv_form,
        fmt,
        prefill,
        splits,
        groups,
        kpf,
    };
    if splits == 1 {
        return Some(vec![Draft::new(
            IntelAttn(spec),
            [q, k, v, slots, positions],
            out_len,
        )]);
    }
    let split_lists = lists.checked_mul(splits)?;
    let stride = width.checked_add(2)?;
    let part_len = split_lists.checked_mul(stride)?;
    let reduce_work = split_lists.checked_mul(width)?;
    if reduce_work == 0 || part_len.checked_mul(4).is_none() || lists.checked_mul(THREADS).is_none()
    {
        return None;
    }
    let reduce = IntelAttnReduce {
        rows_ext,
        heads,
        lists,
        splits,
        width,
    };
    Some(vec![
        Draft::new(
            IntelAttn(spec),
            [
                Read::Node(q),
                Read::Node(k),
                Read::Node(v),
                Read::Node(slots),
                Read::Node(positions),
            ],
            part_len,
        ),
        Draft::new(reduce, [Read::Draft(0)], out_len),
    ])
}

tessera_device::device_rule!(INTEL_LACKS, "intel_attn", propose_intel_attn);
