//! CUDA warp-cooperative direct and expert-grouped MXFP4 picked matmul rules.

use tessera_cuda_linear::{LINEAR_UTIL, match_clamped_relu2};
use tessera_device::io::x_accepts;
use tessera_device::{Backend, cuda_rule, form_bf16 as plain_bf16, io_defs, needs};
use tessera_device_linear::picked_group::{GRP_BM, HEADER, SORT_SMEM, SORT_THREADS, tile_layout};
use tessera_graph::Order;
use tessera_lower::form::{Load as Stored, writable};
use tessera_lower::{
    Compute, Draft, Kernel, Launch, Load, Ops, Read, Shape, Source, Step, T, Tree, load_key,
    plan_target,
};

const SRC: &str = concat!(
    include_str!("picked_mxfp4.cu"),
    "\n",
    include_str!("k768_tc.cuh")
);
const WIDE_WARPS: usize = 4;
const SMEM_U32_PER_WARP: usize = 140;
const WIDE_SMEM: usize = WIDE_WARPS * SMEM_U32_PER_WARP * 4;
const K768_WIDE_COLS: usize = 32;
const K768_GRP_COLS: usize = 64;
const K768_GRP_COLS_WIDE: usize = 128;
const K768_WIDE_SMEM: usize = 1636 * 4;
const K768_X_ELEMS: usize = 4 * 768;
const K768_GRP_SMEM_BASE: usize = K768_WIDE_SMEM + 4 * 8 + 4 * 4;
const K768_TC8_SMEM: usize = 27_824;
const K768_TC8_HYB_SMEM: usize = 29_872;

fn k768_grp_smem(x_bf16: bool) -> usize {
    K768_GRP_SMEM_BASE + K768_X_ELEMS * if x_bf16 { 2 } else { 4 }
}
const GRP_MAX_BLK: u32 = 4;

pub(crate) const MAX_ROWS: usize = (u32::MAX as usize) - 256;
pub(crate) const MAX_N: usize = (u32::MAX as usize) - 256;
pub(crate) const MAX_K: usize = (u32::MAX as usize) - 1024;

tessera_device::device_module!(
    picked_mxfp4_source,
    picked_mxfp4_source_with = Cuda("picked_mxfp4.kernel", SRC, &[LINEAR_UTIL[0], HEADER])
);

tessera_lower::knob_table! {
    kernel "cuda_picked_mxfp4" as PickedMx4Tune;
    group_min_rows = 16, knob 1..=4096;
    narrow_max_n = 256, knob 0..=1024;
    bf16_narrow_n, knob 0..=1024, unset;
    bf16_narrow_n = 1024, chip "sm_121";
    evict = 1, knob 0..=2;
    evict = 2, chip "sm_121";
    min_blocks, knob 1..=8, unset;
    bf16_tc = 1, knob 0..=1;
    grp_bm, knob 4..=32, unset;
    grp_bn128, knob 0..=1, unset;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum PickKind {
    Wide,
    Nar4,
    Nar8,
    Grp,
}

impl PickKind {
    fn warps(self) -> usize {
        if self == Self::Nar8 { 8 } else { 4 }
    }

    fn threads(self) -> usize {
        self.warps() * 32
    }

    fn smem(self) -> usize {
        match self {
            Self::Wide | Self::Grp => WIDE_SMEM,
            Self::Nar4 | Self::Nar8 => (self.warps() * SMEM_U32_PER_WARP + self.warps()) * 4,
        }
    }

    fn meta(self) -> (&'static str, usize, &'static str, u32) {
        match self {
            Self::Wide => ("cuda_picked_mxfp4_dec_wide", 1, "MX4_WIDE_BLK", 6),
            Self::Nar4 => ("cuda_picked_mxfp4_dec_nar4", 2, "MX4_NAR4_BLK", 6),
            Self::Nar8 => ("cuda_picked_mxfp4_dec_nar8", 3, "MX4_NAR8_BLK", 3),
            Self::Grp => ("cuda_picked_mxfp4_grp4", 5, "MX4_GRP_BLK", GRP_MAX_BLK),
        }
    }

    fn across(self, n: usize) -> usize {
        match self {
            Self::Wide | Self::Grp => n.div_ceil(WIDE_WARPS),
            Self::Nar4 | Self::Nar8 => n,
        }
    }
}

pub(crate) fn max_tiles(rows: usize, count: usize) -> Option<usize> {
    Some(tile_layout(rows, count, GRP_BM)?.0)
}

pub(crate) fn meta_len(rows: usize, count: usize) -> Option<usize> {
    Some(tile_layout(rows, count, GRP_BM)?.1)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn check_bounds(
    rows: usize,
    n: usize,
    k: usize,
    count: usize,
    stride: usize,
    offset: usize,
    repeat: usize,
    first: usize,
) -> Option<()> {
    if rows == 0
        || rows > MAX_ROWS
        || n == 0
        || n > MAX_N
        || k == 0
        || k > MAX_K
        || !k.is_multiple_of(32)
        || count == 0
        || stride == 0
        || repeat == 0
        || !rows.is_multiple_of(repeat)
    {
        return None;
    }
    if offset.checked_add(n)? > stride {
        return None;
    }
    if [rows, n, k, count, stride, offset, repeat, first]
        .iter()
        .any(|&v| u32::try_from(v).is_err())
    {
        return None;
    }
    let x_rows = rows / repeat;
    x_rows.checked_mul(k)?.checked_mul(4)?;
    let row_bytes = (k / 32).checked_mul(17)?;
    count.checked_mul(stride)?.checked_mul(row_bytes)?;
    rows.checked_mul(n)?.checked_mul(4)?;
    Some(())
}

fn common_defs(
    base: Vec<(&'static str, usize)>,
    k: &CudaPickedMxfp4,
) -> Vec<(&'static str, usize)> {
    let mut defs = io_defs(base, k.x_bf16, k.y_bf16, false);
    if k.evict != 1 {
        defs.push(("MX4_EVICT", k.evict as usize));
    }
    if k.relu2 {
        defs.push(("MX4_RELU2", 1));
        if k.mid_bf16 {
            defs.push(("MID_BF16", 1));
        }
        if k.clamp_bits != 0 {
            defs.push(("MX4_CLAMP_BITS", k.clamp_bits as usize));
        }
    }
    if k.is_k768() {
        defs.push(("MX4_K768", 1));
        if k.k768_tc {
            defs.push(("MX4_K768_TC", 1));
            defs.push(("MX4_K768_XROWS", k.k768_xrows()));
            if k.grp_bm > 8 {
                defs.push(("MX4_K768_HYB", 1));
                defs.push(("MX4_K768_HYB_TILES", if k.grp_bm <= 16 { 2 } else { 4 }));
            }
            if k.grp_bn128 {
                defs.push(("MX4_K768_BN128", 1));
            }
        }
        return defs;
    }
    if k.k < 1024 {
        defs.push(("MX4_NO_MAIN", 1));
    }
    if k.k.is_multiple_of(512) {
        defs.push(("MX4_K512", 1));
    }
    if k.k.is_multiple_of(1024) {
        defs.push(("MX4_K1024", 1));
    }
    defs
}

/// Direct or expert-grouped warp-cooperative CUDA picked MXFP4 kernel.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.kind == PickKind::Grp { "cuda_picked_mxfp4_grp" } else { "cuda_picked_mxfp4" },
    sizes = [self.rows, self.n, self.k],
    work = self.rows * self.n * self.k,
    accepts = match input { 0 => plain_bf16(form) == Some(self.x_bf16), 1 => form.name() == self.form.name(), 2 => form.name() == "u32", _ => false },
    emits = x_accepts(self.y_bf16, form),
    needs = needs(Backend::Cuda, self.smem(), self.kind.threads()),
    order = Order::PerConfig,
    source = picked_source(self),
    launches = picked_launches,
    shape = Shape::grid(
        (self.across(), if self.kind == PickKind::Grp { self.aux } else { self.rows }),
        self.kind.threads(),
    ),
    load = picked_load,
    load_key = load_key((
        (self.kind, self.rows, self.n, self.k, self.count, self.stride, self.offset, self.repeat),
        (self.aux, self.x_bf16, self.y_bf16, self.relu2, self.mid_bf16, self.clamp_bits, self.evict, self.min_blocks, self.k768_tc, self.grp_bm, self.grp_bn128, self.form.name()),
    )),
    pdl,
    unproven,
)]
struct CudaPickedMxfp4 {
    kind: PickKind,
    rows: usize,
    n: usize,
    k: usize,
    count: usize,
    stride: usize,
    offset: usize,
    repeat: usize,
    aux: usize,
    x_bf16: bool,
    y_bf16: bool,
    relu2: bool,
    mid_bf16: bool,
    clamp_bits: u32,
    evict: u32,
    min_blocks: Option<u32>,
    k768_tc: bool,
    grp_bm: usize,
    grp_bn128: bool,
    form: &'static dyn Stored,
}

impl CudaPickedMxfp4 {
    fn is_k768(&self) -> bool {
        matches!(self.kind, PickKind::Wide | PickKind::Grp)
            && self.k == 768
            && self.n.is_multiple_of(2)
            && self.offset.is_multiple_of(2)
            && self.stride.is_multiple_of(2)
    }

    fn k768_xrows(&self) -> usize {
        8
    }

    fn max_blk(&self) -> u32 {
        if self.k768_tc {
            3
        } else if self.is_k768()
            && (self.kind == PickKind::Wide || (self.kind == PickKind::Grp && self.x_bf16))
        {
            8
        } else {
            self.kind.meta().3
        }
    }

    fn across(&self) -> usize {
        if self.is_k768() {
            let cols = if self.kind == PickKind::Grp {
                if self.k768_tc && self.grp_bn128 {
                    K768_GRP_COLS_WIDE
                } else {
                    K768_GRP_COLS
                }
            } else {
                K768_WIDE_COLS
            };
            self.n.div_ceil(cols)
        } else {
            self.kind.across(self.n)
        }
    }

    fn smem(&self) -> usize {
        if self.k768_tc {
            if self.grp_bm <= 8 {
                K768_TC8_SMEM
            } else {
                K768_TC8_HYB_SMEM
            }
        } else if self.is_k768() {
            if self.kind == PickKind::Grp {
                k768_grp_smem(self.x_bf16)
            } else {
                K768_WIDE_SMEM
            }
        } else {
            self.kind.smem()
        }
    }
}

fn picked_source(k: &CudaPickedMxfp4) -> Source {
    let (base_entry, kind, blk_def, _) = k.kind.meta();
    let entry = if k.kind == PickKind::Grp && k.is_k768() {
        "cuda_picked_mxfp4_grp4_k768"
    } else {
        base_entry
    };
    let mut defs = vec![("MX4_ONLY_KIND", kind)];
    if let Some(mb) = k.min_blocks {
        defs.push((blk_def, mb as usize));
    }
    let defs = common_defs(defs, k);
    picked_mxfp4_source_with(entry, defs)
}

fn picked_launches(k: &CudaPickedMxfp4, step: &Step) -> Vec<Launch> {
    let counts = [k.n, k.k, k.count, k.stride, k.offset, k.repeat, k.aux];
    vec![Launch::plain(step, &counts, k.shape().expect("a grid"))]
}

fn picked_load(k: &CudaPickedMxfp4, _: usize) -> Option<Load> {
    let x_elem = if k.x_bf16 { 2 } else { 4 };
    let y_elem = if k.y_bf16 { 2 } else { 4 };
    let x_rows = k.rows / k.repeat;
    let threads = k.kind.threads();
    let (tile_rows, meta_bytes, step_k, float_ops, held) = if k.kind == PickKind::Grp {
        let bm = k.grp_bm;
        let est = k.rows.div_ceil(bm).max(k.rows.min(k.count));
        let mlen = tile_layout(k.rows, k.count, bm)?.1;
        let fops = if k.k768_tc { 12.0 } else { 40.0 };
        (est, 4 * mlen, 1024.0, fops, 64.0)
    } else {
        let sk = match k.kind {
            PickKind::Nar4 => 4096.0,
            PickKind::Nar8 => 8192.0,
            _ => 1024.0,
        };
        (k.rows, 4 * k.rows, sk, 24.0, 48.0)
    };
    let groups = k.across() * tile_rows;
    let trips = if k.is_k768() {
        if k.k768_tc && k.grp_bn128 { 8.0 } else { 4.0 }
    } else {
        (k.k as f64 / step_k).max(1.0)
    };
    Some(Load {
        threads: groups * threads,
        group: threads,
        trips,
        trip: Ops {
            float: float_ops,
            int: 20.0,
            loads: 1.5,
            width: 16.0,
            fresh: 1.0,
            shared: 1.0,
            held,
            e2m1: 32.0,
            ..Ops::default()
        },
        reads: vec![
            k.form.bytes(tile_rows * k.n * k.k) as f64,
            (x_elem * x_rows * k.k) as f64,
            meta_bytes as f64,
        ],
        written: (y_elem * k.rows * k.n) as f64,
        flight: 256.0,
        group_bytes: k.smem() as f64,
    })
}

/// Groups routed MXFP4 picks into `bm` tiles plus OOB.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_picked_mxfp4_group",
    sizes = [self.rows, self.count, self.bm],
    work = self.rows + self.count,
    accepts = grp_meta_accepts,
    emits = u32_only,
    needs = needs(Backend::Cuda, SORT_SMEM, SORT_THREADS),
    order = Order::PerConfig,
    source = picked_mxfp4_source_with("cuda_picked_mxfp4_group", [("MX4_ONLY_KIND", 4)]),
    launches = grp_meta_launches,
    shape = Shape::grid((1, 1), SORT_THREADS),
    load = grp_meta_load,
    load_key = load_key((self.rows, self.count, self.first, self.bm)),
    shared,
    pdl,
    unproven,
)]
struct CudaPickedMxfp4Group {
    rows: usize,
    count: usize,
    first: usize,
    bm: usize,
}

fn grp_meta_accepts(_: &CudaPickedMxfp4Group, input: usize, form: &dyn Stored) -> bool {
    input == 0 && form.name() == "u32"
}

fn u32_only<K>(_: &K, form: &dyn Stored) -> bool {
    form.name() == "u32"
}

fn grp_meta_launches(g: &CudaPickedMxfp4Group, step: &Step) -> Vec<Launch> {
    let counts = [g.rows, g.count, g.first, g.bm];
    vec![Launch::plain(step, &counts, g.shape().expect("a grid"))]
}

fn grp_meta_load(g: &CudaPickedMxfp4Group, _: usize) -> Option<Load> {
    let out_words = tile_layout(g.rows, g.count, g.bm)?.1;
    Some(Load {
        threads: SORT_THREADS,
        group: SORT_THREADS,
        trips: g.rows.div_ceil(SORT_THREADS).max(1) as f64,
        reads: vec![(4 * g.rows) as f64],
        written: (4 * out_words) as f64,
        flight: 64.0,
        group_bytes: SORT_SMEM as f64,
        ..Load::default()
    })
}

fn propose_picked_mxfp4(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let y_bf16 = plain_bf16(writable(tree.node(at).form))?;
    let (mat_t, relu2, mid_bf16, clamp_bits) = match match_clamped_relu2(tree, at) {
        Some((m, mid, clamp)) => (m, true, mid, clamp),
        None => (at, false, false, 0),
    };
    let site: tessera_sites::Matmul = tree.site(mat_t)?;
    let pick = site.picked?;
    if site.form.name() != "mxfp4" || tree.node(pick.ids).form.name() != "u32" {
        return None;
    }
    let x_bf16 = plain_bf16(tree.node(site.x).form)?;
    let first = pick.first.unwrap_or(0);
    let x_elems = tree.elements(site.x);
    if site.k == 0 || !x_elems.is_multiple_of(site.k) {
        return None;
    }
    let x_rows = x_elems / site.k;
    if x_rows == 0 || !site.m.is_multiple_of(x_rows) || site.m / x_rows != pick.repeat {
        return None;
    }
    if tree.elements(pick.ids) != site.m || tree.elements(at) != site.m.checked_mul(site.n)? {
        return None;
    }
    check_bounds(
        site.m,
        site.n,
        site.k,
        pick.count,
        pick.stride,
        pick.offset,
        pick.repeat,
        first,
    )?;

    let target = plan_target(tree, x_rows);
    let tune = PickedMx4Tune::at(&tree.knobs, target);
    let evict = tune.evict() as u32;
    let min_blocks = tune.min_blocks().map(|v| v as u32);
    let k768_ok = site.k == 768
        && site.n.is_multiple_of(2)
        && pick.offset.is_multiple_of(2)
        && pick.stride.is_multiple_of(2);
    let k768_tc = k768_ok
        && tune.bf16_tc() != 0
        && tree.compute_at(at) == Compute::Bf16
        && tree.compute_at(mat_t) == Compute::Bf16
        && tessera_device::sm_arch(&tree.chip).is_some_and(|v| v >= 80);
    let grp_bm = if k768_tc {
        tune.grp_bm().unwrap_or(if x_rows <= 8 {
            8
        } else if x_rows <= 16 {
            16
        } else {
            32
        })
    } else {
        GRP_BM
    };
    let grp_bn128 = k768_tc
        && tune
            .grp_bn128()
            .map_or(x_rows >= 8 && site.n >= K768_GRP_COLS_WIDE, |v| v != 0);
    let make = |kind: PickKind, aux: usize| {
        let tc = kind == PickKind::Grp && k768_tc;
        let mut kern = CudaPickedMxfp4 {
            kind,
            rows: site.m,
            n: site.n,
            k: site.k,
            count: pick.count,
            stride: pick.stride,
            offset: pick.offset,
            repeat: pick.repeat,
            aux,
            x_bf16,
            y_bf16,
            relu2,
            mid_bf16,
            clamp_bits,
            evict,
            min_blocks: None,
            k768_tc: tc,
            grp_bm: if tc { grp_bm } else { GRP_BM },
            grp_bn128: tc && grp_bn128,
            form: site.form,
        };
        kern.min_blocks = min_blocks.map(|v| v.min(kern.max_blk()));
        kern
    };
    let use_grouped = site.m >= tune.group_min_rows();
    let grp_layout = if k768_tc {
        tile_layout(site.m, pick.count, grp_bm)
    } else {
        max_tiles(site.m, pick.count).zip(meta_len(site.m, pick.count))
    };
    if use_grouped
        && let Some((mt, mlen)) = grp_layout
        && u16::try_from(mt).is_ok()
        && u32::try_from(mlen).is_ok()
    {
        let kern = make(PickKind::Grp, mt);
        if u32::try_from(kern.across()).is_ok() {
            let group = CudaPickedMxfp4Group {
                rows: site.m,
                count: pick.count,
                first,
                bm: grp_bm,
            };
            return Some(vec![
                Draft::new(group, [Read::Node(pick.ids)], mlen),
                Draft::new(
                    kern,
                    [Read::Node(site.x), Read::Node(site.w), Read::Draft(0)],
                    site.m * site.n,
                ),
            ]);
        }
    }

    let explicit_narrow = tree
        .knobs
        .lookup_at("cuda_picked_mxfp4", "narrow_max_n", &target)
        .is_some();
    let narrow_max_n = if !explicit_narrow && x_bf16 {
        tune.bf16_narrow_n().unwrap_or(tune.narrow_max_n())
    } else {
        tune.narrow_max_n()
    };
    let kind = if site.n <= narrow_max_n && site.k >= 2048 {
        if site.k >= 4096 {
            PickKind::Nar8
        } else {
            PickKind::Nar4
        }
    } else {
        PickKind::Wide
    };
    let kern = make(kind, first);
    u32::try_from(kern.across()).ok()?;
    u16::try_from(site.m).ok()?;
    Some(vec![Draft::new(
        kern,
        [site.x, site.w, pick.ids],
        site.m * site.n,
    )])
}

cuda_rule!("cuda_picked_mxfp4", propose_picked_mxfp4);
