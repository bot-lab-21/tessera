//! Multi-output Blackwell MXFP8 prefill matmul sharing one quantized input.

use super::{
    FlatGather, MAX_N, PrepBlock, SMEM_128_FLAT, check_bounds, flat_gather_info, flat_prep_len,
    flat_row_words, make_prep_draft, mm128_source, mxfp8_prefill_source_with, pick_split_k,
    pre_len, prefill_base_load, prefill_knobs, smem_128, ws128, y_bytes,
};
use tessera_device::{Backend, cuda_rule, f32_only, io_defs, needs};
use tessera_graph::{DType, Op, Order, Select};
use tessera_kernel_registry::names;
use tessera_linear::io::x_accepts;
use tessera_linear::mxfp8_siblings_fused;
use tessera_lower::form::Load as Stored;
use tessera_lower::kernels::GatherRows;
use tessera_lower::{
    Arg, Compute, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Term, Tree,
    load_key,
};

/// Sibling MXFP8 prefill projections on one 128x128 grid.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.ks > 1 { "cuda_mm_mxfp8_128_multi_sk" } else { "cuda_mm_mxfp8_128_multi" },
    sizes = [self.m, self.total_n(), self.k],
    work = (self.m as f64) * (self.total_n() as f64) * (self.k as f64),
    accepts = if input == 0 { form.name() == if self.flat == 1 { "u32" } else { "f32" } } else { form.name() == self.form.name() },
    emits = if self.ks > 1 { f32_only(self, form) } else { x_accepts(self.y_bf16, form) },
    emits_at = if self.ks > 1 { f32_only(self, form) } else { x_accepts(self.y_bf16, form) },
    needs = self.multi_needs(),
    order = Order::PerConfig,
    source = self.multi_source(),
    launches = multi_launches,
    shape = self.grid_shape(),
    load = multi_load,
    load_key = load_key((
        self.count, (self.ws, self.ws_w_stages, self.ws_swiz, self.ws_band), self.units, self.m, self.ns, self.k, self.ks, self.y_bf16, self.flat,
        self.form.name(), self.min_blocks,
    )),
    pdl,
    unproven,
)]
struct CudaMxfp8Multi {
    count: u8,
    ws: bool,
    ws_w_stages: usize,
    ws_swiz: usize,
    ws_band: usize,
    units: usize,
    m: usize,
    ns: [usize; 4],
    k: usize,
    ks: usize,
    y_bf16: bool,
    flat: u8,
    form: &'static dyn Stored,
    min_blocks: Option<u32>,
}

impl CudaMxfp8Multi {
    fn total_n(self) -> usize {
        self.ns[..self.count as usize].iter().sum()
    }
    fn total_nb(self) -> usize {
        self.ns[..self.count as usize]
            .iter()
            .map(|&n| n.div_ceil(128))
            .sum()
    }
    fn entry(self) -> &'static str {
        let entries = if self.form.name() == "mxfp8p" {
            names!(["cuda_mxfp8p_128_"] "m2" "m3" "m4" "m2_flat" "m3_flat" "m4_flat" "m2_sk" "m3_sk" "m4_sk")
        } else {
            names!(["cuda_mxfp8_128_"] "m2" "m3" "m4" "m2_flat" "m3_flat" "m4_flat" "m2_sk" "m3_sk" "m4_sk")
        };
        let offset = if self.ks > 1 {
            6
        } else {
            3 * usize::from(self.flat != 0)
        };
        entries[offset + usize::from(self.count - 2)]
    }
    fn multi_needs(self) -> Needs {
        if self.ws {
            let sm = if self.flat != 0 {
                ws128::SMEM_WS128_X2D
            } else {
                ws128::ws_smem(self.ws_w_stages, self.y_bf16 && self.ks == 1)
            };
            return Needs {
                mxfp8_tile: true,
                dynamic_shared: sm,
                ..needs(Backend::Cuda, 0, ws128::THREADS_WS128)
            };
        }
        let sm = if self.flat != 0 {
            SMEM_128_FLAT
        } else {
            smem_128(self.k)
        };
        Needs {
            mxfp8_tile: true,
            ..needs(Backend::Cuda, sm, 256)
        }
    }
    fn multi_source(self) -> Source {
        if self.ws {
            return ws128::ws128_source(
                ws128::multi_entry(self.count, self.ks, self.flat),
                self.y_bf16,
                false,
                self.ws_w_stages,
                self.ws_swiz,
                self.ws_band,
            );
        }
        mm128_source(
            self.entry(),
            self.k,
            [
                false,
                self.y_bf16,
                false,
                self.form.name() == "mxfp8p",
                self.flat == 2,
                false,
            ],
            self.min_blocks,
            None,
        )
    }
    fn grid_shape(self) -> Shape {
        if self.ws {
            let tiles = self.total_nb() * self.m.div_ceil(128) * self.ks;
            let cap = if self.flat == 2 && self.units > 64 {
                self.units.saturating_sub(4)
            } else {
                self.units
            };
            return ws128::ws128_grid(tiles, cap);
        }
        Shape::grid((self.total_nb() * self.ks, self.m.div_ceil(128)), 256)
    }
}

fn multi_launches(k: &CudaMxfp8Multi, step: &Step) -> Vec<Launch> {
    let c = k.count as usize;
    let mut args: Vec<Arg> = (0..=c).map(|i| step.read(i)).collect();
    if k.ks > 1 {
        args.push(step.out());
    } else {
        args.extend((0..c).map(|i| step.out_at(i)));
    }
    args.push(Arg::count(k.m));
    args.extend(k.ns[..c].iter().map(|&n| Arg::count(n)));
    args.push(Arg::count(k.k));
    if k.ks > 1 {
        args.push(Arg::count(k.ks));
    }
    vec![Launch {
        args,
        shape: k.grid_shape(),
    }]
}

fn multi_load(k: &CudaMxfp8Multi, _: usize) -> Option<Load> {
    let (c, total_n, m_tiles) = (k.count as usize, k.total_n(), k.m.div_ceil(128));
    let y_elem = y_bytes(k.ks, k.y_bf16);
    let mut reads = Vec::with_capacity(1 + c);
    let x_words = match k.flat {
        2 => flat_row_words(k.m, k.k),
        1 => flat_prep_len(k.m, k.k),
        _ => pre_len(k.m, k.k),
    };
    reads.push((4 * x_words) as f64);
    reads.extend(k.ns[..c].iter().map(|&n| k.form.bytes(n * k.k) as f64));
    if k.ks == 1 && m_tiles > 1 {
        let width = ws128::group_width(k.ws_swiz);
        for &n in &k.ns[..c] {
            reads.resize(
                reads.len() + n.div_ceil(width) * (m_tiles / 2),
                k.form.bytes(n.min(width) * k.k) as f64,
            );
        }
    }
    let (group, bk, trips, smem) = if k.ws {
        (
            ws128::THREADS_WS128,
            128usize,
            (k.k / 128) as f64 / k.ks as f64,
            if k.flat != 0 {
                ws128::SMEM_WS128_X2D
            } else {
                ws128::ws_smem(k.ws_w_stages, k.y_bf16 && k.ks == 1)
            },
        )
    } else {
        (
            256usize,
            64usize,
            (k.k / 32) as f64 * 0.5 / k.ks as f64,
            if k.flat != 0 {
                SMEM_128_FLAT
            } else {
                smem_128(k.k)
            },
        )
    };
    let stats = (
        trips,
        (y_elem * k.m * total_n) as f64,
        112.0,
        10_240.0 / (group as f64 * 16.0),
    );
    let mut load = prefill_base_load(k.total_nb() * k.ks * m_tiles, group, reads, stats);
    load.group_bytes = smem as f64;
    load.trip.fp8_flops = (2 * 128 * 128 * bk / group) as f64;
    Some(load)
}

/// Fused split-K reduction for two to four sibling MXFP8 projections.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_mm_mxfp8_multi_reduce",
    sizes = [self.m, self.total_n(), self.ks],
    work = (self.m as f64) * (self.total_n() as f64) * (self.ks as f64),
    accepts = form.name() == "f32",
    emits = x_accepts(self.y_bf16, form),
    emits_at = x_accepts(self.y_bf16, form),
    needs = Needs { mxfp8_tile: true, ..needs(Backend::Cuda, 0, 256) },
    order = Order::PerConfig,
    source = multi_red_source(self),
    launches = multi_red_launches,
    shape = self.grid_shape(),
    load = multi_red_load,
    load_key = load_key((self.count, self.m, self.ns, self.ks, self.y_bf16, self.min_blocks)),
    pdl,
    unproven,
)]
struct CudaMxfp8MultiReduce {
    count: u8,
    m: usize,
    ns: [usize; 4],
    ks: usize,
    y_bf16: bool,
    min_blocks: Option<u32>,
}

impl CudaMxfp8MultiReduce {
    fn total_n(self) -> usize {
        self.ns[..self.count as usize].iter().sum()
    }
    fn grid_shape(self) -> Shape {
        Shape::grid(((self.m * (self.total_n() / 4)).div_ceil(256), 1), 256)
    }
}

fn multi_red_source(r: &CudaMxfp8MultiReduce) -> Source {
    let entry = match r.count {
        2 => "cuda_mxfp8_multi_reduce_m2",
        3 => "cuda_mxfp8_multi_reduce_m3",
        4 => "cuda_mxfp8_multi_reduce_m4",
        _ => unreachable!("multi reduce supports 2 to 4 outputs"),
    };
    let defs = io_defs(
        r.min_blocks.map(|v| ("CMX_RED_MIN_BLK", v as usize)),
        false,
        r.y_bf16,
        false,
    );
    mxfp8_prefill_source_with(entry, defs)
}

fn multi_red_launches(r: &CudaMxfp8MultiReduce, step: &Step) -> Vec<Launch> {
    let c = r.count as usize;
    let mut args = vec![step.read(0)];
    args.extend((0..c).map(|i| step.out_at(i)));
    args.push(Arg::count(r.m));
    args.extend(r.ns[..c].iter().map(|&n| Arg::count(n)));
    args.push(Arg::count(r.ks));
    vec![Launch {
        args,
        shape: r.grid_shape(),
    }]
}

fn multi_red_load(r: &CudaMxfp8MultiReduce, _: usize) -> Option<Load> {
    let (total_n, y_elem) = (r.total_n(), if r.y_bf16 { 2 } else { 4 });
    let groups = (r.m * (total_n / 4)).div_ceil(256);
    Some(Load {
        threads: groups * 256,
        group: 256,
        trips: r.ks as f64,
        reads: vec![(4 * r.ks * r.m * total_n) as f64],
        written: (y_elem * r.m * total_n) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

pub(crate) fn check_multi_bounds(m: usize, ns: &[usize], k: usize, ks: usize) -> Option<()> {
    let (mut total_n, mut total_nb) = (0usize, 0usize);
    for &n in ns {
        check_bounds(m, n, k, ks)?;
        total_n = total_n.checked_add(n)?;
        total_nb = total_nb.checked_add(n.div_ceil(128))?;
    }
    if total_n > MAX_N {
        return None;
    }
    m.checked_mul(total_n)?.checked_mul(ks)?.checked_mul(4)?;
    u32::try_from(total_nb.checked_mul(m.div_ceil(128))?).ok()?;
    i32::try_from(total_nb.checked_mul(ks)?).ok()?;
    i32::try_from(m.checked_mul(total_n / 4)?.div_ceil(256)).ok()?;
    Some(())
}

fn has_moe_mx4(tree: &Tree, x: T) -> bool {
    tree.readers_of(x).into_iter().any(|u| {
        let n = tree.node(u);
        if n.term != Term::Op(Op::Matmul) || n.args.first() != Some(&x) {
            return false;
        }
        n.args.get(1).is_some_and(|&pick| {
            let pn = tree.node(pick);
            pn.term == Term::Op(Op::Select(Select::Gather))
                && pn
                    .args
                    .first()
                    .is_some_and(|&w| matches!(tree.node(w).form.name(), "mxfp4" | "mxfp4p"))
        })
    })
}

fn attach_outputs(draft: Draft, m: usize, group: &[(T, T, usize)]) -> Draft {
    group[1..]
        .iter()
        .fold(draft, |d, &(t, _, n)| d.also(t, m * n))
}

/// Shared `[local_flat_row_prep, gather_rows]` drafts replacing `x_all`.
pub fn flat_gather_drafts(
    fg: FlatGather,
    k: usize,
    x_bf16: bool,
    evict: Option<u32>,
    block: PrepBlock,
) -> [Draft; 2] {
    let prep = make_prep_draft(fg.x_own, fg.local_m, k, x_bf16, evict, block, 2);
    let gather = GatherRows {
        len: fg.total_words,
        start: fg.start_words,
        wire: DType::F32,
        bf16: false,
    };
    [prep, Draft::new(gather, [Read::Draft(0)], fg.total_words)]
}

fn propose_128_multi(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if tree.compute_at(at) != Compute::Bf16 {
        return None;
    }
    let (first, mut group, y_bf16, tune, flat_g) = match mxfp8_siblings_fused(tree, at, 16, 32, 0) {
        Some((first, group, y_bf16)) => {
            let tune = prefill_knobs(tree, first.m);
            if let Some(fg) = (tune.flat_prep >= 2)
                .then(|| flat_gather_info(tree, first.x, first.m, first.k, first.x_bf16))
                .flatten()
            {
                (first, group, y_bf16, tune, Some(fg))
            } else {
                let (first, group, y_bf16) = super::prep::prefill_siblings(tree, at)?;
                let tune = prefill_knobs(tree, first.m);
                (first, group, y_bf16, tune, None)
            }
        }
        None => return None,
    };
    let split_32 = group.len() >= 5 && group.len() % 4 == 1;
    group.truncate(if split_32 { 3 } else { 4 });
    let (m, k, x, bf) = (first.m, first.k, first.x, first.x_bf16);
    let planar = first.form.name() == "mxfp8p" && k.is_multiple_of(256);
    if tune.tile_128s == Some(2)
        || !(planar || first.form.name() == "mxfp8")
        || m < tune.min_rows_128
    {
        return None;
    }
    let (mut ns, count) = ([0usize; 4], group.len());
    let mut reads = vec![Read::Draft(0)];
    for (i, &(_, w, n)) in group.iter().enumerate() {
        ns[i] = n;
        reads.push(Read::Node(w));
    }
    let total_n: usize = ns[..count].iter().sum();
    let total_nb: usize = ns[..count].iter().map(|&n| n.div_ceil(128)).sum();
    let base = m.div_ceil(128) * total_nb;
    let (mg, target) = (tune.min_groups_128, tune.target_sk_groups);
    let ks = if flat_g.is_some() {
        1
    } else {
        pick_split_k(base, mg, target, k / 128, 4, 8, m, total_n)
    };
    check_multi_bounds(m, &ns[..count], k, ks)?;
    let flat: u8 = if flat_g.is_some() {
        2
    } else if tune.flat_prep >= 1 && ks == 1 && k.is_multiple_of(256) && has_moe_mx4(tree, x) {
        1
    } else {
        0
    };
    if flat == 2 {
        reads[0] = Read::Draft(1);
    }
    let ws = tune.tma_ws && ws128::can_ws128(planar, k, m, false, flat, tune.ws_min_rows);
    let mm = CudaMxfp8Multi {
        count: count as u8,
        ws,
        ws_w_stages: if ws && flat == 0 { tune.ws_w_stages } else { 0 },
        ws_swiz: if ws { tune.ws_swiz } else { 0 },
        ws_band: if ws { tune.ws_band } else { 0 },
        units: tree.units,
        m,
        ns,
        k,
        ks,
        y_bf16: ks == 1 && y_bf16,
        flat,
        form: first.form,
        min_blocks: tune.mm_blk,
    };
    let attach = |d| attach_outputs(d, m, &group);
    let len = m * ns[0];
    if let Some(fg) = flat_g {
        let [prep, gather] = flat_gather_drafts(fg, k, bf, tune.evict, tune.prep_blk);
        return Some(vec![prep, gather, attach(Draft::new(mm, reads, len))]);
    }
    let prep = make_prep_draft(x, m, k, bf, tune.evict, tune.prep_blk, flat);
    let covered: Vec<T> = group.iter().map(|&(t, _, _)| t).collect();
    let fold = (flat == 0)
        .then(|| super::prep::wide_fold(tree, x, at, m, k, &covered))
        .flatten();
    let tail = if ks == 1 {
        vec![attach(Draft::new(mm, reads, len))]
    } else {
        let red = CudaMxfp8MultiReduce {
            count: count as u8,
            m,
            ns,
            ks,
            y_bf16,
            min_blocks: tune.red_blk,
        };
        vec![
            Draft::new(mm, reads, ks * m * total_n),
            attach(Draft::new(red, [Read::Draft(1)], len)),
        ]
    };
    let mut out: Vec<Draft> = std::iter::once(prep)
        .chain(tail.clone())
        .map(|d| d.choice(0))
        .collect();
    if let Some(wf) = fold {
        out.extend(std::iter::once(wf).chain(tail).map(|d| d.choice(1)));
    }
    Some(out)
}

cuda_rule!("cuda_mm_mxfp8_128_multi", propose_128_multi);
