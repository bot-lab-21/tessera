//! Metal 4 picked-group tensor-op and split-NR lowering rule.

use crate::pg_group::{GroupMode, group_draft_for, indirect_meta_offset, pick_turn_draft};
use crate::pg_meta::{
    pg_bm_for, pg_nax_entry, pg_nax_name, pg_sg_nblk, pg_sg_threads, pg_split_on, pg_split_order,
    pg_swiz4_on, pg_tx_entry, pg_tx_mode, pg_tx_smem, pg_ws_name, pg_ws32_for,
};
use crate::pg_split::{
    PickedTrellisPfSwizMetal, PickedTrellisSkSwizMetal, pf_swiz_draft, sk_swiz_draft,
};
use crate::{split_source, tx_source};
use tessera_graph::Order;
use tessera_linear::io::{BLOCK, THREADS};
use tessera_linear::trellis_form::max_tiles;
use tessera_lower::Backend;
use tessera_lower::form::Load as Stored;
use tessera_lower::sites::Coded;
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Tree};
use tessera_mem::trellis::{Q7X_BOOK, parse_form_any, parse_mix_half};
use tessera_metal_trellis::{
    GUESS, ScaleForm, grouped_accepts, grouped_load, pick_reduce_draft, picked_scale_args,
};

const LACKS: &[Backend] = Backend::Metal.others();

tessera_lower::knob_table! {
    kernel "picked_trellis_metal" as PgTune;
    grp_split_goal = 0, knob 0..=16384;
    grp_split_goal = 4096, chip "applegpu_g17d";
    grp_split_cap, knob 1..=8, dynamic;
    pg_tx_bm = 0, knob 0..=64;
    pg_tx_bm = 32, rows 16..=u64::MAX;
    pg_tx_bm = 32, chip "applegpu_g17d";
    pg_tx_s10 = 0, knob 0..=5;
    pg_tx_s10 = 5, chip "applegpu_g17d";
    pg_ws32, knob 0..=11, dynamic;
    pg_ws32_hi, knob 0..=11, unset;
    pg_ws32_max_rows = 240, knob 0..=1024;
    pg_bm64_min_rows = 0, knob 0..=2048;
    pg_lpt = 1, knob 0..=3;
    pg_swiz4 = 0, knob 0..=1;
    pg_split_nr = 0, knob 0..=1;
    group_heavy_first = 0, knob 0..=1;
    group_heavy_first = 1, chip "applegpu_g17d";
    indirect_dispatch = 0, knob 0..=1;
    indirect_dispatch = 1, chip "applegpu_g17d";
}

/// Companion knob reader combining base and picked-group tables.
#[derive(Clone, Copy)]
struct PgKnobs<'a> {
    tree: &'a Tree<'a>,
    rows: usize,
    pg: PgTune<'a>,
}

impl<'a> PgKnobs<'a> {
    fn at(tree: &'a Tree<'a>, rows: usize) -> Self {
        let tgt = tessera_lower::plan_target(tree, rows);
        Self {
            tree,
            rows,
            pg: PgTune::at(&tree.knobs, tgt),
        }
    }

    fn base(&self, name: &str, default: usize) -> usize {
        let tgt = tessera_lower::plan_target(self.tree, self.rows);
        self.tree
            .knobs
            .read_default("picked_trellis_metal", name, Some(&tgt), &[], default)
    }

    fn grp_splits(&self) -> Option<usize> {
        let tgt = tessera_lower::plan_target(self.tree, self.rows);
        self.tree
            .knobs
            .at("picked_trellis_metal", "grp_splits", &tgt)
    }

    fn grp_split_max_n(&self) -> usize {
        let def = if self.tree.chip == "applegpu_g17d" {
            2304
        } else {
            2048
        };
        self.base("grp_split_max_n", def)
    }
}

/// Chooses the K-split factor for grouped picked expert decode.
fn split_k_grouped(knobs: PgKnobs<'_>, rows: usize, count: usize, n: usize, k: usize) -> usize {
    let ibs = k / BLOCK;
    if ibs <= 1 || k < knobs.base("grp_split_min_k", 4096) || n > knobs.grp_split_max_n() {
        return 1;
    }
    if let Some(s) = knobs.grp_splits() {
        return s.clamp(1, ibs);
    }
    let goal = knobs.pg.grp_split_goal();
    if goal == 0 {
        return 1;
    }
    let c = count.max(1) as f64;
    let active = (c * (1.0 - (1.0 - 1.0 / c).powi(rows.min(i32::MAX as usize) as i32)))
        .ceil()
        .max(1.0) as usize;
    let base = (n / BLOCK) * active;
    if base >= goal {
        return 1;
    }
    let cap = knobs
        .pg
        .grp_split_cap(|| if rows <= 12 { 8 } else { 4 })
        .min(ibs);
    let want = goal.div_ceil(base.max(1)).clamp(1, cap);
    (2..=want)
        .rev()
        .find(|d| ibs.is_multiple_of(*d))
        .unwrap_or(want)
}

fn pg_kernel_name(site: &Coded, split_nr: bool, ws32: u8, swiz4: bool, kind: u8) -> &'static str {
    let base = if split_nr {
        pg_nax_name(ws32, kind)
    } else {
        pg_ws_name(ws32, swiz4, kind)
    };
    site.form.suffixed(base)
}

fn pg_kernel_source(split_nr: bool, entry: &'static str) -> Source {
    if split_nr {
        split_source(entry)
    } else {
        tx_source(entry)
    }
}

/// Shared split-K load model for grouped decode PSOs.
pub(crate) fn pg_sk_load_for(
    s: Coded,
    (splits, bm): (usize, usize),
    su: ScaleForm,
    (blk, th): (usize, usize),
    scale: f64,
    pre_reads: &[f64],
    has_xh: bool,
) -> Option<Load> {
    let out = s.rows * s.n;
    let down = max_tiles(s.rows, s.count, bm);
    let mut reads = Vec::with_capacity(pre_reads.len() + 5);
    reads.extend_from_slice(pre_reads);
    reads.extend([
        s.form.bytes(out * s.k) as f64 * scale,
        (4 * (s.rows / s.repeat) * s.k) as f64 * scale,
        (4 * (1 + 3 * down + s.rows)) as f64 * scale,
        su.bytes(s.rows * s.k) * scale,
    ]);
    if has_xh {
        reads.push((2 * s.rows * s.k) as f64 * scale);
    }
    let mut load = Load {
        threads: (s.n / blk) * splits * down * th,
        group: th,
        trips: (s.k / BLOCK).div_ceil(splits) as f64,
        reads,
        written: (4 * splits * out) as f64 * scale,
        flight: 1024.0,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    Some(load)
}

/// Non-split Metal 4 grouped tensor-op decode kernel.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = pg_kernel_name(&self.site, self.split_nr, self.ws32, self.swiz4, 1),
    sizes = [self.site.rows, self.site.n, self.site.k],
    work = self.site.rows * self.site.n * self.site.k / if self.split_nr { 2 } else { 1 },
    guess = GUESS,
    accepts = pg_accepts,
    emits = tessera_linear::f32_only,
    needs = Needs {
        tensor_ops: true,
        ..Needs::metal(pg_threads(self), pg_tx_smem(self.bm, self.s10, self.ws32, false))
    },
    order = Order::PerConfig,
    source = pg_kernel_source(self.split_nr, pg_entry(self)),
    launches = pg_launches,
    load = pg_load,
)]
struct PickedTrellisPgMetal {
    site: Coded,
    bits: u32,
    book: u32,
    bm: usize,
    scales: [ScaleForm; 2],
    turned_at: Option<usize>,
    indirect: bool,
    s10: u8,
    ws32: u8,
    swiz4: bool,
    split_nr: bool,
}

fn pg_threads(p: &PickedTrellisPgMetal) -> usize {
    if p.s10 == 5 && p.bits == 6 {
        pg_sg_threads(p.bm, false, p.ws32)
    } else {
        THREADS
    }
}

fn pg_accepts(p: &PickedTrellisPgMetal, input: usize, form: &dyn Stored) -> bool {
    grouped_accepts(&p.site, p.scales, p.turned_at, input, form)
}

fn pg_entry(p: &PickedTrellisPgMetal) -> &'static str {
    if p.split_nr {
        return pg_nax_entry(p.bm, p.ws32, 1);
    }
    pg_tx_entry(p.bm, p.bits, false, p.s10, p.ws32, p.swiz4)
}

fn pg_load(p: &PickedTrellisPgMetal, _: usize) -> Option<Load> {
    let mut load = grouped_load(&p.site, p.scales, 4, false);
    let tiles = max_tiles(p.site.rows, p.site.count, p.bm);
    let th = pg_threads(p);
    load.threads = (p.site.n / BLOCK) * tiles * th;
    load.group = th;
    load.reads[2] = (4 * (1 + 3 * tiles + p.site.rows)) as f64;
    let scale = if p.split_nr {
        0.25
    } else if p.turned_at.is_some() {
        0.5
    } else {
        0.75
    };
    for r in &mut load.reads {
        *r *= scale;
    }
    load.written *= scale;
    load.flight = 512.0;
    Some(load)
}

fn pg_launches(p: &PickedTrellisPgMetal, step: &Step) -> Vec<Launch> {
    let th = pg_threads(p);
    let shape = if p.indirect {
        Shape::indirect(
            step.reads[2],
            indirect_meta_offset(p.site.rows, p.site.count, p.bm, 0),
            th,
        )
    } else {
        Shape::grid(
            (p.site.n / BLOCK, max_tiles(p.site.rows, p.site.count, p.bm)),
            th,
        )
    };
    let mut args = picked_scale_args(&p.site, p.scales, step, p.bits, p.book);
    args.push(Arg::value(&p.site.cap));
    if let Some(at) = p.turned_at {
        args.push(step.read(at));
    }
    vec![Launch { args, shape }]
}

/// Split-K partial product for Metal 4 grouped decode.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = pg_kernel_name(&self.site, self.split_nr, self.ws32, self.swiz4, 0),
    sizes = [self.site.rows, self.site.n, self.site.k, self.splits],
    work = self.site.rows * self.site.n * self.site.k / if self.split_nr { 2 } else { 1 },
    guess = GUESS,
    accepts = pg_sk_accepts,
    emits = tessera_linear::f32_only,
    needs = Needs {
        tensor_ops: true,
        ..Needs::metal(pg_sk_layout(self).1, pg_tx_smem(self.bm, self.s10, self.ws32, true))
    },
    order = Order::PerConfig,
    source = pg_kernel_source(self.split_nr, pg_sk_entry(self)),
    launches = pg_sk_launches,
    load = pg_sk_load,
    load_key = tessera_lower::load_key((
        self.site.rows,
        self.site.n,
        self.site.k,
        self.site.repeat,
        self.splits,
        self.su,
        self.bm,
        (self.s10, self.ws32, self.swiz4, self.split_nr),
        self.site.form.name(),
    )),
)]
struct PickedTrellisPgSkMetal {
    site: Coded,
    bits: u32,
    splits: usize,
    su: ScaleForm,
    bm: usize,
    indirect: bool,
    s10: u8,
    turned_at: Option<usize>,
    ws32: u8,
    swiz4: bool,
    split_nr: bool,
}

fn pg_sk_layout(k: &PickedTrellisPgSkMetal) -> (usize, usize) {
    if k.bits == 6 && k.s10 == 5 {
        (pg_sg_nblk(true, k.ws32), pg_sg_threads(k.bm, true, k.ws32))
    } else {
        (BLOCK, THREADS)
    }
}

fn pg_sk_entry(k: &PickedTrellisPgSkMetal) -> &'static str {
    if k.split_nr {
        return pg_nax_entry(k.bm, k.ws32, 0);
    }
    pg_tx_entry(k.bm, k.bits, true, k.s10, k.ws32, k.swiz4)
}

fn pg_sk_accepts(k: &PickedTrellisPgSkMetal, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 | 2 => form.name() == "f32",
        1 => form.name() == k.site.form.name(),
        3 => k.su.matches(form),
        i if Some(i) == k.turned_at => form.name() == "f32",
        _ => false,
    }
}

fn pg_sk_load(k: &PickedTrellisPgSkMetal, _: usize) -> Option<Load> {
    let scale = if k.split_nr {
        0.25
    } else if k.turned_at.is_some() {
        0.5
    } else {
        0.75
    };
    pg_sk_load_for(
        k.site,
        (k.splits, k.bm),
        k.su,
        pg_sk_layout(k),
        scale,
        &[],
        k.turned_at.is_some(),
    )
}

/// Shared split-K launch builder for grouped NAX and scalar PSOs.
pub(crate) fn pg_sk_launch_for(
    s: Coded,
    (splits, bm, bits): (usize, usize, u32),
    su: ScaleForm,
    (blk, th): (usize, usize),
    (indirect, slot, shift): (bool, usize, usize),
    xh: Option<usize>,
    step: &Step,
) -> Vec<Launch> {
    let shape = if indirect {
        Shape::indirect(
            step.reads[2 + shift],
            indirect_meta_offset(s.rows, s.count, bm, slot),
            th,
        )
    } else {
        Shape::grid(((s.n / blk) * splits, max_tiles(s.rows, s.count, bm)), th)
    };
    let su_code = su.code();
    let mut args = vec![
        step.read(shift),
        step.read(1 + shift),
        step.read(2 + shift),
        s.su_arg(step, 3 + shift),
        step.out(),
    ];
    args.extend([s.rows, s.n, s.k, s.count, s.repeat, s.first].map(Arg::count));
    args.extend([Arg::value(&bits), Arg::count(splits), Arg::value(&su_code)]);
    if let Some(at) = xh {
        args.push(step.read(at));
    }
    vec![Launch { args, shape }]
}

fn pg_sk_launches(k: &PickedTrellisPgSkMetal, step: &Step) -> Vec<Launch> {
    pg_sk_launch_for(
        k.site,
        (k.splits, k.bm, k.bits),
        k.su,
        pg_sk_layout(k),
        (k.indirect, 0, 0),
        k.turned_at,
        step,
    )
}

/// Hybrid Metal 4 grouped split-K drafts.
fn grp_split_tx(
    site: Coded,
    scales: [ScaleForm; 2],
    reads: &[T],
    bits: u32,
    splits: usize,
    (bm, s10, ws32, swiz4, split_nr): (usize, u8, u8, bool, bool),
    mode: GroupMode,
) -> Vec<Draft> {
    let pre_turn = s10 == 5;
    let blk = if pre_turn && bits == 6 {
        pg_sg_nblk(true, ws32)
    } else {
        BLOCK
    };
    let turn_x = if pre_turn { site.k / BLOCK } else { 0 };
    let mut drafts = vec![group_draft_for(
        site.rows,
        site.count,
        site.first,
        bm,
        Read::Node(reads[2]),
        mode.indirect
            .then_some(((site.n / blk) * splits, false, turn_x)),
        mode.order,
    )];
    let turned_at = pre_turn.then(|| {
        let nr = [
            Read::Node(reads[0]),
            Read::Node(reads[1]),
            Read::Node(reads[2]),
            Read::Node(reads[3]),
        ];
        drafts.push(pick_turn_draft(
            site,
            scales[0],
            &nr,
            bm,
            mode.indirect,
            swiz4,
        ));
        4usize
    });
    let sk = PickedTrellisPgSkMetal {
        site,
        bits,
        splits,
        su: scales[0],
        bm,
        indirect: mode.indirect,
        s10,
        turned_at,
        ws32,
        swiz4,
        split_nr,
    };
    let mut sk_reads = vec![
        Read::Node(reads[0]),
        Read::Node(reads[1]),
        Read::Draft(0),
        Read::Node(reads[3]),
    ];
    if pre_turn {
        sk_reads.push(Read::Draft(1));
    }
    let sk_idx = drafts.len();
    let part_len = splits * site.rows * site.n;
    drafts.push(Draft::new(sk, sk_reads.clone(), part_len));
    if split_nr {
        let swiz = PickedTrellisSkSwizMetal {
            site,
            bits,
            splits,
            su: scales[0],
            bm,
            indirect: mode.indirect,
            ind_slot: 4,
            ws32,
        };
        drafts.push(sk_swiz_draft(sk_idx, swiz, &sk_reads, part_len));
    }
    let sk_done = drafts.len() - 1;
    let mut red_reads = vec![
        Read::Draft(sk_done),
        Read::Node(reads[2]),
        Read::Node(reads[4]),
    ];
    if site.has_extra() {
        red_reads.push(Read::Node(reads[5]));
    }
    drafts.push(pick_reduce_draft(site, splits, scales[1], red_reads));
    drafts
}

/// Matches rotated Metal 4 grouped picked-trellis decode sites.
fn propose_pg(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if !tree.tensor_ops {
        return None;
    }
    let (site, reads) = Coded::find_capped(tree, at, BLOCK)?;
    if !site.turned || site.any_bf16() || site.post > 8 {
        return None;
    }
    let name = site.form.name();
    let mixed = parse_mix_half(name).map(|book| (0, book));
    let (bits, book) = parse_form_any(name)
        .filter(|&(_, b)| b != Q7X_BOOK || site.turned)
        .or(mixed)?;
    if book != 3 || !matches!(bits, 6 | 8) {
        return None;
    }
    let knobs = PgKnobs::at(tree, site.rows);
    let tune = knobs.pg;
    let prefill = site.rows >= knobs.base("pf_min_rows", 64)
        && site.rows >= site.count.saturating_mul(knobs.base("pf_density", 2));
    if prefill || site.rows < knobs.base("group_min_rows", 16) {
        return None;
    }
    let pg_bm = pg_bm_for(tune, site.rows, bits)?;
    let scales = [
        ScaleForm::of(tree.node(reads[3]).form),
        ScaleForm::of(tree.node(reads[4]).form),
    ];
    let order = if tune.group_heavy_first() == 0 {
        0
    } else {
        (tune.pg_lpt() as u8).min(3) + 1
    };
    let mode = GroupMode {
        indirect: tune.indirect_dispatch() != 0,
        order,
    };
    let pg_s10 = pg_tx_mode(pg_bm, bits, tune.pg_tx_s10() as u8);
    let pg_ws32 = if matches!(pg_bm, 16 | 32 | 64) && pg_s10 == 5 && bits == 6 {
        pg_ws32_for(tune, tree, site.rows)
    } else {
        0
    };
    let pg_swiz4 = pg_swiz4_on(pg_bm, pg_s10, pg_ws32, tune.pg_swiz4() != 0);
    let pg_split = bits == 6 && pg_split_on(pg_bm, pg_s10, pg_swiz4, tune.pg_split_nr() != 0);
    let pg_mode = if pg_split {
        GroupMode {
            order: pg_split_order(tune.pg_lpt()),
            ..mode
        }
    } else {
        mode
    };
    let splits = split_k_grouped(knobs, site.rows, site.count, site.n, site.k);
    if splits > 1 {
        return Some(grp_split_tx(
            site,
            scales,
            &reads,
            bits,
            splits,
            (pg_bm, pg_s10, pg_ws32, pg_swiz4, pg_split),
            pg_mode,
        ));
    }
    let node_reads: Vec<Read> = reads.iter().copied().map(Read::Node).collect();
    let mut tx_reads = node_reads.clone();
    tx_reads[2] = Read::Draft(0);
    let pre_turn = pg_s10 == 5;
    let turn_x = if pre_turn { site.k / BLOCK } else { 0 };
    let tx_grp = group_draft_for(
        site.rows,
        site.count,
        site.first,
        pg_bm,
        node_reads[2],
        pg_mode.indirect.then_some((site.n / BLOCK, false, turn_x)),
        pg_mode.order,
    );
    let mut drafts = vec![tx_grp];
    let tx_turned = pre_turn.then(|| {
        drafts.push(pick_turn_draft(
            site,
            scales[0],
            &node_reads,
            pg_bm,
            pg_mode.indirect,
            pg_swiz4,
        ));
        tx_reads.push(Read::Draft(1));
        tx_reads.len() - 1
    });
    let pg_tx = PickedTrellisPgMetal {
        site,
        bits,
        book,
        bm: pg_bm,
        scales,
        turned_at: tx_turned,
        indirect: pg_mode.indirect,
        s10: pg_s10,
        ws32: pg_ws32,
        swiz4: pg_swiz4,
        split_nr: pg_split,
    };
    let nax_idx = drafts.len();
    drafts.push(Draft::new(pg_tx, tx_reads.clone(), site.rows * site.n));
    if pg_split && let Some(turned_at) = tx_turned {
        let swiz = PickedTrellisPfSwizMetal {
            site,
            bits,
            book,
            bm: pg_bm,
            scales,
            turned_at,
            indirect: pg_mode.indirect,
            ind_slot: 4,
            ws32: pg_ws32,
        };
        drafts.push(pf_swiz_draft(nax_idx, swiz, &tx_reads, site.rows * site.n));
    }
    Some(drafts)
}

tessera_lower::rule!("picked_trellis_pg", propose_pg, lacks = LACKS);
