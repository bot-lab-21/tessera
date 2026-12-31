//! Grouping and compact pre-turn kernels for Metal 4 decode.

use crate::turn_source;
use tessera_graph::Order;
use tessera_linear::io::{BLOCK, THREADS};
use tessera_linear::trellis_form::{PickGroup, PickGroupBackend, max_tiles, meta_len};
use tessera_lower::sites::{Coded, group_load};
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step};
use tessera_metal_trellis::{GROUP_SMEM, GROUP_SRC, GUESS, ScaleForm, group_draft};

/// Tile grouping dispatch options.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GroupMode {
    pub(crate) indirect: bool,
    pub(crate) order: u8,
}

#[derive(Clone, Copy, Debug)]
struct MetalGroup<const ORDER: u8>;

impl<const ORDER: u8> PickGroupBackend for MetalGroup<ORDER> {
    const NAME: &'static str = match ORDER {
        6 => "picked_metal_group_sns",
        5 => "picked_metal_group_sn",
        4 => "picked_metal_group_lpts",
        3 => "picked_metal_group_lpt4",
        2 => "picked_metal_group_lpt",
        1 => "picked_metal_group_hf",
        _ => "picked_metal_group",
    };
    const THREADS: usize = THREADS;
    const EMITS: &'static str = "f32";
    const GUESS: f64 = GUESS;
    const SHARED: bool = true;

    fn needs() -> Needs {
        Needs::metal(THREADS, GROUP_SMEM)
    }

    fn source() -> Source {
        let entry = match ORDER {
            6 => "tm_pick_group_sns",
            5 => "tm_pick_group_sn",
            4 => "tm_pick_group_lpts",
            3 => "tm_pick_group_lpt4",
            2 => "tm_pick_group_lpt",
            1 => "tm_pick_group_hf",
            _ => "tm_pick_group",
        };
        Source::metal(GROUP_SRC, entry)
    }

    fn load(rows: usize, count: usize, bm: usize) -> Option<Load> {
        let tiles = max_tiles(rows, count, bm);
        Some(group_load(rows, tiles, THREADS, GROUP_SMEM))
    }
}

/// Byte offset of indirect descriptor `slot` in `tm_pick_group_ind`.
pub(crate) fn indirect_meta_offset(rows: usize, count: usize, bm: usize, slot: usize) -> usize {
    (meta_len(rows, count, bm) + slot * 3) * 4
}

fn group_ind_name(order: u8) -> &'static str {
    match order {
        6 => "picked_metal_group_isns",
        5 => "picked_metal_group_isn",
        4 => "picked_metal_group_ilpts",
        3 => "picked_metal_group_ilpt4",
        2 => "picked_metal_group_ilpt",
        1 => "picked_metal_group_ihf",
        _ => "picked_metal_group_ind",
    }
}

fn group_ind_entry(order: u8) -> &'static str {
    match order {
        6 => "tm_pick_group_isns",
        5 => "tm_pick_group_isn",
        4 => "tm_pick_group_ilpts",
        3 => "tm_pick_group_ilpt4",
        2 => "tm_pick_group_ilpt",
        1 => "tm_pick_group_ihf",
        _ => "tm_pick_group_ind",
    }
}

/// Groups routed rows and writes indirect grids past `meta_len`.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = group_ind_name(self.order),
    sizes = [
        self.rows,
        self.count,
        self.bm,
        self.grid_x,
        usize::from(self.swap),
        self.turn_x
    ],
    work = self.rows + self.count,
    guess = GUESS,
    accepts = form.name() == "u32",
    emits = tessera_linear::f32_only,
    needs = Needs::metal(THREADS, GROUP_SMEM),
    order = Order::PerConfig,
    source = Source::metal(GROUP_SRC, group_ind_entry(self.order)),
    launches = group_ind_launches,
    load = group_ind_load,
    load_key = tessera_lower::load_key((
        self.rows,
        self.count,
        self.first,
        self.bm,
        self.grid_x,
        self.swap,
        self.turn_x,
        self.order,
    )),
    shared,
)]
struct MetalGroupIndirect {
    rows: usize,
    count: usize,
    first: usize,
    bm: usize,
    grid_x: usize,
    swap: bool,
    turn_x: usize,
    order: u8,
}

fn group_ind_load(g: &MetalGroupIndirect, _: usize) -> Option<Load> {
    Some(group_load(
        g.rows,
        max_tiles(g.rows, g.count, g.bm),
        THREADS,
        GROUP_SMEM,
    ))
}

fn group_ind_launches(g: &MetalGroupIndirect, step: &Step) -> Vec<Launch> {
    let args = vec![
        step.read(0),
        step.out(),
        Arg::count(g.rows),
        Arg::count(g.count),
        Arg::count(g.first),
        Arg::count(g.bm),
        Arg::count(g.grid_x),
        Arg::count(usize::from(g.swap)),
        Arg::count(g.turn_x),
        Arg::count(0),
        Arg::count(0),
    ];
    vec![Launch {
        args,
        shape: Shape::grid((1, 1), THREADS),
    }]
}

/// Grouping draft, optionally writing indirect grids for `(grid_x, swap, turn_x)`.
pub(crate) fn group_draft_for(
    rows: usize,
    count: usize,
    first: usize,
    bm: usize,
    ids: Read,
    indirect: Option<(usize, bool, usize)>,
    order: u8,
) -> Draft {
    let Some((grid_x, swap, turn_x)) = indirect else {
        let len = meta_len(rows, count, bm);
        return match order {
            6 => Draft::new(
                PickGroup::<MetalGroup<6>>::new(rows, count, first, bm),
                [ids],
                len + 2,
            ),
            5 => Draft::new(
                PickGroup::<MetalGroup<5>>::new(rows, count, first, bm),
                [ids],
                len + 2,
            ),
            4 => Draft::new(
                PickGroup::<MetalGroup<4>>::new(rows, count, first, bm),
                [ids],
                len,
            ),
            3 => Draft::new(
                PickGroup::<MetalGroup<3>>::new(rows, count, first, bm),
                [ids],
                len,
            ),
            2 => Draft::new(
                PickGroup::<MetalGroup<2>>::new(rows, count, first, bm),
                [ids],
                len,
            ),
            1 => Draft::new(
                PickGroup::<MetalGroup<1>>::new(rows, count, first, bm),
                [ids],
                len,
            ),
            _ => group_draft(rows, count, first, bm, ids),
        };
    };
    let extra = if order >= 5 {
        15
    } else if turn_x > 0 {
        6
    } else {
        3
    };
    let group = MetalGroupIndirect {
        rows,
        count,
        first,
        bm,
        grid_x,
        swap,
        turn_x,
        order,
    };
    Draft::new(group, [ids], meta_len(rows, count, bm) + extra)
}

/// Rotates each tile's rows once into compact `xh`.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.swiz4 { "picked_metal_turn_pg4" } else { "picked_metal_turn_pg" },
    sizes = [self.rows, self.k, self.count, self.repeat, self.bm],
    work = self.rows * self.k,
    guess = GUESS,
    accepts = (input == 2 && self.su.matches(form)) || (input != 2 && form.name() == "f32"),
    emits = tessera_linear::f32_only,
    needs = Needs::metal(128, 0),
    order = Order::PerConfig,
    source = turn_source("tm_pick_turn_pg"),
    launches = pg_turn_launches,
    load = pg_turn_load,
    shared,
)]
struct PickTurnPg {
    rows: usize,
    k: usize,
    count: usize,
    repeat: usize,
    bm: usize,
    su_first: usize,
    su: ScaleForm,
    indirect: bool,
    swiz4: bool,
}

fn pg_turn_load(t: &PickTurnPg, _: usize) -> Option<Load> {
    let tiles = max_tiles(t.rows, t.count, t.bm);
    let reads = vec![
        ((t.rows / t.repeat) * t.k) as f64,
        (1 + 3 * tiles + t.rows) as f64,
        t.su.bytes(t.count * t.k) * 0.25,
    ];
    Some(Load {
        threads: (t.k / BLOCK) * tiles * 128,
        group: 128,
        trips: 1.0,
        reads,
        written: (t.rows * t.k) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn pg_turn_launches(t: &PickTurnPg, step: &Step) -> Vec<Launch> {
    let su = t.su.code() | (u32::from(t.swiz4) << 2);
    let args = vec![
        step.read(0),
        step.read(1),
        Arg::at(step.reads[2], t.su_first * t.k),
        step.out(),
        Arg::count(t.rows),
        Arg::count(t.k),
        Arg::count(t.count),
        Arg::count(t.repeat),
        Arg::count(t.bm),
        Arg::value(&su),
    ];
    let shape = if t.indirect {
        Shape::indirect(
            step.reads[1],
            indirect_meta_offset(t.rows, t.count, t.bm, 1),
            128,
        )
    } else {
        Shape::grid((t.k / BLOCK, max_tiles(t.rows, t.count, t.bm)), 128)
    };
    vec![Launch { args, shape }]
}

/// Hoisted compact hybrid rotation draft for grouped decode.
pub(crate) fn pick_turn_draft(
    site: Coded,
    su: ScaleForm,
    reads: &[Read],
    bm: usize,
    indirect: bool,
    swiz4: bool,
) -> Draft {
    let turn = PickTurnPg {
        rows: site.rows,
        k: site.k,
        count: site.count,
        repeat: site.repeat,
        bm,
        su_first: site.su_first,
        su,
        indirect,
        swiz4,
    };
    Draft::new(
        turn,
        [reads[0], Read::Draft(0), reads[3]],
        site.rows * site.k,
    )
}
