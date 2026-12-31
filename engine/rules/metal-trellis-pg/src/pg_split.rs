//! Scalar `nr <= 3` companion PSOs for split-nr grouped k3 decode.

use crate::pg_group::indirect_meta_offset;
use crate::pg_meta::{PG_SWIZ_TX_SMEM, pg_sg_nblk, pg_sg_threads, pg_swiz_entry, pg_swiz_name};
use crate::pg_rule::{pg_sk_launch_for, pg_sk_load_for};
use crate::split_source;
use tessera_graph::Order;
use tessera_linear::io::BLOCK;
use tessera_linear::trellis_form::max_tiles;
use tessera_lower::form::Load as Stored;
use tessera_lower::sites::Coded;
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Needs, Read, Shape, Step};
use tessera_metal_trellis::{GUESS, ScaleForm, grouped_accepts, grouped_load};

/// Zero-SMEM scalar `nr <= 3` grouped split-K k3 decode.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.site.form.suffixed(pg_swiz_name(self.bm, self.ws32, true)),
    sizes = [self.site.rows, self.site.n, self.site.k, self.splits],
    work = self.site.rows * self.site.n * self.site.k / 2,
    guess = GUESS,
    accepts = sk_swiz_accepts,
    emits = tessera_linear::f32_only,
    needs = Needs::metal(pg_sg_threads(self.bm, true, self.ws32), 0),
    order = Order::PerConfig,
    source = split_source(pg_swiz_entry(self.bm, self.ws32, true)),
    launches = sk_swiz_launches,
    load = sk_swiz_load,
    load_key = tessera_lower::load_key((
        self.site.rows,
        self.site.n,
        self.site.k,
        self.site.repeat,
        self.splits,
        self.su,
        self.bm,
        self.indirect,
        self.ws32,
        self.site.form.name(),
    )),
    overwrites,
)]
pub(crate) struct PickedTrellisSkSwizMetal {
    pub(crate) site: Coded,
    pub(crate) bits: u32,
    pub(crate) splits: usize,
    pub(crate) su: ScaleForm,
    pub(crate) bm: usize,
    pub(crate) indirect: bool,
    pub(crate) ind_slot: usize,
    pub(crate) ws32: u8,
}

fn sk_swiz_accepts(k: &PickedTrellisSkSwizMetal, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 | 1 | 3 | 5 => form.name() == "f32",
        2 => form.name() == k.site.form.name(),
        4 => k.su.matches(form),
        _ => false,
    }
}

fn sk_swiz_load(k: &PickedTrellisSkSwizMetal, _: usize) -> Option<Load> {
    let out = k.site.rows * k.site.n;
    let layout = (pg_sg_nblk(true, k.ws32), pg_sg_threads(k.bm, true, k.ws32));
    pg_sk_load_for(
        k.site,
        (k.splits, k.bm),
        k.su,
        layout,
        0.25,
        &[(4 * k.splits * out) as f64 * 0.01],
        true,
    )
}

fn sk_swiz_launches(k: &PickedTrellisSkSwizMetal, step: &Step) -> Vec<Launch> {
    let layout = (pg_sg_nblk(true, k.ws32), pg_sg_threads(k.bm, true, k.ws32));
    pg_sk_launch_for(
        k.site,
        (k.splits, k.bm, k.bits),
        k.su,
        layout,
        (k.indirect, k.ind_slot, 1),
        Some(5),
        step,
    )
}

/// Scalar `nr <= 3` non-split grouped k3 decode (1,536 B SMEM).
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.site.form.suffixed(pg_swiz_name(self.bm, self.ws32, false)),
    sizes = [self.site.rows, self.site.n, self.site.k],
    work = self.site.rows * self.site.n * self.site.k / 2,
    guess = GUESS,
    accepts = pf_swiz_accepts,
    emits = tessera_linear::f32_only,
    needs = Needs::metal(pg_sg_threads(self.bm, false, self.ws32), PG_SWIZ_TX_SMEM),
    order = Order::PerConfig,
    source = split_source(pg_swiz_entry(self.bm, self.ws32, false)),
    launches = pf_swiz_launches,
    load = pf_swiz_load,
    overwrites,
)]
pub(crate) struct PickedTrellisPfSwizMetal {
    pub(crate) site: Coded,
    pub(crate) bits: u32,
    pub(crate) book: u32,
    pub(crate) bm: usize,
    pub(crate) scales: [ScaleForm; 2],
    pub(crate) turned_at: usize,
    pub(crate) indirect: bool,
    pub(crate) ind_slot: usize,
    pub(crate) ws32: u8,
}

fn pf_swiz_accepts(p: &PickedTrellisPfSwizMetal, input: usize, form: &dyn Stored) -> bool {
    let Some(orig) = input.checked_sub(1) else {
        return form.name() == "f32";
    };
    grouped_accepts(&p.site, p.scales, Some(p.turned_at), orig, form)
}

fn pf_swiz_load(p: &PickedTrellisPfSwizMetal, _: usize) -> Option<Load> {
    let mut load = grouped_load(&p.site, p.scales, 4, false);
    let tiles = max_tiles(p.site.rows, p.site.count, p.bm);
    let th = pg_sg_threads(p.bm, false, p.ws32);
    load.threads = (p.site.n / BLOCK) * tiles * th;
    load.group = th;
    load.reads[2] = (4 * (1 + 3 * tiles + p.site.rows)) as f64;
    for r in &mut load.reads {
        *r *= 0.25;
    }
    load.written *= 0.25;
    load.flight = 512.0;
    Some(load)
}

fn pf_swiz_launches(p: &PickedTrellisPfSwizMetal, step: &Step) -> Vec<Launch> {
    let s = p.site;
    let th = pg_sg_threads(p.bm, false, p.ws32);
    let shape = if p.indirect {
        Shape::indirect(
            step.reads[3],
            indirect_meta_offset(s.rows, s.count, p.bm, p.ind_slot),
            th,
        )
    } else {
        Shape::grid((s.n / BLOCK, max_tiles(s.rows, s.count, p.bm)), th)
    };
    let flags = 1 | ((p.scales[0].code() as usize) << 1) | ((p.scales[1].code() as usize) << 3);
    let args = vec![
        step.read(1),
        step.read(2),
        step.read(3),
        s.su_arg(step, 4),
        s.sv_arg(step, 5),
        step.read(if s.has_extra() { 6 } else { 1 }),
        step.out(),
        Arg::count(s.rows),
        Arg::count(s.n),
        Arg::count(s.k),
        Arg::count(s.count),
        Arg::count(s.repeat),
        Arg::count(s.first),
        Arg::value(&p.bits),
        Arg::value(&p.book),
        Arg::count(flags),
        Arg::value(&s.post),
        Arg::value(&s.cap),
        step.read(p.turned_at + 1),
    ];
    vec![Launch { args, shape }]
}

/// Builds a companion `overwrites` draft prepending `Read::Draft(nax_idx)`.
fn with_nax_read(nax_idx: usize, reads: &[Read]) -> Vec<Read> {
    let mut out = Vec::with_capacity(reads.len() + 1);
    out.push(Read::Draft(nax_idx));
    out.extend_from_slice(reads);
    out
}

/// Companion `PickedTrellisSkSwizMetal` draft writing over `nax_idx`.
pub(crate) fn sk_swiz_draft(
    nax_idx: usize,
    k: PickedTrellisSkSwizMetal,
    reads: &[Read],
    len: usize,
) -> Draft {
    Draft::new(k, with_nax_read(nax_idx, reads), len)
}

/// Companion `PickedTrellisPfSwizMetal` draft writing over `nax_idx`.
pub(crate) fn pf_swiz_draft(
    nax_idx: usize,
    k: PickedTrellisPfSwizMetal,
    reads: &[Read],
    len: usize,
) -> Draft {
    Draft::new(k, with_nax_read(nax_idx, reads), len)
}
