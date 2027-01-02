//! Decode down-projection kernel and optional weighted Mix fusion.

use super::{
    DEC_BM, DEC_DN_GEN_SMEM, DEC_DN_K2_SMEM, DEC_DN_K3_SMEM, DEC_DN2_K2_SMEM, DecDims, DecOpts,
    R2_BM4, R2_GROUPED, R2_HAS_SIGNS_OUT, R2_MIX_W_BF16, R2_OUT_BF16, R2_ROW_DOWN,
    R2_SIGNS_OUT_BF16, ROW_SPAN, apply_r2_trip, btab_words, dec_entry, elem_bytes, grid_launch,
    ids_read_bytes, k2_gen_smem, moe_relu2_source_with, push_tune_defs, row_source_with,
};
use crate::relu2::Scales;
use tessera_cuda_rocm_trellis::dtr_needs;
use tessera_device::io::{BLOCK, THREADS, x_accepts};
use tessera_device::trellis_form::is_k2_form;
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::{Arg, Kernel, Launch, Load, Source, Step, prefixed};

const DN1_NAMES: [&str; 7] = [
    "r2c_dec_dn1_k2_mul1",
    "r2c_dec_dn1_k3_mul1",
    "r2c_dec_dn1_k4_mul1",
    "r2c_dec_dn1_k3_pmcgx",
    "r2c_dec_dn1_k4_pmcgx",
    "r2c_dec_dn1_gen",
    "r2c_dec_dn1_k2_gen",
];
const DN2_NAMES: [&str; 7] = [
    "r2c_dec_dn2_k2_mul1",
    "r2c_dec_dn2_k3_mul1",
    "r2c_dec_dn2_k4_mul1",
    "r2c_dec_dn2_k3_pmcgx",
    "r2c_dec_dn2_k4_pmcgx",
    "r2c_dec_dn2_gen",
    "r2c_dec_dn2_k2_gen",
];

/// Threads of a down block.
fn dn_threads(k: &Relu2DecDown) -> usize {
    THREADS * k.parts / k.split_n
}

fn dec_dn_entry(k: &Relu2DecDown) -> (&'static str, bool, usize) {
    if (k.flags & R2_ROW_DOWN) != 0 {
        return ("r2c_row_dn", false, 4 * ROW_SPAN * k.parts);
    }
    if k.split_n > 1 {
        let entry = if k.opts.k2 == 4 {
            "r2c_dec_dn_split_k2"
        } else {
            "r2c_dec_dn_split_k3"
        };
        return (entry, true, 0);
    }
    let names = if k.dual_ob { &DN2_NAMES } else { &DN1_NAMES };
    let k2_smem = if k.dual_ob {
        DEC_DN2_K2_SMEM
    } else {
        DEC_DN_K2_SMEM
    };
    let gen_smem = if is_k2_form(k.opts.k2, k.opts.book) {
        k2_gen_smem(k.opts.k2, k.dual_ob)
    } else {
        DEC_DN_GEN_SMEM
    };
    dec_entry(
        k.opts.book,
        k.opts.k2,
        names,
        [k2_smem, DEC_DN_K3_SMEM, gen_smem],
    )
}

fn dec_dn_source(k: &Relu2DecDown) -> Source {
    let (base, k2_gen, _) = dec_dn_entry(k);
    if (k.flags & R2_ROW_DOWN) != 0 {
        let defs = [
            ("R2_ROW_BOOK", k.opts.book as usize),
            ("R2_ROW_PARTS", k.parts),
        ];
        return row_source_with(k.scales.entry(base), defs.into_iter().chain(k.scales.def()));
    }
    let mut defs = vec![("R2_ONLY_KIND", if k.dual_ob { 3 } else { 2 })];
    if k.split_n > 1 {
        defs.push(("R2_DN_SPLIT_N", k.split_n));
    }
    if k2_gen {
        defs.push(("R2_ONLY_K2_GEN", 1));
    }
    if k.mix_k > 0 {
        defs.push(("R2_DEC_MIX", 1));
    }
    push_tune_defs(&mut defs, k.opts);
    defs.extend(k.scales.def());
    let entry = if k.mix_k > 0 {
        prefixed("m_", base)
    } else {
        base
    };
    moe_relu2_source_with(k.scales.entry(entry), defs)
}

/// Fused decode rotated trellis down projection with optional Mix reduction.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_trellis_r2_dec_down",
    order = Order::PerConfig,
    source = dec_dn_source(self),
    launches = dec_dn_launches,
    load = dec_dn_load,
    load_key = tessera_lower::load_key((
        self.dims,
        (self.out_dim, self.dual_ob, self.split_n, self.flags, self.down_form.name(), self.opts, self.scales, self.parts, self.mix_k),
    )),
    sizes = [self.dims.rows, self.out_dim, self.dims.ffn],
    work = self.dims.max_slots * self.out_dim * self.dims.ffn,
    accepts = dec_dn_accepts,
    emits = dec_dn_emits,
    needs = tessera_lower::Needs { group_threads: dn_threads(self), ..dtr_needs(dec_dn_entry(self).2) },
    unproven, pdl,
)]
pub(super) struct Relu2DecDown {
    pub(super) dims: DecDims,
    pub(super) out_dim: usize,
    pub(super) first: usize,
    pub(super) sv_first: usize,
    pub(super) dual_ob: bool,
    pub(super) split_n: usize,
    pub(super) parts: usize,
    pub(super) flags: u32,
    pub(super) opts: DecOpts,
    pub(super) scales: Scales,
    pub(super) down_form: &'static dyn Stored,
    pub(super) mix_k: u16,
}

fn dec_dn_accepts(k: &Relu2DecDown, input: usize, form: &dyn Stored) -> bool {
    let has_sg = (k.flags & R2_HAS_SIGNS_OUT) != 0;
    match input {
        0 => form.name() == "f32",
        3 => k.scales.accepts(0, form),
        1 => form.name() == "u32",
        2 => form.name() == k.down_form.name(),
        4 if has_sg => x_accepts((k.flags & R2_SIGNS_OUT_BF16) != 0, form),
        i if k.mix_k > 0 && i == 4 + usize::from(has_sg) => {
            x_accepts((k.flags & R2_MIX_W_BF16) != 0, form)
        }
        _ => false,
    }
}

fn dec_dn_emits(k: &Relu2DecDown, form: &dyn Stored) -> bool {
    x_accepts((k.flags & R2_OUT_BF16) != 0, form)
}

fn dec_dn_across(k: &Relu2DecDown) -> usize {
    let n_ob = k.out_dim / BLOCK;
    if (k.flags & R2_ROW_DOWN) != 0 {
        k.out_dim.div_ceil(ROW_SPAN)
    } else if k.dual_ob {
        n_ob.div_ceil(2)
    } else {
        n_ob
    }
}

fn dec_dn_launches(k: &Relu2DecDown, step: &Step) -> Vec<Launch> {
    let has_sg = (k.flags & R2_HAS_SIGNS_OUT) != 0;
    let across = dec_dn_across(k);
    let mut args = Vec::new();
    if k.split_n > 1 || k.mix_k > 0 {
        args.extend([step.out_at(1), step.out_at(2)]);
    }
    if k.mix_k > 0 {
        let wt_i = 4 + usize::from(has_sg);
        args.extend([step.read(wt_i), Arg::count(k.mix_k as usize)]);
    }
    args.extend([
        step.read(0),
        step.read(1),
        step.read(2),
        Arg::at(step.reads[3], k.sv_first * k.out_dim),
        step.read(if has_sg { 4 } else { 0 }),
        step.out(),
        Arg::count(k.dims.total_rows),
        Arg::count(k.out_dim),
        Arg::count(k.dims.ffn),
        Arg::count(k.dims.count),
        Arg::count(k.first),
        Arg::value(&k.opts.k2),
        Arg::value(&k.opts.book),
        Arg::value(&k.flags),
    ]);
    grid_launch(args, across * k.split_n, k.dims.max_slots, dn_threads(k))
}

fn dec_dn_load(k: &Relu2DecDown, _: usize) -> Option<Load> {
    let across = dec_dn_across(k);
    let grouped = (k.flags & R2_GROUPED) != 0;
    let bm = if (k.flags & R2_BM4) != 0 { 4 } else { DEC_BM };
    let chunks = k.dims.ffn / BLOCK;
    let slots = k.dims.active_slots;
    let y_elem = elem_bytes((k.flags & R2_OUT_BF16) != 0);
    let out_rows = if k.mix_k > 0 {
        k.dims.rows
    } else {
        k.dims.total_rows
    };
    let mut reads = vec![
        k.down_form.bytes(slots * k.out_dim * k.dims.ffn) as f64,
        (4 * slots * chunks * btab_words(k.flags, bm)) as f64,
        ids_read_bytes(grouped, k.dims.total_rows, k.dims.count, bm),
        k.scales.bytes(0, slots * k.out_dim),
    ];
    if (k.flags & R2_HAS_SIGNS_OUT) != 0 {
        reads.push((elem_bytes((k.flags & R2_SIGNS_OUT_BF16) != 0) * k.out_dim) as f64);
    }
    if k.mix_k > 0 {
        reads.push((elem_bytes((k.flags & R2_MIX_W_BF16) != 0) * k.dims.total_rows) as f64);
    }
    let scratch = if k.split_n > 1 {
        let bytes = (4 * k.dims.total_rows * k.out_dim) as f64;
        reads.push(bytes);
        bytes
    } else {
        0.0
    };
    let mut load = Load {
        threads: across * slots * THREADS * k.parts,
        group: dn_threads(k),
        trips: chunks as f64,
        reads,
        written: (y_elem * out_rows * k.out_dim) as f64 + scratch,
        flight: 1024.0,
        group_bytes: dec_dn_entry(k).2 as f64,
        ..Load::default()
    };
    apply_r2_trip(if k.dual_ob { 1.5 } else { 1.0 }, &mut load);
    Some(load)
}
