//! Lowers a graph to kernel launches over device buffers.

#![allow(
    clippy::len_without_is_empty,
    reason = "the workspace dead code check removes unused is_empty"
)]

mod assign;
mod cache;
#[cfg(any(test, feature = "testing"))]
pub mod cache_test;
mod cost;
mod error;
pub mod kernels;
mod recipe;
pub mod rule;
mod select;
pub mod sites;
#[cfg(any(test, feature = "testing"))]
pub mod testing;
mod tree;

pub use assign::{assign, assign_side, assign_waves, router_side, schedule_waves};
pub use cache::{Cache, CacheKey};
pub use cost::{ASKERS, Ask, Device, UNPROVEN};
pub use error::{Size, Uncovered, Unsupported};
pub use form::{Filed, Pins, Site, Weight};
pub use recipe::{
    Compute, Dtype, KNOB_TABLES, KNOBS, Knob, KnobRead, KnobTable, Knobs, Launching, Recipe, SITES,
    Scoped, Wires, find_knob, knob_faults, knobs, labels, register_knob,
};
pub use rule::{Attn, Draft, Propose, Read, Rule, linked, plan_target, rules};
pub use select::{Home, Op, Report, Selected, Val, Value, select};
pub use select::{QSA_SCREEN_TAG, qsa_screen_kept, report_to};
pub use tessera_codegen::{Dialect, Precision, Terms, hip_tiles, ir, kept, prelude, terms};
pub use tessera_engine_settings::{Backend, ByBackend, FAST_MAX_ROWS, Pick, Reads, Settings};
pub use tessera_kernel_macro::Kernel;
pub use tessera_kernel_registry::{
    kernel_base, kernel_header, knob_table, metal_source, module, names,
};
pub use tessera_mem::{Buffer, DType, Reader, Tensor, View, Writer};
pub use tessera_platform::{
    chips::metal_native_bf16,
    limits::Limits,
    platform::{LowerPlatform, Platform},
};
pub use tessera_sim::{Cluster, Fit, Link, Tag, Zone, ZoneKind};
pub use tessera_steps::fp4_shadow;
pub use tessera_steps::{
    Arg, COMMIT, Collective, Extent, Fp4ShadowArg, GUESS, Keeping, KeptInfo, Kernel, KernelRef,
    KeyPart, L2Policy, Lanes, Launch, Loaded, Needs, Output, PEEK, Plan, Resident, RowPlan,
    ShadowFormat, Shape, Share, SignSide, Slot, Source, SourceKey, Step, ToArg, WeightShare,
    define_prefix, kernel_identity, load_key, peak, prefixed, schedule, small, source, source_key,
};
pub(crate) use tessera_steps::{Crossing, Ring};
pub use tessera_work::{Load, Ops};
pub use tree::{RING_CHUNK, T, Term, Tree, Wants, yoco_tail, yoco_tap_back};

/// Default persistent rollback slack rows per sliding-window ring.
pub const RING_SLACK: usize = 2048;

/// Pins: registered storage forms for a lowered graph.
pub mod form {
    pub(crate) use tessera_codegen::form::U8_FORM;
    pub use tessera_codegen::form::{
        B128_F16_FORM, BF16_FORM, F16_FORM, F32_FORM, FP8_FORM, INT4_FORM, INT4_G32_FORM, LOADS,
        Load, NVFP4_FORM, NVFP4_G16_FORM, U32_FORM, named,
    };
    pub use tessera_kernel_registry::form::*;

    /// Elements one wide load brings a lane.
    pub const WIDE: u32 = 4;

    /// Unique entry name for a kernel specialized on `(in_form, out_form)`.
    pub fn io_name(base: &str, in_form: &dyn Load, out_form: &dyn Load) -> String {
        plan_entry(base, &[in_form.name(), out_form.name()])
    }

    /// Whether a plain f32 or bf16 `form` is bf16.
    pub fn bf16_flag(form: &dyn Load) -> Option<bool> {
        match form.name() {
            "f32" => Some(false),
            "bf16" => Some(true),
            _ => None,
        }
    }

    /// Whether `form` is bf16 if `bf16`, else f32.
    pub fn is_plain(bf16: bool, form: &dyn Load) -> bool {
        bf16_flag(form) == Some(bf16)
    }

    /// Bytes per element: bf16 if `bf16`, else f32.
    pub fn plain_bytes(bf16: bool) -> usize {
        if bf16 { 2 } else { 4 }
    }

    /// The bf16 form if `bf16`, else f32.
    pub fn f32_or_bf16(bf16: bool) -> &'static dyn Load {
        if bf16 { BF16_FORM } else { F32_FORM }
    }
}

/// Accepts only f32 outputs.
pub fn f32_only<K>(_: &K, form: &dyn form::Load) -> bool {
    form.name() == "f32"
}

/// Sliding-ring chunk cap from `kv:ring_chunk`, defaulting to `RING_CHUNK`.
pub fn ring_chunk_cap(knobs: &Knobs) -> usize {
    knobs.get("kv", "ring_chunk").unwrap_or(RING_CHUNK).max(1)
}

/// Persistent sliding-ring slack from `kv:ring_slack`, defaulting to
/// `min(RING_SLACK, ring_chunk_cap(knobs))`.
pub(crate) fn ring_slack_cap(knobs: &Knobs) -> usize {
    knobs
        .get("kv", "ring_slack")
        .unwrap_or_else(|| RING_SLACK.min(ring_chunk_cap(knobs)))
        .max(1)
}

/// Ring capacity for sliding-window kept `index` under `knobs`.
pub fn sliding_ring_with(g: &Graph, index: u32, knobs: &Knobs) -> Option<usize> {
    let slack = ring_slack_cap(knobs);
    tree::sliding_ring_window(g, index, slack).map(|(ring, _)| ring)
}

pub use kernels::{dequant_e2m1_mag, dequant_e2m1_mag_inline, q4_sq, q4_sq_inline};

/// KV Hadamard rotation mode from `kv:rot`.
pub(crate) fn kv_rot(knobs: &Knobs) -> usize {
    knobs.get("kv", "rot").unwrap_or(0)
}

/// KV Hadamard block width from `kv:wht_block`.
pub(crate) fn kv_wht_block(knobs: &Knobs) -> u32 {
    if knobs.get("kv", "wht_block") == Some(256) {
        256
    } else {
        128
    }
}

/// Whether Bent/Semi-Bent sign flips apply to KV WHT.
pub(crate) fn kv_rad(knobs: &Knobs) -> bool {
    knobs.get("kv", "rad").unwrap_or(0) != 0
}

/// In-register MSE scale search level for `form` from `kv:mse_scale`.
pub fn kv_mse_scale(knobs: &Knobs, form: &str) -> u32 {
    if !matches!(form, "nvfp4_g16" | "int4" | "int4_512" | "int4_g32") {
        return 0;
    }
    let def = usize::from(form == "nvfp4_g16");
    knobs.get("kv", "mse_scale").unwrap_or(def).min(2) as u32
}

/// Max tokens before sliding rings wrap under `knobs`.
pub fn sliding_ring_slack_with(g: &Graph, knobs: &Knobs) -> usize {
    let slack = ring_slack_cap(knobs);
    (0..g.kept.len() as u32)
        .filter_map(|i| tree::sliding_ring_window(g, i, slack))
        .map(|(ring, win)| ring.saturating_sub(win))
        .min()
        .unwrap_or(usize::MAX)
}

use tessera_graph::{DimName, Graph, Size as DimSize};
use tessera_steps::pack_shape;

/// Selects kernels, orders them, then assigns buffers.
pub fn lower(
    g: &Graph,
    entry: usize,
    sizes: &[(DimName, u64)],
    device: &Device,
) -> Result<Plan, Error> {
    lower_upto(g, entry, Wants::ALL, sizes, &[], device)
}

fn plan_rows(g: &Graph, sizes: &[(DimName, u64)], upto: &[DimName]) -> Option<u64> {
    let rows = g.dims.iter().find(|d| d.name == DimName::Rows);
    match rows.map(|d| d.size) {
        None => Some(0),
        Some(DimSize::Fixed(n)) => Some(n),
        Some(_) if upto.contains(&DimName::Rows) => None,
        Some(_) => Some(
            sizes
                .iter()
                .find(|(d, _)| *d == DimName::Rows)
                .map_or(0, |(_, n)| *n),
        ),
    }
}

fn pack(
    g: &Graph,
    picked: &Selected,
    device: &Device,
    sizes: &[(DimName, u64)],
    upto: &[DimName],
) -> Plan {
    let batch_rows = plan_rows(g, sizes, upto);
    let mut stripped;
    let p = &device.platform;
    let strip_budget = (Backend::named(&p.backend) == Some(Backend::Cuda)
        && picked.ranks <= 1
        && !picked.ops.iter().any(|o| o.kernel.crosses()))
    .then(|| batch_rows.filter(|&r| r > 0))
    .flatten()
    .and_then(|rows| {
        let t = module::Target {
            rows,
            chip: &p.arch,
        };
        match L2StripTune::at(&device.knobs, t).budget_mib() {
            Some(m) => (m > 0).then_some(m << 20),
            None => tessera_sim::known_cache(&p.backend, &p.name),
        }
    });
    let picked = if let Some(budget) = strip_budget {
        stripped = picked.clone();
        tessera_steps::strip_l2(&mut stripped, budget);
        &stripped
    } else {
        picked
    };
    let max_buf = device.platform.limits.max_buffer_bytes;
    let d2d = !KernelRef::new(kernels::Map::copy_for(4, form::F32_FORM, form::F32_FORM))
        .fits(&device.platform);
    let mut plan = if Backend::named(&device.platform.backend) == Some(Backend::Metal) {
        assign::assign_capped(picked, &schedule_waves(picked), true, false, max_buf, d2d)
    } else {
        let side = assign::router_side(
            &device.knobs,
            &device.platform.arch,
            batch_rows.unwrap_or(0),
        );
        let heavy = device.knobs.phase_heavy();
        let order = tessera_steps::schedule_phased(picked, heavy);
        assign::assign_phased(
            picked,
            &order,
            side,
            max_buf,
            (heavy, device.knobs.phase_lane()),
            d2d,
        )
    };
    plan.batch_rows = batch_rows;
    plan
}

knob_table! {
    kernel "l2_strip" as L2StripTune;
    budget_mib, knob 0..=256, unset;
}

knob_table! {
    kernel "kv" as KvSlackTune;
    // Persistent rollback slack rows reserved by each sliding KV ring.
    ring_slack = RING_SLACK, knob 64..=65_536;
    // KV WHT rotation mode (0..=4).
    rot = 0, knob 0..=4;
    // KV WHT block width (128 or 256).
    wht_block = 0, knob 0..=256;
    // Bent/Semi-Bent sign flip on KV WHT.
    rad = 0, knob 0..=1;
    // In-register MSE scale search level (0..=2).
    mse_scale, knob 0..=2, unset;
}

/// The same, with `upto` dimensions read at launch.
pub fn lower_upto(
    g: &Graph,
    entry: usize,
    wants: Wants,
    sizes: &[(DimName, u64)],
    upto: &[DimName],
    device: &Device,
) -> Result<Plan, Error> {
    let picked = select::select_with(g, entry, wants, sizes, upto, device, false)?.0;
    Ok(pack(g, &picked, device, sizes, upto))
}

/// Lowers `entry` and returns a fast-path diagnostic report.
pub fn explain(
    g: &Graph,
    entry: usize,
    sizes: &[(DimName, u64)],
    device: &Device,
) -> Result<Report, Error> {
    Ok(explain_upto(g, entry, Wants::ALL, sizes, &[], device)?.1)
}

/// The same, with `upto` dimensions read at launch.
pub(crate) fn explain_upto(
    g: &Graph,
    entry: usize,
    wants: Wants,
    sizes: &[(DimName, u64)],
    upto: &[DimName],
    device: &Device,
) -> Result<(Plan, Report), Error> {
    let (picked, report) = select::select_with(g, entry, wants, sizes, upto, device, true)?;
    let plan = pack(g, &picked, device, sizes, upto);
    Ok((plan, report.expect("explain produces report")))
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The graph uses something without a rule yet.
    #[error("{0}")]
    Unsupported(#[from] Unsupported),
    /// A dimension has no size for this launch.
    #[error("{0} has no size in this launch")]
    Size(#[from] Size),
    /// A view did not fit its buffer or its use.
    #[error("memory: {0}")]
    Memory(#[from] tessera_mem::Error),
    /// A runtime dimension was never bound.
    #[error("a runtime dimension has no value")]
    Unbound,
    /// A stored device file could not be read.
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    /// A required favored rule did not cover any step.
    #[error("favored rule `{0}` did not cover any step in the plan")]
    FavoredUnused(String),
    /// A chosen rule read an unemitted node.
    #[error("rule `{0}` at node {1} (rows={3:?}) reads unemitted node {2}")]
    MissingRead(&'static str, u32, u32, Option<u64>),
}

mod wants {
    use super::Wants;
    use tessera_graph::{DimExpr, Graph, Op, Role, Select, View};

    impl Wants {
        pub const ALL: Self = Self(u32::MAX, false);
        /// No outputs: the launch only appends kept rows and state.
        pub const NONE: Self = Self(0, false);
        /// Global kept caches only: skips trailing sliding-window layers.
        pub const EARLY: Self = Self(1 << 31, false);

        /// The outputs of `entry` with `role`.
        pub fn role(g: &Graph, entry: usize, role: Role) -> Self {
            Self::roles(g, entry, &[role])
        }

        /// The outputs of `entry` matching any of `roles`.
        pub fn roles(g: &Graph, entry: usize, roles: &[Role]) -> Self {
            let outputs = g.entries.get(entry).map_or(&[][..], |e| &e.outputs);
            let at = outputs
                .iter()
                .enumerate()
                .filter(|(_, o)| roles.contains(&o.role));
            let (n, bits) = at.fold((0, 0), |(n, bits), (i, _)| (n + 1, bits | 1 << i.min(30)));
            if outputs.len() > 31 && n == outputs.len() {
                Self::ALL
            } else {
                Self(bits, false)
            }
        }

        /// Marks logits outputs to emit screened bounds instead.
        pub fn screened(self) -> Self {
            Self(self.0, true)
        }

        /// Marks screened bounds when `on` is true.
        pub fn screen_if(self, on: bool) -> Self {
            if on { self.screened() } else { self }
        }

        /// Whether this launch requests screened head bounds.
        pub fn is_screened(self) -> bool {
            self.1
        }

        /// Whether the launch reads output `output`.
        pub fn has(self, output: usize) -> bool {
            self != Self::EARLY && (self.0 >> output.min(30) & 1 == 1)
        }

        /// Whether `entry`'s token output is its logits' top 1.
        pub fn top_of_logits(g: &Graph, entry: usize) -> bool {
            let outputs = &g.entries[entry].outputs;
            let of = |role| {
                let all: Vec<_> = outputs.iter().filter(|o| o.role == role).collect();
                (all.len() == 1).then(|| all[0].node)
            };
            let (Some(mut at), Some(logits)) = (of(Role::Tokens), of(Role::Logits)) else {
                return false;
            };
            while let Op::View(View::Reshape(_)) = g.node(at).op {
                at = g.node(at).args[0];
            }
            let top = g.node(at);
            let Op::Select(Select::TopK { k }) = &top.op else {
                return false;
            };
            *k == DimExpr::Const(1) && top.args == [logits]
        }

        /// Whether `entry`'s logits output uses a screened weight.
        pub fn has_screen(g: &Graph, entry: usize, pins: &crate::form::Pins) -> bool {
            let Some(e) = g.entries.get(entry).filter(|e| e.outputs.len() <= 32) else {
                return false;
            };
            let mut logits = e.outputs.iter().filter(|o| o.role == Role::Logits);
            let (Some(out), None) = (logits.next(), logits.next()) else {
                return false;
            };
            let n = g.node(out.node);
            let Some(&w_id) = n.args.get(1).filter(|_| n.op == Op::Matmul) else {
                return false;
            };
            let Op::Weight(w) = g.node(w_id).op else {
                return false;
            };
            pins.form(&g.weights[w as usize].path).screen().is_some()
        }
    }
}

mod qsa_cert {
    use crate::tree::{T, Term, Tree, kept_flags};
    use tessera_graph::{DimExpr, Graph, Op};

    fn fixed_dim(g: &Graph, e: Option<&DimExpr>, w: u64) -> bool {
        e.and_then(|e| e.poly(&g.dims).ok())
            .and_then(|p| p.as_const())
            == Some(w)
    }

    /// Sparse KV and dense index kept row widths.
    pub fn kept_row_widths(g: &Graph) -> (usize, usize) {
        let (sparse, rings) = kept_flags(g, crate::RING_SLACK);
        let dim_max = |e: &DimExpr| e.value(&g.dims, &|n| g.dim_max(n)).unwrap_or(0) as usize;
        let mut cert_bk = vec![false; g.kept.len()];
        for n in &g.nodes {
            if let Op::Qsa(q) = &n.op
                && let Some(bk) = q.block_cache
                && (q.ragged, q.compress) == (true, 4)
                && (1..=512).contains(&(q.budget / 4))
                && fixed_dim(g, g.node(n.args[0]).ty.shape.0.get(1), 4)
                && let Some(slot) = cert_bk.get_mut(bk as usize)
            {
                *slot = true;
            }
        }
        let (mut kv_w, mut idx_w) = (0usize, 0usize);
        for (i, ((k, is_sparse), ring)) in g.kept.iter().zip(sparse).zip(rings).enumerate() {
            if ring.is_some() || k.shape.0.len() < 2 || !matches!(k.shape.0[1], DimExpr::Dim(_)) {
                continue;
            }
            let w: usize = k.shape.0[2..].iter().map(dim_max).product();
            if is_sparse {
                kv_w = kv_w.saturating_add(w);
            } else {
                idx_w = idx_w.saturating_add(w + if cert_bk[i] && w == 32 { 25 } else { 0 });
            }
        }
        (kv_w, idx_w)
    }

    impl<'a> Tree<'a> {
        /// Whether `fast_qsa_cert` owns `at` across all buckets.
        pub fn qsa_cert_active(&self, at: T) -> bool {
            let node = self.node(at);
            let Term::Op(Op::Qsa(op)) = node.term else {
                return false;
            };
            let Some((_, lay, raw_ctx)) = op.block_cache.and_then(|bk| self.kept_layout(bk)) else {
                return false;
            };
            let (mut sf, mut pk, mut sb) = (None, None, Vec::new());
            if let Some(lbl) = self.labels.get(node.from.0 as usize) {
                for s in self
                    .scoped
                    .iter()
                    .filter(|s| crate::form::in_scope(&s.at, lbl))
                {
                    (sf, pk) = (s.favor.as_deref().or(sf), s.pick.as_deref().or(pk));
                    sb.extend(s.barred.iter().map(String::as_str));
                }
            }
            let bar = |n: &str| {
                n.starts_with("fast_qsa_cert")
                    || matches!(n, "fast_qsa_batch" | "fast_qsa_keys_inc")
            };
            let b_any = self.barred.iter().any(|b| bar(b)) || sb.iter().any(|&b| bar(b));
            let (q, k, kn) = (node.args[0], node.args[1], node.args[2]);
            let rows = self.node(q).shape.first().copied().unwrap_or(0);
            let mb = self.node(k).extents[1].most() / 4;
            let tgt = crate::plan_target(self, rows);
            let max_rows = self
                .knobs
                .at("fast_qsa_cert", "max_rows", &tgt)
                .unwrap_or(16);
            let min_blocks = self
                .knobs
                .at("fast_qsa_cert", "min_blocks", &tgt)
                .unwrap_or(16_384);
            let pk_c = pk.is_some_and(|p| p.starts_with("fast_qsa_cert"))
                && rows <= max_rows
                && mb >= min_blocks;
            let pk_o = matches!(
                pk,
                Some("qsa_keys" | "qsa_score" | "qsa_top" | "qsa_expand")
                    | Some("fast_qsa_batch" | "fast_qsa_keys_inc")
            );
            let fav_o = matches!(self.favored.as_deref(), Some("fast_qsa" | "qsa"))
                || matches!(sf, Some("fast_qsa" | "qsa"));
            let off = !self.is_cuda
                || self.compute_at(at) != crate::Compute::Bf16
                || self.group_bytes < 33_840;
            if off || b_any || pk_o || (!pk_c && fav_o) {
                return false;
            }
            let fixed = |n: T, ax: usize, w: u64| {
                fixed_dim(self.g, self.g.node(self.node(n).from).ty.shape.0.get(ax), w)
            };
            let max_pos = (self.node(k).extents[1].most().max(raw_ctx) / 4).saturating_sub(1) * 4;
            let freq = if op.theta < 1.0 && op.rotary >= 2 {
                (op.theta as f64).powf(-((op.rotary - 2) as f64) / op.rotary as f64)
            } else {
                1.0
            };
            let rope_ok = op.rotary <= 128
                && op.rotary.is_multiple_of(2)
                && (op.mrope.is_some()
                    || op.rotary == 0
                    || (op.theta > 0.0
                        && op.theta.is_finite()
                        && (max_pos as f64 * freq) <= 1_048_576.0));
            let (qf, kf, knf) = (
                self.node(q).form.name(),
                self.node(k).form.name(),
                self.node(kn).form.name(),
            );
            op.ragged
                && rope_ok
                && self.node(q).shape.first().copied().unwrap_or(0) > 0
                && op.compress == 4
                && (1..=512).contains(&(op.budget / 4))
                && matches!(&self.node(k).term, Term::Op(Op::Append(_)))
                && self.node(k).args[1..3] == node.args[3..5]
                && matches!(&self.node(kn).term, Term::Leaf(crate::Home::Weight(_)))
                && fixed(k, 2, 128)
                && fixed(q, 1, 4)
                && fixed(q, 2, 128)
                && matches!(qf, "f32" | "bf16")
                && matches!(knf, "f32" | "bf16")
                && matches!(kf, "fp8" | "bf16")
                && lay.run(raw_ctx) >= 4
                && lay.page().is_none_or(|p| p >= 4 && p.is_multiple_of(4))
                && (lay.page().is_some() || raw_ctx.is_multiple_of(4))
                && crate::rules().iter().any(|r| r.name == "fast_qsa_cert")
        }
    }
}
pub use qsa_cert::kept_row_widths;
