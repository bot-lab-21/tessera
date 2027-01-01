//! AX8860P matmul lowering rule for BF16 and planar quantized weights.

use crate::cost::{BEAT_BYTES, OCM_BYTES, OCM_SAFE, SIM_COST, SimCost, transfer_bytes};
use tessera_ax8860_axk::{AxKernel, Axk, Const, LACKS, is_bf16};
use tessera_graph::{Op, View};
use tessera_lower::form::Load as Stored;
use tessera_lower::{Draft, Load, Ops, T, Term, Tree, plan_target};
use tessera_sites::Matmul;

const SRC_BF16: &str = include_str!("matmul_bf16.axk");
const SRC_QUANT: &str = include_str!("matmul_quant.axk");
const SRC_W4A8: &str = include_str!("matmul_w4a8.axk");

static KERNEL_BF16: Axk = Axk::new(SRC_BF16);
static KERNEL_QUANT: Axk = Axk::new(SRC_QUANT);
static KERNEL_W4A8: Axk = Axk::new(SRC_W4A8);

/// Output alignment in elements.
const STEP: usize = 16;
/// Outputs of one CONV product on a core.
pub(crate) const JOB_OUTPUTS: usize = 128;
/// Largest BF16 inputs per CONV pass.
const BF16_MAX_PASS: usize = 384;
/// Largest FP8 inputs per CONV pass.
const FP8_MAX_PASS: usize = 1536;
/// Largest 4-bit inputs per CONV pass.
const FP4_MAX_PASS: usize = 1536;
/// Bytes of one OCM line.
const LINE_BYTES: usize = 128;
/// Largest row count in the CONV batch field.
const MAX_ROWS: usize = 1 << 10;

tessera_lower::knob_table! {
    kernel "ax8860_matmul" as MatmulTune;
    // Maximum BF16 inputs per CONV pass (128, 256, or 384).
    most = 384, knob 128..=384;
    // Maximum contiguous passes merged into one weight load.
    joined = 8, knob 1..=1024;
    // Weight buffers in OCM for BF16 kernels.
    bf16_buffers = 6, knob 2..=1024;
    // Prefetch distance in weight steps for BF16 kernels.
    bf16_ahead = 2, knob 1..=1024;
    // Weight buffers in OCM for planar FP4/FP8 kernels.
    buffers = 10, knob 2..=1024;
    // Prefetch distance in weight steps for planar FP4/FP8 kernels.
    ahead = 8, knob 1..=1024;
    // Maximum input channels per CONV pass for FP4 kernels.
    fp4_pass_in = 1536, knob 256..=1536;
    // Maximum input channels per CONV pass for FP8 kernels.
    fp8_pass_in = 1536, knob 256..=1536;
    // Largest row tile per CONV segment.
    max_rows = 1024, knob 1..=1024;
    // Weight buffers in OCM for W4A8 kernels.
    w4a8_buffers = 8, knob 2..=1024;
    // Prefetch distance in weight steps for W4A8 kernels.
    w4a8_ahead = 6, knob 1..=1024;
    // Maximum input channels per CONV pass for W4A8 kernels.
    w4a8_pass_in = 1536, knob 128..=1536;
    // Extra cycles matching the cost of one segment launch.
    seg_cycles = 512, knob 0..=65536;
    // Extra cycles matching the overhead of one weight load.
    load_cycles = 192, knob 0..=65536;
    // Cycles per CONV pass microcode fetch.
    idma_pass_cycles = 15, knob 0..=1000;
    // Percent compute-to-weight-load ratio for DRAM channel pairing.
    pair_ratio_pct = 150, knob 0..=1000;
    // FP32 output-tile ring slots for nvfp4p tensor scaling.
    raw_ring = 6, knob 1..=1024;
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    Bf16,
    Mxfp4p,
    Mxfp8p,
    Nvfp4p,
    W4a8p,
}

impl Kind {
    fn of(name: &str) -> Option<Self> {
        match name {
            "bf16" => Some(Self::Bf16),
            "mxfp4p" => Some(Self::Mxfp4p),
            "mxfp8p" => Some(Self::Mxfp8p),
            "nvfp4p" => Some(Self::Nvfp4p),
            "w4a8p" => Some(Self::W4a8p),
            _ => None,
        }
    }

    #[cfg(test)]
    pub(crate) fn source(self) -> &'static str {
        match self {
            Self::Bf16 => SRC_BF16,
            Self::W4a8p => SRC_W4A8,
            Self::Mxfp4p | Self::Mxfp8p | Self::Nvfp4p => SRC_QUANT,
        }
    }

    pub(crate) fn pass_key(self) -> &'static str {
        if self == Self::Bf16 {
            "most"
        } else {
            "pass_in"
        }
    }

    pub(crate) fn quant_format(self) -> Option<usize> {
        match self {
            Self::Mxfp4p => Some(1),
            Self::Mxfp8p => Some(2),
            Self::Nvfp4p => Some(3),
            Self::Bf16 | Self::W4a8p => None,
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Bf16 => "ax8860_matmul_bf16",
            Self::Mxfp4p => "ax8860_matmul_mxfp4p",
            Self::Mxfp8p => "ax8860_matmul_mxfp8p",
            Self::Nvfp4p => "ax8860_matmul_nvfp4p",
            Self::W4a8p => "ax8860_matmul_w4a8p",
        }
    }

    fn input_step(self) -> usize {
        match self {
            Self::Bf16 => STEP,
            Self::Mxfp8p => 32,
            Self::Mxfp4p | Self::Nvfp4p => 64,
            Self::W4a8p => 128,
        }
    }

    fn pass_inputs(self, tune: &MatmulTune) -> usize {
        match self {
            Self::Bf16 => (tune.most() / 128 * 128).clamp(128, BF16_MAX_PASS),
            Self::Mxfp8p => (tune.fp8_pass_in() / 32 * 32).clamp(256, FP8_MAX_PASS),
            Self::Mxfp4p | Self::Nvfp4p => (tune.fp4_pass_in() / 64 * 64).clamp(256, FP4_MAX_PASS),
            Self::W4a8p => (tune.w4a8_pass_in() / 128 * 128).clamp(128, FP4_MAX_PASS),
        }
    }

    fn min_pass(self) -> usize {
        match self {
            Self::Bf16 | Self::W4a8p => 128,
            _ => 256,
        }
    }

    fn pass_step(self) -> usize {
        match self {
            Self::Bf16 => 128,
            _ => self.input_step(),
        }
    }

    fn pass_candidates(self, k: usize, limit: usize) -> Vec<usize> {
        let (step, min_p) = (self.pass_step(), self.min_pass());
        let mut raw = Vec::new();
        for p in [limit, 1536, 1024, 768, 512, 384, 256, 128] {
            let q = (p / step * step).clamp(min_p, limit);
            if q <= limit {
                raw.push(q);
            }
        }
        let max_d = (k / min_p).min(64);
        for d in 1..=max_d {
            if k.is_multiple_of(d) {
                let p = k / d;
                if p >= min_p && p <= limit && p.is_multiple_of(step) {
                    raw.push(p);
                }
            }
        }
        raw.sort_unstable();
        raw.dedup();
        // Keep the smallest pass_in for each distinct pass count.
        let mut out = Vec::new();
        let mut seen = Vec::new();
        for p in raw {
            let parts = k.div_ceil(p);
            if !seen.contains(&parts) {
                seen.push(parts);
                out.push(p);
            }
        }
        out.reverse();
        out
    }

    pub(crate) fn scale_table(self) -> Vec<i32> {
        match self {
            Self::Mxfp4p => (0..128i32).map(|k| (2 * k) | ((2 * k + 1) << 16)).collect(),
            Self::Mxfp8p => (0..128i32)
                .map(|k| ((2 * k) << 7) | (((2 * k + 1) << 7) << 16))
                .collect(),
            _ => vec![0; 8],
        }
    }
}

struct Site {
    x: T,
    w: T,
    batches: usize,
    m: usize,
    n: usize,
    stored_n: usize,
    k: usize,
    w_form: &'static dyn Stored,
}

fn batched_weight(tree: &Tree, w: T, [batches, n, k]: [usize; 3]) -> Option<T> {
    if tree.leaf(w) {
        return Some(w);
    }
    let wn = tree.node(w);
    if !matches!(wn.term, Term::Op(Op::View(View::Reshape(_)))) {
        return None;
    }
    let leaf = *wn.args.first()?;
    let ln = tree.node(leaf);
    if !tree.leaf(leaf) || ln.form.name() != wn.form.name() {
        return None;
    }
    let [leaf_n, leaf_k] = ln.shape[..] else {
        return None;
    };
    if leaf_k != k || batches.checked_mul(n) != Some(leaf_n) {
        return None;
    }
    let flat_ok = match ln.form.name() {
        "bf16" | "mxfp8p" | "nvfp4p" => true,
        "w4a8p" => batches == 1 || n.is_multiple_of(JOB_OUTPUTS),
        "mxfp4p" => batches == 1,
        _ => false,
    };
    flat_ok.then_some(leaf)
}

fn find_site(tree: &Tree, at: T) -> Option<Site> {
    let node = tree.node(at);
    if node.term != Term::Op(Op::Matmul) {
        return None;
    }
    if let Some(site) = tree.site::<Matmul>(at)
        && site.picked.is_none()
        && tree.leaf(site.w)
    {
        let stored_n = *tree.node(site.w).shape.first()?;
        if tree.elements(site.x) != site.m * site.k {
            return None;
        }
        return Some(Site {
            x: site.x,
            w: site.w,
            batches: 1,
            m: site.m,
            n: site.n,
            stored_n,
            k: site.k,
            w_form: site.form,
        });
    }
    let (x, w) = (node.args[0], *node.args.get(1)?);
    let [batches, n, k] = tree.node(w).shape[..] else {
        return None;
    };
    let w = batched_weight(tree, w, [batches, n, k])?;
    let elements = tree.elements(x);
    let stride = batches.checked_mul(k)?;
    if stride == 0 || !elements.is_multiple_of(stride) {
        return None;
    }
    let m = elements / stride;
    if tree.elements(at) != batches.checked_mul(m)?.checked_mul(n)? {
        return None;
    }
    Some(Site {
        x,
        w,
        batches,
        m,
        n,
        stored_n: n,
        k,
        w_form: tree.node(w).form,
    })
}

pub(crate) struct CostCtx {
    pub(crate) sim: SimCost,
    pub(crate) kind: Kind,
    pub(crate) fp32_inputs: bool,
    pub(crate) fp32_results: bool,
    pub(crate) cores: usize,
    pub(crate) m: usize,
    pub(crate) k: usize,
    pub(crate) products: usize,
    pub(crate) raw_ring: usize,
    pub(crate) seg_cycles: f64,
    pub(crate) load_cycles: f64,
}

impl CostCtx {
    fn code_row(&self) -> usize {
        match self.kind {
            Kind::Bf16 => 2 * self.k,
            Kind::Mxfp8p => self.k,
            _ => self.k / 2,
        }
    }

    fn scale_group(&self) -> Option<usize> {
        match self.kind {
            Kind::Bf16 => None,
            Kind::Mxfp4p | Kind::Mxfp8p => Some(32),
            Kind::Nvfp4p => Some(16),
            Kind::W4a8p => Some(128),
        }
    }

    /// Conservative OCM buffer lower bound `(fixed, per_each)` in bytes.
    fn ocm_budget(
        &self,
        pass_in: usize,
        rows: usize,
        joined: usize,
        bufs: usize,
    ) -> (usize, usize) {
        let parts = self.k.div_ceil(pass_in);
        let load_in = (pass_in * joined).min(self.k);
        let max_pass = pass_in.min(self.k);
        let out_b = if self.fp32_results { 4 } else { 2 };
        let p_rows = if parts > 1 {
            rows.next_multiple_of(8)
        } else {
            1
        };
        match self.kind {
            Kind::Bf16 => {
                let x = rows * self.k * 2;
                let wide = if self.fp32_inputs {
                    rows * self.k * 4
                } else {
                    0
                };
                let weights = bufs * JOB_OUTPUTS * load_in * 2;
                let per_each = rows * JOB_OUTPUTS * (6 + (parts - 1) * 4);
                (x + wide + weights, per_each)
            }
            Kind::W4a8p => {
                let x_s8 = rows * self.k;
                let per_buf = 64 * load_in + load_in + 512 + max_pass;
                let base = x_s8 + rows * 4 + bufs * per_buf;
                let per_each = p_rows * JOB_OUTPUTS * 4 + rows * JOB_OUTPUTS * (4 + out_b);
                (base, per_each)
            }
            Kind::Mxfp4p | Kind::Mxfp8p | Kind::Nvfp4p => {
                let x = rows * self.k * 2;
                let wide = if self.fp32_inputs {
                    rows * self.k * 4
                } else {
                    0
                };
                let group = if self.kind == Kind::Nvfp4p { 16 } else { 32 };
                let min_t = if self.kind == Kind::Nvfp4p { 32 } else { 16 };
                let s_cap = min_t.max(max_pass / group);
                let ls_cap =
                    (load_in / group).max((parts.min(joined) - 1) * (pass_in / group) + min_t);
                let p_scale = if self.kind == Kind::Mxfp8p { 512 } else { 128 };
                let w_buf = if self.kind == Kind::Mxfp8p {
                    JOB_OUTPUTS * load_in
                } else {
                    64 * load_in
                };
                let t_rows = s_cap * if self.kind == Kind::Nvfp4p { 1 } else { 2 };
                let long_cols = if self.kind == Kind::Nvfp4p {
                    4
                } else {
                    4 * s_cap
                };
                let pack_rows = if self.kind == Kind::Mxfp4p { s_cap } else { 1 };
                let wide_rows = if self.kind == Kind::Mxfp8p {
                    max_pass / group
                } else {
                    1
                };
                let per_buf = w_buf
                    + JOB_OUTPUTS * ls_cap
                    + t_rows * JOB_OUTPUTS
                    + 512
                    + p_scale * (max_pass / group)
                    + 64 * long_cols
                    + pack_rows * JOB_OUTPUTS
                    + wide_rows * JOB_OUTPUTS * 4;
                let base = x + wide + bufs * per_buf;
                let per_each = p_rows * JOB_OUTPUTS * 4 + rows * JOB_OUTPUTS * out_b;
                (base, per_each)
            }
        }
    }

    fn raw_bytes(&self, rows: usize) -> usize {
        if self.kind == Kind::Nvfp4p {
            rows * JOB_OUTPUTS * 4
        } else {
            0
        }
    }

    pub(crate) fn ocm_used(
        &self,
        pass_in: usize,
        rows: usize,
        joined: usize,
        each: usize,
        bufs: usize,
    ) -> usize {
        let (base, per_each) = self.ocm_budget(pass_in, rows, joined, bufs);
        let q_extra = if self.kind == Kind::W4a8p && each >= self.products {
            let slots = 1 + usize::from(rows > 8);
            slots * rows.min(8) * self.k * 10
        } else {
            0
        };
        let raw_used = each.min(self.raw_ring).saturating_mul(self.raw_bytes(rows));
        base.saturating_add(q_extra)
            .saturating_add(raw_used)
            .saturating_add(each.saturating_mul(per_each))
    }

    fn ocm_safe(
        &self,
        pass_in: usize,
        rows: usize,
        joined: usize,
        each: usize,
        bufs: usize,
    ) -> bool {
        let used = self.ocm_used(pass_in, rows, joined, each, bufs);
        let ops_seg = each.saturating_mul(self.k.div_ceil(pass_in));
        used <= OCM_SAFE && ops_seg <= 160
    }

    fn est_max_each(&self, pass_in: usize, rows: usize, joined: usize, bufs: usize) -> usize {
        let (base, per_each) = self.ocm_budget(pass_in, rows, joined, bufs);
        if base >= OCM_BYTES {
            return 0;
        }
        let free = OCM_BYTES - base;
        let raw = self.raw_bytes(rows);
        let e1 = (free / (per_each + raw).max(1)).min(self.raw_ring);
        let ring = self.raw_ring.saturating_mul(raw);
        let e2 = if ring < free {
            (free - ring) / per_each.max(1)
        } else {
            0
        };
        e1.max(e2).min(self.products)
    }

    fn weight_dram(
        &self,
        pass_in: usize,
        joined: usize,
        prods_seg: usize,
        ahead: usize,
        pair_channels: bool,
    ) -> (f64, usize) {
        let parts = self.k.div_ceil(pass_in);
        let loads = parts.div_ceil(joined);
        let code_row = self.code_row();
        let group = self.scale_group();
        let bw_dual = (2.0 * self.sim.sdma_port_bytes * self.cores as f64).min(self.sim.dram_bytes)
            / self.cores as f64;
        let bw_single = self.sim.sdma_port_bytes;
        let steps = prods_seg * loads;
        let dual = steps >= 2 && ahead >= 2;
        let c_slice = |l: usize| -> (usize, usize) {
            let of = l * pass_in * joined;
            let elems = (pass_in * joined).min(self.k - of);
            (of * code_row / self.k, elems * code_row / self.k)
        };
        let mut effs = Vec::with_capacity(loads);
        for l in 0..loads {
            let (c_of, c_line) = c_slice(l);
            let next_c = (dual && pair_channels).then(|| c_slice((l + 1) % loads));
            let mut eff = transfer_bytes(&self.sim, JOB_OUTPUTS, code_row, c_of, c_line, next_c);
            if let Some(g) = group {
                let s_slice = |idx: usize| -> (usize, usize) {
                    let of = idx * pass_in * joined;
                    let elems = (pass_in * joined).min(self.k - of);
                    (of / g, elems / g)
                };
                let (s_of, s_line) = s_slice(l);
                if self.kind == Kind::W4a8p {
                    eff += (JOB_OUTPUTS * s_line) as f64;
                } else {
                    let next_s = (dual && pair_channels).then(|| s_slice((l + 1) % loads));
                    eff += transfer_bytes(&self.sim, JOB_OUTPUTS, self.k / g, s_of, s_line, next_s);
                }
            }
            effs.push(eff);
        }
        // Each SDMA engine caps at 32 B/cycle. Sum even/odd steps.
        let cycles = if !dual {
            effs.iter().sum::<f64>() * (prods_seg as f64) / bw_single
        } else {
            let (mut even, mut odd) = (0.0, 0.0);
            for s in 0..steps {
                let e = effs[s % loads];
                if s % 2 == 0 {
                    even += e;
                } else {
                    odd += e;
                }
            }
            let shared = 2.0 * even.min(odd);
            let solo = (even - odd).abs();
            shared / bw_dual + solo / bw_single
        };
        (cycles, loads)
    }

    fn conv_par(&self, pass_in: usize, each: usize, bufs: usize) -> (usize, usize) {
        let parts = self.k.div_ceil(pass_in);
        if self.kind == Kind::Bf16 {
            ((each * parts).min(self.products * parts).clamp(1, 4), 1)
        } else {
            let par = each.min(self.products).min(bufs).clamp(1, 4);
            (par, par)
        }
    }

    fn comp_per_core(&self, pass_in: usize, rows: usize, each: usize, bufs: usize) -> f64 {
        let parts = self.k.div_ceil(pass_in);
        let (par, _) = self.conv_par(pass_in, each, bufs);
        let code_row = self.code_row();
        let act_elem = if self.kind == Kind::W4a8p { 1 } else { 2 };
        let out_beats_row = if self.fp32_results { 16.0 } else { 8.0 };
        let weight_loads = self.m.div_ceil(rows);
        let turns = self.products.div_ceil(each);
        let beat = BEAT_BYTES as f64;
        let unit = self.sim.unit_latency;
        let mut prod_cycles = 0.0;
        for block in 0..weight_loads {
            let r = rows.min(self.m - block * rows) as f64;
            for p in 0..parts {
                let pe = pass_in.min(self.k - p * pass_in);
                let w_beats = (JOB_OUTPUTS * pe * code_row / self.k) as f64 / beat;
                let in_beats = r * (pe * act_elem) as f64 / beat;
                let out_beats = r * out_beats_row;
                let prep = match self.kind {
                    Kind::Bf16 => {
                        if p > 0 {
                            r * 16.0 + unit
                        } else {
                            0.0
                        }
                    }
                    Kind::Mxfp4p => 4.0 * unit + (JOB_OUTPUTS * (pe / 32) * 4) as f64 / beat,
                    Kind::Mxfp8p => 4.0 * unit + (JOB_OUTPUTS * (pe / 32) * 8) as f64 / beat,
                    Kind::Nvfp4p => 2.0 * unit + (JOB_OUTPUTS * (pe / 16) * 2) as f64 / beat,
                    Kind::W4a8p => 2.0 * unit + (JOB_OUTPUTS * (pe / 128) * 2) as f64 / beat,
                };
                prod_cycles += w_beats + in_beats.max(out_beats) + self.sim.conv_latency + prep;
            }
        }
        let x_prep = if self.kind == Kind::W4a8p {
            (turns * self.m * self.k * 6) as f64 / (4.0 * beat)
        } else if self.fp32_inputs {
            (turns * self.m * self.k * 4) as f64 / (4.0 * beat)
        } else {
            0.0
        };
        (self.products as f64) * prod_cycles / (par as f64) + x_prep
    }

    fn score(
        &self,
        pass_in: usize,
        rows: usize,
        joined: usize,
        each: usize,
        bufs: usize,
        ahead: usize,
    ) -> f64 {
        let bw = (2.0 * self.sim.sdma_port_bytes * self.cores as f64).min(self.sim.dram_bytes)
            / self.cores as f64;
        let bw_single = self.sim.sdma_port_bytes;
        let weight_loads = self.m.div_ceil(rows);
        let turns = self.products.div_ceil(each);
        let segs = (weight_loads * turns) as f64;
        let prods_seg = self.products.min(each).max(1);
        let comp = self.comp_per_core(pass_in, rows, each, bufs);
        let (seg_pair, loads) = self.weight_dram(pass_in, joined, prods_seg, ahead, true);
        let (seg_solo, _) = self.weight_dram(pass_in, joined, prods_seg, ahead, false);
        let scale = (self.products as f64) / (prods_seg as f64);
        let w_pair = seg_pair * scale;
        let w_solo = seg_solo * scale;
        // High compute reduces DRAM channel overlap between adjacent loads.
        let pair_w =
            ((weight_loads as f64) * w_pair * self.sim.pair_ratio / comp.max(1.0)).min(1.0);
        let w_cyc = w_pair * pair_w + w_solo * (1.0 - pair_w);
        let sdma_ops = if self.kind == Kind::Bf16 { 1.0 } else { 2.0 };
        let w_dram = (weight_loads as f64)
            * (w_cyc
                + (self.products * loads) as f64
                    * (sdma_ops * self.sim.dram_latency + self.load_cycles));
        let x_elem = if self.fp32_inputs { 4 } else { 2 };
        // Activation loads use one SDMA engine per segment.
        let x_dram = (turns * self.m * self.k * x_elem) as f64 / bw_single;
        let out_elem = if self.fp32_results { 4 } else { 2 };
        let out_bw = if prods_seg >= 2 { bw } else { bw_single };
        let out_dram = (self.m * self.products * JOB_OUTPUTS * out_elem) as f64 / out_bw;
        let dram = w_dram + x_dram + out_dram;
        let steps_seg = (prods_seg * loads).max(1);
        let (_, held) = self.conv_par(pass_in, each, bufs);
        let free = bufs.saturating_sub(held);
        let overlap = if steps_seg <= 1 {
            0.0
        } else if ahead >= 2 && (bufs >= steps_seg || free >= 2) {
            1.0
        } else if free >= 1 || bufs >= steps_seg {
            0.5
        } else {
            0.0
        };
        let serial = dram + comp;
        let drain = if self.kind == Kind::Bf16 {
            let pass_tail = if comp < w_dram {
                (JOB_OUTPUTS * pass_in.min(self.k) * 2 / BEAT_BYTES) as f64
            } else {
                0.0
            };
            w_dram.min(comp) / (steps_seg as f64) + pass_tail
        } else {
            dram.min(comp) / (prods_seg as f64)
        };
        let pipelined = dram.max(comp) + drain;
        let pipe = serial * (1.0 - overlap) + pipelined * overlap;
        // Microcode fetch scales with segments and passes.
        let idma_passes = (weight_loads * self.products * self.k.div_ceil(pass_in)) as f64
            * self.sim.idma_pass_cycles;
        let seg = segs * (self.sim.idma_latency + self.seg_cycles) + idma_passes;
        let buf_tie = 0.005 * w_dram / (bufs as f64);
        pipe + seg + buf_tie
    }
}

struct FitCfg<'a> {
    kernel: &'a Axk,
    consts: &'a [(&'static str, Const)],
    pass_key: &'static str,
    passes: Vec<usize>,
    want_bufs: usize,
    want_ahead: usize,
    max_rows: usize,
    max_joined_knob: usize,
}

type Cand = (f64, usize, usize, usize, usize, usize, usize);

/// Smallest `each` with the same turn count.
fn canon_each(products: usize, each: usize) -> usize {
    let min_e = products.div_ceil(products.div_ceil(each));
    min_e.max(each.min(4))
}

fn probe_base(base: &[(&'static str, usize)], max_prods: usize) -> Vec<(&'static str, usize)> {
    let cap = max_prods * JOB_OUTPUTS;
    base.iter()
        .map(|&(k, v)| match k {
            "n_cores" | "batches" => (k, 1),
            "outputs" | "stored_outputs" => (k, v.min(cap)),
            _ => (k, v),
        })
        .collect()
}

fn fit_best(
    tree: &Tree,
    base: &[(&'static str, usize)],
    cfg: &FitCfg<'_>,
    cost: &CostCtx,
) -> Option<(&'static str, usize, usize)> {
    let probe_cap = cost.products.min(64);
    // 1. Score all analytical candidates up front and probe best-first.
    let mut queue: Vec<Cand> = Vec::new();
    let mut push_cand = |pass_in: usize, rows: usize, joined: usize, bufs: usize, ahead: usize| {
        let est = cost.est_max_each(pass_in, rows, joined, bufs);
        if est == 0 {
            return;
        }
        let opt_each = canon_each(cost.products, est);
        let sc = cost.score(pass_in, rows, joined, opt_each, bufs, ahead);
        queue.push((sc, pass_in, rows, joined, opt_each, bufs, ahead));
    };
    for &pass_in in &cfg.passes {
        let parts = cost.k.div_ceil(pass_in);
        let max_joined = parts.min(cfg.max_joined_knob);
        let mut prev_loads = 0;
        let mut joined = max_joined;
        while joined > 0 {
            let loads = parts.div_ceil(joined);
            if loads != prev_loads {
                prev_loads = loads;
                let steps = (cost.products * loads).max(1);
                let mut cur_bufs = cfg.want_bufs.min(steps + 1).max(2);
                loop {
                    let ahead = cfg.want_ahead.min(cur_bufs - 1).min(steps).max(1);
                    let mut rows = cfg.max_rows;
                    while rows > 0 {
                        push_cand(pass_in, rows, joined, cur_bufs, ahead);
                        rows /= 2;
                    }
                    if cur_bufs <= 2 {
                        break;
                    }
                    cur_bufs = match cur_bufs {
                        b if b > 8 => 8,
                        b if b > 6 => 6,
                        b if b > 4 => 4,
                        _ => 2,
                    };
                }
            }
            joined /= 2;
        }
    }
    queue.sort_by(|a, b| a.0.total_cmp(&b.0));

    // Probe in score order with monotonic OCM pruning.
    let mut failed_one: Vec<(bool, usize, usize, usize, usize)> = Vec::new();
    let mut upper_each: Vec<(bool, usize, usize, usize, usize, usize)> = Vec::new();
    let mut cands: Vec<Cand> = Vec::new();
    let mut best_cost = f64::INFINITY;
    for (opt_score, pass_in, rows, joined, est_each, cur_bufs, ahead) in queue {
        if opt_score >= best_cost {
            break;
        }
        let mp = cost.k.div_ceil(pass_in) > 1;
        let load_in = (pass_in * joined).min(cost.k);
        if failed_one.iter().any(|&(m, p, l, r, b)| {
            m == mp && pass_in >= p && load_in >= l && rows >= r && cur_bufs >= b
        }) {
            continue;
        }
        let mut hi = est_each.min(probe_cap);
        for &(m, p, l, r, b, u) in &upper_each {
            if m == mp && pass_in >= p && load_in >= l && rows >= r && cur_bufs >= b {
                hi = hi.min(u);
            }
        }
        if hi == 0 || cost.score(pass_in, rows, joined, hi, cur_bufs, ahead) >= best_cost {
            continue;
        }
        // Skip the probe when OCM and microcode fit with margin.
        if hi == est_each && cost.ocm_safe(pass_in, rows, joined, est_each, cur_bufs) {
            let mut full = base.to_vec();
            full.extend([
                (cfg.pass_key, pass_in),
                ("buffers", cur_bufs),
                ("ahead", ahead),
                ("joined", joined),
                ("batch", cost.m),
                ("rows", rows),
            ]);
            if let Some((text, got)) = cfg
                .kernel
                .largest_with(tree, &full, cfg.consts, "each", est_each)
                && got == est_each
            {
                return Some((text, rows, pass_in));
            }
        }
        let tail = [
            (cfg.pass_key, pass_in),
            ("buffers", cur_bufs),
            ("ahead", ahead),
            ("joined", joined),
            ("batch", rows),
            ("rows", rows),
        ];
        // Size probes to `hi` products on 1 core.
        let mut params = probe_base(base, hi);
        params.extend(tail);
        let mut found = cfg
            .kernel
            .largest_with(tree, &params, cfg.consts, "each", hi)
            .map(|(_, e)| e);
        if found == Some(probe_cap) && est_each > probe_cap {
            let mut full_p = probe_base(base, est_each);
            full_p.extend(tail);
            found = cfg
                .kernel
                .largest_with(tree, &full_p, cfg.consts, "each", est_each)
                .map(|(_, e)| e);
        }
        let Some(each) = found else {
            failed_one.push((mp, pass_in, load_in, rows, cur_bufs));
            continue;
        };
        if each < hi {
            upper_each.push((mp, pass_in, load_in, rows, cur_bufs, each));
        }
        let c = cost.score(pass_in, rows, joined, each, cur_bufs, ahead);
        if c < best_cost {
            best_cost = c;
        }
        cands.push((c, pass_in, rows, joined, each, cur_bufs, ahead));
    }

    cands.sort_by(|a, b| a.0.total_cmp(&b.0));
    for (_, pass_in, rows, joined, each, cur_bufs, ahead) in cands {
        let mut params = base.to_vec();
        params.extend([
            (cfg.pass_key, pass_in),
            ("buffers", cur_bufs),
            ("ahead", ahead),
            ("joined", joined),
            ("batch", cost.m),
            ("rows", rows),
        ]);
        if let Some((text, got)) = cfg
            .kernel
            .largest_with(tree, &params, cfg.consts, "each", each)
            && got == each
        {
            return Some((text, rows, pass_in));
        }
    }
    None
}

fn build_kernel(
    tree: &Tree,
    kind: Kind,
    base: &[(&'static str, usize)],
    site: &Site,
    (cores, products, fp32_inputs, fp32_results): (usize, usize, bool, bool),
    tune: &MatmulTune,
) -> Option<(&'static str, usize, usize)> {
    let max_rows = site.m.min(tune.max_rows()).min(MAX_ROWS);
    let (kernel, want_bufs, want_ahead) = match kind {
        Kind::Bf16 => (
            &KERNEL_BF16,
            tune.bf16_buffers().max(2),
            tune.bf16_ahead().max(1),
        ),
        Kind::W4a8p => (
            &KERNEL_W4A8,
            tune.w4a8_buffers().max(2),
            tune.w4a8_ahead().max(1),
        ),
        _ => (&KERNEL_QUANT, tune.buffers().max(2), tune.ahead().max(1)),
    };
    let pass_key = kind.pass_key();
    let consts = match kind {
        Kind::Bf16 | Kind::W4a8p => Vec::new(),
        _ => vec![("scale_table", Const::Words(kind.scale_table()))],
    };
    let mut base = base.to_vec();
    let raw_ring = tune.raw_ring().max(1);
    if let Some(fmt) = kind.quant_format() {
        base.push(("format", fmt));
        base.push(("raw_ring", raw_ring));
    }
    let passes = kind.pass_candidates(site.k, kind.pass_inputs(tune));
    let cfg = FitCfg {
        kernel,
        consts: &consts,
        pass_key,
        passes,
        want_bufs,
        want_ahead,
        max_rows,
        max_joined_knob: tune.joined().max(1),
    };
    let sim = SimCost {
        idma_pass_cycles: tune.idma_pass_cycles() as f64,
        pair_ratio: tune.pair_ratio_pct() as f64 / 100.0,
        ..SIM_COST
    };
    let cost = CostCtx {
        sim,
        kind,
        fp32_inputs,
        fp32_results,
        cores,
        m: site.m,
        k: site.k,
        products,
        raw_ring,
        seg_cycles: tune.seg_cycles() as f64,
        load_cycles: tune.load_cycles() as f64,
    };
    fit_best(tree, &base, &cfg, &cost)
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if tree.lanes != 16 {
        return None;
    }
    let site = find_site(tree, at)?;
    let kind = Kind::of(site.w_form.name())?;
    let (x_form, out_form) = (tree.node(site.x).form, tree.node(at).form);
    if site.m == 0 || site.n == 0 || site.k == 0 || !site.k.is_multiple_of(kind.input_step()) {
        return None;
    }
    let fp32_inputs = !is_bf16(x_form)?;
    let fp32_results = !is_bf16(out_form)?;
    let tune = MatmulTune::at(&tree.knobs, plan_target(tree, site.batches * site.m));
    // Kernels use 1 or 4 cores. Each needs a product.
    let cores = if site.n.div_ceil(JOB_OUTPUTS) < 4 {
        1
    } else {
        4
    };
    let base = vec![
        ("n_cores", cores),
        ("batches", site.batches),
        ("inputs", site.k),
        ("outputs", site.n),
        ("stored_outputs", site.stored_n),
        ("fp32_inputs", usize::from(fp32_inputs)),
        ("fp32_results", usize::from(fp32_results)),
    ];
    let products = site.n.div_ceil(JOB_OUTPUTS).div_ceil(cores);
    let w_bytes = site.w_form.bytes_shape(&tree.node(site.w).shape);
    let (text, rows, pass_in) = build_kernel(
        tree,
        kind,
        &base,
        &site,
        (cores, products, fp32_inputs, fp32_results),
        &tune,
    )?;
    let total_m = site.batches * site.m;
    let weight_loads = site.m.div_ceil(rows);
    let trip_bytes = (JOB_OUTPUTS as f64 * pass_in as f64 * site.w_form.element_bytes()) as usize;
    let load = Load {
        group_bytes: 0.0,
        flight: (2 * LINE_BYTES) as f64,
        reads: vec![
            x_form.bytes(total_m * site.k) as f64,
            (w_bytes * weight_loads) as f64,
        ],
        trip: Ops {
            bf16_flops: (2 * site.m * JOB_OUTPUTS * pass_in) as f64,
            loads: (trip_bytes / LINE_BYTES * weight_loads) as f64,
            width: LINE_BYTES as f64,
            fresh: 1.0,
            ..Ops::default()
        },
        trips: (site.batches * site.n.div_ceil(JOB_OUTPUTS) * site.k.div_ceil(pass_in))
            .div_ceil(cores) as f64,
        group: 1,
        threads: cores,
        written: out_form.bytes(total_m * site.n) as f64,
    };
    let kernel = AxKernel {
        name: kind.name(),
        text,
        sizes: vec![site.batches, site.m, site.n, site.k, rows],
        work: total_m * site.n * site.k,
        reads: vec![x_form, site.w_form],
        writes: vec![out_form],
        load,
    };
    Some(vec![Draft::new(kernel, [site.x, site.w], total_m * site.n)])
}

tessera_lower::rule!("ax8860_matmul", propose, lacks = LACKS);
