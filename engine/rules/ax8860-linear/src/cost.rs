//! Cost constants and DRAM transfer models for linear rules.

use crate::matmul::{JOB_OUTPUTS, Kind};
use npu_sim::timing::Costs;

/// DRAM channel interleave period in bytes.
pub(crate) const DRAM_PERIOD: usize = 4096;
/// Bytes per DRAM channel stripe.
const DRAM_CHANNEL_BYTES: usize = 512;
/// Number of DRAM channels.
pub(crate) const DRAM_CHANNELS: usize = DRAM_PERIOD / DRAM_CHANNEL_BYTES;
/// Bytes of one OCM beat.
pub(crate) const BEAT_BYTES: usize = 32;
/// Total OCM tensor capacity per core in bytes (`OCM_END - OCM_START`).
pub(crate) const OCM_BYTES: usize = 0x70_0000 - 0x65c00;
/// OCM bytes per core for large tensors.
pub(crate) const OCM_MAIN: usize = 0x6f_8000 - 0x65c00;
/// Main OCM tensor budget leaving margin before probing is needed.
pub(crate) const OCM_SAFE: usize = OCM_MAIN - 0x1_0000;

/// Hardware constants of the device model.
#[derive(Clone, Copy)]
pub(crate) struct SimCost {
    /// Total chip DRAM rate in bytes per cycle.
    pub dram_bytes: f64,
    /// Single SDMA engine port rate in bytes per cycle.
    pub sdma_port_bytes: f64,
    /// Extra DRAM bytes charged per strided line.
    pub dram_line_gap: f64,
    /// Minimum DRAM bytes charged per strided line.
    pub dram_line_least: f64,
    /// Cycles per SDMA transfer setup.
    pub dram_latency: f64,
    /// Cycles per CONV job latency.
    pub conv_latency: f64,
    /// Cycles per TENG or DAU unit latency.
    pub unit_latency: f64,
    /// Cycles per segment microcode fetch (`idma_latency`).
    pub idma_latency: f64,
    /// Microcode bytes that load in one cycle.
    pub idma_bytes: f64,
    /// Cycles per CONV pass microcode fetch.
    pub idma_pass_cycles: f64,
    /// Compute-to-weight-load ratio where channel pairing fades.
    pub pair_ratio: f64,
}

impl SimCost {
    /// DRAM bytes per cycle of each core.
    pub(crate) fn core_rate(&self, cores: usize) -> f64 {
        (self.dram_bytes / cores as f64).min(2.0 * self.sdma_port_bytes)
    }
}

pub(crate) const SIM_COST: SimCost = SimCost {
    dram_bytes: Costs::MAIX2027.dram_bytes,
    sdma_port_bytes: BEAT_BYTES as f64,
    dram_line_gap: Costs::MAIX2027.dram_line_gap,
    dram_line_least: Costs::MAIX2027.dram_line_least,
    dram_latency: Costs::MAIX2027.dram_latency,
    conv_latency: Costs::MAIX2027.conv_latency,
    unit_latency: Costs::MAIX2027.unit,
    idma_latency: Costs::MAIX2027.idma_latency,
    idma_bytes: Costs::MAIX2027.idma_bytes,
    idma_pass_cycles: 15.0,
    pair_ratio: 1.5,
};

/// Mean bytes of one line on each channel.
pub(crate) fn channel_bytes(
    unit: usize,
    stride: usize,
    of: usize,
    line: usize,
) -> [f64; DRAM_CHANNELS] {
    let mut hits = [0.0f64; DRAM_CHANNELS];
    // Lines start at this number of places in a period.
    let (mut a, mut b) = (DRAM_PERIOD / unit, stride % DRAM_PERIOD / unit);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    let starts = DRAM_PERIOD / unit / a;
    let mut first = of % DRAM_PERIOD;
    for _ in 0..starts {
        let (mut pos, mut rest) = (first, line);
        while rest > 0 {
            let channel = (pos / DRAM_CHANNEL_BYTES) % DRAM_CHANNELS;
            let take = rest.min(DRAM_CHANNEL_BYTES - (pos % DRAM_CHANNEL_BYTES));
            hits[channel] += take as f64 / starts as f64;
            pos += take;
            rest -= take;
        }
        first = (first + stride) % DRAM_PERIOD;
    }
    hits
}

/// DRAM conflict factor for loads with these offsets and sizes.
pub(crate) fn channel_factor(stride: usize, loads: &[(usize, usize)]) -> f64 {
    if loads.iter().all(|&(_, line)| line == 0 || line >= stride) {
        return 1.0;
    }
    let mut hits = [0.0f64; DRAM_CHANNELS];
    for &(of, line) in loads {
        for (sum, bytes) in hits
            .iter_mut()
            .zip(channel_bytes(DRAM_CHANNEL_BYTES, stride, of, line))
        {
            *sum += bytes;
        }
    }
    let sum: f64 = hits.iter().sum();
    let max = hits.iter().copied().fold(0.0f64, f64::max);
    if sum <= 0.0 {
        1.0
    } else {
        (max / (sum / DRAM_CHANNELS as f64)).clamp(1.0, DRAM_CHANNELS as f64)
    }
}

/// DRAM time of `lines` lines in bytes.
pub(crate) fn line_bytes(sim: &SimCost, lines: usize, line: usize) -> f64 {
    lines as f64 * (line as f64 + sim.dram_line_gap).max(sim.dram_line_least)
}

/// Effective DRAM bytes of one 2D transfer.
pub(crate) fn transfer_bytes(
    sim: &SimCost,
    rows: usize,
    stride: usize,
    of: usize,
    line: usize,
    next: Option<(usize, usize)>,
) -> f64 {
    if line == 0 || rows == 0 {
        return 0.0;
    }
    if line >= stride {
        (rows * line) as f64
    } else {
        let pair = [(of, line), next.unwrap_or_default()];
        line_bytes(sim, rows, line) * channel_factor(stride, &pair)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct PlanCfg {
    pub pass_in: usize,
    pub rows: usize,
    pub joined: usize,
    pub each: usize,
    pub bufs: usize,
    pub ahead: usize,
    pub k_splits: usize,
    pub out_ring: usize,
}

impl PlanCfg {
    #[cfg(test)]
    pub(crate) fn for_test(
        pass_in: usize,
        rows: usize,
        joined: usize,
        each: usize,
        bufs: usize,
        k_splits: usize,
    ) -> Self {
        Self {
            pass_in,
            rows,
            joined,
            each,
            bufs,
            ahead: bufs - 1,
            k_splits,
            out_ring: 4,
        }
    }
}

pub(crate) struct CostCtx {
    pub(crate) sim: SimCost,
    pub(crate) kind: Kind,
    pub(crate) fp32_inputs: bool,
    pub(crate) fp32_results: bool,
    pub(crate) dual_x: bool,
    pub(crate) cores: usize,
    pub(crate) batches: usize,
    pub(crate) out_products: usize,
    pub(crate) job_outputs: usize,
    pub(crate) m: usize,
    pub(crate) k: usize,
    pub(crate) products: usize,
    pub(crate) raw_ring: usize,
    pub(crate) seg_cycles: f64,
    pub(crate) load_cycles: f64,
}

impl CostCtx {
    fn max_b_cnt(&self, each: usize) -> usize {
        if self.batches <= 1 || self.kind == Kind::W4a8p {
            1
        } else {
            let span = each.min(self.products).max(1);
            (1 + (span - 1).div_ceil(self.out_products.max(1))).min(self.batches)
        }
    }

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

    /// Conservative OCM buffer lower bound `(fixed, per_ring)` in bytes.
    fn ocm_budget(
        &self,
        pass_in: usize,
        rows: usize,
        joined: usize,
        bufs: usize,
        b_cnt: usize,
        k_splits: usize,
    ) -> (usize, usize) {
        let parts = self.k.div_ceil(pass_in);
        let load_in = (pass_in * joined).min(self.k);
        let max_pass = pass_in.min(self.k);
        let out_b = if self.fp32_results { 4 } else { 2 };
        let max_sub = parts.div_ceil(k_splits);
        let p_rows = if max_sub > 1 {
            rows.next_multiple_of(8)
        } else {
            1
        };
        match self.kind {
            Kind::Bf16 => {
                let x = b_cnt * rows * self.k * 2;
                let wide = if self.fp32_inputs {
                    b_cnt.min(2) * rows * self.k * 4
                } else {
                    0
                };
                let weights = bufs * JOB_OUTPUTS * load_in * 2;
                let part = if parts > 1 {
                    4 * rows * JOB_OUTPUTS * 4
                } else {
                    0
                };
                let sum_b = if self.fp32_results || parts > 1 { 4 } else { 0 };
                let rnd_b = if !self.fp32_results { 2 } else { 0 };
                let per_ring = rows * JOB_OUTPUTS * (sum_b + rnd_b);
                (x + wide + weights + part, per_ring)
            }
            Kind::W4a8p => {
                let x_s8 = rows * self.k;
                let per_buf = 64 * load_in + load_in + 512 + max_pass;
                let base = x_s8 + rows * 4 + bufs * per_buf;
                let per_ring = p_rows * JOB_OUTPUTS * 4 + rows * JOB_OUTPUTS * (4 + out_b);
                (base, per_ring)
            }
            Kind::Mxfp4p | Kind::Mxfp8p | Kind::Nvfp4p => {
                let x = b_cnt * rows * self.k * 2;
                let wide = if self.fp32_inputs {
                    b_cnt.min(2) * rows * self.k * 4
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
                let prep_slots = if k_splits == 1 {
                    bufs
                } else {
                    bufs.min(8 / k_splits) * k_splits
                };
                let per_w = w_buf + JOB_OUTPUTS * ls_cap;
                let per_prep = t_rows * JOB_OUTPUTS
                    + 512
                    + p_scale * (max_pass / group)
                    + 64 * long_cols
                    + pack_rows * JOB_OUTPUTS
                    + wide_rows * JOB_OUTPUTS * 4;
                let base = x + wide + bufs * per_w + prep_slots * per_prep;
                let p_each = if max_sub > 1 {
                    k_splits * p_rows * JOB_OUTPUTS * 4
                } else {
                    0
                };
                let sp_each = if k_splits > 1 {
                    k_splits * rows * JOB_OUTPUTS * 4
                } else {
                    0
                };
                let per_ring = p_each + sp_each + rows * JOB_OUTPUTS * out_b;
                (base, per_ring)
            }
        }
    }

    fn raw_bytes(&self, rows: usize, k_splits: usize) -> usize {
        if self.kind == Kind::Nvfp4p && k_splits == 1 {
            rows * JOB_OUTPUTS * 4
        } else {
            0
        }
    }

    pub(crate) fn ocm_used(&self, p: PlanCfg) -> usize {
        let (base, per_ring) = self.ocm_budget(
            p.pass_in,
            p.rows,
            p.joined,
            p.bufs,
            self.max_b_cnt(p.each),
            p.k_splits,
        );
        let q_extra = if self.kind == Kind::W4a8p && p.each >= self.products {
            let slots = p.rows.div_ceil(8).min(4);
            slots * p.rows.min(8) * self.k * 10
        } else {
            0
        };
        let raw_used = p
            .each
            .min(self.raw_ring)
            .saturating_mul(self.raw_bytes(p.rows, p.k_splits));
        let ring_used = p.each.min(p.out_ring).saturating_mul(per_ring);
        base.saturating_add(q_extra)
            .saturating_add(raw_used)
            .saturating_add(ring_used)
    }

    pub(crate) fn ocm_safe(&self, p: PlanCfg) -> bool {
        let used = self.ocm_used(p);
        let ops_seg = p.each.saturating_mul(self.k.div_ceil(p.pass_in));
        used <= OCM_SAFE && ops_seg <= 160
    }

    pub(crate) fn est_max_each(
        &self,
        pass_in: usize,
        rows: usize,
        joined: usize,
        bufs: usize,
        k_splits: usize,
        out_ring: usize,
    ) -> usize {
        let fit_with = |b_cnt: usize, cap: usize| -> usize {
            let (base, per_ring) = self.ocm_budget(pass_in, rows, joined, bufs, b_cnt, k_splits);
            if base >= OCM_BYTES {
                return 0;
            }
            let free = OCM_BYTES - base;
            let raw = self.raw_bytes(rows, k_splits);
            let ring_max = out_ring.saturating_mul(per_ring) + self.raw_ring.saturating_mul(raw);
            if ring_max < free {
                return cap;
            }
            let mut best = 0;
            for e in 1..=cap.min(out_ring.max(self.raw_ring)) {
                let need = e.min(out_ring).saturating_mul(per_ring)
                    + e.min(self.raw_ring).saturating_mul(raw);
                if need < free {
                    best = e;
                } else {
                    break;
                }
            }
            best
        };
        let all = fit_with(self.max_b_cnt(self.products), self.products);
        if all > 0 || self.batches <= 1 {
            all
        } else {
            fit_with(1, self.out_products.min(self.products))
        }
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
        let bw_dual = self.sim.core_rate(self.cores);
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
            let mut eff =
                transfer_bytes(&self.sim, self.job_outputs, code_row, c_of, c_line, next_c);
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
                    eff += transfer_bytes(
                        &self.sim,
                        self.job_outputs,
                        self.k / g,
                        s_of,
                        s_line,
                        next_s,
                    );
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

    fn conv_par(
        &self,
        pass_in: usize,
        each: usize,
        bufs: usize,
        k_splits: usize,
    ) -> (usize, usize) {
        let parts = self.k.div_ceil(pass_in);
        if self.kind == Kind::Bf16 {
            ((each * parts).min(self.products * parts).clamp(1, 4), 1)
        } else if k_splits > 1 {
            let par = (each.min(self.products) * k_splits).clamp(1, 4);
            let held = each
                .min(self.products)
                .min(bufs)
                .min(4usize.div_ceil(k_splits))
                .clamp(1, 4);
            (par, held)
        } else {
            let par = each.min(self.products).min(bufs).clamp(1, 4);
            (par, par)
        }
    }

    fn comp_per_core(
        &self,
        pass_in: usize,
        rows: usize,
        each: usize,
        bufs: usize,
        k_splits: usize,
    ) -> (f64, f64) {
        let parts = self.k.div_ceil(pass_in);
        let (par, _) = self.conv_par(pass_in, each, bufs, k_splits);
        let code_row = self.code_row();
        let act_elem = if self.kind == Kind::W4a8p { 1 } else { 2 };
        let out_beats_row = if self.fp32_results { 16.0 } else { 8.0 };
        let turns = self.products.div_ceil(each);
        let beat = BEAT_BYTES as f64;
        let unit = self.sim.unit_latency;
        let mut prod_cycles = 0.0;
        let mut teng_red = 0.0;
        // Full row tiles have equal times.
        let rest = self.m % rows;
        for (tiles, r) in [(self.m / rows, rows), (rest.min(1), rest)] {
            let (tiles, r) = (tiles as f64, r as f64);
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
                let pass = w_beats + in_beats.max(out_beats) + self.sim.conv_latency + prep;
                prod_cycles += tiles * pass;
            }
            if k_splits > 1 {
                teng_red += tiles * (k_splits - 1) as f64 * (r * 16.0 + unit);
            }
        }
        let x_batches = turns * self.max_b_cnt(each);
        let x_prep = if self.kind == Kind::W4a8p {
            (turns * self.m * self.k * 6) as f64 / (4.0 * beat)
        } else if self.fp32_inputs {
            (x_batches * self.m * self.k * 4) as f64 / (4.0 * beat)
        } else {
            0.0
        };
        let one_tail = if self.kind.quant_format().is_some() {
            let sub = parts.div_ceil(k_splits) as f64 / parts as f64;
            let red = if k_splits > 1 {
                k_splits.ilog2() as f64 * (rows.min(self.m) as f64 * 16.0 + unit)
            } else {
                0.0
            };
            prod_cycles * sub + red
        } else {
            0.0
        };
        let conv_total = (self.products as f64) * prod_cycles / (par as f64);
        let teng_total = (self.products as f64) * teng_red / 4.0;
        (conv_total.max(teng_total) + x_prep, one_tail)
    }

    /// Least `score` of plans with `rows`.
    pub(crate) fn least_score(&self, rows: usize) -> f64 {
        let jobs = self.m.div_ceil(rows) * self.products;
        (jobs * self.job_outputs * self.code_row()) as f64 / self.sim.core_rate(self.cores)
    }

    pub(crate) fn score(&self, p: PlanCfg) -> f64 {
        let (pass_in, rows, joined, each, bufs, ahead, k_splits) = (
            p.pass_in, p.rows, p.joined, p.each, p.bufs, p.ahead, p.k_splits,
        );
        let bw = self.sim.core_rate(self.cores);
        let bw_single = self.sim.sdma_port_bytes;
        let weight_loads = self.m.div_ceil(rows);
        let turns = self.products.div_ceil(each);
        let segs = (weight_loads * turns) as f64;
        let prods_seg = self.products.min(each).max(1);
        let (comp, one_tail) = self.comp_per_core(pass_in, rows, each, bufs, k_splits);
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
            * (w_cyc + (self.products * loads) as f64 * sdma_ops * self.sim.dram_latency);
        let load_oh = (weight_loads * self.products * loads) as f64 * self.load_cycles;
        let x_elem = if self.fp32_inputs { 4 } else { 2 };
        let x_batches = turns * self.max_b_cnt(each);
        let x_dual = (self.kind == Kind::W4a8p && rows > 8)
            || (self.kind != Kind::W4a8p
                && ((self.dual_x && rows >= 2) || self.max_b_cnt(each) >= 2));
        let x_bw = if x_dual { bw } else { bw_single };
        let x_dram = (x_batches * self.m * self.k * x_elem) as f64 / x_bw;
        let out_elem = if self.fp32_results { 4 } else { 2 };
        let out_bw = if prods_seg >= 2 { bw } else { bw_single };
        let out_dram = (self.m * self.products * JOB_OUTPUTS * out_elem) as f64 / out_bw;
        let dram = w_dram + x_dram + out_dram;
        let steps_seg = (prods_seg * loads).max(1);
        let (_, held) = self.conv_par(pass_in, each, bufs, k_splits);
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
        let pipelined = if self.kind == Kind::Bf16 {
            let pass_tail = if comp < w_dram {
                (JOB_OUTPUTS * pass_in.min(self.k) * 2 / BEAT_BYTES) as f64
            } else {
                0.0
            };
            dram.max(comp) + w_dram.min(comp) / (steps_seg as f64) + pass_tail
        } else if self.kind.quant_format().is_some() {
            (dram + one_tail.min(comp)).max(comp + dram.min(comp) / (prods_seg as f64))
        } else {
            dram.max(comp) + dram.min(comp) / (prods_seg as f64)
        };
        let pipe = serial * (1.0 - overlap) + pipelined * overlap;
        // Microcode fetch scales with segments and passes.
        let pass_w = match self.kind {
            Kind::Bf16 | Kind::W4a8p => 1.0,
            Kind::Nvfp4p => 8.0,
            Kind::Mxfp4p | Kind::Mxfp8p => 12.0,
        };
        let idma_passes = (weight_loads * self.products * self.k.div_ceil(pass_in)) as f64
            * self.sim.idma_pass_cycles
            * pass_w;
        let seg = segs * (self.sim.idma_latency + self.seg_cycles) + idma_passes + load_oh;
        let buf_tie = 0.005 * w_dram / (bufs as f64);
        let ring_tie = if p.k_splits > 1 && p.out_ring < p.each.min(bufs) {
            0.005 * comp / (p.out_ring as f64)
        } else {
            0.0005 * comp / (p.out_ring as f64)
        };
        pipe + seg + buf_tie + ring_tie
    }
}
