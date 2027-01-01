//! Cost constants and DRAM transfer models for linear rules.

use npu_sim::timing::Costs;

/// DRAM channel interleave period in bytes.
pub(crate) const DRAM_PERIOD: usize = 4096;
/// Bytes per DRAM channel stripe.
const DRAM_CHANNEL_BYTES: usize = 512;
/// Number of DRAM channels.
const DRAM_CHANNELS: usize = DRAM_PERIOD / DRAM_CHANNEL_BYTES;
/// Bytes of one OCM beat.
pub(crate) const BEAT_BYTES: usize = 32;
/// Total OCM tensor capacity per core in bytes (`OCM_END - OCM_START`).
pub(crate) const OCM_BYTES: usize = 0x70_0000 - 0x65c00;
/// Main OCM tensor budget leaving margin before probing is needed.
pub(crate) const OCM_SAFE: usize = 0x6f_8000 - 0x65c00 - 0x1_0000;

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
    /// Cycles per CONV pass microcode fetch.
    pub idma_pass_cycles: f64,
    /// Compute-to-weight-load ratio where channel pairing fades.
    pub pair_ratio: f64,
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
    idma_pass_cycles: 15.0,
    pair_ratio: 1.5,
};

/// 8-channel DRAM conflict factor for a strided load pair.
pub(crate) fn channel_factor(
    stride: usize,
    of: usize,
    line: usize,
    next: Option<(usize, usize)>,
) -> f64 {
    if line == 0 || line >= stride {
        return 1.0;
    }
    let mut hits = [0.0f64; DRAM_CHANNELS];
    let mut add_load = |base_of: usize, len: usize| {
        // Sum channel hits over the 4096-byte interleave period.
        let step = (stride / DRAM_CHANNEL_BYTES) % DRAM_CHANNELS;
        let starts = if step == 0 {
            1
        } else {
            let (mut a, mut b) = (step, DRAM_CHANNELS);
            while b != 0 {
                (a, b) = (b, a % b);
            }
            DRAM_CHANNELS / a
        };
        let mut s = base_of % DRAM_PERIOD;
        for _ in 0..starts {
            let mut rem = len;
            let mut pos = s;
            while rem > 0 {
                let ch = (pos / DRAM_CHANNEL_BYTES) % DRAM_CHANNELS;
                let take = rem.min(DRAM_CHANNEL_BYTES - (pos % DRAM_CHANNEL_BYTES));
                hits[ch] += take as f64 / starts as f64;
                pos += take;
                rem -= take;
            }
            s = (s + stride) % DRAM_PERIOD;
        }
    };
    add_load(of, line);
    if let Some((of2, len2)) = next {
        add_load(of2, len2);
    }
    let sum: f64 = hits.iter().sum();
    let max = hits.iter().copied().fold(0.0f64, f64::max);
    if sum <= 0.0 {
        1.0
    } else {
        (max / (sum / DRAM_CHANNELS as f64)).clamp(1.0, DRAM_CHANNELS as f64)
    }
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
        let stretch = channel_factor(stride, of, line, next);
        rows as f64 * (line as f64 + sim.dram_line_gap).max(sim.dram_line_least) * stretch
    }
}
