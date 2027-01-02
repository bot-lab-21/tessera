//! Hardware bandwidth and latency model for column-sharded `AllGather`.

use super::Shares;
use tessera_graph::{Graph, Parts};

/// A split graph, and the splits it left out.
#[derive(Clone, Debug)]
pub struct Sharded {
    pub graph: Graph,
    pub whole: Vec<Whole>,
}

/// A weight a split would claim, kept whole, and why.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Whole {
    pub weight: u32,
    pub why: String,
}

/// Byte size of weight `w` for concrete `shape`.
pub type WeightBytes<'a> = dyn Fn(u32, &[usize]) -> usize + 'a;

/// Hardware bandwidth and link cost for deciding column-sharded `AllGather`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GatherCost {
    /// Device memory bandwidth in bytes per second.
    pub dram_bw: f64,
    /// Fixed seconds per `AllGather` barrier before payload transfer.
    pub stop_s: f64,
    /// Transfer seconds per gathered output byte.
    pub byte_s: f64,
    /// Bytes per gathered output element on the wire.
    pub wire_bytes: usize,
    /// Rows used to size gathered activation traffic.
    pub rows: usize,
}

impl GatherCost {
    /// Seconds of weight memory traffic saved on the bottleneck rank.
    pub fn dram_saved_s(&self, parts: &Parts, weight_bytes: usize) -> f64 {
        let total: u64 = parts.0.iter().map(|&p| u64::from(p)).sum();
        let peak: u64 = parts.0.iter().copied().max().unwrap_or(0) as u64;
        if total == 0 || peak >= total || self.dram_bw <= 0.0 {
            return 0.0;
        }
        let saved = weight_bytes as f64 * (total - peak) as f64 / total as f64;
        saved / self.dram_bw
    }

    /// Seconds added by one `AllGather` of `out_n` columns.
    pub fn gather_s(&self, out_n: usize) -> f64 {
        let elems = out_n.saturating_mul(self.rows.max(1));
        let out_bytes = elems.saturating_mul(self.wire_bytes) as f64;
        self.stop_s + out_bytes * self.byte_s
    }

    /// Whether sharding saves more time than `AllGather` costs.
    pub fn worth_sharding(&self, parts: &Parts, weight_bytes: usize, out_n: usize) -> bool {
        self.dram_saved_s(parts, weight_bytes) > self.gather_s(out_n)
    }
}

/// Bound hardware gather model and weight byte lookup.
pub(crate) struct GatherModel<'a> {
    pub(crate) cost: GatherCost,
    pub(crate) bytes: &'a WeightBytes<'a>,
}

/// The ranks' parts, form share check, and gather cutoff.
pub(crate) struct Fit<'a> {
    /// Per-rank partition weights.
    pub(crate) parts: &'a Parts,
    /// Checks whether a weight's byte layout splits cleanly.
    pub(crate) shares: &'a Shares<'a>,
    /// Minimum weight elements (`N * K`) to amortize `AllGather`.
    pub(crate) min_gather: usize,
    /// Optional hardware gather cost model overriding `min_gather`.
    pub(crate) gather_cost: Option<GatherModel<'a>>,
}
