//! Collective device-sum trait and parameter structs for ranked execution.

use crate::{Error, SplitSum};
use tessera_mem::DType;
use tessera_profile::fuse::{AddNorm, HcPostSum, MhcSum};

/// Parameters for a reduce-scatter or contiguous row gather.
#[derive(Clone, Copy, Debug)]
pub struct SliceOp {
    pub from: u64,
    pub to: u64,
    pub start: usize,
    pub len: usize,
    pub total: usize,
    pub wire: DType,
    pub bf16: bool,
}

/// Parameters for an uneven row-major all-gather.
#[derive(Clone, Copy, Debug)]
pub struct GatherOp<'a> {
    pub from: u64,
    pub to: u64,
    pub part: usize,
    pub total: usize,
    pub widths: &'a [usize],
    pub rows: usize,
    pub wire: DType,
    pub bf16: bool,
}

/// A sum or gather across ranks between two device addresses.
pub trait Sum {
    /// Queues `len` floats as `wire` parts. Zero starts the grid.
    fn sum(&mut self, from: u64, to: u64, len: usize, wire: DType) -> Result<(), Error>;
    /// Queues `len` BF16 values as `wire` parts.
    fn sum_bf16(&mut self, _from: u64, _to: u64, _len: usize, _wire: DType) -> Result<bool, Error> {
        Ok(false)
    }
    /// Queues a fused all-reduce, residual add, and RMS norm.
    fn sum_add_norm(&mut self, _args: AddNorm) -> Result<bool, Error> {
        Ok(false)
    }
    /// Queues a fused reduce-scatter, residual add, and RMS norm.
    fn reduce_scatter_add_norm(&mut self, _args: AddNorm) -> Result<bool, Error> {
        Ok(false)
    }
    /// Whether fused reduce-scatter add-norm handles `(rows, width, wire)`.
    fn supports_rs_add_norm(&self, _rows: usize, _width: usize, _wire: DType) -> bool {
        false
    }
    /// Reserves device scratch for aliased reduce-scatter norm output.
    fn prep_rs_scratch(&mut self, _bytes: usize) -> Result<(), Error> {
        Ok(())
    }
    /// Device pointer to reserved reduce-scatter scratch, if at least `bytes`.
    fn rs_scratch(&self, _bytes: usize) -> Option<u64> {
        None
    }
    /// Drops retired reduce-scatter scratch once all graphs are cleared.
    fn reclaim_scratch(&mut self) -> Result<(), Error> {
        Ok(())
    }
    /// Queues a fused all-reduce and hyper-connection post-mix.
    fn sum_hc_post(&mut self, _args: HcPostSum) -> Result<bool, Error> {
        Ok(false)
    }
    /// Queues a fused all-reduce and 4-stream mHC epilogue.
    fn sum_mhc(&mut self, _args: MhcSum) -> Result<bool, Error> {
        Ok(false)
    }
    /// Queues a fused reduce-scatter and 4-stream mHC epilogue.
    fn reduce_scatter_mhc(&mut self, _args: MhcSum) -> Result<bool, Error> {
        Ok(false)
    }
    /// Whether fused reduce-scatter mHC handles `(rows, dim, wire)`.
    fn supports_rs_mhc(&self, _rows: usize, _dim: usize, _wire: DType) -> bool {
        false
    }
    /// Compiles and prepares lazy mHC kernels for `mask`.
    fn prep_mhc(&mut self, _mask: u64) -> Result<(), Error> {
        Ok(())
    }
    /// Whether split-phase send and wait handles this sum.
    fn supports_split_sum(&self, _len: usize, _wire: DType, _bf16: bool) -> bool {
        false
    }
    /// Queues one split send before one same-lane wait.
    fn sum_send(&mut self, _op: SplitSum) -> Result<bool, Error> {
        Ok(false)
    }
    /// Finishes the outstanding same-lane `sum_send` and advances sequence state.
    fn sum_wait(&mut self, _op: SplitSum) -> Result<bool, Error> {
        Ok(false)
    }
    /// Finishes the outstanding same-lane `sum_send` fused with norm.
    fn sum_wait_add_norm(&mut self, _args: AddNorm) -> Result<bool, Error> {
        Ok(false)
    }
    /// Whether split-phase async row gather is supported for `op`.
    fn supports_split_gather_rows(&self, _op: SliceOp) -> bool {
        false
    }
    /// Queues split-phase row-gather send without waiting.
    fn gather_rows_send(&mut self, _op: SliceOp) -> Result<bool, Error> {
        Ok(false)
    }
    /// Finishes same-lane `gather_rows_send` and advances sequence state.
    fn gather_rows_wait(&mut self, _op: SliceOp) -> Result<bool, Error> {
        Ok(false)
    }
    /// Whether split-phase async all-gather is supported for `op`.
    fn supports_split_gather(&self, _op: GatherOp<'_>) -> bool {
        false
    }
    /// Queues split-phase all-gather send without waiting.
    fn gather_send(&mut self, _op: GatherOp<'_>) -> Result<bool, Error> {
        Ok(false)
    }
    /// Finishes same-lane `gather_send` and advances sequence state.
    fn gather_wait(&mut self, _op: GatherOp<'_>) -> Result<bool, Error> {
        Ok(false)
    }
    /// Whether split-phase async reduce-scatter is supported for `op`.
    fn supports_split_reduce_scatter(&self, _op: SliceOp) -> bool {
        false
    }
    /// Queues split-phase reduce-scatter send without waiting.
    fn reduce_scatter_send(&mut self, _op: SliceOp) -> Result<bool, Error> {
        Ok(false)
    }
    /// Finishes same-lane `reduce_scatter_send` and advances sequence state.
    fn reduce_scatter_wait(&mut self, _op: SliceOp) -> Result<bool, Error> {
        Ok(false)
    }
    /// Direct-stage RDMA send slots when supported for `(bytes, wire, bf16)`.
    fn direct_stage(&self, _bytes: usize, _wire: DType, _bf16: bool) -> Option<crate::DirectStage> {
        None
    }
    /// The wire dtype for sums the model leaves unpinned.
    fn wire(&self) -> DType {
        DType::F32
    }
    /// Whether `sum` takes parts as `wire`.
    fn carries(&self, wire: DType) -> bool {
        matches!(wire, DType::F32 | DType::Bf16)
    }
    /// Queues a gather of `part` floats over `rows` rows.
    fn gather(
        &mut self,
        _from: u64,
        _to: u64,
        _part: usize,
        _total: usize,
        _rows: usize,
    ) -> Result<bool, Error> {
        Ok(false)
    }
    /// Queues a gather of `part` BF16 values over `rows` rows.
    fn gather_bf16(
        &mut self,
        _from: u64,
        _to: u64,
        _part: usize,
        _total: usize,
        _rows: usize,
    ) -> Result<bool, Error> {
        Ok(false)
    }
    /// Queues an uneven gather described by `op`.
    fn gather_parts(&mut self, _op: GatherOp<'_>) -> Result<bool, Error> {
        Ok(false)
    }
    /// Queues a reduce-scatter writing `op.len` values at `op.start`.
    fn reduce_scatter(&mut self, _op: SliceOp) -> Result<bool, Error> {
        Ok(false)
    }
    /// Queues a contiguous row gather landing at `op.start`.
    fn gather_rows(&mut self, _op: SliceOp) -> Result<bool, Error> {
        Ok(false)
    }
    /// Whether launches capture into a device graph.
    fn capturable(&self) -> bool {
        false
    }
    /// Whether another runner shares this collective channel.
    fn is_shared(&self) -> bool {
        false
    }
    /// Whether its traffic shares the host bus with host copies.
    fn shares_bus(&self) -> bool {
        false
    }
    /// Stops a running grid before context-syncing device calls.
    fn pause(&mut self) -> Result<(), Error> {
        Ok(())
    }
    /// Fails if a queued sum failed. May wait.
    fn check(&mut self) -> Result<(), Error> {
        Ok(())
    }
    /// Gives later sums a barrier round, and times them.
    fn timing(&mut self, _on: bool) {}
    /// Enables or disables PDL for collective launches.
    fn set_pdl(&mut self, _on: bool) {}
    /// Seconds waiting and moving since the last call, if timed.
    fn spent(&mut self) -> Result<Option<[f64; 2]>, Error> {
        Ok(None)
    }
}
