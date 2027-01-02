//! One process's rank of a plan, over a transport.
mod sum;
use crate::{Error, Run};
use std::ops::Range;
use std::sync::Arc;
pub use sum::{GatherOp, SliceOp, Sum};
use tessera_lower::kernels::{AllGather, AllReduce, GatherRows, ReduceScatter};
use tessera_lower::{Plan, Step};
use tessera_mem::DType;
pub use tessera_profile::fuse::{AddNorm, HcPostSum, MhcSum, wire};
/// Aborts a capture cleanly on error or host-fallback gather.
pub enum Capture {
    Err(Error),
    Split(usize),
}
impl Capture {
    pub fn into_error(self) -> Error {
        match self {
            Self::Err(e) => e,
            Self::Split(_) => unreachable!("plain launch never splits"),
        }
    }
}
impl From<tessera_gpukit::Error> for Capture {
    fn from(e: tessera_gpukit::Error) -> Self {
        Self::Err(e.into())
    }
}
impl From<Error> for Capture {
    fn from(e: Error) -> Self {
        Self::Err(e)
    }
}
/// A device runner that captures crossing steps in one graph.
pub trait RankRun: Run {
    fn can_graph(&self, steps: Range<usize>) -> bool;
    /// Whether the device runner holds a weight pager.
    fn has_pager(&self) -> bool {
        false
    }
    fn write_with(
        &mut self,
        slot: tessera_lower::Slot,
        src: tessera_mem::View,
        _sum: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<(), Error> {
        self.write(slot, src)
    }
    fn write_at_with(
        &mut self,
        slot: tessera_lower::Slot,
        offset: usize,
        bytes: &[u8],
        _sum: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<(), Error> {
        self.write_at(slot, offset, bytes)
    }
    fn zero_slot_with(
        &mut self,
        slot: tessera_lower::Slot,
        _sum: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<bool, Error> {
        self.zero_slot(slot)
    }
    fn read_with(
        &self,
        slot: tessera_lower::Slot,
        _sum: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<tessera_mem::Tensor, Error> {
        self.read(slot)
    }
    fn read_many_with(
        &self,
        slots: &[tessera_lower::Slot],
        _sum: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<Vec<tessera_mem::Tensor>, Error> {
        self.read_many(slots)
    }
    fn kv_bulk_with(
        &mut self,
        op: crate::KvBulkOp<'_, '_>,
        _sum: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<bool, Error> {
        self.kv_bulk(op)
    }
    fn upload_weight_with(
        &mut self,
        weight: u32,
        slot: tessera_lower::Slot,
        bytes: &[u8],
        sum: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<(), Error> {
        if (crate::held::is_var_weight(slot.form.name()) || self.has_pager())
            && let Some(g) = sum
        {
            g.pause()?;
        }
        Run::upload_weight(self, weight, slot, bytes)
    }
    fn upload_held_weight_with(
        &mut self,
        weight: u32,
        part: Option<u8>,
        slot: tessera_lower::Slot,
        slot_bytes: usize,
        bytes: &[u8],
        sum: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<(), Error> {
        if ((part.is_none() && crate::held::is_var_weight(slot.form.name())) || self.has_pager())
            && let Some(g) = sum
        {
            g.pause()?;
        }
        Run::upload_held_weight(self, weight, part, slot, slot_bytes, bytes)
    }
    fn copy_from_with(
        &mut self,
        dst: tessera_lower::Slot,
        dst_byte_off: usize,
        src_addr: u64,
        bytes: usize,
        _sum: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<(), Error> {
        Run::copy_from(self, dst, dst_byte_off, src_addr, bytes)
    }
    fn refresh_with(&mut self, sum: Option<&mut (dyn Sum + 'static)>) -> Result<(), Error>;
    fn replan_with(
        &mut self,
        plan: &Plan,
        sum: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<(), Error>;
    fn replan_shared_with(
        &mut self,
        plan: Arc<Plan>,
        sum: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<(), Error> {
        self.replan_with(&plan, sum)
    }
    fn run_with(
        &mut self,
        steps: Range<usize>,
        wait: bool,
        cross: bool,
        sum: &mut (dyn Sum + 'static),
    ) -> Result<Option<usize>, Error>;
    fn run_span_with(
        &mut self,
        steps: Range<usize>,
        (wait, _maintain): (bool, bool),
        cross: bool,
        sum: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<Option<usize>, Error> {
        match sum {
            Some(grid) => self.run_with(steps, wait, cross, grid),
            None if wait => self.submit(steps).map(|()| None),
            None => self.queue(steps).map(|()| None),
        }
    }
    fn finish_device(&self) -> Result<(), Error>;
    fn cache_pressure(&self, _plans: usize, _steps: usize) -> crate::CacheTrim {
        crate::CacheTrim::None
    }
    fn trim_caches_with(
        &mut self,
        sum: Option<&mut (dyn Sum + 'static)>,
        trim: crate::CacheTrim,
    ) -> Result<(), Error> {
        let _ = (sum, trim);
        self.trim_caches()
    }
    fn unified_excess(&self) -> Option<u64> {
        None
    }
    fn apply_unified_excess(&mut self, _excess: u64) -> Option<usize> {
        None
    }
    fn retain(&mut self);
}
/// Unpinned sums' wire: `setting`, else `grid`'s, else F32 for host.
pub fn sum_wire(setting: Option<DType>, grid: Option<&dyn Sum>) -> DType {
    setting.unwrap_or_else(|| grid.map_or(DType::F32, |g| g.wire()))
}
/// Queues one crossing step on `grid`. False means host fallback.
pub fn grid_cross(step: &Step, from: u64, to: u64, grid: &mut dyn Sum) -> Result<bool, Error> {
    let (src, dst) = (step.reads[0], step.write);
    match step.kernel.name() {
        AllReduce::NAME => match (src.form.name(), dst.form.name()) {
            ("f32", "f32") => grid.sum(from, to, dst.len, wire(step)).map(|()| true),
            ("bf16", "bf16") => grid.sum_bf16(from, to, dst.len, wire(step)),
            _ => Ok(false),
        },
        AllGather::NAME => {
            let sizes = step.kernel.sizes();
            let rows = sizes[0];
            let (bf16, op_wire) = match (src.form.name(), dst.form.name()) {
                ("f32", "f32") => (false, wire(step)),
                ("i32", "i32") | ("u32", "u32") => (false, DType::F32),
                ("bf16", "bf16") => (true, wire(step)),
                ("f16", "f16") => (true, DType::Bf16),
                _ => return Ok(false),
            };
            if sizes.len() > 1 {
                let widths = &sizes[1..];
                let cols = widths.iter().try_fold(0usize, |a, &v| a.checked_add(v));
                if rows == 0
                    || !src.len.is_multiple_of(rows)
                    || cols.and_then(|c| c.checked_mul(rows)) != Some(dst.len)
                {
                    return Ok(false);
                }
                let op = GatherOp {
                    from,
                    to,
                    part: src.len,
                    total: dst.len,
                    widths,
                    rows,
                    wire: op_wire,
                    bf16,
                };
                return grid.gather_parts(op);
            }
            if bf16 {
                grid.gather_bf16(from, to, src.len, dst.len, rows)
            } else {
                grid.gather(from, to, src.len, dst.len, rows)
            }
        }
        ReduceScatter::NAME | GatherRows::NAME => {
            let is_rs = step.kernel.name() == ReduceScatter::NAME;
            let bf16 = match (src.form.name(), dst.form.name()) {
                ("f32", "f32") => false,
                ("u32", "u32") if !is_rs => false,
                ("bf16", "bf16") => true,
                _ => return Ok(false),
            };
            let sizes = step.kernel.sizes();
            let op = SliceOp {
                from,
                to,
                start: sizes[0],
                len: if is_rs { dst.len } else { src.len },
                total: if is_rs { sizes[1] } else { dst.len },
                wire: wire(step),
                bf16,
            };
            if is_rs {
                grid.reduce_scatter(op)
            } else {
                grid.gather_rows(op)
            }
        }
        _ => Ok(false),
    }
}
