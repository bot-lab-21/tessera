//! The kernels lowering itself launches: maps, copies, sums and appends.

use crate::Kernel;

mod collective;
mod map;
mod reduce_max;
mod scatter;
mod stage;
mod widen;

pub use collective::{AllGather, AllReduce, GatherRows, ReduceScatter};
pub(crate) use map::operands;
pub use map::{Map, MapStage, add_operand_forms, add_operands, finish, hash_stages, write_stages};
pub(crate) use scatter::{Scatter, SwaBounds, SwaCopy};
pub use scatter::{dequant_e2m1_mag, dequant_e2m1_mag_inline, q4_sq, q4_sq_inline};
pub use stage::{Batches, Ring, Stage, place};
pub use tessera_kernel_registry::join::Join;
pub(crate) use widen::Narrow;
pub(crate) use widen::Widen;

/// Copies a value into the step's zone.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    crate = crate,
    name = "move",
    sizes = [],
    // The runner copies, so nothing compiles.
    source = Map::plain(Vec::new()).source(),
    launches = Vec::new(),
)]
pub(crate) struct Move;

/// Copies raw bytes between equal-form slots via device copy.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    crate = crate,
    name = "copy_bytes",
    sizes = [],
    work = self.bytes,
    // The runner copies bytes directly, so nothing compiles.
    source = Map::plain(Vec::new()).source(),
    launches = Vec::new(),
)]
pub struct CopyBytes {
    pub bytes: usize,
}

impl CopyBytes {
    /// Its kernel name. Runners dispatch D2D copies by it.
    pub const NAME: &'static str = "copy_bytes";
}
