//! Patterns rules recognize at tree nodes, one type each.

mod attend;
mod coded;
mod conv;
mod gate_norm;
mod matmul;
mod near;

pub use attend::{Attend, Delta, GroupIndex, Hits, Ssm, TiledIndexer, qsa_unique_ids};
pub use coded::{Coded, group_launch, group_load};
pub use conv::{ConvRaw, conv_halo_words, match_conv_raw, match_conv_site};
pub use gate_norm::PostGateNorm;
pub use matmul::{Finished, Matmul, Picked, PreRotated, Rotated, Unscaled};
pub use near::Near;
