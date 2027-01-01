//! Pages of kept rows, shared between runs by refcount.

mod evict;
pub mod file_at;
#[cfg(test)]
mod file_at_test;
mod flight;
#[cfg(test)]
mod flight_test;
mod lanes;
#[cfg(test)]
mod lanes_test;
pub mod ple_io;
mod pool;
#[cfg(test)]
mod pool_test;
mod prefix;
pub mod read_pool;
#[cfg(test)]
mod read_pool_test;
pub mod remote;
mod reuse;
#[cfg(test)]
mod reuse_test;
mod spec;
pub mod steering;
mod store;
#[cfg(test)]
mod store_test;
mod tier;
mod tiering;
#[cfg(test)]
mod tiering_test;
pub mod uring;
pub mod uring_pool;
#[cfg(test)]
mod uring_pool_test;

pub use evict::{Evict, Oldest};
pub use lanes::{Lanes, LanesSnapshot};
pub use pool::{Error, Pool, RunId, RunKey, Stats, SteerNamespace, Tag};
pub use prefix::Prefixes;
pub use remote::Transport;
pub use reuse::{Begin, Why, begin};
pub use spec::{GroupSpec, Keep, KvConfig, StoreKind, TierSpec};
pub use store::{KvMsg, KvStore, PageKey, PageStore, StoreStats, decode_msg, page_keys};
pub use tessera_mem::{Move, PageCopy};
pub use tier::{RamStore, TieredStore, mem_available};
pub use tiering::{Aged, EVICT_COLD, EVICT_PINNED, Room, Spot, Tiering};
