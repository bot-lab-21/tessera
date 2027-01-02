//! NPU rules for hyper-connections with any number of streams.

mod layout;
mod mix;
mod pre;
mod project;
mod update;

/// Sums and gates that the kernels include.
const FILES: &[(&str, &str)] = &[("common.axk", include_str!("common.axk"))];
