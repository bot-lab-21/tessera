//! Loads tasks over ranks, then serves them on HTTP.

pub(crate) mod auth;
#[cfg(test)]
mod loading_test;
pub(crate) mod lower;
pub mod ranks;
mod ranks_config;
#[cfg(test)]
mod ranks_test;
pub(crate) mod recall;
pub mod start;
#[cfg(test)]
mod start_test;
mod stop;
pub mod task;
#[cfg(test)]
mod vision_test;
