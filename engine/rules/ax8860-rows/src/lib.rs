//! AX8860P rules for kernels that work on rows.

mod allow;
mod argmax;
mod cat;
mod cost;
mod extra_row;
mod gather;
mod join;
mod kept_gather;
mod log_scale;
mod permute;
mod program;
mod reduce;
mod rows;
mod scores;
mod sinkhorn;
mod view;

/// Picks 1 or 4 Neutron cores from work and knobs.
pub(crate) fn pick_cores(work: usize, threshold: usize, max_cores: usize) -> usize {
    if max_cores >= 4 && work >= threshold.max(4) {
        4
    } else {
        1
    }
}
