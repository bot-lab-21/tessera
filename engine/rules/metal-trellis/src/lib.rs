//! Metal trellis matmul kernels. Linking this crate registers them.

/// Picked trellis entries `tm_{kind}_{book}_t`, in `book_slot` order.
macro_rules! book_row {
    ($k:literal) => {
        tessera_lower::names!(["tm_" $k "_"] "mcg_t" "mul1_t" "pmcgx_t" "pmul1xf16_t" "pmul1x_t" "mul1f16_t" "q7x_t")
    };
}

mod dense;
mod dense_aux;
mod fast_tx;
mod site;
mod trellis_metal;
mod trellis_picked_sk;
mod trellis_tensor;

pub const DECODE_SRC: &str = include_str!("trellis_decode.metal");
pub const METAL_SRC: &str = include_str!("trellis_metal.metal");
pub const PICKED_SRC: &str = include_str!("trellis_metal_picked.metal");
pub const TENSOR_SRC: &str = include_str!("trellis_tensor.metal");
pub const GROUP_SRC: &str = include_str!("group.metal");

pub use trellis_metal::{
    GROUP_SMEM, GUESS, ScaleForm, group_draft, grouped_accepts, grouped_load, picked_scale_args,
};
pub use trellis_picked_sk::pick_reduce_draft;

/// Whether `chip` is an Apple Silicon Metal 4 (`g17+`) GPU.
pub(crate) fn is_g17_plus(chip: &str) -> bool {
    chip.strip_prefix("applegpu_g")
        .and_then(|s| s.split(|c: char| !c.is_ascii_digit()).next())
        .and_then(|d| d.parse::<u32>().ok())
        .is_some_and(|fam| fam >= 17)
}

/// Effective GPU core count for `g17+` scaling.
pub(crate) fn g17_units(units: usize) -> usize {
    if units > 0 { units } else { 80 }
}

/// Scaled split-K goal on `g17+`, else `fallback`.
pub(crate) fn g17_goal(tree: &tessera_lower::Tree, mult: usize, fallback: usize) -> usize {
    if is_g17_plus(&tree.chip) {
        (g17_units(tree.units) * mult).clamp(64, 1024)
    } else {
        fallback
    }
}
