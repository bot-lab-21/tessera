//! Host offsets of paged KV pools.

use std::collections::HashMap;
use tessera_lower::{KeptInfo, Plan};

/// Must match `tessera_steps::paging::aligned`.
const HOST_ALIGN: usize = 256;

/// Per-kept-index byte offset and page byte stride in host RAM.
pub type HostSpans = HashMap<u32, (usize, usize)>;

/// Computes host offsets, total size, and whether entries are replicated.
pub fn host_layout(
    plan: &Plan,
    pages: usize,
    page_rows: usize,
) -> Option<(HostSpans, usize, bool)> {
    if pages == 0 || page_rows == 0 {
        return None;
    }
    let paged = |i: &KeptInfo| i.paged(page_rows);
    let has_sparse = plan.kept_info.iter().any(|i| i.sparse && paged(i));
    let (mut by_index, mut total, mut shareable) = (HashMap::new(), 0usize, true);
    for (&(index, slot), info) in plan.kept.iter().zip(&plan.kept_info) {
        if !paged(info) || (has_sparse && !info.sparse) {
            continue;
        }
        let elems = page_rows.checked_mul(info.width as usize)?;
        let pbytes = slot.form.bytes(elems);
        if pbytes > 0 {
            let page_bytes = pages.checked_mul(pbytes)?;
            let rounded = page_bytes
                .checked_add(HOST_ALIGN - 1)
                .and_then(|n| n.checked_div(HOST_ALIGN))
                .and_then(|n| n.checked_mul(HOST_ALIGN))?;
            let next = total.checked_add(rounded)?;
            by_index.insert(index, (total, pbytes));
            total = next;
            shareable &= info.replicated;
        }
    }
    (!by_index.is_empty() && total > 0).then_some((by_index, total, shareable))
}
