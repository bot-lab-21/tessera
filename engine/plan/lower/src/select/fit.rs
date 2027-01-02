//! Checks that a draft fits a zone and grid.

use crate::form::F32_FORM;
use crate::rule::{Draft, Read};
use crate::tree::{T, Tree};
use crate::{Arg, Shape, Slot, Source, Step};
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use tessera_platform::limits::{GRID_ACROSS, GRID_DOWN};
use tessera_sim::ZoneKind;

/// A tree runs on a CPU too, in lockstep.
pub(crate) fn fits(d: &Draft, kind: ZoneKind) -> bool {
    d.kernel.runs_on() == kind || (kind == ZoneKind::Cpu && made(d))
}

/// Why a single launch shape exceeds GPU grid limits.
fn shape_mismatch(shape: Shape) -> Option<String> {
    let Shape::Grid { across, down, .. } = shape else {
        return None;
    };
    if down > GRID_DOWN {
        return Some(format!("grid height {down} exceeds {GRID_DOWN}"));
    }
    if across > GRID_ACROSS {
        return Some(format!("grid width {across} exceeds {GRID_ACROSS}"));
    }
    None
}

/// Why a draft's grid is too large for a GPU.
pub(crate) fn grid_mismatch(d: &Draft, kind: ZoneKind) -> Option<String> {
    if kind != ZoneKind::Gpu {
        return None;
    }
    if let Some(shape) = d.kernel.shape() {
        return shape_mismatch(shape);
    }
    for launch in stand_in(d).launches() {
        if let Some(reason) = shape_mismatch(launch.shape) {
            return Some(reason);
        }
        if let Some(n) = launch.args.iter().find_map(Arg::too_wide) {
            return Some(format!("count {n} does not fit the u32 argument"));
        }
    }
    None
}

/// A step whose shapes read sizes, not buffers.
fn stand_in(d: &Draft) -> Step {
    let slot = Slot {
        buffer: 0,
        offset: 0,
        len: d.len,
        form: F32_FORM,
        dims: 0,
        shape: [0; 4],
    };
    Step {
        kernel: d.kernel.clone(),
        rule: "",
        site: None,
        reads: vec![slot; d.reads.len()],
        write: slot,
        also: vec![
            slot;
            d.also.len() + usize::from(d.scratch > 0) + usize::from(d.counters > 0) + 1
        ],
        covers: Vec::new(),
        zone: 0,
        lane: 0,
        table: Some(slot),
        index_table: None,
    }
}

/// Whether a kernel is a tree, asked once per name.
fn made(d: &Draft) -> bool {
    // Hand-written text may not support this lane count.
    if d.kernel.needs().compiler {
        return false;
    }
    // Building a body costs more than the cover.
    static MADE: OnceLock<Mutex<HashMap<&'static str, bool>>> = OnceLock::new();
    let name = d.kernel.name();
    let mut known = MADE.get_or_init(Mutex::default).lock().expect("made");
    *known
        .entry(name)
        .or_insert_with(|| matches!(d.kernel.source(), Source::Made(_)))
}

/// True when `drafts` require a generated widen or narrow kernel.
pub(crate) fn needs_cast(tree: &Tree, t: T, drafts: &[Draft]) -> bool {
    let last = drafts.len().saturating_sub(1);
    for (idx, d) in drafts.iter().enumerate() {
        for (i, r) in d.reads.iter().enumerate() {
            let node = match r {
                Read::Node(a) => *a,
                Read::Kept(k) => match tree.kept_rows(*k) {
                    Some((a, _)) if !tree.kept_state(a) => a,
                    _ => continue,
                },
                Read::Draft(_) => continue,
            };
            let form = tree.node(node).form;
            if form.narrow() && !d.kernel.accepts(i, form) {
                return true;
            }
        }
        let out_form = d.write_form.unwrap_or_else(|| match d.writes {
            Some(w) => tree.node(w).form,
            None if idx == last => tree.node(t).form,
            None => F32_FORM,
        });
        if out_form.narrow() && !d.kernel.emits_at(0, out_form) {
            return true;
        }
        for (k, &(w, _)) in d.also.iter().enumerate() {
            let form = tree.node(w).form;
            if form.narrow() && !d.kernel.emits_at(k + 1, form) {
                return true;
            }
        }
    }
    false
}
