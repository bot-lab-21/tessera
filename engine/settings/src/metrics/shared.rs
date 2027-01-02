//! Metrics other ranks hand to rank 0.

use super::{histograms, metrics};
use std::collections::{BTreeMap, HashMap};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// The cells of one rank, by metric name.
pub(super) type Cells = HashMap<String, Vec<u64>>;

/// Frame mark, above any profile's length prefix.
const TAG: [u8; 4] = u32::MAX.to_le_bytes();

/// Least milliseconds between two frames. Zero shares nothing.
static EVERY: AtomicU64 = AtomicU64::new(0);
static SENT: Mutex<Option<Instant>> = Mutex::new(None);
static KEPT: Mutex<BTreeMap<u32, Cells>> = Mutex::new(BTreeMap::new());

/// Sets the least milliseconds between two frames.
pub fn share_every(ms: u64) {
    EVERY.store(ms, Relaxed);
}

/// This rank's frame for rank 0, when due.
pub fn share(rank: u32, mine: &[u8]) -> Option<Vec<u8>> {
    let every = EVERY.load(Relaxed);
    if every == 0 || rank == 0 || !mine.is_empty() {
        return None;
    }
    let mut sent = SENT.lock().unwrap_or_else(|e| e.into_inner());
    if sent.is_some_and(|at| at.elapsed() < Duration::from_millis(every)) {
        return None;
    }
    *sent = Some(Instant::now());
    let mut out = TAG.to_vec();
    for h in histograms() {
        if h.count() != 0 {
            put(&mut out, h.name, &h.cells());
        }
    }
    for m in metrics() {
        if m.get() != 0 {
            put(&mut out, m.name, &[m.get()]);
        }
    }
    Some(out)
}

fn put(out: &mut Vec<u8>, name: &str, cells: &[u64]) {
    out.extend_from_slice(&(name.len() as u32).to_le_bytes());
    out.extend_from_slice(name.as_bytes());
    out.extend_from_slice(&(cells.len() as u32).to_le_bytes());
    for cell in cells {
        out.extend_from_slice(&cell.to_le_bytes());
    }
}

/// Keeps the frame of `rank`. Other bytes change nothing.
pub fn keep(rank: u32, bytes: &[u8]) {
    let Some(mut rest) = bytes.strip_prefix(&TAG) else {
        return;
    };
    let mut cells = Cells::new();
    while !rest.is_empty() {
        let Some((name, values)) = take(&mut rest) else {
            return;
        };
        cells.insert(name, values);
    }
    let mut kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
    kept.insert(rank, cells);
}

fn word(rest: &mut &[u8]) -> Option<usize> {
    let (word, tail) = rest.split_first_chunk::<4>()?;
    *rest = tail;
    Some(u32::from_le_bytes(*word) as usize)
}

fn take(rest: &mut &[u8]) -> Option<(String, Vec<u64>)> {
    let len = word(rest)?;
    let (name, tail) = rest.split_at_checked(len)?;
    *rest = tail;
    let len = word(rest)?.checked_mul(8)?;
    let (cells, tail) = rest.split_at_checked(len)?;
    *rest = tail;
    let (cells, _) = cells.as_chunks::<8>();
    let cells = cells.iter().map(|c| u64::from_le_bytes(*c)).collect();
    Some((String::from_utf8(name.to_vec()).ok()?, cells))
}

/// The last cells each rank shared, lowest rank first.
pub(super) fn kept() -> BTreeMap<u32, Cells> {
    KEPT.lock().unwrap_or_else(|e| e.into_inner()).clone()
}
