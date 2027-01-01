//! Block closers held inside an open tag value.

use super::closer::{Closer, Closers, find_closers_for, tail_hold};
use super::json::ObjScan;
use super::spec::{BlockSpec, Body};

/// Value and block hits, and the scan state while held.
pub(super) type ValueHits = (Option<(usize, usize)>, Option<(usize, usize)>, Option<Hold>);

/// Where the next step resumes while a closer is held.
#[derive(Clone, Copy)]
pub(super) struct Hold {
    end: usize,
    open: usize,
    last: Option<usize>,
}

/// Scanned text of a value that holds a block closer.
#[derive(Clone, Default)]
pub(super) struct Settled {
    json: bool,
    first: Option<(usize, usize)>,
    end: usize,
    open: usize,
    last: Option<usize>,
    scan: ObjScan,
}

impl Settled {
    /// An open value, typed JSON when `json`.
    pub(super) fn new(json: bool) -> Self {
        Self {
            json,
            ..Self::default()
        }
    }

    /// Closer hits in `buf`, outside JSON strings when typed.
    pub(super) fn hits(
        &self,
        spec: &BlockSpec,
        scan: Option<&ObjScan>,
        buf: &str,
        eof: bool,
    ) -> ValueHits {
        if self.end.max(self.open) > buf.len() {
            return Self::new(self.json).hits(spec, scan, buf, eof);
        }
        let at = self.end;
        let shift = |(pos, len): (usize, usize)| (at + pos, len);
        let json = self.json_scan(scan);
        let val_hit = match json {
            Some(s) => s.find_closers(spec.val_close(), &buf[at..], eof),
            None => find_closers_for(&buf[at..], spec.val_close(), eof),
        };
        let val_hit = val_hit.map(shift);
        let first = self.first.or_else(|| match json {
            Some(s) => s.find_closer(&spec.close, buf, eof),
            None => spec.close.find_for(buf, eof),
        });
        let first = first.filter(|&(b, _)| val_hit.is_none_or(|(v, _)| b < v));
        spec.value_end(buf, val_hit, first, self, eof)
    }

    /// The block closer unless held, or the first stop.
    pub(super) fn closer(
        &self,
        spec: &BlockSpec,
        scan: Option<&ObjScan>,
        closers: &Closers,
        slot: usize,
        buf: &str,
        eof: bool,
    ) -> Option<(usize, usize)> {
        if self.end.max(self.open) > buf.len() {
            return Self::new(self.json).closer(spec, scan, closers, slot, buf, eof);
        }
        if slot == 1 {
            spec.close.find_from_for(buf, self.end, eof)?;
            let (_, blk_hit, hold) = self.hits(spec, scan, buf, eof);
            return blk_hit.filter(|_| hold.is_none());
        }
        let at = self.end;
        let Some(scan) = self.json_scan(scan) else {
            return closers.find_from_for(buf, at, eof);
        };
        let hit = scan.find_closer(closers, &buf[at..], eof);
        hit.map(|(pos, len)| (at + pos, len))
    }

    /// Records a step's hits after `emit` bytes left `buf`.
    pub(super) fn update(
        &mut self,
        (_, blk_hit, hold): ValueHits,
        buf: &str,
        emit: usize,
        scan: Option<&ObjScan>,
    ) {
        let (Some((b_at, b_len)), Some(hold)) = (blk_hit, hold) else {
            if self.first.is_some() {
                *self = Self::new(self.json);
            }
            return;
        };
        let old = if self.first.is_some() { self.end } else { emit };
        if hold.end < old || old < emit || hold.end < b_at {
            *self = Self::new(self.json);
            return;
        }
        if let Some(scan) = scan.filter(|_| self.json) {
            if self.first.is_none() {
                self.scan = scan.clone();
            }
            self.scan.feed(&buf[old - emit..hold.end - emit]);
        }
        self.first = Some((b_at - emit, b_len));
        self.end = hold.end - emit;
        self.open = hold.open.max(emit) - emit;
        self.last = hold.last.filter(|&p| p >= emit).map(|p| p - emit);
    }

    /// JSON state at `end` of a typed value.
    fn json_scan<'a>(&'a self, scan: Option<&'a ObjScan>) -> Option<&'a ObjScan> {
        let scan = scan.filter(|_| self.json)?;
        Some(self.first.map_or(scan, |_| &self.scan))
    }
}

impl BlockSpec {
    /// Value closers of a tags body.
    fn val_close(&self) -> &[Closer] {
        match &self.body {
            Body::Tags {
                delims: Some(d), ..
            } => &d.val_close,
            _ => &[],
        }
    }

    /// A held closer ends the value when a call opens.
    fn value_end(
        &self,
        buf: &str,
        val_hit: Option<(usize, usize)>,
        first: Option<(usize, usize)>,
        settled: &Settled,
        eof: bool,
    ) -> ValueHits {
        let Some((b_at, b_len)) = first else {
            let blk_hit = val_hit.and_then(|(at, _)| self.close.find_from_for(buf, at, eof));
            return (val_hit, blk_hit, None);
        };
        let opens = |at: usize, end: usize| at < end && self.open.strip(&buf[at..end]).is_some();
        let heads = self.open.heads();
        let from = b_at + b_len;
        if let Some((v_at, _)) = val_hit {
            let Some(heads) = heads else {
                return (val_hit, first, None);
            };
            for head in heads {
                for at in starts(buf, head, from, v_at) {
                    if opens(at, v_at) {
                        return (val_hit, first, None);
                    }
                }
            }
            return (val_hit, self.close.find_from_for(buf, v_at, eof), None);
        }
        if eof {
            return (None, first, None);
        }
        let Some(heads) = heads else {
            if b_at < self.val_safe(buf) {
                return (None, first, None);
            }
            return (None, first, Some(self.settled(buf, from, None)));
        };
        let mut safe = None;
        let mut fits = |at: usize| opens(at, *safe.get_or_insert_with(|| self.val_safe(buf)));
        let mut last = settled.last.filter(|_| settled.first.is_some());
        if last.is_some_and(&mut fits) {
            return (None, first, None);
        }
        let from = settled.open.max(from);
        let mut longest = 0;
        for head in heads {
            longest = longest.max(head.len());
            for at in starts(buf, head, from, buf.len()) {
                if fits(at) {
                    return (None, first, None);
                }
                last = last.max(Some(at));
            }
        }
        let mut open = buf.len().saturating_sub(longest.saturating_sub(1));
        while !buf.is_char_boundary(open) {
            open -= 1;
        }
        let next = last.map_or(0, |at| at + char_len(buf, at));
        let hold = self.settled(buf, open.max(from).max(next), last);
        (None, first, Some(hold))
    }

    /// Where a value closer cut at the end may start.
    fn val_safe(&self, buf: &str) -> usize {
        let mut safe = buf.len();
        for c in self.val_close() {
            safe = safe.min(buf.len() - tail_hold(buf, &[c.needle.as_str()]));
        }
        safe
    }

    /// Settled end, with the opener search offsets.
    fn settled(&self, buf: &str, open: usize, last: Option<usize>) -> Hold {
        let blk = match &self.close {
            Closers::Literals(list) => list.as_slice(),
            Closers::Pattern { .. } => &[],
        };
        let mut end = buf.len();
        for c in self.val_close().iter().chain(blk) {
            end = end.min(buf.len().saturating_sub(c.needle.len().saturating_sub(1)));
        }
        if blk.is_empty() {
            end = end.min(buf.len() - self.close.tail_hold(buf));
        }
        while !buf.is_char_boundary(end) {
            end -= 1;
        }
        Hold { end, open, last }
    }
}

/// Starts of `head` in `buf[from..to]`.
fn starts<'a>(
    buf: &'a str,
    head: &'a str,
    from: usize,
    to: usize,
) -> impl Iterator<Item = usize> + 'a {
    let mut pos = from;
    std::iter::from_fn(move || {
        let at = pos + buf.get(pos..to)?.find(head)?;
        pos = at + char_len(buf, at);
        Some(at)
    })
}

/// Byte length of the char at `at`, else one.
fn char_len(buf: &str, at: usize) -> usize {
    buf[at..].chars().next().map_or(1, char::len_utf8)
}
