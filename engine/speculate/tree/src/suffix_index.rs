//! O(1) incremental Suffix Automaton with skeleton rename and edit anchors.

use std::collections::HashMap;
use std::mem::size_of;

/// Sentinel for absent automaton state or token position.
const NONE: u32 = u32::MAX;
/// Sentinel symbol for first-seen tokens in the skeleton automaton.
const SLOT_SYM: u32 = u32::MAX - 1;
/// Linear transition cap before promoting edges to a `HashMap`.
const SMALL_CAP: usize = 16;
/// Max suffix-link ancestors refreshed on `extend` for O(1) append.
const LINK_HOPS: u32 = 8;
/// Max same-length suffix-link hops scanned under `tie_cap`.
const TIE_HOPS: u32 = 8;
/// Max continuation tokens compared for template agreement.
pub const AGREE_PROBE: usize = 32;
/// Hard state cap on exact SAM for bounded RAM.
const MAX_EXACT_STATES: usize = 196_608;
/// Hard state cap on skeleton SAM for bounded RAM.
const MAX_SKEL_STATES: usize = 49_152;
/// Hard cap on tracked token-frequency keys.
const MAX_FREQ_KEYS: usize = 65_536;
/// Hard cap on indexed prompt 4-gram edit-copy anchors.
const MAX_ANCHORS: usize = 16_384;
/// Backward window scanned for consistent 1-to-1 identifier renames.
const RENAME_WIN: usize = 48;
/// Maximum simultaneous 1-to-1 renamed identifiers in one window.
const MAX_RENAMES: usize = 4;
/// Backward prompt offset tolerance for edit-copy anchor jumps.
const ANCHOR_BACK: usize = 64;
/// Forward prompt offset horizon for edit-copy anchor jumps.
const ANCHOR_AHEAD: usize = 1024;
/// Minimum prior prompt-copy peak enabling edit-copy re-anchoring.
const HOT_ANCHOR_K: usize = 6;

/// Matched SAM state with optional earlier occurrence agreement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SamMatch {
    pub len: usize,
    pub pos: usize,
    pub alt_pos: Option<usize>,
    pub occ: u32,
    pub agree: usize,
}

/// Verified skeleton or 1-to-1 identifier-renaming continuation plan.
#[derive(Clone, Copy, Debug)]
pub struct RenamePlan {
    pub matched_len: usize,
    pub pos: usize,
    pub rename: [(u32, u32); MAX_RENAMES],
    pub rename_len: usize,
    pub skel_stop: bool,
}

#[derive(Clone, Copy, Debug)]
struct Align {
    exact: usize,
    confirmed: usize,
    before: usize,
    after: usize,
    rename: [(u32, u32); MAX_RENAMES],
    rlen: usize,
}

pub(crate) fn tok_at(history: &[u32], extra: &[u32], idx: usize) -> u32 {
    if idx < history.len() {
        history[idx]
    } else {
        extra[idx - history.len()]
    }
}

fn hash4(t: [u32; 4]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for x in t {
        h ^= u64::from(x);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Materializes `max_out` continuation tokens starting after `best_pos`.
pub fn take_cont(history: &[u32], extra: &[u32], best_pos: usize, max_out: usize) -> Vec<u32> {
    let nt = history.len() + extra.len();
    let mut out = Vec::with_capacity(max_out);
    let mut idx = best_pos + 1;
    while out.len() < max_out {
        let tok = if idx < nt {
            tok_at(history, extra, idx)
        } else {
            out[idx - nt]
        };
        out.push(tok);
        idx += 1;
    }
    out
}

/// Counts agreeing continuation tokens after `pos` and `alt`.
fn agree_len(history: &[u32], extra: &[u32], pos: usize, alt: usize, lim: usize) -> usize {
    let nt = history.len() + extra.len();
    let mut n = 0usize;
    while n < lim && pos + 1 + n < nt && alt + 1 + n < nt {
        if tok_at(history, extra, pos + 1 + n) != tok_at(history, extra, alt + 1 + n) {
            break;
        }
        n += 1;
    }
    n
}

#[derive(Clone, Copy, Debug, Default)]
enum Edges {
    #[default]
    Empty,
    One(u32, u32),
    Small(u32),
    Map(u32),
}

#[derive(Clone, Copy, Debug)]
struct SamNode {
    len: u32,
    link: u32,
    first_pos: u32,
    last_pos: u32,
    prev_pos: u32,
    occ: u32,
    edges: Edges,
}

impl SamNode {
    fn root() -> Self {
        Self {
            len: 0,
            link: NONE,
            first_pos: NONE,
            last_pos: NONE,
            prev_pos: NONE,
            occ: 0,
            edges: Edges::Empty,
        }
    }
}

#[derive(Clone, Debug)]
struct SuffixSam {
    nodes: Vec<SamNode>,
    small: Vec<Vec<(u32, u32)>>,
    maps: Vec<HashMap<u32, u32>>,
    last: u32,
    last_len: u32,
}

impl Default for SuffixSam {
    fn default() -> Self {
        Self::new()
    }
}

impl SuffixSam {
    fn new() -> Self {
        Self {
            nodes: vec![SamNode::root()],
            small: Vec::new(),
            maps: Vec::new(),
            last: 0,
            last_len: 0,
        }
    }

    fn len(&self) -> usize {
        self.nodes.len().saturating_sub(1)
    }

    fn clear(&mut self) {
        self.nodes.truncate(1);
        if let Some(root) = self.nodes.first_mut() {
            *root = SamNode::root();
        } else {
            self.nodes.push(SamNode::root());
        }
        self.small.clear();
        self.maps.clear();
        (self.last, self.last_len) = (0, 0);
    }

    fn memory_bytes(&self) -> usize {
        let small_inner: usize = self
            .small
            .iter()
            .map(|v| v.capacity() * size_of::<(u32, u32)>())
            .sum();
        let map_inner: usize = self.maps.iter().map(|m| m.capacity() * 16).sum();
        self.nodes.capacity() * size_of::<SamNode>()
            + self.small.capacity() * size_of::<Vec<(u32, u32)>>()
            + small_inner
            + self.maps.capacity() * size_of::<HashMap<u32, u32>>()
            + map_inner
    }

    fn edge_get(&self, node: u32, tok: u32) -> Option<u32> {
        match self.nodes[node as usize].edges {
            Edges::Empty => None,
            Edges::One(k, v) => (k == tok).then_some(v),
            Edges::Small(idx) => self.small[idx as usize]
                .iter()
                .find_map(|&(k, to)| (k == tok).then_some(to)),
            Edges::Map(idx) => self.maps[idx as usize].get(&tok).copied(),
        }
    }

    fn edge_set(&mut self, node: u32, tok: u32, to: u32) {
        match self.nodes[node as usize].edges {
            Edges::Empty => self.nodes[node as usize].edges = Edges::One(tok, to),
            Edges::One(k, _) if k == tok => self.nodes[node as usize].edges = Edges::One(tok, to),
            Edges::One(k, v) => {
                let idx = self.small.len() as u32;
                self.small.push(vec![(k, v), (tok, to)]);
                self.nodes[node as usize].edges = Edges::Small(idx);
            }
            Edges::Small(idx) => {
                let vec = &mut self.small[idx as usize];
                if let Some((_, v)) = vec.iter_mut().find(|(k, _)| *k == tok) {
                    *v = to;
                    return;
                }
                if vec.len() < SMALL_CAP {
                    vec.push((tok, to));
                    return;
                }
                let mut map: HashMap<u32, u32> = std::mem::take(vec).into_iter().collect();
                map.insert(tok, to);
                let midx = self.maps.len() as u32;
                self.maps.push(map);
                self.nodes[node as usize].edges = Edges::Map(midx);
            }
            Edges::Map(idx) => {
                self.maps[idx as usize].insert(tok, to);
            }
        }
    }

    fn clone_edges(&mut self, edges: Edges) -> Edges {
        match edges {
            Edges::Empty | Edges::One(_, _) => edges,
            Edges::Small(idx) => {
                let next = self.small.len() as u32;
                self.small.push(self.small[idx as usize].clone());
                Edges::Small(next)
            }
            Edges::Map(idx) => {
                let next = self.maps.len() as u32;
                self.maps.push(self.maps[idx as usize].clone());
                Edges::Map(next)
            }
        }
    }

    fn record_pos(&mut self, mut v: u32, pos: u32) {
        let mut hops = 0u32;
        while v != 0 && v != NONE && hops < LINK_HOPS {
            let n = &mut self.nodes[v as usize];
            if n.last_pos == pos {
                break;
            }
            (n.prev_pos, n.last_pos) = (n.last_pos, pos);
            n.occ = n.occ.saturating_add(1);
            v = n.link;
            hops += 1;
        }
    }

    fn clone_state(&mut self, p: u32, q: u32, tok: u32, pos: u32) -> u32 {
        let qn = self.nodes[q as usize];
        let edges = self.clone_edges(qn.edges);
        let clone_id = self.nodes.len() as u32;
        let prev = if qn.last_pos == pos {
            qn.prev_pos
        } else {
            qn.last_pos
        };
        self.nodes.push(SamNode {
            len: self.nodes[p as usize].len + 1,
            link: qn.link,
            first_pos: qn.first_pos,
            last_pos: pos,
            prev_pos: prev,
            occ: qn.occ.saturating_add(u32::from(qn.last_pos != pos)),
            edges,
        });
        let mut cur_p = p;
        while cur_p != NONE && self.edge_get(cur_p, tok) == Some(q) {
            self.edge_set(cur_p, tok, clone_id);
            cur_p = self.nodes[cur_p as usize].link;
        }
        self.nodes[q as usize].link = clone_id;
        clone_id
    }

    fn extend_capped(&mut self, tok: u32, pos: u32, max_states: usize) {
        if self.nodes.len() + 2 > max_states {
            let (v, len) = self.walk_from(self.last, self.last_len as usize, &[tok]);
            (self.last, self.last_len) = (v, len as u32);
            return;
        }
        let cur = self.nodes.len() as u32;
        let len = self.nodes[self.last as usize].len + 1;
        self.nodes.push(SamNode {
            len,
            link: 0,
            first_pos: pos,
            last_pos: pos,
            prev_pos: NONE,
            occ: 1,
            edges: Edges::Empty,
        });
        let mut p = self.last;
        while p != NONE && self.edge_get(p, tok).is_none() {
            self.edge_set(p, tok, cur);
            p = self.nodes[p as usize].link;
        }
        if p != NONE
            && let Some(q) = self.edge_get(p, tok)
        {
            if self.nodes[q as usize].len == self.nodes[p as usize].len + 1 {
                self.nodes[cur as usize].link = q;
                self.record_pos(q, pos);
            } else {
                let clone = self.clone_state(p, q, tok, pos);
                self.nodes[cur as usize].link = clone;
                let parent = self.nodes[clone as usize].link;
                self.record_pos(parent, pos);
            }
        }
        (self.last, self.last_len) = (cur, len);
    }

    fn walk_from(&self, mut v: u32, mut cur_len: usize, seq: &[u32]) -> (u32, usize) {
        for &tok in seq {
            while v != 0 && self.edge_get(v, tok).is_none() {
                v = self.nodes[v as usize].link;
                if v == NONE {
                    (v, cur_len) = (0, 0);
                    break;
                }
                cur_len = self.nodes[v as usize].len as usize;
            }
            if let Some(next) = self.edge_get(v, tok) {
                (v, cur_len) = (next, cur_len + 1);
            } else {
                (v, cur_len) = (0, 0);
            }
        }
        (v, cur_len)
    }

    fn find_match(
        &self,
        history: &[u32],
        extra: &[u32],
        prompt_len: usize,
        (min_len, self_gap): (usize, usize),
        tie_cap: Option<usize>,
    ) -> Option<SamMatch> {
        let (nh, nt) = (history.len(), history.len() + extra.len());
        if nh == 0 || nt <= min_len || self.nodes.len() <= 1 {
            return None;
        }
        let (mut v, mut cur_len) = self.walk_from(self.last, self.last_len as usize, extra);
        let max_pos = if extra.is_empty() { nh - 1 } else { nh };
        let (mut best, mut tie_hops): (Option<SamMatch>, u32) = (None, 0);
        while v != 0 && v != NONE && cur_len >= min_len {
            let n = &self.nodes[v as usize];
            let recent = if (n.last_pos as usize) < max_pos {
                Some(n.last_pos as usize)
            } else if (n.prev_pos as usize) < max_pos {
                Some(n.prev_pos as usize)
            } else {
                None
            };
            let earliest = ((n.first_pos as usize) < max_pos).then_some(n.first_pos as usize);
            for pos in [recent, earliest].into_iter().flatten() {
                let alt_pos = if n.prev_pos != NONE && (n.prev_pos as usize) + min_len <= pos {
                    Some(n.prev_pos as usize)
                } else if n.first_pos != NONE && (n.first_pos as usize) + min_len <= pos {
                    Some(n.first_pos as usize)
                } else {
                    None
                };
                let agree = alt_pos.map_or(0, |a| agree_len(history, extra, pos, a, AGREE_PROBE));
                let need = if pos < prompt_len || (alt_pos.is_some() && n.occ >= 2 && agree >= 2) {
                    min_len
                } else {
                    min_len + self_gap
                };
                let m = cur_len.min(pos + 1).min(nt - 1);
                if m < need {
                    continue;
                }
                let eff = tie_cap.map_or(m, |cap| m.min(cap));
                let cand = SamMatch {
                    len: eff,
                    pos,
                    alt_pos,
                    occ: n.occ,
                    agree,
                };
                if best.is_none_or(|b| (cand.len, cand.agree, cand.pos) > (b.len, b.agree, b.pos)) {
                    best = Some(cand);
                }
            }
            let next_v = n.link;
            if next_v == 0 || next_v == NONE {
                break;
            }
            let next_len = self.nodes[next_v as usize].len as usize;
            if let Some(b) = best {
                let next_eff = tie_cap.map_or(next_len, |cap| next_len.min(cap));
                if next_eff < b.len || (next_eff == b.len && tie_cap.is_none()) {
                    break;
                }
                if next_eff == b.len {
                    tie_hops += 1;
                    if tie_hops >= TIE_HOPS {
                        break;
                    }
                }
            }
            (v, cur_len) = (next_v, next_len);
        }
        best
    }

    fn find_seq(
        &self,
        seq: &[u32],
        (max_pos, nt, pl, min_len, self_gap): (usize, usize, usize, usize, usize),
    ) -> Option<(usize, usize)> {
        if self.nodes.len() <= 1 || seq.len() < min_len {
            return None;
        }
        let (mut v, mut cur_len) = self.walk_from(0, 0, seq);
        let mut best: Option<(usize, usize)> = None;
        while v != 0 && v != NONE && cur_len >= min_len {
            let n = &self.nodes[v as usize];
            for p in [n.last_pos, n.prev_pos, n.first_pos] {
                if p == NONE || (p as usize) >= max_pos {
                    continue;
                }
                let pos = p as usize;
                let need = min_len + if pos < pl { 0 } else { self_gap };
                let m = cur_len.min(pos + 1).min(nt - 1);
                if m >= need && best.is_none_or(|b| (m, pos) > b) {
                    best = Some((m, pos));
                }
            }
            let next_v = n.link;
            if next_v == 0 || next_v == NONE {
                break;
            }
            let next_len = self.nodes[next_v as usize].len as usize;
            if best.is_some_and(|(bl, _)| next_len < bl) {
                break;
            }
            (v, cur_len) = (next_v, next_len);
        }
        best
    }
}

/// Bounded exact SAM, skeleton SAM, and O(1) prompt anchor index.
#[derive(Clone, Debug, Default)]
pub struct SuffixIndex {
    exact: SuffixSam,
    skel: SuffixSam,
    freq: HashMap<u32, u16>,
    anchors: HashMap<u64, u32>,
    ring: [u32; 4],
    ring_len: usize,
    last_prompt: Option<usize>,
    anchor_peak: usize,
}

impl SuffixIndex {
    /// Creates an empty bounded suffix index.
    pub fn new() -> Self {
        Self {
            exact: SuffixSam::new(),
            skel: SuffixSam::new(),
            ..Self::default()
        }
    }

    /// Number of non-root states indexed in the exact SAM.
    pub fn table_len(&self) -> usize {
        self.exact.len()
    }

    /// Resets all automaton states, frequencies, and prompt anchors.
    pub fn clear(&mut self) {
        self.exact.clear();
        self.skel.clear();
        self.freq.clear();
        self.anchors.clear();
        (self.ring_len, self.last_prompt, self.anchor_peak) = (0, None, 0);
    }

    /// Estimated host RAM bytes held by all suffix index tables.
    pub fn memory_bytes(&self) -> usize {
        self.exact.memory_bytes()
            + self.skel.memory_bytes()
            + self.freq.capacity() * 12
            + self.anchors.capacity() * 20
    }

    /// Appends one token to exact, skeleton, and prompt anchor indices.
    pub fn extend(&mut self, tok: u32, pos: u32, prompt_len: usize) {
        self.exact.extend_capped(tok, pos, MAX_EXACT_STATES);
        let seen = if let Some(c) = self.freq.get_mut(&tok) {
            *c = c.saturating_add(1);
            *c
        } else if self.freq.len() < MAX_FREQ_KEYS {
            self.freq.insert(tok, 1);
            1
        } else {
            1
        };
        let sym = if seen >= 2 { tok } else { SLOT_SYM };
        self.skel.extend_capped(sym, pos, MAX_SKEL_STATES);
        if self.ring_len < 4 {
            self.ring[self.ring_len] = tok;
            self.ring_len += 1;
        } else {
            self.ring.copy_within(1..4, 0);
            self.ring[3] = tok;
        }
        if self.ring_len == 4 && (pos as usize) < prompt_len && self.anchors.len() < MAX_ANCHORS {
            self.anchors.entry(hash4(self.ring)).or_insert(pos);
        }
    }

    /// Finds longest exact match with template agreement metadata.
    pub fn find_match(
        &self,
        history: &[u32],
        extra: &[u32],
        prompt_len: usize,
        cfg: (usize, usize),
        tie_cap: Option<usize>,
    ) -> Option<SamMatch> {
        self.exact
            .find_match(history, extra, prompt_len, cfg, tie_cap)
    }

    /// Records a verified prompt copy for edit-copy anchor jumps.
    pub fn note_copy(&mut self, end_pos: usize, accepted: usize, prompt_len: usize) {
        if end_pos < prompt_len && accepted >= 3 {
            self.last_prompt = Some(end_pos);
            if accepted >= 4 {
                self.anchor_peak = self.anchor_peak.max(accepted);
            }
        }
    }

    /// Halves the stored edit-copy peak after an anchor miss.
    pub fn decay_anchor(&mut self) {
        self.anchor_peak /= 2;
    }

    /// Whether a hot prompt anchor is eligible for cooldown bypass.
    pub fn has_anchor(&self) -> bool {
        self.last_prompt.is_some() && self.anchor_peak >= HOT_ANCHOR_K
    }

    /// Target draft cap scaled from the recorded edit-copy peak.
    pub fn anchor_k(&self) -> usize {
        self.anchor_peak.saturating_mul(2)
    }

    /// Checks O(1) prompt 4-gram anchor jump near `last_prompt`.
    pub fn find_anchor(&self, h: &[u32], e: &[u32], pl: usize) -> Option<usize> {
        let (last_p, nt) = (self.last_prompt?, h.len() + e.len());
        if nt < 4 || pl == 0 {
            return None;
        }
        let tail = [
            tok_at(h, e, nt - 4),
            tok_at(h, e, nt - 3),
            tok_at(h, e, nt - 2),
            tok_at(h, e, nt - 1),
        ];
        let pos = *self.anchors.get(&hash4(tail))? as usize;
        let lo = last_p.saturating_sub(ANCHOR_BACK);
        let hi = last_p.saturating_add(ANCHOR_AHEAD).min(pl - 1);
        (lo..=hi).contains(&pos).then_some(pos)
    }

    fn align_window(
        h: &[u32],
        e: &[u32],
        pos: usize,
        (pl, min_len, self_gap): (usize, usize, usize),
    ) -> Option<Align> {
        let (nh, nt) = (h.len(), h.len() + e.len());
        if pos >= nh || pos + 1 >= nt {
            return None;
        }
        let need = min_len + if pos < pl { 0 } else { self_gap };
        let lim = RENAME_WIN.min(pos + 1).min(nt - 1);
        let (mut rename, mut rlen) = ([(0u32, 0u32); MAX_RENAMES], 0usize);
        let (mut exact, mut diffs, mut confirmed, mut consec) = (0usize, 0usize, 0usize, 0usize);
        let (mut after, mut before, mut saw_diff) = (0usize, 0usize, false);
        let mut best: Option<Align> = None;
        for d in 0..lim {
            let (a, b) = (h[pos - d], tok_at(h, e, nt - 1 - d));
            if a == b {
                if rename[..rlen].iter().any(|&(s, t)| s == a || t == b) {
                    break;
                }
                (exact, consec) = (exact + 1, 0);
                if saw_diff {
                    before += 1;
                } else {
                    after += 1;
                }
            } else {
                consec += 1;
                if consec > 2 {
                    break;
                }
                saw_diff = true;
                if let Some(&(_, mapped)) = rename[..rlen].iter().find(|&&(s, _)| s == a) {
                    if mapped != b {
                        break;
                    }
                    confirmed += 1;
                } else if rename[..rlen].iter().any(|&(_, t)| t == b) || rlen >= MAX_RENAMES {
                    break;
                } else {
                    rename[rlen] = (a, b);
                    rlen += 1;
                }
                diffs += 1;
            }
            if exact >= need
                && exact >= diffs.saturating_mul(2)
                && best
                    .as_ref()
                    .is_none_or(|p| (exact, confirmed) > (p.exact, p.confirmed))
            {
                best = Some(Align {
                    exact,
                    confirmed,
                    before,
                    after,
                    rename,
                    rlen,
                });
            }
        }
        best
    }

    /// Attaches consistent 1-to-1 rename map onto a single-occurrence hit.
    pub fn exact_rename(
        &self,
        h: &[u32],
        e: &[u32],
        pos: usize,
        cfg: (usize, usize, usize),
    ) -> Option<RenamePlan> {
        let al = Self::align_window(h, e, pos, cfg)?;
        if al.rlen > 0 && (al.confirmed >= 1 || (al.before >= 2 && al.after >= 2)) {
            Some(RenamePlan {
                matched_len: al.exact,
                pos,
                rename: al.rename,
                rename_len: al.rlen,
                skel_stop: false,
            })
        } else {
            None
        }
    }

    /// Searches skeleton SAM and masked anchors for renamed matches.
    pub fn find_renamed(
        &self,
        h: &[u32],
        e: &[u32],
        (pl, min_len, self_gap): (usize, usize, usize),
    ) -> Option<RenamePlan> {
        let (nh, nt) = (h.len(), h.len() + e.len());
        if nh == 0 || nt <= min_len {
            return None;
        }
        let (mut cands, mut n_cand) = ([(0usize, false); 4], 0usize);
        let mut push = |pos: usize, skel: bool| {
            if pos < nh
                && pos + 1 < nt
                && n_cand < cands.len()
                && !cands[..n_cand].iter().any(|&(p, _)| p == pos)
            {
                cands[n_cand] = (pos, skel);
                n_cand += 1;
            }
        };
        let skel_e: Vec<u32> = e
            .iter()
            .map(|&t| {
                if self.freq.get(&t).copied().unwrap_or(0) >= 2 {
                    t
                } else {
                    SLOT_SYM
                }
            })
            .collect();
        if let Some(m) = self
            .skel
            .find_match(h, &skel_e, pl, (min_len, self_gap), None)
        {
            push(m.pos, true);
        }
        let wlen = RENAME_WIN.min(nt);
        let mut tail = [0u32; RENAME_WIN];
        for (i, slot) in tail[..wlen].iter_mut().enumerate() {
            *slot = tok_at(h, e, nt - wlen + i);
        }
        for drop_n in [1usize, 2] {
            if wlen > drop_n + 2 {
                let max_pos = (nt - 1 - drop_n).min(nh.saturating_sub(drop_n));
                let lim = (max_pos, nt, pl, min_len.saturating_sub(1).max(3), self_gap);
                if let Some((_, p)) = self.exact.find_seq(&tail[..wlen - drop_n], lim) {
                    push(p + drop_n, false);
                }
            }
        }
        let mut best: Option<(usize, usize, RenamePlan)> = None;
        for &(pos, from_skel) in &cands[..n_cand] {
            let Some(al) = Self::align_window(h, e, pos, (pl, min_len, self_gap)) else {
                continue;
            };
            let ok = al.confirmed >= 1
                || (al.before >= 2 && al.after >= 1)
                || (from_skel && al.exact >= min_len.max(4));
            if ok
                && best
                    .as_ref()
                    .is_none_or(|&(be, bp, _)| (al.exact, pos) > (be, bp))
            {
                best = Some((
                    al.exact,
                    pos,
                    RenamePlan {
                        matched_len: al.exact,
                        pos,
                        rename: al.rename,
                        rename_len: al.rlen,
                        skel_stop: from_skel && al.confirmed == 0,
                    },
                ));
            }
        }
        best.map(|(_, _, p)| p)
    }

    /// Materializes renamed continuation tokens with fresh-slot stop guard.
    pub fn take_renamed(
        &self,
        h: &[u32],
        e: &[u32],
        plan: &RenamePlan,
        max_out: usize,
    ) -> Vec<u32> {
        let (nt, map) = (h.len() + e.len(), &plan.rename[..plan.rename_len]);
        let (mut out, mut idx) = (Vec::with_capacity(max_out), plan.pos + 1);
        while out.len() < max_out {
            let raw = if idx < nt {
                tok_at(h, e, idx)
            } else {
                out[idx - nt]
            };
            let tok = match map.iter().find_map(|&(s, t)| (s == raw).then_some(t)) {
                Some(t) => t,
                None if plan.skel_stop && self.freq.get(&raw).copied().unwrap_or(0) <= 1 => break,
                None => raw,
            };
            out.push(tok);
            idx += 1;
        }
        out
    }
}

#[cfg(test)]
mod sam_test;
