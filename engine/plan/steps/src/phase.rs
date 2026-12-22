//! Sum groups that overlap one row half's heavy block.

use crate::hazard::COMM_LANE;
use crate::selected::{Home, Selected, Val};

const NONE: u32 = u32::MAX;
const MIXED: u32 = u32::MAX - 1;

/// Sum groups of a plan with independent sum chains.
pub(crate) struct Phases {
    /// Each sum's group.
    grp: Vec<u32>,
    /// Each sum's chain, named by its first sum.
    chain: Vec<u32>,
    /// Each other op's latest sum ancestor through temporaries.
    src: Vec<u32>,
}

/// Groups sums, cutting each chain before its most weight-fed sums.
pub(crate) fn phases(s: &Selected, heavy: u64) -> Option<Phases> {
    if heavy == 0 {
        return None;
    }
    let (n, nv) = (s.ops.len(), s.values.len());
    let held = |v: &Val| {
        let value = &s.values[s.base_val(*v).0 as usize];
        match value.home {
            Home::Weight(_) | Home::Part(..) => value.len as u64,
            _ => 0,
        }
    };
    let (mut grp, mut chain, mut src) = (vec![NONE; n], vec![NONE; n], vec![NONE; n]);
    // Per temporary: latest sum, chain, deepest group, weight read since.
    let (mut v_src, mut v_chain) = (vec![NONE; nv], vec![NONE; nv]);
    let (mut v_grp, mut v_w) = (vec![0u32; nv], vec![0u64; nv]);
    let temp = |v: Val| {
        let b = s.base_val(v).0 as usize;
        (s.values[b].home == Home::Temp).then_some(b)
    };
    let mut cut_at = u64::MAX;
    for pass in 0..2 {
        v_src.fill(NONE);
        v_chain.fill(NONE);
        v_grp.fill(0);
        v_w.fill(0);
        let mut top = 0u64;
        for (i, op) in s.ops.iter().enumerate() {
            let (mut m, mut c, mut g) = (NONE, NONE, 0u32);
            for b in op.reads.iter().filter_map(|&r| temp(r)) {
                if v_src[b] == NONE {
                    continue;
                }
                m = if m == NONE { v_src[b] } else { m.max(v_src[b]) };
                c = if c == NONE || c == v_chain[b] {
                    v_chain[b]
                } else {
                    MIXED
                };
                g = g.max(v_grp[b]);
            }
            let mut fed = 0u64;
            for b in op.reads.iter().filter_map(|&r| temp(r)) {
                if v_src[b] == m {
                    fed = fed.max(v_w[b]);
                }
            }
            let sum = op.kernel.crosses();
            let (out_src, out_chain, out_grp, out_w) = if sum {
                top = top.max(fed);
                (chain[i], grp[i]) = match c {
                    NONE => (i as u32, 0),
                    MIXED => (i as u32, g + 1),
                    _ => (c, g + u32::from(fed >= cut_at)),
                };
                (i as u32, chain[i], grp[i], 0)
            } else {
                src[i] = m;
                (
                    m,
                    c,
                    g,
                    fed.saturating_add(op.reads.iter().map(held).sum::<u64>()),
                )
            };
            for b in std::iter::once(op.write)
                .chain(op.also.iter().copied())
                .filter_map(temp)
            {
                (v_src[b], v_chain[b], v_grp[b], v_w[b]) = (out_src, out_chain, out_grp, out_w);
            }
        }
        if pass == 0 {
            cut_at = top.div_ceil(heavy).max(1);
        }
    }
    let cut = |root: usize| (0..n).any(|i| chain[i] == root as u32 && grp[i] > grp[root]);
    let roots = (0..n).filter(|&i| chain[i] == i as u32 && cut(i)).count();
    (roots >= 2).then_some(Phases { grp, chain, src })
}

impl Phases {
    /// A sum's place among sums: its group, then its chain.
    pub(crate) fn key(&self, i: usize) -> (u32, u32) {
        (self.grp[i], self.chain[i])
    }

    /// Puts sums on the comm lane, their readers on `side`.
    pub(crate) fn place(
        &self,
        s: &Selected,
        order: &[usize],
        side: u8,
        lanes: &mut [u8],
        last: &mut [usize],
        extended: &mut [bool],
    ) {
        let mut starts = Vec::new();
        let mut cur = None;
        for (at, &i) in order.iter().enumerate() {
            if self.grp[i] != NONE && cur != Some(self.key(i)) {
                starts.push(at);
                cur = Some(self.key(i));
            }
        }
        for (k, &begin) in starts.iter().enumerate() {
            let end = starts.get(k + 1).copied().unwrap_or(order.len());
            let key = self.key(order[begin]);
            for at in begin..end {
                let i = order[at];
                let op = &s.ops[i];
                if op.kernel.crosses() {
                    lanes[at] = COMM_LANE;
                } else if self.src[i] != NONE && self.key(self.src[i] as usize) == key {
                    lanes[at] = side;
                }
                for &v in op.reads.iter().chain([&op.write]).chain(&op.also) {
                    let bv = s.base_val(v).0 as usize;
                    if end > last[bv] {
                        last[bv] = end;
                        extended[bv] = true;
                    }
                }
            }
        }
    }
}
