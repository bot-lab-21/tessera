//! Banned greedy picks on graphs without a mask port.

use crate::{
    Allowed, Edit, Engine, Error, FEW, Head, Row, Tensor, ends, guide, launch_of, ranks, target,
    visual,
};
use std::borrow::Cow;
use std::ops::Range;
use tessera_engine_hooks::{Pick, TapCb, TapsBuf, VerifyOut, pad_candidates};
use tessera_graph::DimName::{Candidates, EditWords};
use tessera_graph::{DimExpr, DimName, Graph, Op, Role, Select, View};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{PEEK, Slot, Wants};

pub(crate) struct SlicedFeeds {
    pub(crate) entry: usize,
    pub(crate) graph: u8,
    pub(crate) rep_router: bool,
    pub(crate) sizes: Vec<(DimName, u64)>,
    pub(crate) verified: Option<target::Verified>,
    pub(crate) feeds: Vec<Tensor>,
    pub(crate) ple_feeds: Vec<usize>,
    pub(crate) bias_feeds: Vec<usize>,
    pub(crate) vis_zero_feeds: Vec<usize>,
    pub(crate) order: Option<(Vec<usize>, Vec<u32>)>,
}

fn selected<'a, T: Clone>(all: &'a [T], idx: Option<&[usize]>) -> Cow<'a, [T]> {
    match idx {
        Some(ids) => Cow::Owned(ids.iter().map(|&i| all[i].clone()).collect()),
        None => Cow::Borrowed(all),
    }
}

/// Static width of `entry`'s unique `Tokens` top-1 input, if provable.
pub(crate) fn token_width(g: &Graph, entry: usize) -> Option<usize> {
    let mut outs = g.entries[entry]
        .outputs
        .iter()
        .filter(|o| o.role == Role::Tokens);
    let (Some(out), None) = (outs.next(), outs.next()) else {
        return None;
    };
    let mut at = out.node;
    while let Op::View(View::Reshape(_)) = g.node(at).op {
        at = *g.node(at).args.first()?;
    }
    let top = g.node(at);
    let Op::Select(Select::TopK { k }) = &top.op else {
        return None;
    };
    (*k == DimExpr::Const(1) && top.args.len() == 1)
        .then(|| g.node(top.args[0]).ty.shape.0.last())
        .flatten()?
        .value(&g.dims, &|_| None)
        .filter(|&n| n > 0)
        .map(|n| n as usize)
}

/// Whether `edits` stay finite and sign-preserving on the device head.
pub(crate) fn safe_edits(edits: &[Edit]) -> bool {
    let ok = |e: &Edit| e.add.abs() <= 1e12 && (1e-6..=1e6).contains(&e.rep);
    edits.iter().all(ok) && guide::merged(edits.to_vec()).iter().all(ok)
}

/// Whether `bits` permits at least one in-vocabulary token.
pub(crate) fn has_allowed_bit(bits: &[u32], vocab: usize) -> bool {
    let (full, rem) = ((vocab / 32).min(bits.len()), vocab % 32);
    let mask = (1u32 << rem) - 1;
    bits[..full].iter().any(|&w| w != 0)
        || (rem > 0 && bits.get(full).is_some_and(|&w| w & mask != 0))
}

/// Applies optional merged `edits` and returns finite-only argmax.
fn host_argmax_row(row: &mut [f32], allow: Option<&Allowed>, edits: Option<&[Edit]>) -> u32 {
    if let Some(ed) = edits {
        guide::edit(row, &guide::merged(ed.to_vec()));
    }
    crate::sample::argmax(row, allow)
}

impl Engine {
    /// Guided picks without a mask port, from device ids first.
    pub(crate) fn pick_unmasked(
        &mut self,
        rows: &[Row],
        picks: &[u32],
        allowed: &[Allowed],
    ) -> Result<Vec<u32>, Error> {
        let vocab = self.vocab.ok_or(Error::Mask)?;
        self.check_rows(rows)?;
        let both = [Role::Tokens, Role::Logits];
        let roles = match self.device_picks(rows, picks, allowed)? {
            true => &both[..],
            false => &both[1..],
        };
        let (ids_at, logits_at) = (
            self.output(roles, Role::Tokens),
            self.output(roles, Role::Logits),
        );
        let wants = Wants::roles(&self.graph, self.full, roles);
        let outputs = self.run(rows, picks, Head::Full(None), wants)?;
        let slot = outputs[logits_at.ok_or(Error::Scores)?];
        let (mut ids, mut keep) = (vec![0; picks.len()], vec![false; picks.len()]);
        if let Some(ids_at) = ids_at {
            ids = self.runner.ids(outputs[ids_at])?;
            ids.truncate(picks.len());
            let fits = |(&id, allow): (&u32, &Allowed)| {
                (id as usize) < vocab && !matches!(allow, Allowed::Bits(_)) && allow.allows(id)
            };
            keep = ids.iter().zip(allowed).map(fits).collect();
        }
        let mut floats = None;
        if keep.contains(&false) {
            floats = Some(self.read_floats(slot, picks.len() * vocab)?);
        }
        // Kept picks need normal logits, equal under any float mode.
        if let Some(all) = &floats {
            for (k, &id) in ids.iter().enumerate() {
                if keep[k] {
                    keep[k] = all[k * vocab + id as usize].is_normal();
                }
            }
        } else {
            let indices: Vec<usize> = ids
                .iter()
                .enumerate()
                .map(|(k, &id)| k * vocab + id as usize)
                .collect();
            for (k, v) in self.read_points(slot, &indices)?.into_iter().enumerate() {
                keep[k] = v.is_normal();
            }
            if keep.contains(&false) {
                floats = Some(self.read_floats(slot, picks.len() * vocab)?);
            }
        }
        if let Some(all) = floats {
            for (k, (id, allow)) in ids.iter_mut().zip(allowed).enumerate() {
                if !keep[k] {
                    *id = crate::sample::argmax(&all[k * vocab..(k + 1) * vocab], Some(allow));
                }
            }
        }
        self.report();
        Ok(ids)
    }

    /// Whether one quiet, unpaged rank installs a device top 1.
    fn device_picks(
        &mut self,
        rows: &[Row],
        picks: &[u32],
        allowed: &[Allowed],
    ) -> Result<bool, Error> {
        let base = self.runner.base();
        let quiet = self.control.is_none() && base.beside == 0 && base.profile.is_none();
        let bits = allowed.iter().all(|a| matches!(a, Allowed::Bits(_)));
        // Kernel index sums stay in u32 below i32 widths.
        let narrow = self.vocab.is_some_and(|v| i32::try_from(v).is_ok());
        if !quiet || bits || !narrow {
            return Ok(false);
        }
        self.grow_solo_pool(rows)?;
        let full = self.full;
        let both = [Role::Tokens, Role::Logits];
        let logits_at = self.output(&both, Role::Logits);
        let wants = Wants::roles(&self.graph, full, &both);
        let Ok((graph, plan, runner)) = self.planned(rows, picks, wants) else {
            return Ok(false);
        };
        let form = logits_at
            .and_then(|at| plan.outputs.get(at))
            .map(|o| o.slot.form.name());
        // F32 and BF16 share one normal range, decoded alone.
        let wide = form.is_some_and(|f| f == F32_FORM.name() || f == BF16_FORM.name());
        // A raw fit keeps the pager closed and grids unused.
        let raw = runner.base().validate(plan, 0).is_ok()
            && plan.steps.iter().all(|s| s.kernel.resident().is_none());
        // A failed install falls back to host picks.
        Ok(wide && raw && Wants::top_of_logits(graph, full) && runner.replan(plan).is_ok())
    }

    /// The place of `role` among the entry's `roles` outputs.
    fn output(&self, roles: &[Role], role: Role) -> Option<usize> {
        let outs = self.graph.entries[self.full].outputs.iter();
        outs.filter(|o| roles.contains(&o.role))
            .position(|o| o.role == role)
    }

    /// Single elements at `indices` of `slot`, batched into one transfer.
    fn read_points(&mut self, slot: Slot, indices: &[usize]) -> Result<Vec<f32>, Error> {
        if indices.is_empty() {
            return Ok(Vec::new());
        }
        if indices.iter().any(|&at| at >= slot.len) {
            return Err(Error::Scores);
        }
        if ![F32_FORM.name(), BF16_FORM.name()].contains(&slot.form.name()) {
            let max_end = indices.iter().copied().max().unwrap_or(0) + 1;
            let all = self.read_floats(slot, max_end)?;
            return Ok(indices.iter().map(|&at| all[at]).collect());
        }
        let elem = slot.form.bytes(1);
        let mut raw = vec![0u8; indices.len() * elem];
        let mut spans: Vec<(Slot, usize, &mut [u8])> = indices
            .iter()
            .zip(raw.chunks_exact_mut(elem))
            .map(|(&at, dst)| (slot, slot.form.offset(at), dst))
            .collect();
        if !self
            .runner
            .kv_bulk(tessera_run::KvBulkOp::Download(&mut spans))?
        {
            let held = self.runner.held();
            let backing = held.get(slot).backing();
            if let Some(all) = backing.mapped() {
                let base = slot.start();
                for (_, off, dst) in spans {
                    let start = base + off;
                    dst.copy_from_slice(&all[start..start + dst.len()]);
                }
            } else {
                for (s, off, dst) in spans {
                    held.download(s, off, dst)?;
                }
            }
        }
        Ok(slot.form.unpack_all(&raw))
    }

    /// Elements `at` of `slot`, alone if they decode alone.
    pub(crate) fn read_span(&mut self, slot: Slot, at: Range<usize>) -> Result<Vec<f32>, Error> {
        if at.start > at.end || at.end > slot.len {
            return Err(Error::Scores);
        }
        if ![F32_FORM.name(), BF16_FORM.name()].contains(&slot.form.name()) {
            return Ok(self.read_floats(slot, at.end)?.split_off(at.start));
        }
        let mut bytes = vec![0; slot.form.bytes(at.len())];
        let held = self.runner.held();
        held.download(slot, slot.form.offset(at.start), &mut bytes)?;
        Ok(slot.form.unpack_all(&bytes))
    }

    /// Whether the runner draws sampled tokens on the device.
    pub(crate) fn can_sample_rows(&self) -> bool {
        self.vocab.is_some() && self.runner.can_sample_rows()
    }

    /// Draws each row's last token on the device.
    pub(crate) fn last_sampled(
        &mut self,
        rows: &[Row],
        params: &[tessera_run::SampleRow],
    ) -> Result<Vec<u32>, Error> {
        let picks = ends(rows);
        self.bounded_picks(rows, &picks, 0, |e, chunk, local, idx| {
            let sub = selected(params, idx);
            let vocab = e.vocab.ok_or(Error::Scores)?;
            let full = Wants::role(&e.graph, e.full, Role::Logits);
            let screen = sub.iter().all(|p| p.temp.is_finite()) && e.screened(local.len());
            let out = e.run(chunk, local, Head::Full(None), full.screen_if(screen))?[0];
            let ids = match e.runner.sample_rows(out, vocab, &sub)? {
                Some(ids) => ids,
                // Packed logits draw on the host, with the same units.
                None => {
                    let mut logits = e.read_floats(out, local.len() * vocab)?;
                    crate::sample::host_draws(&mut logits, vocab, &sub)
                }
            };
            e.report();
            Ok(ids)
        })
    }

    /// Proven token head width from `Tokens` top-1 input or `Logits`.
    pub(crate) fn mask_vocab(&self) -> Option<usize> {
        token_width(&self.graph, self.full).or(self.vocab)
    }

    /// Whether `edits` fit the device head and stay numerically safe.
    pub(crate) fn edits_for_device(&self, edits: &[Edit]) -> bool {
        self.edits_fit(edits.len()) && safe_edits(edits)
    }

    /// Attempts sparse candidate selection when cheaper than the full head.
    fn try_sparse_guided(
        &mut self,
        (chunk, local): (&[Row], &[u32]),
        sub: &[Allowed],
        (vocab, words): (usize, usize),
    ) -> Result<Option<Vec<u32>>, Error> {
        if self.sparse.is_none() {
            return Ok(None);
        }
        let mut lists = Vec::with_capacity(sub.len());
        for a in sub {
            match a {
                Allowed::One(id) if (*id as usize) < vocab => lists.push(vec![*id]),
                Allowed::Few(ids)
                    if !ids.is_empty()
                        && ids.len() <= FEW
                        && ids.iter().all(|&id| (id as usize) < vocab) =>
                {
                    let mut s = ids.clone();
                    s.sort_unstable();
                    s.dedup();
                    lists.push(s);
                }
                _ => return Ok(None),
            }
        }
        let (ids, k) = pad_candidates(&lists);
        // Past half the vocabulary, the full head reads less.
        if 2 * local.len().next_power_of_two() * k > 32 * words {
            return Ok(None);
        }
        let at = self.launch(chunk, local, Head::Sparse(ids, k))?;
        let out = lists
            .iter()
            .zip(at)
            .map(|(l, i)| l.get(i as usize).copied().unwrap_or(l[0]))
            .collect();
        Ok(Some(out))
    }

    /// As `last`, each pick from its `allowed` set.
    pub fn last_guided(&mut self, rows: &[Row], allowed: &[Allowed]) -> Result<Vec<u32>, Error> {
        self.guided(rows, allowed, true)
    }

    /// As `last_guided`, optionally bypassing the sparse candidate head.
    pub(crate) fn guided(
        &mut self,
        rows: &[Row],
        allowed: &[Allowed],
        sparse: bool,
    ) -> Result<Vec<u32>, Error> {
        let picks = ends(rows);
        if allowed.len() != picks.len() {
            return Err(Error::Mask);
        }
        self.bounded_picks(rows, &picks, 0, |e, chunk, local, idx| {
            let sub = selected(allowed, idx);
            let Some(words) = e.words else {
                return e.pick_unmasked(chunk, local, &sub);
            };
            let vocab = e.mask_vocab().ok_or(Error::Mask)?;
            if sparse
                && let Some(ids) = e.try_sparse_guided((chunk, local), &sub, (vocab, words))?
            {
                return Ok(ids);
            }
            let mut bits = Vec::with_capacity(sub.len() * words);
            for a in sub.iter() {
                let row = a.bits(words);
                match has_allowed_bit(&row, vocab) {
                    true => bits.extend_from_slice(&row),
                    false => bits.extend(std::iter::repeat_n(u32::MAX, words)),
                }
            }
            let mut ids = e.launch(chunk, local, Head::Full(Some(bits)))?;
            for id in &mut ids {
                if (*id as usize) >= vocab {
                    *id = 0;
                }
            }
            Ok(ids)
        })
    }

    /// As `last_guided`, with each pick's logits changed by its edits.
    pub fn last_edited(
        &mut self,
        rows: &[Row],
        allowed: &[Allowed],
        edits: &[&[Edit]],
    ) -> Result<Vec<u32>, Error> {
        let picks = ends(rows);
        if allowed.len() != picks.len()
            || edits.len() != picks.len()
            || self.words.is_none()
            || !edits.iter().all(|es| self.edits_fit(es.len()))
        {
            return Err(Error::Mask);
        }
        let vocab = self.mask_vocab().ok_or(Error::Mask)?;
        if !edits.iter().all(|es| safe_edits(es)) {
            let (mut logits, v) = self.last_logits(rows)?;
            return Ok(logits
                .chunks_exact_mut(v)
                .zip(allowed.iter().zip(edits))
                .map(|(row, (allow, ed))| host_argmax_row(row, Some(allow), Some(ed)))
                .collect());
        }
        self.bounded_picks(rows, &picks, 0, |e, chunk, local, idx| {
            let words = e.words.ok_or(Error::Mask)?;
            let sub = selected(allowed, idx);
            let mut a = Vec::with_capacity(sub.len());
            for allow in sub.iter() {
                let row = allow.bits(words);
                a.push(if has_allowed_bit(&row, vocab) {
                    allow
                } else {
                    &Allowed::Any
                });
            }
            let ed = selected(edits, idx);
            let head = e.edited(&a, &ed)?;
            let mut ids = e.launch(chunk, local, head)?;
            for id in &mut ids {
                if (*id as usize) >= vocab {
                    *id = 0;
                }
            }
            Ok(ids)
        })
    }

    /// Each pick's logits over its `ids`, in one launch.
    pub fn scores(
        &mut self,
        rows: &[Row],
        picks: &[u32],
        ids: &[Vec<u32>],
    ) -> Result<Vec<Vec<f32>>, Error> {
        let fits = |l: &Vec<u32>| !l.is_empty() && l.len() <= FEW;
        if self.sparse.is_none() || ids.len() != picks.len() || !ids.iter().all(fits) {
            return Err(Error::Scores);
        }
        self.bounded_picks(rows, picks, Vec::new(), |e, chunk, local, idx| {
            let sub = selected(ids, idx);
            let (flat, k) = pad_candidates(&sub);
            let head = Head::Sparse(flat, k);
            let wants = Wants::role(&e.graph, e.entry(&head)?, Role::Logits);
            let outputs = e.run(chunk, local, head, wants)?;
            let all = e.read_floats(outputs[0], sub.len() * k)?;
            Ok(all
                .chunks(k)
                .zip(sub.iter())
                .map(|(r, l)| r[..l.len()].to_vec())
                .collect())
        })
    }

    /// Checks rank sync and agrees the full-entry logits width.
    pub(crate) fn agreed_vocab(&mut self) -> Result<usize, Error> {
        self.require_synced()?;
        let v = self.vocab.map_or(0, |w| w as u64 + 1);
        let (lo, hi) = self.runner.agree_range(v)?;
        if lo == 0 || lo != hi {
            return Err(if lo == 0 { Error::Scores } else { Error::Rows });
        }
        Ok((lo - 1) as usize)
    }

    pub(crate) fn logits_with(
        &mut self,
        rows: &[Row],
        picks: &[u32],
        taps: bool,
        peek: bool,
        on_taps: Option<TapCb<'_>>,
    ) -> Result<(Vec<f32>, usize, Option<TapsBuf>), Error> {
        let vocab = self.agreed_vocab()?;
        let (out, taps) = self.tapped(
            rows,
            picks,
            (Head::Full(None), peek),
            &[Role::Logits],
            (taps, false),
            on_taps,
        )?;
        let logits = self.read_floats(out[0], picks.len() * vocab);
        let logits = self.agree_prep(logits)?;
        self.report();
        Ok((logits, vocab, taps))
    }

    pub(crate) fn launch_with(
        &mut self,
        rows: &[Row],
        picks: &[u32],
        head: Head,
        taps: bool,
        peek: bool,
        on_taps: Option<TapCb<'_>>,
    ) -> Result<(Vec<u32>, Option<TapsBuf>), Error> {
        let (out, taps) = self.tapped(
            rows,
            picks,
            (head, peek),
            &[Role::Tokens],
            (taps, false),
            on_taps,
        )?;
        let ids = self
            .runner
            .ids(out[0])
            .map_err(Error::from)
            .and_then(|v| (v.len() >= picks.len()).then_some(v).ok_or(Error::Rows));
        let mut ids = self.agree_prep(ids)?;
        ids.truncate(picks.len());
        self.report();
        Ok((ids, taps))
    }

    /// Picks an anchor token and taps for prefill.
    pub(crate) fn prefill_pick_with(
        &mut self,
        rows: &[Row],
        sampler: &mut tessera_engine_hooks::sample::Sampler,
    ) -> Result<(u32, tessera_engine_hooks::TapsBuf), Error> {
        if sampler.greedy() {
            return self.step_taps_last(rows);
        }
        let (param, vocab) = (sampler.device_row(), self.agreed_vocab()?);
        self.check_rows(rows)?;
        let screen = param.temp.is_finite() && self.screened(1);
        let head = (Head::Full(None), false);
        // The prompt's last row picks, as with greedy.
        let last = [rows.len() as u32 - 1];
        let (out, taps) = self.tapped(rows, &last, head, &[Role::Logits], (true, screen), None)?;
        let anchor = (|| -> Result<u32, Error> {
            match self.runner.sample_rows(out[0], vocab, &[param])? {
                Some(ids) => Ok(ids[0]),
                None => {
                    let mut logits = self.read_floats(out[0], vocab)?;
                    Ok(sampler.weights(&mut logits, None, &[]).draw(param.unit))
                }
            }
        })();
        let anchor = self.agree_prep(anchor)?;
        self.report();
        Ok((anchor, taps.expect("taps were asked for")))
    }

    /// Runs target verify for mixed picks on device.
    pub(crate) fn verify_picks(
        &mut self,
        rows: &[Row],
        picks: &[Pick],
        on_taps: Option<TapCb<'_>>,
    ) -> Result<(VerifyOut, TapsBuf), Error> {
        self.require_synced()?;
        let (all_top, host, any_top) = (
            picks.iter().all(|p| *p == Pick::Top),
            picks.iter().all(|p| *p == Pick::Host),
            picks.contains(&Pick::Top),
        );
        let mode = u64::from(picks.len() == rows.len())
            | (u64::from(all_top) << 1)
            | (u64::from(host) << 2)
            | (u64::from(any_top) << 3);
        let (lo, hi) = self.runner.agree_range(mode)?;
        if lo != hi || lo & 1 == 0 {
            return Err(Error::Rows);
        }
        let peek = self.stateful || self.bounded.is_some();
        let head = (Head::Full(None), peek);
        let all: Vec<u32> = (0..rows.len() as u32).collect();
        if all_top {
            let (ids, taps) =
                self.launch_with(rows, &all, Head::Full(None), true, peek, on_taps)?;
            return Ok((VerifyOut::Ids(ids), taps.expect("taps were asked for")));
        }
        // Greedy and drawn rows stay on device. Host rows download.
        if let Some(reqs) = Pick::all_verify(picks)
            && self.screened(reqs.len())
        {
            let vocab = self.vocab.ok_or(Error::Scores)?;
            let (out, taps) =
                self.tapped(rows, &all, head, &[Role::Logits], (true, true), on_taps)?;
            let res = match self.runner.verify_rows(out[0], vocab, &reqs)? {
                Some(drawn) => VerifyOut::from_all(vocab, picks, drawn),
                None => VerifyOut::Logits(self.read_floats(out[0], all.len() * vocab)?, vocab),
            };
            self.report();
            return Ok((res, taps.expect("taps")));
        }
        let top_ok = !(!host && any_top)
            || self
                .runner
                .agree_range(u64::from(Wants::top_of_logits(&self.graph, self.full)))?
                .0
                == 1;
        if host || (any_top && !top_ok) {
            let (logits, vocab, taps) = self.logits_with(rows, &all, true, peek, on_taps)?;
            return Ok((
                VerifyOut::Logits(logits, vocab),
                taps.expect("taps were asked for"),
            ));
        }
        let vocab = self.agreed_vocab()?;
        let roles: &[Role] = if any_top {
            &[Role::Tokens, Role::Logits]
        } else {
            &[Role::Logits]
        };
        let (out, taps) = self.tapped(rows, &all, head, roles, (true, false), on_taps)?;
        let tok = any_top.then(|| out[0]);
        let read = self.read_mixed(
            (tok, Some(out[usize::from(any_top)])),
            rows.len(),
            picks,
            vocab,
        );
        let out = self.agree_prep(read)?;
        self.report();
        Ok((out, taps.expect("taps were asked for")))
    }

    /// Reads verify ids and picked logits for `n` rows.
    pub(crate) fn read_mixed(
        &mut self,
        (tok, slot): (Option<Slot>, Option<Slot>),
        n: usize,
        picks: &[Pick],
        vocab: usize,
    ) -> Result<VerifyOut, Error> {
        let mut ids = match tok {
            Some(s) => self.runner.ids(s)?,
            None => Vec::new(),
        };
        if tok.is_some() && ids.len() < n {
            return Err(Error::Rows);
        }
        let slot = slot.ok_or(Error::Scores)?;
        if n.checked_mul(vocab).is_none_or(|need| slot.len < need) {
            return Err(Error::Scores);
        }
        ids.truncate(n);
        if picks.contains(&Pick::Top) {
            let top = |r: usize| picks[r] == Pick::Top;
            crate::sample::check_top(&mut ids, top, vocab, |at| self.read_span(slot, at))?;
        }
        let drawn = self.runner.verify_rows(slot, vocab, &Pick::draws(picks))?;
        let span = Pick::span(picks, drawn.is_some());
        let logits = self.read_span(slot, span.start * vocab..span.end * vocab)?;
        Ok(VerifyOut::mixed(
            (ids, logits),
            (vocab, span.start),
            picks,
            drawn,
        ))
    }

    /// Runs `rows` locally: the `first` outputs, and taps if asked.
    pub(crate) fn tapped(
        &mut self,
        rows: &[Row],
        picks: &[u32],
        (head, peek): (crate::Head, bool),
        first: &[Role],
        (taps, screen): (bool, bool),
        on_taps: Option<TapCb<'_>>,
    ) -> Result<(Vec<Slot>, Option<TapsBuf>), Error> {
        let width = taps
            .then(|| self.taps.ok_or(Error::Taps))
            .transpose()?
            .unwrap_or(0);
        let roles = [first, &[Role::Taps][..taps as usize]].concat();
        let wants = tessera_lower::Wants::roles(&self.graph, self.full, &roles).screen_if(screen);
        // Outputs come in the entry's order.
        let order = &self.graph.entries[self.full].outputs;
        let wanted = order.iter().filter(|o| roles.contains(&o.role));
        let at = |role| wanted.clone().position(|o| o.role == role).unwrap_or(0);
        let places: Vec<usize> = roles.iter().map(|&r| at(r)).collect();
        let tap_cb = on_taps.filter(|_| taps).map(|cb| (places[first.len()], cb));
        self.bounded_local_begin(rows, peek)?;
        let outputs = match self.run_sliced(rows, picks, head, wants, (peek, false), 1, tap_cb)? {
            tessera_run::SliceOut::Done(out) => out,
            tessera_run::SliceOut::Pending(_) => unreachable!("single slice never suspends"),
        };
        self.bounded_local_end(rows, peek);
        let buf = taps
            .then(|| self.taps_buf(outputs[places[first.len()]], rows.len(), width))
            .transpose()?;
        let out = places[..first.len()].iter().map(|&i| outputs[i]).collect();
        Ok((out, buf))
    }

    /// Whether single-rank device sampling can use a screened head.
    pub(crate) fn screened(&mut self, rows: usize) -> bool {
        let Some(vocab) = self.vocab else {
            return false;
        };
        self.control.is_none()
            && tessera_lower::Wants::has_screen(&self.graph, self.full, &self.device.pins)
            && self.runner.can_screen_rows(rows, vocab)
    }

    /// Builds input feeds and variant metadata before collective planning.
    pub(crate) fn build_sliced_feeds(
        &self,
        rows: &[Row],
        picks: &[u32],
        head: Head,
        wants: Wants,
        (peek, discard_outputs): (bool, bool),
    ) -> Result<(SlicedFeeds, usize), Error> {
        let (mut sizes, [filled, wanted]) =
            launch_of(rows, picks, self.slots, self.context, self.row_bucket_ctx());
        crate::bounded::add_frame_dim(&self.graph, &mut sizes);
        let entry = self.entry(&head)?;
        let ins = &self.graph.entries[entry].inputs;
        let verified = peek.then(|| target::Verified {
            rows: rows.len(),
            filled,
            solo: rows.iter().all(|r| r.slot == 0),
            stale: false,
            slots_port: ins.iter().position(|p| p.role == Role::Slots),
            slots: rows.iter().map(|r| r.slot).collect(),
        });
        if peek {
            sizes.push((PEEK, 1));
        }
        let allow = entry == self.full && !peek;
        let variants = (&self.graph, &self.owned, &self.split, &self.split_owned);
        let graph = ranks::pick_graph(variants, &self.device, allow, filled, &mut sizes);
        let (graph_kind, rep_router) = ranks::variant_tag(variants, graph);
        let chunks = match (!self.can_zigzag() || peek, graph_kind) {
            (true, _) => 0,
            (false, 3) => 2,
            (false, 1) => 1,
            _ => 0,
        };
        let page = self.lanes.as_ref().map_or(8, |l| l.page);
        let order = if chunks > 0
            && filled == rows.len()
            && ranks::pool_aligned(rows, self.zigzag_ratio)
            && (discard_outputs || ranks::order_free(graph, entry, wants))
        {
            ranks::zigzag_order(
                filled,
                chunks,
                self.device.division().ranks(),
                page,
                self.zigzag_ratio,
            )
        } else {
            None
        };
        let row_at = |i: usize| rows[i.min(rows.len() - 1)];
        let column = |of: fn(&Row) -> u32| {
            let data = match &order {
                Some((perm, _)) => perm.iter().map(|&i| of(&row_at(i))).collect(),
                None => (0..filled).map(|i| of(&row_at(i))).collect(),
            };
            Tensor::u32(vec![filled], data)
        };
        let (mut masks, mut listed, mut edits) = match head {
            Head::Full(masks) => (masks, None, None),
            Head::Sparse(ids, k) => (None, Some((ids, k)), None),
            Head::Edited(masks, packed, k) => (Some(masks), None, Some((packed, k))),
        };
        let (mut feeds, mut ple_feeds, mut bias_feeds, mut vis_zero_feeds) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let has_vis = visual::has_visual_rows(&self.slot_visual, rows);
        let perm = order.as_ref().map(|(p, _)| p.as_slice());
        for port in &self.graph.entries[entry].inputs {
            let feed = match port.role {
                Role::Steer => self.control_feed(rows, filled, perm)?,
                Role::Tokens => column(|r| r.token),
                Role::Positions => column(|r| r.position),
                Role::Slots => column(|r| r.slot),
                Role::Picks => {
                    let map = |p: u32| match &order {
                        Some((_, inv)) => inv.get(p as usize).copied().unwrap_or(p),
                        None => p,
                    };
                    let tail = picks.last().copied().map(map).unwrap_or_else(|| map(0));
                    let picked = picks
                        .iter()
                        .copied()
                        .map(map)
                        .chain(std::iter::repeat(tail));
                    Tensor::u32(vec![wanted], picked.take(wanted).collect())
                }
                Role::Allowed => {
                    let words = self.words.ok_or(Error::Mask)?;
                    let mut bits = masks.take().unwrap_or_default();
                    bits.resize(wanted * words, u32::MAX);
                    let Some((packed, k)) = edits.take() else {
                        feeds.push(Tensor::u32(vec![wanted, words], bits));
                        continue;
                    };
                    let mut row = Vec::with_capacity(wanted * (words + 3 * k));
                    for p in 0..wanted {
                        row.extend_from_slice(&bits[p * words..(p + 1) * words]);
                        match packed.get(p * 3 * k..(p + 1) * 3 * k) {
                            Some(mine) => row.extend_from_slice(mine),
                            None => guide::pack(&[], k, &mut row),
                        }
                    }
                    sizes.retain(|(name, _)| *name != EditWords);
                    sizes.push((EditWords, 3 * k as u64));
                    Tensor::u32(vec![wanted, words + 3 * k], row)
                }
                Role::Candidates => {
                    let (mut ids, k) = listed.take().ok_or(Error::Scores)?;
                    let last = ids[ids.len() - k..].to_vec();
                    while ids.len() < wanted * k {
                        ids.extend_from_slice(&last);
                    }
                    sizes.push((Candidates, k as u64));
                    Tensor::u32(vec![wanted, k], ids)
                }
                role @ Role::Ple => {
                    if self.ple.is_none() {
                        return Err(Error::Port { entry, role });
                    }
                    ple_feeds.push(feeds.len());
                    Tensor::f32(vec![], Vec::new())
                }
                Role::Visual if !has_vis => {
                    vis_zero_feeds.push(feeds.len());
                    Tensor::f32(vec![], Vec::new())
                }
                Role::VisualMask if !has_vis => Tensor::f32(vec![filled, 1], vec![1.0f32; filled]),
                Role::Mrope | Role::Visual | Role::VisualMask => {
                    if port.role == Role::Mrope
                        && let Some(t) = self.bounded_mrope(rows.len(), filled, perm)?
                    {
                        t
                    } else {
                        visual::fill_port(&self.graph, port, &self.slot_visual, rows, filled, perm)
                    }
                }
                Role::FramePositions => {
                    self.bounded_feed(Role::FramePositions, rows.len(), filled, perm)?
                }
                Role::SlotBias => {
                    self.require_slot_bias()?;
                    bias_feeds.push(feeds.len());
                    Tensor::f32(vec![], Vec::new())
                }
                role => return Err(Error::Port { entry, role }),
            };
            feeds.push(feed);
        }
        if masks.is_some() || edits.is_some() {
            return Err(Error::Mask);
        }
        Ok((
            SlicedFeeds {
                entry,
                graph: graph_kind,
                rep_router,
                sizes,
                verified,
                feeds,
                ple_feeds,
                bias_feeds,
                vis_zero_feeds,
                order,
            },
            filled,
        ))
    }
}

impl Engine {
    pub fn load_steering(&mut self, first: u32, tables: Vec<Tensor>) -> Result<(), Error> {
        if !tables.is_empty() {
            self.controls = vec![[0; 2]; self.slots];
            for (i, t) in tables.into_iter().enumerate() {
                self.load_weight(first + i as u32, &crate::Weight::Floats(t))?;
            }
        }
        Ok(())
    }
    pub(crate) fn control_feed(
        &self,
        rows: &[Row],
        filled: usize,
        order: Option<&[usize]>,
    ) -> Result<Tensor, Error> {
        let mut words = vec![0; filled * 2];
        for (i, pair) in words
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .take(rows.len())
            .enumerate()
        {
            let at = order.map_or(i, |o| o[i]);
            let slot = rows[at].slot as usize;
            pair.copy_from_slice(self.controls.get(slot).ok_or(Error::Rows)?);
        }
        Ok(Tensor::u32(vec![filled, 2], words))
    }
}

impl Engine {
    pub(crate) fn steer_slot(
        &mut self,
        slot: u32,
        sel: crate::SteerSelection,
    ) -> Result<(), Error> {
        if self.controls.is_empty() {
            return Ok(());
        }
        if self.is_lead() {
            let mut w = tessera_engine_comm::Writer::default();
            w.u32(crate::ranks::SET_STEER)
                .u32(slot)
                .u32(sel.slot)
                .u32(sel.scale_bits);
            self.round(&w.0)?;
        }
        crate::Hooks::set_steering(self, slot, sel);
        Ok(())
    }

    pub(crate) fn apply_steer(&mut self, rest: &[u8]) -> Result<(), Error> {
        let mut r = tessera_engine_comm::Reader(rest);
        let at = r.u32().ok_or(Error::Wire)? as usize;
        *self.controls.get_mut(at).ok_or(Error::Wire)? =
            [r.u32().ok_or(Error::Wire)?, r.u32().ok_or(Error::Wire)?];
        r.is_empty().then_some(()).ok_or(Error::Wire)
    }

    /// Loads `count` KV pages past `vram` into `pages`.
    pub(crate) fn load_kv_pages(
        &mut self,
        pages: &[u32],
        tokens: &[u32],
        vram: usize,
        count: usize,
    ) -> Result<usize, Error> {
        if self.kv_store.is_none() {
            return Ok(0);
        }
        self.ensure_kept_plan()?;
        let (store, run) = (self.kv_store.as_mut().expect("kv_store"), &mut self.runner);
        store.load_pages_for(pages, tokens, vram, count, Error::Store, |p, g, b| {
            run.upload_kept_pages(p, g, b)?
                .then_some(())
                .ok_or(Error::RowPlace)
        })
    }
}
