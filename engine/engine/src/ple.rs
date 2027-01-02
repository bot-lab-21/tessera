//! Engine glue for host PLE embedding stores.

use crate::{PleConfig, PleStore, Row, ranks};
use tessera_engine_hooks::ple::{f32_ne_bytes, scatter_head_shards, scatter_packed_shards};
use tessera_graph::{DType, Graph, NodeId, Op, Role, Stage};
use tessera_mem::Tensor;

tessera_lower::knob_table! {
    kernel "ple" as PleKnobs;
    // Packed Role::Ple upload: 0=off, 1=cuda, 2=all.
    packed = 1, knob 0..=2;
    // Per-table host PLE cache rows override (0 keeps default).
    cache_rows = 0, knob 0..=usize::MAX as u64;
    // Total host PLE cache MiB override (0 keeps default).
    cache_mib = 0, knob 0..=usize::MAX as u64;
}

/// Whether every consumer of `entry`'s `port` slices it with `Stage::OwnRows`.
fn ple_is_owned(graph: &Graph, entry: usize, port: usize) -> bool {
    let want = Op::Input {
        entry: entry as u32,
        port: port as u32,
    };
    let Some(pos) = graph.nodes.iter().position(|n| n.op == want) else {
        return false;
    };
    let id = NodeId(pos as u32);
    let mut seen = false;
    for n in &graph.nodes[pos + 1..] {
        if !n.args.contains(&id) {
            continue;
        }
        seen = true;
        if !matches!(&n.op, Op::Row(r) if r.0.as_slice() == [Stage::OwnRows]) {
            return false;
        }
    }
    seen
}

/// Returns this rank's row range when `ple_feeds` are all owned.
pub(crate) fn owned_slice(
    dev: &tessera_lower::Device,
    graph: &Graph,
    entry: usize,
    ple_feeds: &[usize],
    filled: usize,
) -> Option<(usize, usize)> {
    (dev.ranks() > 1
        && !ple_feeds.is_empty()
        && ple_feeds.iter().all(|&p| ple_is_owned(graph, entry, p)))
    .then(|| {
        let (first, count) = dev.division().rows(filled, dev.rank as usize);
        (first, first + count)
    })
    .filter(|&(lo, hi)| lo > 0 || hi < filled)
}

/// This rank's rows of an even `nf` split, if partial.
fn even_own_range(dev: &tessera_lower::Device, nf: usize) -> Option<(usize, usize)> {
    let p = dev.division();
    let each = p.rows(nf, 0).1;
    if each == 0 || !(1..p.ranks()).all(|r| p.rows(nf, r).1 == each) {
        return None;
    }
    let (first, count) = p.rows(nf, dev.rank as usize);
    (first > 0 || first + count < nf).then_some((first, first + count))
}

impl crate::Engine {
    /// Reserves host PLE cache bytes against unified-memory budgets.
    pub fn reserve_ple(&mut self, bytes: u64) -> Result<(), crate::Error> {
        self.runner.set_host_pool(bytes)?;
        if tessera_run::sizer::counting() {
            self.ple_guard = None;
            self.ple_guard = tessera_run::sizer::track_ple(bytes);
        }
        Ok(())
    }

    /// Attaches a host PLE store, enforcing unified-memory budgets.
    pub fn try_set_ple(&mut self, store: PleStore) -> Result<(), crate::Error> {
        self.attach_ple(store, true)
    }

    /// Attaches a host PLE store for `Role::Ple` graphs.
    pub fn set_ple(&mut self, store: PleStore) {
        let _ = self.attach_ple(store, false);
    }

    /// Applies `ple:cache_rows` or `ple:cache_mib` knobs to `cfg`.
    pub fn size_ple(&self, cfg: &mut PleConfig) {
        let k = PleKnobs::at(
            &self.device.knobs,
            tessera_lower::module::Target {
                rows: 0,
                chip: &self.device.platform.arch,
            },
        );
        if k.cache_rows() > 0 {
            cfg.set_cache_rows(k.cache_rows());
        } else if k.cache_mib() > 0 {
            cfg.set_cache_mib(k.cache_mib());
        }
    }

    fn ple_ports_align(&self, form: &'static dyn tessera_lower::form::Load) -> bool {
        let mut ports = self
            .graph
            .entries
            .iter()
            .flat_map(|e| e.inputs.iter().filter(|p| p.role == Role::Ple))
            .peekable();
        ports.peek().is_some()
            && ports.all(|p| {
                p.ty.dtype.is_float()
                    && p.ty
                        .shape
                        .0
                        .last()
                        .and_then(|d| d.value(&self.graph.dims, &|_| None))
                        .is_some_and(|w| (w as usize).is_multiple_of(form.align()))
            })
    }

    fn attach_ple(&mut self, mut store: PleStore, enforce: bool) -> Result<(), crate::Error> {
        let (rank, world) = (self.device.rank as usize, self.device.ranks());
        if world > 1 && !self.runner.device().contains("sizing") {
            store.set_rank_shard(rank, world);
        }
        let host = store.host_bytes();
        let res = self.runner.set_host_pool(host);
        if enforce {
            res?;
        }
        let t = tessera_lower::module::Target {
            rows: 0,
            chip: &self.device.platform.arch,
        };
        let mode = PleKnobs::at(&self.device.knobs, t).packed();
        let want = mode == 2 || (mode == 1 && self.runner.platform().backend == "cuda");
        let form = want
            .then(|| store.packed_form())
            .flatten()
            .and_then(tessera_lower::form::named)
            .filter(|&f| self.ple_ports_align(f));
        if form.map(|f| f.name()) != self.device.pins.ple.map(|f| f.name()) {
            let mut pins = self.device.pins.clone();
            pins.ple = form;
            self.device = self.device.clone().pinned(pins);
            self.plans.clear();
        }
        store.set_packed_prefetch(form.is_some());
        self.stateful |= store.is_stateful();
        self.ple_guard = tessera_run::sizer::counting()
            .then(|| tessera_run::sizer::track_ple(host))
            .flatten();
        self.ple = Some(store);
        Ok(())
    }

    /// Whether a host PLE store is attached.
    pub fn has_ple(&self) -> bool {
        self.ple.is_some()
    }

    pub(crate) fn hint_next_ple_at(&mut self, rows: Vec<Row>, queue: bool) {
        if self.ple.is_none() {
            return;
        }
        if queue
            && self.is_lead()
            && let Some(ops) = &mut self.pending_state_ops
        {
            ops.retain(|op| !matches!(op, tessera_engine_hooks::StateOp::HintPle(..)));
            if let Some(first) = rows.first()
                && (first.slot as usize) < self.slots
            {
                let (slot, pos0) = (first.slot, first.position);
                let ok = u32::try_from(rows.len()).is_ok_and(|n| {
                    pos0.checked_add(n)
                        .is_some_and(|e| e as usize <= self.context)
                }) && rows
                    .iter()
                    .enumerate()
                    .all(|(i, r)| r.slot == slot && r.position == pos0 + i as u32);
                if ok {
                    let tokens = rows.iter().map(|r| r.token).collect();
                    ops.push(tessera_engine_hooks::StateOp::HintPle(slot, pos0, tokens));
                }
            }
        }
        if let Some(ple) = &mut self.ple {
            ple.set_hint(rows);
        }
    }

    /// Hints the next prefill chunk for background PLE prefetch.
    pub fn hint_next_ple(&mut self, rows: Vec<Row>) {
        self.hint_next_ple_at(rows, true);
    }

    pub(crate) fn hint_ple_linear(&mut self, rows: Vec<Row>) {
        if let Some(ple) = &mut self.ple {
            ple.set_hint_linear(rows);
        }
    }

    pub(crate) fn hint_ple_discard(&mut self, rows: Vec<Row>) {
        if let Some(ple) = &mut self.ple {
            ple.set_hint_discard(rows);
        }
    }

    fn owned_ple_range(
        &self,
        entry: usize,
        ple_feeds: &[usize],
        nf: usize,
    ) -> Option<(usize, usize)> {
        let ov = self.owned.as_ref()?;
        if self.device.ranks() <= 1
            || ov.min == 0
            || nf < ov.min
            || ple_feeds.is_empty()
            || !ple_feeds.iter().all(|&p| ple_is_owned(&ov.graph, entry, p))
        {
            return None;
        }
        even_own_range(&self.device, nf)
    }

    /// Warms or prefetches the attached PLE store in background.
    pub fn warm_ple(&mut self, rows: Vec<crate::Row>) {
        if self.ple.is_none() || rows.is_empty() {
            return;
        }
        let filled = self.row_bucket_ctx().prompt(rows.len());
        let ple_ports: Vec<usize> = self.graph.entries[self.full]
            .inputs
            .iter()
            .enumerate()
            .filter_map(|(i, p)| (p.role == Role::Ple).then_some(i))
            .collect();
        let own = self.owned_ple_range(self.full, &ple_ports, filled);
        let world = self.device.ranks();
        let rank = self.device.rank as usize;
        let use_shard = own.is_none()
            && self.control.is_some()
            && filled <= tessera_engine_hooks::ple::HEAD_SHARD_MAX_ROWS
            && self.ple.as_ref().is_some_and(|p| p.can_head_shard(world));
        if let Some(ple) = &mut self.ple {
            if use_shard {
                ple.prefetch_head_shard(rows, rank, world);
            } else {
                ple.warm_rows_owned(&rows, own);
            }
        }
    }

    /// Starts background prefetch for any queued prefill hint.
    pub(crate) fn start_ple_hint(
        &mut self,
        entry: usize,
        ple_feeds: &[usize],
        wants: tessera_lower::Wants,
        (peek, discard_outputs): (bool, bool),
    ) {
        if self.ple.is_none() {
            return;
        }
        let buckets = self.row_bucket_ctx();
        let hint_owned = self.device.ranks() > 1
            && self.owned.as_ref().is_some_and(|ov| {
                !ple_feeds.is_empty()
                    && ple_feeds.iter().all(|&p| ple_is_owned(&ov.graph, entry, p))
            });
        let own_min = self.owned.as_ref().map_or(usize::MAX, |ov| ov.min);
        let allow_split = entry == self.full && !peek;
        let can_zz = self.can_zigzag() && !peek;
        let zz_ratio = self.zigzag_ratio;
        let page = self.lanes.as_ref().map_or(8, |l| l.page);
        let (base, owned, split, split_owned) =
            (&self.graph, &self.owned, &self.split, &self.split_owned);
        let dev = &self.device;
        if let Some(ple) = &mut self.ple {
            ple.start_hint_plan(
                |n| buckets.prompt(n),
                |rows, nf, allow_zz, force_zz| {
                    let own = (hint_owned && own_min != 0 && nf >= own_min)
                        .then(|| even_own_range(dev, nf))
                        .flatten();
                    let inv = if allow_zz
                        && can_zz
                        && nf == rows.len()
                        && ranks::pool_aligned(rows, zz_ratio)
                    {
                        let mut dummy = Vec::new();
                        let variants = (base, owned, split, split_owned);
                        let g = ranks::pick_graph(variants, dev, allow_split, nf, &mut dummy);
                        let chunks = match ranks::variant_tag(variants, g).0 {
                            3 => 2,
                            1 => 1,
                            _ => 0,
                        };
                        if chunks > 0
                            && (force_zz || discard_outputs || ranks::order_free(g, entry, wants))
                        {
                            ranks::zigzag_order(nf, chunks, dev.division().ranks(), page, zz_ratio)
                                .map(|(_, inv)| inv)
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    (own, inv)
                },
            );
        }
    }

    /// Zeroes skipped `Role::Visual` slots directly on device.
    fn zero_vis_slots(&mut self, vis_zero: &[usize]) -> Result<(), crate::Error> {
        for &idx in vis_zero {
            let slot = self.runner.plan().inputs[idx];
            if !self.runner.zero_slot(slot)? {
                let z = Tensor::zeros(vec![slot.len], slot.form.dtype());
                self.runner.write(slot, z.view())?;
            }
        }
        Ok(())
    }

    /// Feeds non-skipped entry inputs and syncs `Role::SlotBias`.
    fn feed_inputs(
        &mut self,
        feeds: &[Tensor],
        (ple_skip, bias_feeds, vis_zero): (&[usize], &[usize], &[usize]),
        prev_plan_id: u64,
    ) -> Result<(), crate::Error> {
        let views: Vec<_> = feeds.iter().map(Tensor::view).collect();
        if bias_feeds.is_empty() && vis_zero.is_empty() {
            self.invalidate_bias_upload();
            if ple_skip.is_empty() {
                self.runner.feed(&views)?;
            } else {
                let mut skip = vec![false; feeds.len()];
                for &idx in ple_skip {
                    skip[idx] = true;
                }
                self.runner.feed_skip(&views, &skip)?;
            }
            return Ok(());
        }
        if bias_feeds.is_empty() {
            self.invalidate_bias_upload();
        }
        let res = (|| -> Result<(), crate::Error> {
            if !bias_feeds.is_empty() && feeds.len() == self.runner.plan().inputs.len() {
                self.check_bias_slots(bias_feeds)?;
            }
            let mut skip = vec![false; feeds.len()];
            ple_skip
                .iter()
                .chain(bias_feeds)
                .chain(vis_zero)
                .for_each(|&i| skip[i] = true);
            self.runner.feed_skip(&views, &skip)?;
            self.zero_vis_slots(vis_zero)?;
            if !bias_feeds.is_empty() {
                self.sync_slot_bias(prev_plan_id, bias_feeds)?;
            }
            Ok(())
        })();
        if res.is_err() {
            self.invalidate_bias_upload();
        }
        res
    }

    /// Uploads raw bytes to each `ple_feeds` slot at `lo`.
    fn upload_ple_slots(
        &mut self,
        ple_feeds: &[usize],
        filled: usize,
        (lo, out_rows): (usize, usize),
        raw: &[u8],
    ) -> Result<(), crate::Error> {
        let slots: Vec<_> = ple_feeds
            .iter()
            .map(|&i| self.runner.plan().inputs[i])
            .collect();
        for (&idx, slot) in ple_feeds.iter().zip(slots) {
            let row_bytes = (filled > 0 && slot.len.is_multiple_of(filled))
                .then(|| slot.form.bytes(slot.len / filled));
            let Some(rb) = row_bytes.filter(|&rb| raw.len() == out_rows * rb) else {
                self.invalidate_bias_upload();
                return Err(tessera_run::Error::InputShape(idx).into());
            };
            if let Err(e) = self.runner.write_at(slot, lo * rb, raw) {
                self.invalidate_bias_upload();
                return Err(e.into());
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn feed_packed_ple(
        &mut self,
        (ple_feeds, bias_feeds, vis_zero): (&[usize], &[usize], &[usize]),
        prev_plan_id: u64,
        rows: &[crate::Row],
        filled: usize,
        own: Option<(usize, usize)>,
        inv: Option<&[u32]>,
        feeds: &mut [Tensor],
    ) -> Result<std::time::Duration, crate::Error> {
        let ins = &self.runner.plan().inputs;
        let slice_own = own.filter(|&(lo, hi)| lo < hi && hi <= filled).filter(|_| {
            ple_feeds.iter().all(|&i| {
                ins.get(i).is_some_and(|s| {
                    filled > 0
                        && s.len.is_multiple_of(filled)
                        && (s.len / filled).is_multiple_of(s.form.block())
                })
            })
        });
        let (rank, world) = (self.device.rank as usize, self.device.ranks());
        let use_shard = slice_own.is_none()
            && inv.is_none()
            && self.control.is_some()
            && filled <= tessera_engine_hooks::ple::HEAD_SHARD_MAX_ROWS
            && self.ple.as_ref().is_some_and(|p| p.can_head_shard(world));
        let t0 = std::time::Instant::now();
        let raw = if use_shard {
            let used = rows.len();
            let mine = self
                .ple
                .as_mut()
                .expect("ple")
                .fill_packed_shard(rows, used, rank, world);
            let parts = match mine {
                Ok(m) => {
                    let ex = self.exchange(&m);
                    if let Some(ple) = &self.ple {
                        ple.recycle_packed(m);
                    }
                    ex?
                }
                Err(e) => {
                    let _ = self.exchange(&[]);
                    return Err(e.into());
                }
            };
            let (meta, rb) = self.ple.as_ref().expect("ple").packed_layout();
            scatter_packed_shards(meta, &parts, (used, filled), rb, world)?
        } else if slice_own.is_some()
            && self.control.is_some()
            && self
                .ple
                .as_ref()
                .is_some_and(|p| p.has_sharded_scales(world))
            && let Some(mut ple) = self.ple.take()
        {
            let res = ple.fill_packed_synced(rows, filled, slice_own, inv, (rank, world), |b| {
                self.exchange(b)
            });
            self.ple = Some(ple);
            res?
        } else {
            self.ple
                .as_mut()
                .expect("ple")
                .fill_packed(rows, filled, slice_own, inv)?
        };
        let dt = t0.elapsed();
        self.runner.note("engine: ple", dt.as_secs_f64());
        let res = (|| -> Result<(), crate::Error> {
            self.feed_inputs(feeds, (ple_feeds, bias_feeds, vis_zero), prev_plan_id)?;
            let span = slice_own.map_or((0, filled), |(lo, hi)| (lo, hi - lo));
            self.upload_ple_slots(ple_feeds, filled, span, &raw)
        })();
        if let Some(ple) = &self.ple {
            ple.recycle_packed(raw);
        }
        res?;
        Ok(dt)
    }

    /// Completes `Role::Ple` feeds and uploads every entry input.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(crate) fn feed_with_ple(
        &mut self,
        (pf, bf, vz, prev): (&[usize], &[usize], &[usize], u64),
        (rows, filled, own, inv): (&[crate::Row], usize, Option<(usize, usize)>, Option<&[u32]>),
        feeds: &mut [Tensor],
    ) -> Result<std::time::Duration, crate::Error> {
        if pf.is_empty() {
            self.feed_inputs(feeds, (&[], bf, vz), prev)?;
            return Ok(std::time::Duration::ZERO);
        }
        if let Some(want) = self.ple.as_ref().and_then(PleStore::packed_form)
            && pf.iter().all(|&i| {
                self.runner
                    .plan()
                    .inputs
                    .get(i)
                    .is_some_and(|s| s.form.name() == want)
            })
        {
            return self.feed_packed_ple((pf, bf, vz), prev, rows, filled, own, inv, feeds);
        }
        let slice_own = own.filter(|&(lo, hi)| lo < hi && hi <= filled).filter(|_| {
            let ins = &self.runner.plan().inputs;
            pf.iter().all(|&i| {
                ins.get(i).is_some_and(|s| {
                    s.form.block() == 1
                        && s.form.dtype() == DType::F32
                        && s.form.bytes(1) == 4
                        && filled > 0
                        && s.len.is_multiple_of(filled)
                })
            })
        });
        let world = self.device.ranks();
        let rank = self.device.rank as usize;
        let use_shard = slice_own.is_none()
            && inv.is_none()
            && self.control.is_some()
            && filled <= tessera_engine_hooks::ple::HEAD_SHARD_MAX_ROWS
            && self.ple.as_ref().is_some_and(|p| p.can_head_shard(world));
        let t0 = std::time::Instant::now();
        let out = if use_shard {
            let used = rows.len();
            let ple = self.ple.as_mut().expect("ple store checked");
            match ple.fill_head_shard(rows, used, rank, world) {
                Ok(mine) => {
                    let ex = self.exchange(f32_ne_bytes(&mine));
                    if let Some(ple) = &self.ple {
                        ple.recycle_f32(mine);
                    }
                    let parts = ex?;
                    let (meta, embed_dim) =
                        self.ple.as_ref().expect("ple store checked").shard_layout();
                    scatter_head_shards(meta, &parts, (used, filled), embed_dim, world)?
                }
                Err(e) => {
                    let _ = self.exchange(&[]);
                    return Err(e.into());
                }
            }
        } else if slice_own.is_some()
            && self.control.is_some()
            && self
                .ple
                .as_ref()
                .is_some_and(|p| p.has_sharded_scales(world))
            && let Some(mut ple) = self.ple.take()
        {
            let res = ple.fill_owned_synced(rows, filled, slice_own, inv, (rank, world), |b| {
                self.exchange(b)
            });
            self.ple = Some(ple);
            res?
        } else {
            let ple = self.ple.as_mut().expect("ple store checked");
            ple.fill_owned_inv(rows, filled, slice_own, inv)?
        };
        let dt = t0.elapsed();
        self.runner.note("engine: ple", dt.as_secs_f64());
        if let Some((lo, hi)) = slice_own {
            let res = (|| -> Result<(), crate::Error> {
                self.feed_inputs(feeds, (pf, bf, vz), prev)?;
                let raw = out.view().packed().map_err(tessera_run::Error::from)?;
                self.upload_ple_slots(pf, filled, (lo, hi - lo), &raw)
            })();
            if let Some(ple) = &self.ple
                && let Ok(vals) = out.into_f32()
            {
                ple.recycle_f32(vals);
            }
            res?;
            return Ok(dt);
        }
        for &idx in &pf[1..] {
            feeds[idx] = out.clone();
        }
        feeds[pf[0]] = out;
        self.feed_inputs(feeds, (&[], bf, vz), prev)?;
        Ok(dt)
    }
}
