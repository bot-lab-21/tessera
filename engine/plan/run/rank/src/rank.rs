//! One process's rank of a plan, over a transport.
mod run_impl;
use std::cell::{Cell, Ref, RefCell, RefMut};
use std::ops::Range;
use std::rc::Rc;
use std::time::Instant;
use tessera_engine_comm::{Transport, gathered, gathered_rows, summed, summed_slice};
use tessera_engine_settings::Settings;
use tessera_lower::{Launching, Plan, Step};
use tessera_mem::DType;
use tessera_run::rank::{AddNorm, GatherOp, MhcSum, RankRun, SliceOp, Sum, grid_cross, wire};
use tessera_run::{DirectStage, Error, Run, SplitSum};
/// Fails if `grid` cannot carry a wire of `plan`.
fn carried(plan: &Plan, grid: Option<&dyn Sum>) -> Result<(), Error> {
    let Some(grid) = grid else {
        return Ok(());
    };
    for step in &plan.steps {
        if let Some(wire) = step.kernel.wire()
            && !grid.carries(wire)
        {
            return Err(Error::Wire(wire));
        }
    }
    Ok(())
}
enum Inner {
    Plain(Box<dyn Run>),
    Device(Box<dyn RankRun>),
}
pub(super) fn grid_mut(
    grid: &mut Option<RefCell<Box<dyn Sum>>>,
) -> Option<&mut (dyn Sum + 'static)> {
    grid.as_mut().map(|g| g.get_mut().as_mut())
}

impl Inner {
    fn run(&self) -> &dyn Run {
        match self {
            Self::Plain(r) => r.as_ref(),
            Self::Device(r) => r.as_ref(),
        }
    }
    fn run_mut(&mut self) -> &mut dyn Run {
        match self {
            Self::Plain(r) => r.as_mut(),
            Self::Device(r) => r.as_mut(),
        }
    }
}
fn check_rank<T: Transport>(plan: &Plan, transport: &T) -> Result<(), Error> {
    let fits = plan.ranks.max(1) == transport.ranks() && plan.rank == transport.rank();
    if !fits {
        return Err(Error::RankMismatch {
            plan: plan.rank,
            plans: plan.ranks,
            rank: transport.rank(),
            ranks: transport.ranks(),
        });
    }
    Ok(())
}
/// One rank: its runner and its way to the others.
pub struct Rank<T: Transport> {
    runner: Inner,
    transport: T,
    /// A persistent grid that runs the sums, if given.
    grid: Option<RefCell<Box<dyn Sum>>>,
    /// Host-fallback gather steps cached for one `plan.id`.
    host_gathers: (u64, Vec<usize>),
    /// Whether an async `queue` launched grid sums not yet checked.
    queued_sums: bool,
    /// Whether any device tap stage allocation succeeded across ranks.
    ever_staged: bool,
    /// Whether every replan must vote across ranks.
    vote_replan: bool,
    /// Whether crossing sums may request programmatic dependent launch.
    pdl: bool,
    /// Cached cluster check for whether any rank is integrated.
    any_integrated: Option<bool>,
    /// Whether `ranks:launch_times` is on.
    launch_times: bool,
    /// Whether `ranks:sum_times` is on.
    sum_times: bool,
    /// Sum seconds read since the last waited launch.
    sums: Option<[f64; 2]>,
    /// When the last timed launch ended.
    launch_ended: Option<Instant>,
}
impl<T: Transport> Drop for Rank<T> {
    fn drop(&mut self) {
        // Stop any live persistent grid before dropping device buffers.
        if let Some(grid) = self.grid.as_mut().map(RefCell::get_mut) {
            let quiesced = grid.pause().is_ok()
                && match &self.runner {
                    Inner::Device(dev) => dev.finish_device().is_ok(),
                    Inner::Plain(_) => true,
                };
            if !quiesced {
                if let Inner::Device(dev) = &mut self.runner {
                    dev.retain();
                }
                std::mem::forget(self.grid.take());
            }
        }
    }
}
impl<T: Transport> Rank<T> {
    /// A runner for the transport's rank of `plan`.
    pub fn open(plan: Plan, settings: &Settings, transport: T) -> Result<Self, Error> {
        check_rank(&plan, &transport)?;
        tessera_run::configure(settings);
        let mut plan = plan;
        let mut runner = None;
        for opener in tessera_run::open::sorted() {
            tessera_run::open::admit(opener, settings)?;
            let opened = match opener.ranked {
                Some(ranked) => ranked(plan, settings).map(|r| r.map(Inner::Device)),
                None => (opener.plain)(plan, settings).map(|r| r.map(Inner::Plain)),
            };
            match opened {
                Ok(run) => {
                    let mut run = run?;
                    if opener.reads {
                        run.run_mut().base_mut().reads = settings.reads;
                    }
                    runner = Some(run);
                    break;
                }
                Err(back) => plan = *back,
            }
        }
        let runner = runner.expect("the host opener takes every plan");
        Ok(Self::new(runner, transport))
    }
    /// A ranked runner that sums on the device of `runner`.
    pub fn with_runner(runner: Box<dyn RankRun>, transport: T) -> Result<Self, Error> {
        check_rank(runner.plan(), &transport)?;
        Ok(Self::new(Inner::Device(runner), transport))
    }
    fn new(runner: Inner, transport: T) -> Self {
        Self {
            runner,
            transport,
            grid: None,
            host_gathers: (0, Vec::new()),
            queued_sums: false,
            ever_staged: false,
            vote_replan: false,
            pdl: Launching::default().pdl,
            any_integrated: None,
            launch_times: false,
            sum_times: false,
            sums: None,
            launch_ended: None,
        }
    }
    fn grid_ref(&self) -> Option<RefMut<'_, dyn Sum + 'static>> {
        self.grid
            .as_ref()
            .map(|g| RefMut::map(g.borrow_mut(), |g| &mut **g))
    }
    fn grid_read(&self) -> Option<Ref<'_, dyn Sum + 'static>> {
        self.grid.as_ref().map(|g| Ref::map(g.borrow(), |g| &**g))
    }
    /// Runs the sums through `grid` from now on.
    pub fn with_grid(mut self, mut grid: Option<Box<dyn Sum>>) -> Result<Self, Error> {
        carried(self.runner.run().plan(), grid.as_deref())?;
        if let Some(g) = &mut grid {
            g.set_pdl(self.pdl);
        }
        self.grid = grid.map(RefCell::new);
        Ok(self)
    }
    /// Whether sums run on the device.
    pub fn on_device(&self) -> bool {
        self.grid.is_some()
    }
    /// One crossing step through the persistent grid.
    fn grid_step(&mut self, i: usize, step: &Step) -> Result<bool, Error> {
        let at = |slot| self.runner.run().address(slot).ok_or(Error::Unaddressed(i));
        let (from, to) = (at(step.reads[0])?, at(step.write)?);
        let grid = grid_mut(&mut self.grid).expect("a grid");
        grid_cross(step, from, to, grid)
    }
    /// Whether `span` reaches the end of the plan's forward steps.
    fn crosses_forward(&self, span: &Range<usize>) -> bool {
        let end = self.runner.run().plan().forward().end;
        !span.is_empty() && span.start < end && span.end >= end
    }
    /// Whether `span` launches on a device runner crossing forward end.
    fn device_crosses(&self, span: &Range<usize>) -> bool {
        matches!(self.runner, Inner::Device(_)) && self.crosses_forward(span)
    }
    /// Runs `steps` with crossing steps inside device graphs.
    fn submit_graphed(
        &mut self,
        steps: Range<usize>,
        wait: bool,
    ) -> Result<Option<(bool, bool)>, Error> {
        let Inner::Device(dev) = &mut self.runner else {
            return Ok(None);
        };
        dev.refresh_with(grid_mut(&mut self.grid))?;
        if !dev.can_graph(steps.clone()) {
            return Ok(None);
        }
        let plan_id = dev.plan().id;
        if self.host_gathers.0 != plan_id {
            self.host_gathers = (plan_id, Vec::new());
        }
        let mut from = steps.start;
        let mut used_grid = false;
        let (mut device_crossed, mut device_maintained) = (false, false);
        while from < steps.end {
            let next_host = self
                .host_gathers
                .1
                .iter()
                .copied()
                .find(|&at| at >= from && at < steps.end);
            let end = next_host.unwrap_or(steps.end);
            if from < end {
                let span = from..end;
                let has_cross = span
                    .clone()
                    .any(|i| self.runner.run().plan().steps[i].kernel.crosses());
                let crossed_now = self.crosses_forward(&span);
                let Inner::Device(dev) = &mut self.runner else {
                    unreachable!()
                };
                let grid = grid_mut(&mut self.grid).expect("a grid");
                let sync = wait || next_host.is_some();
                let maintain = wait && sync;
                let split = match dev.run_span_with(span, (sync, maintain), has_cross, Some(grid)) {
                    Ok(s) => s,
                    Err(e) => {
                        if used_grid || has_cross || std::mem::take(&mut self.queued_sums) {
                            let _ = grid.check();
                        }
                        return Err(e);
                    }
                };
                if let Some(at) = split {
                    self.host_gathers.1.push(at);
                    self.host_gathers.1.sort_unstable();
                    self.host_gathers.1.dedup();
                    continue;
                }
                device_crossed |= crossed_now;
                device_maintained |= crossed_now && maintain;
                used_grid |= has_cross;
            }
            if let Some(at) = next_host {
                let step = self.runner.run().plan().steps[at].clone();
                if let Err(e) = self.host_cross(&step) {
                    if used_grid || std::mem::take(&mut self.queued_sums) {
                        let _ = grid_mut(&mut self.grid).expect("a grid").check();
                    }
                    return Err(e);
                }
                from = at + 1;
            } else {
                from = end;
            }
        }
        if !wait {
            self.queued_sums |= used_grid;
        } else if used_grid || std::mem::take(&mut self.queued_sums) {
            grid_mut(&mut self.grid).expect("a grid").check()?;
        }
        Ok(Some((device_crossed, device_maintained)))
    }
    /// Runs a plain span, pausing the grid on cold capture.
    fn run_span(&mut self, span: Range<usize>, wait: bool, maintain: bool) -> Result<(), Error> {
        if let Inner::Device(dev) = &mut self.runner {
            return dev
                .run_span_with(span, (wait, maintain), false, grid_mut(&mut self.grid))
                .map(|_| ());
        }
        match wait {
            true => self.runner.run_mut().submit(span),
            false => self.runner.run_mut().queue(span),
        }
    }
    /// Notes the seconds since `from` as `name`. Returns now.
    pub(super) fn lap(&mut self, name: &str, from: Instant) -> Instant {
        let now = Instant::now();
        self.note(name, (now - from).as_secs_f64());
        now
    }
    /// Sum seconds since the last read, kept for `submit`.
    pub(super) fn spent(&mut self) -> Result<Option<[f64; 2]>, Error> {
        let Some(grid) = grid_mut(&mut self.grid) else {
            return Ok(None);
        };
        let spent = grid.spent()?;
        if let (true, Some([wait, moved])) = (self.sum_times, spent) {
            let [w, m] = self.sums.unwrap_or_default();
            self.sums = Some([w + wait, m + moved]);
        }
        Ok(spent)
    }
    /// Runs `steps`, omitting the trailing sync when `wait` is false.
    fn run_steps(&mut self, steps: Range<usize>, wait: bool) -> Result<(), Error> {
        let timed = self.base().profile.is_some();
        if let Some(grid) = grid_mut(&mut self.grid) {
            grid.timing(timed || self.sum_times);
        }
        if grid_mut(&mut self.grid)
            .as_deref()
            .is_some_and(|g| g.capturable())
            && let Some((device_crossed, device_maintained)) =
                self.submit_graphed(steps.clone(), wait)?
        {
            if self.crosses_forward(&steps)
                && !device_maintained
                && (wait || !device_crossed)
                && let Inner::Device(dev) = &mut self.runner
            {
                dev.settle_forward(wait, !device_crossed, grid_mut(&mut self.grid))?;
            }
            if timed
                && wait
                && let Some([waited, moved]) = self.spent()?
            {
                self.note("all_reduce: wait", waited);
                self.note("all_reduce: transfer", moved);
            }
            return Ok(());
        }
        let mut from = steps.start;
        let mut sum_secs = 0.0f64;
        let (mut device_crossed, mut device_maintained) = (false, false);
        for i in steps.clone() {
            let step = &self.runner.run().plan().steps[i];
            if !step.kernel.crosses() {
                continue;
            }
            let step = step.clone();
            let host_only = self.grid.is_none() || !matches!(self.runner, Inner::Device(_));
            let span = from..i;
            let sync = !(self.grid.is_some() && !timed);
            let span_maintain = wait && sync;
            let crossed_now = self.device_crosses(&span);
            self.run_span(span, sync, span_maintain)?;
            device_crossed |= crossed_now;
            device_maintained |= crossed_now && span_maintain;
            from = i + 1;
            let ran = if !host_only {
                let start = timed.then(Instant::now);
                let ok = self.grid_step(i, &step)?;
                if ok
                    && let Some(t0) = start
                    && grid_mut(&mut self.grid)
                        .as_deref()
                        .is_some_and(|g| g.capturable())
                    && let Inner::Device(dev) = &self.runner
                {
                    dev.finish_device()?;
                    sum_secs += t0.elapsed().as_secs_f64();
                }
                ok
            } else {
                false
            };
            if !ran {
                self.host_cross(&step)?;
            }
        }
        let crossed = from > steps.start;
        let tail = from..steps.end;
        let tail_crossed = self.device_crosses(&tail);
        if !wait && !timed && (self.grid.is_some() || !crossed) {
            self.queued_sums |= crossed;
            self.run_span(tail, false, false)?;
            device_crossed |= tail_crossed;
            if self.crosses_forward(&steps)
                && !device_maintained
                && !device_crossed
                && let Inner::Device(dev) = &mut self.runner
            {
                dev.settle_forward(false, true, grid_mut(&mut self.grid))?;
            }
            return Ok(());
        }
        self.run_span(tail, true, wait)?;
        device_crossed |= tail_crossed;
        device_maintained |= tail_crossed && wait;
        if self.crosses_forward(&steps)
            && !device_maintained
            && (wait || !device_crossed)
            && let Inner::Device(dev) = &mut self.runner
        {
            dev.settle_forward(wait, !device_crossed, grid_mut(&mut self.grid))?;
        }
        let need_check = crossed || std::mem::take(&mut self.queued_sums);
        let Some(grid) = grid_mut(&mut self.grid).filter(|_| need_check) else {
            return Ok(());
        };
        grid.check()?;
        if let Some([wait, moved]) = self.spent()? {
            self.note("all_reduce: wait", wait);
            self.note("all_reduce: transfer", moved);
            self.note("all_reduce", wait + moved);
        } else if timed && sum_secs > 0.0 {
            self.note("all_reduce", sum_secs);
        }
        Ok(())
    }
    pub(super) fn agree_replan(&mut self, res: Result<(), Error>) -> Result<(), Error> {
        if !(self.ever_staged || self.vote_replan) {
            return res;
        }
        self.agree_outcome(res)
    }
    pub(super) fn agree_outcome(&mut self, res: Result<(), Error>) -> Result<(), Error> {
        if self.transport.ranks() <= 1 {
            return res;
        }
        let tag = match &res {
            Ok(()) => 0u8,
            Err(e) if e.is_oom() => 1,
            Err(_) => 2,
        };
        let mut msg = run_impl::vote_frame(tag);
        let mut votes = self.transport.exchange(&msg)?;
        let mut drained = false;
        for _ in 0..4 {
            if votes.iter().all(|v| run_impl::is_vote(v)) {
                break;
            }
            drained = true;
            msg = run_impl::vote_frame(2);
            votes = self.transport.exchange(&msg)?;
        }
        if !votes.iter().all(|v| run_impl::is_vote(v)) {
            return Err(Error::RankOrder);
        }
        let last = msg.len() - 1;
        if !drained && votes.iter().all(|v| v[last] == 0) {
            return res;
        }
        if drained || votes.iter().any(|v| v[last] == 2) {
            return match res {
                Err(e) if !e.is_oom() => Err(e),
                _ => Err(Error::RankOrder),
            };
        }
        match res {
            Err(e @ Error::OverBudget { .. }) => Err(e),
            _ => Err(Error::OverBudget {
                planned: 0,
                budget: 0,
            }),
        }
    }
    pub(super) fn agree_range(&mut self, v: u64) -> Result<(u64, u64), Error> {
        if self.transport.ranks() <= 1 {
            return Ok((v, v));
        }
        let votes = self.transport.exchange(&v.to_le_bytes())?;
        let (mut lo, mut hi) = (u64::MAX, 0u64);
        for raw in votes {
            let arr: [u8; 8] = raw.try_into().map_err(|_| Error::RankOrder)?;
            let x = u64::from_le_bytes(arr);
            (lo, hi) = (lo.min(x), hi.max(x));
        }
        Ok((lo, hi))
    }
    pub(super) fn agree_bytes(&mut self, bytes: &[u8]) -> Result<bool, Error> {
        if self.transport.ranks() <= 1 {
            return Ok(true);
        }
        let mut buf = Vec::with_capacity(bytes.len() + 1);
        buf.push(1);
        buf.extend_from_slice(bytes);
        let vs = self.exchange_data(&buf)?;
        Ok(vs.iter().all(|v| v.as_slice() == buf.as_slice()))
    }
    fn pause_if(&mut self, when: bool) -> Result<(), Error> {
        if when && let Some(g) = grid_mut(&mut self.grid) {
            g.pause()?;
        }
        Ok(())
    }
}
macro_rules! fwd_sum {
    ($($in:tt).+; pdl $f:ident($($a:ident: $t:ty),*) -> $r:ty) => {
        fn $f(&mut self, $($a: $t),*) -> $r { let mut g = self.$($in).+.borrow_mut(); g.set_pdl(self.pdl); g.$f($($a),*) }
    };
    ($($in:tt).+; mut $f:ident($($a:ident: $t:ty),*) -> $r:ty) => {
        fn $f(&mut self, $($a: $t),*) -> $r { self.$($in).+.borrow_mut().$f($($a),*) }
    };
    ($($in:tt).+; ref $f:ident($($a:ident: $t:ty),*) -> $r:ty) => {
        fn $f(&self, $($a: $t),*) -> $r { self.$($in).+.borrow().$f($($a),*) }
    };
}
/// One transport shared by target and drafter in alternation.
pub struct SharedTransport(pub Rc<RefCell<Box<dyn Transport>>>);
impl Transport for SharedTransport {
    fwd_sum!(0; ref rank() -> u32);
    fwd_sum!(0; ref ranks() -> u32);
    fwd_sum!(0; mut exchange(mine: &[u8]) -> Result<Vec<Vec<u8>>, tessera_engine_comm::Error>);
}
/// One persistent sum grid shared by target and drafter.
pub struct SharedSum {
    inner: Rc<RefCell<Box<dyn Sum>>>,
    pdl: bool,
    dirty: Cell<bool>,
    dirty_count: Rc<Cell<usize>>,
}
impl SharedSum {
    /// Shares `grid` across `N` callers, tracking scratch reclamation.
    pub fn share<const N: usize>(grid: Box<dyn Sum>) -> [Box<dyn Sum>; N] {
        let inner = Rc::new(RefCell::new(grid));
        let dirty_count = Rc::new(Cell::new(0));
        std::array::from_fn(|_| {
            Box::new(Self {
                inner: inner.clone(),
                pdl: false,
                dirty: Cell::new(false),
                dirty_count: dirty_count.clone(),
            }) as Box<dyn Sum>
        })
    }
    /// Stops counting this share's scratch as in use.
    fn clean(&self) {
        if self.dirty.replace(false) {
            self.dirty_count
                .set(self.dirty_count.get().saturating_sub(1));
        }
    }
}
impl Drop for SharedSum {
    fn drop(&mut self) {
        self.clean();
    }
}
impl Sum for SharedSum {
    fn set_pdl(&mut self, on: bool) {
        self.pdl = on;
        self.inner.borrow_mut().set_pdl(on);
    }
    fn rs_scratch(&self, bytes: usize) -> Option<u64> {
        let ptr = self.inner.borrow().rs_scratch(bytes);
        if ptr.is_some() && !self.dirty.replace(true) {
            self.dirty_count.set(self.dirty_count.get() + 1);
        }
        ptr
    }
    fn reclaim_scratch(&mut self) -> Result<(), Error> {
        self.clean();
        if self.dirty_count.get() == 0 {
            self.inner.borrow_mut().reclaim_scratch()?;
        }
        Ok(())
    }
    fwd_sum!(inner; pdl sum(from: u64, to: u64, len: usize, wire: DType) -> Result<(), Error>);
    fwd_sum!(inner; pdl sum_bf16(from: u64, to: u64, len: usize, wire: DType) -> Result<bool, Error>);
    fwd_sum!(inner; pdl sum_add_norm(args: AddNorm) -> Result<bool, Error>);
    fwd_sum!(inner; pdl reduce_scatter_add_norm(args: AddNorm) -> Result<bool, Error>);
    fwd_sum!(inner; ref supports_rs_add_norm(rows: usize, width: usize, wire: DType) -> bool);
    fwd_sum!(inner; mut prep_rs_scratch(bytes: usize) -> Result<(), Error>);
    fwd_sum!(inner; pdl sum_mhc(args: MhcSum) -> Result<bool, Error>);
    fwd_sum!(inner; pdl reduce_scatter_mhc(args: MhcSum) -> Result<bool, Error>);
    fwd_sum!(inner; ref supports_rs_mhc(rows: usize, dim: usize, wire: DType) -> bool);
    fwd_sum!(inner; mut prep_mhc(mask: u64) -> Result<(), Error>);
    fwd_sum!(inner; ref supports_split_sum(len: usize, wire: DType, bf16: bool) -> bool);
    fwd_sum!(inner; pdl sum_send(op: SplitSum) -> Result<bool, Error>);
    fwd_sum!(inner; pdl sum_wait(op: SplitSum) -> Result<bool, Error>);
    fwd_sum!(inner; pdl sum_wait_add_norm(args: AddNorm) -> Result<bool, Error>);
    fwd_sum!(inner; ref supports_split_gather_rows(op: SliceOp) -> bool);
    fwd_sum!(inner; pdl gather_rows_send(op: SliceOp) -> Result<bool, Error>);
    fwd_sum!(inner; pdl gather_rows_wait(op: SliceOp) -> Result<bool, Error>);
    fwd_sum!(inner; ref supports_split_gather(op: GatherOp<'_>) -> bool);
    fwd_sum!(inner; pdl gather_send(op: GatherOp<'_>) -> Result<bool, Error>);
    fwd_sum!(inner; pdl gather_wait(op: GatherOp<'_>) -> Result<bool, Error>);
    fwd_sum!(inner; ref supports_split_reduce_scatter(op: SliceOp) -> bool);
    fwd_sum!(inner; pdl reduce_scatter_send(op: SliceOp) -> Result<bool, Error>);
    fwd_sum!(inner; pdl reduce_scatter_wait(op: SliceOp) -> Result<bool, Error>);
    fwd_sum!(inner; ref direct_stage(b: usize, w: DType, bf16: bool) -> Option<DirectStage>);
    fwd_sum!(inner; ref wire() -> DType);
    fwd_sum!(inner; ref carries(wire: DType) -> bool);
    fwd_sum!(inner; ref shares_bus() -> bool);
    fwd_sum!(inner; pdl gather(f: u64, t: u64, p: usize, n: usize, r: usize) -> Result<bool, Error>);
    fwd_sum!(inner; pdl gather_bf16(f: u64, t: u64, p: usize, n: usize, r: usize) -> Result<bool, Error>);
    fwd_sum!(inner; pdl gather_parts(op: GatherOp<'_>) -> Result<bool, Error>);
    fwd_sum!(inner; pdl reduce_scatter(op: SliceOp) -> Result<bool, Error>);
    fwd_sum!(inner; pdl gather_rows(op: SliceOp) -> Result<bool, Error>);
    fwd_sum!(inner; ref capturable() -> bool);
    fn is_shared(&self) -> bool {
        Rc::strong_count(&self.inner) > 1
    }
    fwd_sum!(inner; mut pause() -> Result<(), Error>);
    fwd_sum!(inner; mut check() -> Result<(), Error>);
    fwd_sum!(inner; mut timing(on: bool) -> ());
    fwd_sum!(inner; mut spent() -> Result<Option<[f64; 2]>, Error>);
}
