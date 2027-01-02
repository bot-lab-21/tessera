//! Puts launches of different kernels in one resident kernel.

use crate::axcl::SpanId;
use crate::driver::{Driver, KernelHandle, KernelKey};
use crate::graph::{GraphStep, LaunchOf, ReplayMode};
use crate::line::Stops;
use crate::session::{Chain, Entry, Session, Stay, all_have, encode_shot, end_shot, mark};
use npu_tinyc::asm::Module;
use npu_tinyc::compile::{Commands, Source};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

/// Device buffers owned by a single-shot program.
struct DevBufs(Driver, Vec<u64>);

impl DevBufs {
    fn alloc_zero(&mut self, bytes: usize) -> Result<(u64, u64), String> {
        let ptr = self.0.alloc_cmm(bytes, false)?;
        self.1.push(ptr);
        self.0.upload(ptr, &vec![0u8; bytes])?;
        Ok((ptr, self.0.phys_addr(ptr)?))
    }
}

impl Drop for DevBufs {
    fn drop(&mut self) {
        for ptr in self.1.drain(..) {
            self.0.free_cmm(ptr);
        }
    }
}

fn words_as_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn same_keys(a: &[KernelKey], b: &[KernelKey]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.same(y))
}

fn is_subset(sub: &[KernelKey], sup: &[KernelKey]) -> bool {
    sub.iter().all(|b| sup.iter().any(|k| k.same(b)))
}

fn unique_keys(keys: &[KernelKey]) -> Vec<KernelKey> {
    let mut out: Vec<KernelKey> = Vec::new();
    for k in keys {
        if !out.iter().any(|e| e.same(k)) {
            out.push(k.clone());
        }
    }
    out
}

/// Cache of resident artifacts and refused sets.
pub(crate) struct BlockCache<T> {
    entries: Vec<(Vec<KernelKey>, Weak<T>)>,
    /// Artifacts that stay while their kernels stay.
    held: Vec<(Vec<KernelKey>, Arc<T>)>,
    refused: Vec<(Vec<KernelKey>, String)>,
}

impl<T> Default for BlockCache<T> {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            held: Vec::new(),
            refused: Vec::new(),
        }
    }
}

impl<T> BlockCache<T> {
    pub fn find(
        &mut self,
        keys: &[KernelKey],
        mut keep: impl FnMut(&T) -> bool,
        mut matches: impl FnMut(&T) -> bool,
    ) -> Option<Arc<T>> {
        self.prune(&mut keep);
        self.entries.iter().find_map(|(k, w)| {
            same_keys(k, keys)
                .then(|| w.upgrade())
                .flatten()
                .filter(|v| matches(v))
        })
    }

    pub fn insert(
        &mut self,
        keys: Vec<KernelKey>,
        value: &Arc<T>,
        mut keep: impl FnMut(&T) -> bool,
        mut same: impl FnMut(&T) -> bool,
    ) {
        self.prune(&mut keep);
        self.entries.retain(|(k, w)| {
            let dup = same_keys(k, &keys) && w.upgrade().is_some_and(|v| same(&v));
            !dup
        });
        self.entries.push((keys, Arc::downgrade(value)));
    }

    /// Keeps `value` while its kernels stay.
    pub fn hold(&mut self, keys: Vec<KernelKey>, value: Arc<T>) {
        self.held.push((keys, value));
    }

    pub fn check_refused(&mut self, set: &[KernelKey]) -> Option<String> {
        self.refused
            .retain(|(k, _)| k.iter().all(KernelKey::is_alive));
        self.refused
            .iter()
            .find(|(bad, _)| is_subset(bad, set))
            .map(|(_, e)| e.clone())
    }

    pub fn record_refused(&mut self, set: Vec<KernelKey>, err: String) {
        self.refused
            .retain(|(k, _)| k.iter().all(KernelKey::is_alive));
        if self.refused.iter().any(|(bad, _)| is_subset(bad, &set)) {
            return;
        }
        self.refused.retain(|(old, _)| !is_subset(&set, old));
        self.refused.push((set, err));
    }

    pub fn evict(&mut self, value: &Arc<T>) {
        self.entries
            .retain(|(_, w)| !std::ptr::eq(w.as_ptr(), Arc::as_ptr(value)));
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.held.clear();
        self.refused.clear();
    }

    fn prune(&mut self, keep: &mut impl FnMut(&T) -> bool) {
        self.held
            .retain(|(k, v)| k.iter().all(KernelKey::is_alive) && keep(v));
        self.entries.retain(|(k, w)| {
            k.iter().all(KernelKey::is_alive) && w.upgrade().is_some_and(|v| keep(&v))
        });
    }
}

/// Compiled single-shot resident kernel shared across buffer rebinds.
pub(crate) struct ShotModel {
    kernel: KernelHandle,
    commands: Commands,
    cores: usize,
}

impl ShotModel {
    #[cfg(test)]
    pub(crate) fn compile(driver: &Driver, source: &Source) -> Result<Self, String> {
        let defines = ["command_chain=1"];
        let module = source.module(&defines)?;
        let commands = source.commands(&defines)?;
        Self::from_module(driver, &module, commands)
    }

    pub(crate) fn from_module(
        driver: &Driver,
        module: &Module,
        commands: Commands,
    ) -> Result<Self, String> {
        let cores = module.cores.len();
        let cmd_bytes = commands.words as usize * size_of::<u32>();
        if cores == 0 || cmd_bytes == 0 {
            return Err(format!(
                "invalid resident shape: {cores} cores, {cmd_bytes} bytes"
            ));
        }
        let kernel = driver.load_module(module, None)?;
        Ok(Self {
            kernel,
            commands,
            cores,
        })
    }

    fn done_bytes(&self) -> usize {
        self.cores * self.commands.words as usize * size_of::<u32>()
    }
}

/// Self-resetting single-shot resident chain for stream-enqueued replay.
pub(crate) struct Shot {
    model: Arc<ShotModel>,
    unused: u64,
    command: u64,
    shared: u64,
    done: u64,
    /// The first words of the steps that the host starts.
    starts: Vec<Vec<u32>>,
    end: Vec<u32>,
    spans: Vec<SpanId>,
    checked_gen: AtomicU64,
    _bufs: DevBufs,
    driver: Driver,
}

/// 32-byte alignment in u32 words.
const ALIGN_WORDS: usize = 8;

fn slab_words(commands: &Commands, steps: &[Vec<Entry>]) -> Result<usize, String> {
    let cmd_words = (commands.words as usize).next_multiple_of(ALIGN_WORDS);
    let mut total = cmd_words * steps.len().max(1);
    for step in steps {
        for entry in step {
            let cmd = commands
                .commands
                .iter()
                .find(|c| c.name == entry.name)
                .ok_or_else(|| format!("{} is not a command", entry.name))?;
            total += (cmd.rows as usize * 2).next_multiple_of(ALIGN_WORDS);
        }
    }
    Ok(total)
}

impl Shot {
    pub(crate) fn from_model(
        driver: &Driver,
        model: Arc<ShotModel>,
        steps: &[Vec<Entry>],
        stops: &[usize],
        spans: Vec<SpanId>,
        free_gen: u64,
    ) -> Result<Self, String> {
        let cmd_words = model.commands.words as usize;
        let cmd_bytes = cmd_words * size_of::<u32>();
        let total_words = slab_words(&model.commands, steps)?;
        let mut bufs = DevBufs(driver.clone(), Vec::new());
        const UNUSED_WORDS: usize = 8;
        let (unused, _) = bufs.alloc_zero(UNUSED_WORDS * size_of::<u32>())?;
        let (command, _) = bufs.alloc_zero(cmd_bytes)?;
        let (shared, _) = bufs.alloc_zero(cmd_bytes)?;
        let (done, _) = bufs.alloc_zero(model.cores * cmd_bytes)?;
        let (slab_ptr, slab_pa) = bufs.alloc_zero(total_words * size_of::<u32>())?;
        let mut slab = vec![0u32; cmd_words.next_multiple_of(ALIGN_WORDS)];
        let (first, mut starts) = encode_shot(&model.commands, steps, stops, slab_pa, |w| {
            let off = slab.len();
            slab.extend_from_slice(w);
            let pad = slab.len().next_multiple_of(ALIGN_WORDS);
            slab.resize(pad, 0);
            Ok(slab_pa + (off * size_of::<u32>()) as u64)
        })?;
        slab[..cmd_words].copy_from_slice(&first);
        starts.iter_mut().for_each(|s| s.truncate(ALIGN_WORDS));
        let end = end_shot(&model.commands, slab_pa)?;
        driver.upload(slab_ptr, &words_as_bytes(&slab))?;
        driver.upload(command, &words_as_bytes(&first))?;
        Ok(Self {
            model,
            unused,
            command,
            shared,
            done,
            starts,
            end,
            spans,
            checked_gen: AtomicU64::new(free_gen),
            _bufs: bufs,
            driver: driver.clone(),
        })
    }

    #[cfg(test)]
    pub(crate) fn model(&self) -> &Arc<ShotModel> {
        &self.model
    }
}

impl Stops for Shot {
    fn stops(&self) -> usize {
        self.starts.len()
    }

    fn is_at(&self, stop: usize) -> Result<bool, String> {
        let words = self.model.commands.words as usize;
        let mut bytes = vec![0; self.model.done_bytes()];
        self.driver.read_now(self.done, &mut bytes)?;
        let done: Vec<u32> = bytes
            .as_chunks()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect();
        Ok(all_have(&done, words, mark(stop)))
    }

    fn release(&self, stop: usize) -> Result<(), String> {
        let words = &self.starts[stop];
        self.driver.write_now(self.command, &words_as_bytes(words))
    }

    /// The start word is last.
    fn end(&self) -> Result<(), String> {
        let bytes = words_as_bytes(&self.end);
        let (first, rest) = bytes.split_at(ALIGN_WORDS * size_of::<u32>());
        let rest_at = self.command + first.len() as u64;
        self.driver.write_now(rest_at, rest)?;
        self.driver.write_now(self.command, first)
    }

    fn run(&self) -> Result<(), String> {
        let cur = self.driver.free_gen();
        if cur != self.checked_gen.load(Ordering::Acquire) {
            for &(ptr, sz, id) in &self.spans {
                self.driver.check_span_id(ptr, sz, id)?;
            }
            self.checked_gen.store(cur, Ordering::Release);
        }
        if !self.starts.is_empty() {
            // The launch before can have the same stop.
            let none = vec![0; self.model.done_bytes()];
            self.driver.write_now(self.done, &none)?;
        }
        self.driver.enqueue_now(
            &self.model.kernel,
            &[self.unused],
            &[self.command, self.shared, self.done],
        )
    }
}

pub(crate) enum ProgramKind {
    Resident { session: Arc<Session>, chain: Chain },
    Shot(Shot),
}

/// A chain of launches with its resident kernel.
pub struct Program {
    pub(crate) kind: ProgramKind,
    pub(crate) driver: Driver,
}

impl Program {
    #[cfg(test)]
    pub(crate) fn session(&self) -> Option<&Arc<Session>> {
        match &self.kind {
            ProgramKind::Resident { session, .. } => Some(session),
            ProgramKind::Shot(_) => None,
        }
    }
}

impl Drop for Program {
    fn drop(&mut self) {
        // Other launches wait until this kernel stops.
        self.driver.forget(self);
    }
}

/// The device runs one resident kernel at a time.
#[derive(Default)]
pub(crate) struct Programs {
    current: Weak<Session>,
    stay: Stay,
    cache: BlockCache<Session>,
}

fn lock_programs(m: &Mutex<Programs>) -> std::sync::MutexGuard<'_, Programs> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl Programs {
    pub fn stay(&self) -> Stay {
        self.stay
    }

    pub fn set_stay(&mut self, stay: Stay) -> Result<(), String> {
        self.stay = stay.validated()?;
        Ok(())
    }

    pub fn find(&mut self, keys: &[KernelKey], stay: Stay) -> Option<Arc<Session>> {
        self.cache
            .find(keys, |s| !s.is_stuck(), |s| s.stay() == stay)
    }

    pub fn insert(&mut self, keys: Vec<KernelKey>, session: &Arc<Session>) {
        let stay = session.stay();
        self.cache
            .insert(keys, session, |s| !s.is_stuck(), |s| s.stay() == stay);
    }

    pub fn check_refused(&mut self, set: &[KernelKey]) -> Option<String> {
        self.cache.check_refused(set)
    }

    pub fn record_refused(&mut self, set: Vec<KernelKey>, err: String) {
        self.cache.record_refused(set, err);
    }

    pub fn reap_stuck(&mut self) {
        if let Some(session) = self.current.upgrade()
            && session.is_stuck()
            && session.stop().is_ok()
        {
            self.current = Weak::new();
        }
    }

    pub fn stop(&mut self) -> Result<(), String> {
        if let Some(session) = self.current.upgrade()
            && let Err(e) = session.stop()
        {
            if session.is_stuck() {
                self.cache.evict(&session);
                return Err(e);
            }
            self.current = Weak::new();
            return Err(e);
        }
        self.current = Weak::new();
        Ok(())
    }

    pub fn clear(&mut self) -> Result<(), String> {
        let stopped = self.stop();
        self.cache.clear();
        stopped
    }

    pub fn is_current(&self, program: &Program) -> bool {
        let ProgramKind::Resident { session, .. } = &program.kind else {
            return false;
        };
        std::ptr::eq(self.current.as_ptr(), Arc::as_ptr(session))
    }

    pub fn run(&mut self, program: &Program) -> Result<(), String> {
        let ProgramKind::Resident { session, chain } = &program.kind else {
            return Err("expected host-mapped resident session".into());
        };
        if !self.is_current(program) {
            self.stop()?;
            self.current = Arc::downgrade(session);
        }
        let res = session.run(chain);
        if res.is_err() && session.is_stuck() {
            self.cache.evict(session);
        }
        res
    }
}

impl Driver {
    /// Returns the resident stay policy for this driver.
    pub fn stay(&self) -> Stay {
        match self.programs() {
            Some(p) => lock_programs(p).stay(),
            None => Stay::default(),
        }
    }

    /// Overrides the resident stay policy for future graphs.
    pub fn set_stay(&self, stay: Stay) -> Result<(), String> {
        let stay = stay.validated()?;
        let p = self
            .programs()
            .ok_or_else(|| "stay policy is unsupported on host single-shot runtime".to_string())?;
        lock_programs(p).set_stay(stay)
    }

    /// Stops `program` if it is on the device.
    pub(crate) fn forget(&self, program: &Program) {
        if let Some(p) = self.programs() {
            let mut programs = lock_programs(p);
            if programs.is_current(program)
                && let Err(e) = programs.stop()
            {
                eprintln!("warning: an NPU plan did not stop: {e}");
            }
        }
    }
}

/// The kernels of a block, and the steps.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Layout {
    /// The kernel of each command, in the block order.
    pub block: Vec<usize>,
    /// For each step, its commands with their launches.
    pub steps: Vec<Vec<(usize, usize)>>,
}

/// The first position and the length of the longest repeat.
fn repeat(kernels: &[usize]) -> Option<(usize, usize)> {
    let (mut best, mut covered) = (None, 0);
    for length in 1..=kernels.len() / 2 {
        let mut start = 0;
        for at in 0..kernels.len() - length {
            let end = at + 1;
            if kernels[at] != kernels[at + length] {
                start = end;
            } else if end - start >= length && end - start > covered {
                covered = end - start;
                best = Some((start, length));
            }
        }
    }
    best
}

/// Launches in `breaks` start a step. `once` prevents repeats.
pub(crate) fn layout(kernels: &[usize], breaks: &[usize], once: bool) -> Layout {
    let mut block = Vec::new();
    if !once && let Some((start, length)) = repeat(kernels) {
        let repeated = &kernels[start..start + length];
        for kernel in &kernels[..start] {
            if !repeated.contains(kernel) && !block.contains(kernel) {
                block.push(*kernel);
            }
        }
        block.extend(repeated);
    }
    let mut steps: Vec<Vec<(usize, usize)>> = Vec::new();
    let mut from = 0;
    for (launch, kernel) in kernels.iter().enumerate() {
        let is_break = breaks.contains(&launch);
        if is_break {
            from = 0;
        }
        let after = block[from..].iter().position(|k| k == kernel);
        let first = block.iter().position(|k| k == kernel);
        let command = match (after, first) {
            (Some(at), _) => from + at,
            (None, Some(at)) => at,
            (None, None) => {
                block.push(*kernel);
                block.len() - 1
            }
        };
        match steps.last_mut() {
            Some(step) if command >= from && !is_break => step.push((command, launch)),
            _ => steps.push(vec![(command, launch)]),
        }
        from = command + 1;
    }
    Layout { block, steps }
}

enum BuildTry {
    Built(Program),
    Overflow { err: String, set_wide: bool },
}

fn compile_block(block: &[&Source]) -> Result<(Module, Commands), String> {
    let source = Source::resident("plan", block)?;
    let defines = ["command_chain=1"];
    let module = source.module(&defines)?;
    let commands = source.commands(&defines)?;
    Ok((module, commands))
}

/// The kernels of `launches` as one block.
pub(crate) struct Block<'a> {
    sources: Vec<&'a Source>,
    keys: Vec<KernelKey>,
    names: Vec<String>,
    layout: Layout,
    set_wide: bool,
}

impl<'a> Block<'a> {
    pub fn new(
        driver: &Driver,
        launches: impl Iterator<Item = &'a LaunchOf>,
        breaks: &[usize],
        once: bool,
    ) -> Result<Self, String> {
        let mut sources: Vec<(&Source, KernelKey)> = Vec::new();
        let mut kernels = Vec::new();
        for (kernel, ..) in launches {
            let source = driver
                .kernel_source(kernel)
                .ok_or_else(|| "missing kernel source".to_string())?;
            let known = sources.iter().position(|(s, _)| std::ptr::eq(*s, source));
            kernels.push(known.unwrap_or(sources.len()));
            if known.is_none() {
                sources.push((source, kernel.key()));
            }
        }
        let layout = layout(&kernels, breaks, once);
        Ok(Self {
            set_wide: layout.block.len() == sources.len(),
            keys: layout.block.iter().map(|&k| sources[k].1.clone()).collect(),
            names: (0..layout.block.len()).map(|i| format!("k{i}")).collect(),
            sources: layout.block.iter().map(|&k| sources[k].0).collect(),
            layout,
        })
    }

    pub fn steps(&self, resolved: &[Vec<u64>]) -> Vec<Vec<Entry<'_>>> {
        let entry = |&(command, launch): &(usize, usize)| Entry {
            name: &self.names[command],
            tensors: resolved[launch].clone(),
            flags: Vec::new(),
        };
        let steps = self.layout.steps.iter();
        steps.map(|s| s.iter().map(entry).collect()).collect()
    }

    /// The kernels, without repeats.
    pub fn set(&self) -> Vec<KernelKey> {
        unique_keys(&self.keys)
    }

    /// The steps that start with these launches.
    pub fn steps_at(&self, launches: &[usize]) -> Vec<usize> {
        let is_at = |s: &Vec<(usize, usize)>| launches.contains(&s[0].1);
        let steps = self.layout.steps.iter().enumerate();
        steps.filter(|(_, s)| is_at(s)).map(|(i, _)| i).collect()
    }

    /// The shot model. The inner error is the compiler's.
    pub fn shot_model(&self, driver: &Driver) -> Result<Result<Arc<ShotModel>, String>, String> {
        let shots = || {
            driver
                .shots()
                .map(|s| s.lock().unwrap_or_else(|e| e.into_inner()))
        };
        let cached = shots().and_then(|mut s| s.find(&self.keys, |_| true, |_| true));
        if let Some(model) = cached {
            return Ok(Ok(model));
        }
        let (module, commands) = match compile_block(&self.sources) {
            Ok(built) => built,
            Err(err) => return Ok(Err(err)),
        };
        let model = Arc::new(ShotModel::from_module(driver, &module, commands)?);
        if let Some(mut s) = shots() {
            s.insert(self.keys.clone(), &model, |_| true, |_| true);
            s.hold(self.keys.clone(), model.clone());
        }
        Ok(Ok(model))
    }
}

/// The buffers of a shot, without repeats.
pub(crate) fn all_spans(tracked: &[Vec<SpanId>]) -> Vec<SpanId> {
    let mut spans: Vec<SpanId> = tracked.iter().flatten().copied().collect();
    spans.sort_unstable();
    spans.dedup();
    spans
}

fn build_one(
    driver: &Driver,
    launches: &[LaunchOf],
    resolved: &[Vec<u64>],
    tracked: &[Vec<SpanId>],
    free_gen: u64,
) -> Result<BuildTry, String> {
    let block = Block::new(driver, launches.iter(), &[], false)?;
    let (set_wide, steps) = (block.set_wide, block.steps(resolved));
    let kind = if driver.is_host_mapped() {
        let stay = driver.stay();
        let cached = driver
            .programs()
            .and_then(|p| lock_programs(p).find(&block.keys, stay));
        let session = match cached {
            Some(session) => session,
            None => {
                let (module, commands) = match compile_block(&block.sources) {
                    Ok(built) => built,
                    Err(err) => return Ok(BuildTry::Overflow { err, set_wide }),
                };
                let session = Arc::new(driver.resident_module(&module, commands, stay)?);
                if let Some(p) = driver.programs() {
                    lock_programs(p).insert(block.keys.clone(), &session);
                }
                session
            }
        };
        let chain = session.chain(&steps)?;
        ProgramKind::Resident { session, chain }
    } else {
        let model = match block.shot_model(driver)? {
            Ok(model) => model,
            Err(err) => return Ok(BuildTry::Overflow { err, set_wide }),
        };
        let spans = all_spans(tracked);
        ProgramKind::Shot(Shot::from_model(
            driver,
            model,
            &steps,
            &[],
            spans,
            free_gen,
        )?)
    };
    Ok(BuildTry::Built(Program {
        kind,
        driver: driver.clone(),
    }))
}

pub(crate) fn check_refused(driver: &Driver, set: &[KernelKey]) -> Option<String> {
    if let Some(p) = driver.programs() {
        return lock_programs(p).check_refused(set);
    }
    driver.shots().and_then(|s| {
        s.lock()
            .unwrap_or_else(|e| e.into_inner())
            .check_refused(set)
    })
}

pub(crate) fn record_refused(driver: &Driver, set: Vec<KernelKey>, err: String) {
    if let Some(p) = driver.programs() {
        lock_programs(p).record_refused(set, err);
    } else if let Some(s) = driver.shots() {
        s.lock()
            .unwrap_or_else(|e| e.into_inner())
            .record_refused(set, err);
    }
}

fn max_unblocked(driver: &Driver, keys: &[KernelKey], start: usize) -> usize {
    let n = keys.len();
    if check_refused(driver, &unique_keys(&keys[start..n])).is_none() {
        return n;
    }
    let (mut lo, mut hi) = (start + 1, n);
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        if check_refused(driver, &unique_keys(&keys[start..mid])).is_none() {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

fn build_greedy(
    driver: &Driver,
    launches: &[LaunchOf],
    resolved: &[Vec<u64>],
    tracked: &[Vec<SpanId>],
    free_gen: u64,
    out: &mut Vec<GraphStep>,
    first_err: &mut Option<String>,
) -> Result<(), String> {
    let keys: Vec<KernelKey> = launches.iter().map(|(k, ..)| k.key()).collect();
    let n = launches.len();
    let (mut start, mut prev_len) = (0usize, None::<usize>);
    while start < n {
        if n - start == 1 {
            out.push(GraphStep::Single(launches[start].clone()));
            break;
        }
        let mut hi = max_unblocked(driver, &keys, start);
        if hi <= start + 1 {
            if first_err.is_none() {
                *first_err = check_refused(driver, &unique_keys(&keys[start..start + 2]));
            }
            out.push(GraphStep::Single(launches[start].clone()));
            start += 1;
            continue;
        }
        let try_end = |end: usize| {
            build_one(
                driver,
                &launches[start..end],
                &resolved[start..end],
                &tracked[start..end],
                free_gen,
            )
        };
        match try_end(hi)? {
            BuildTry::Built(p) => {
                out.push(GraphStep::Program(Arc::new(p)));
                prev_len = Some(hi - start);
                start = hi;
                continue;
            }
            BuildTry::Overflow { err, set_wide } => {
                if first_err.is_none() {
                    *first_err = Some(err.clone());
                }
                if set_wide {
                    record_refused(driver, unique_keys(&keys[start..hi]), err);
                }
            }
        }
        if hi == start + 2 {
            out.push(GraphStep::Single(launches[start].clone()));
            start += 1;
            continue;
        }
        let (mut lo, mut best) = match try_end(start + 2)? {
            BuildTry::Built(p) => (start + 2, p),
            BuildTry::Overflow { err, set_wide } => {
                if first_err.is_none() {
                    *first_err = Some(err.clone());
                }
                if set_wide {
                    record_refused(driver, unique_keys(&keys[start..start + 2]), err);
                }
                out.push(GraphStep::Single(launches[start].clone()));
                start += 1;
                continue;
            }
        };
        if let Some(pl) = prev_len
            && start + pl > lo
            && start + pl < hi
        {
            let hint = start + pl;
            if check_refused(driver, &unique_keys(&keys[start..hint])).is_some() {
                hi = hint;
            } else {
                match try_end(hint)? {
                    BuildTry::Built(p) => {
                        lo = hint;
                        best = p;
                    }
                    BuildTry::Overflow { err, set_wide } => {
                        if set_wide {
                            record_refused(driver, unique_keys(&keys[start..hint]), err);
                        }
                        hi = hint;
                    }
                }
            }
        }
        while lo + 1 < hi {
            let mid = lo + (hi - lo) / 2;
            if check_refused(driver, &unique_keys(&keys[start..mid])).is_some() {
                hi = mid;
                continue;
            }
            match try_end(mid)? {
                BuildTry::Built(p) => {
                    lo = mid;
                    best = p;
                }
                BuildTry::Overflow { err, set_wide } => {
                    if set_wide {
                        record_refused(driver, unique_keys(&keys[start..mid]), err);
                    }
                    hi = mid;
                }
            }
        }
        out.push(GraphStep::Program(Arc::new(best)));
        prev_len = Some(lo - start);
        start = lo;
    }
    Ok(())
}

/// Compiles `launches` into one or more resident chunks when possible.
pub(crate) fn build_steps(
    driver: &Driver,
    launches: &[LaunchOf],
) -> Result<(Vec<GraphStep>, ReplayMode), String> {
    if !driver.is_host_mapped() && !driver.has_phys_addr() {
        return Ok((
            Vec::new(),
            ReplayMode::Separate {
                reason: "axclrtMemGetDevAddr unavailable".into(),
            },
        ));
    }
    let free_gen = driver.free_gen();
    let mut resolved = Vec::with_capacity(launches.len());
    let mut tracked = Vec::with_capacity(launches.len());
    for (kernel, ins, outs) in launches {
        let (pas, spans) = driver.resolve_tensors_tracked(kernel, ins, outs)?;
        resolved.push(pas);
        tracked.push(spans);
    }
    for (kernel, ..) in launches {
        if driver.kernel_source(kernel).is_none() {
            return Ok((
                Vec::new(),
                ReplayMode::Separate {
                    reason: "kernel has no source".into(),
                },
            ));
        }
    }
    let mut out = Vec::new();
    let mut first_err = None;
    build_greedy(
        driver,
        launches,
        &resolved,
        &tracked,
        free_gen,
        &mut out,
        &mut first_err,
    )?;
    let chunks = out
        .iter()
        .filter(|s| matches!(s, GraphStep::Program(_)))
        .count();
    if chunks == 0 {
        let reason = first_err.unwrap_or_else(|| "resident compilation unavailable".into());
        return Ok((Vec::new(), ReplayMode::Separate { reason }));
    }
    Ok((
        out,
        ReplayMode::Resident {
            chunks,
            split_reason: first_err,
        },
    ))
}
