//! Runs chains of commands on a resident kernel.

use npu_tinyc::compile::Commands;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

type Result<T> = std::result::Result<T, String>;

/// A table has the device address divided by this.
const ADDRESS_UNIT: u64 = 32;
/// Words of a table row.
const ROW_WORDS: usize = 2;
/// The words of a command that all kernels have.
const START: usize = 0;
const CONTINUE: usize = 1;
const NUMBER: usize = 2;
/// The number of the last command of a chain.
const LAST: u32 = 1;

/// Memory that the host and the device use together.
#[derive(Clone, Copy, Debug)]
pub struct Block {
    pub device: u64,
    pub host: u64,
    pub words: usize,
}

impl Block {
    fn word(self, at: usize) -> *mut u32 {
        assert!(at < self.words, "word {at} is not in the block");
        (self.host as *mut u32).wrapping_add(at)
    }

    fn store(self, at: usize, value: u32) {
        // SAFETY: `word` checked the range.
        unsafe { self.word(at).write_volatile(value) };
    }

    fn load(self, at: usize) -> u32 {
        // SAFETY: `word` checked the range.
        unsafe { self.word(at).read_volatile() }
    }
}

/// Makes all writes before it visible to the device.
fn barrier() {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: The instruction only waits.
    unsafe {
        std::arch::asm!("dsb sy", options(nostack, preserves_flags));
    }
    #[cfg(not(target_arch = "aarch64"))]
    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
}

/// A launch.
pub trait Task: Send {
    fn is_done(&self) -> bool;
    /// Cancels the launch after `limit`. It can continue after that.
    fn wait(&mut self, limit: Duration) -> Result<()>;
}

/// A device with one resident kernel.
pub trait Host: Send + Sync + 'static {
    /// Device and host address of new words outside of caches.
    fn alloc(&self, words: usize) -> Result<(u64, u64)>;
    /// A task that did not end can still use `block`.
    fn free(&self, block: Block);
    fn launch(&self, inputs: &[Block], outputs: &[Block]) -> Result<Box<dyn Task>>;
}

/// Default resident timeouts in milliseconds and spin in microseconds.
const DEFAULT_MOST_MS: u64 = 20_000;
const HARDWARE_LIMIT_MS: u64 = 60_000;
const DEFAULT_IDLE_MS: u64 = 100;
const DEFAULT_RUN_MS: u64 = 30_000;
const DEFAULT_SPIN_US: u64 = 200;
const RESET_MIN_MS: u64 = 100;

/// How long the kernel stays on the device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stay {
    /// The runtime ends a task after about 60 s.
    pub most: Duration,
    /// Time without a command, after which other kernels can run.
    pub idle: Duration,
    /// Time for one chain.
    pub run: Duration,
    /// Time before the host thread yields.
    pub spin: Duration,
}

impl Default for Stay {
    fn default() -> Self {
        Self {
            most: Duration::from_millis(DEFAULT_MOST_MS),
            idle: Duration::from_millis(DEFAULT_IDLE_MS),
            run: Duration::from_millis(DEFAULT_RUN_MS),
            spin: Duration::from_micros(DEFAULT_SPIN_US),
        }
    }
}

impl Stay {
    /// Checks hardware launch ceiling and nonzero `most`/`idle`.
    fn check_bounds(self) -> Result<Self> {
        if self.most.is_zero() || self.idle.is_zero() {
            return Err("stay most and idle durations must be > 0".into());
        }
        if self.most.saturating_add(self.run) >= Duration::from_millis(HARDWARE_LIMIT_MS) {
            return Err("stay most + run must be < 60 s (hardware timeout)".into());
        }
        Ok(self)
    }

    /// Checks hardware limits and nonzero `most`, `idle`, and `run`.
    pub fn validated(self) -> Result<Self> {
        self.check_bounds()?;
        if self.run.is_zero() {
            return Err("stay run duration must be > 0".into());
        }
        Ok(self)
    }

    /// Builds and validates stay durations from millisecond and microsecond values.
    pub fn from_ms(most_ms: u64, idle_ms: u64, run_ms: u64, spin_us: u64) -> Result<Self> {
        Self {
            most: Duration::from_millis(most_ms),
            idle: Duration::from_millis(idle_ms),
            run: Duration::from_millis(run_ms),
            spin: Duration::from_micros(spin_us),
        }
        .validated()
    }

    /// When a kernel must stop.
    fn end(&self, start: Instant, used: Instant) -> Instant {
        (start + self.most).min(used + self.idle)
    }
}

/// One command of a chain.
pub struct Entry<'a> {
    pub name: &'a str,
    /// Device addresses: inputs, outputs, remote data.
    pub tensors: Vec<u64>,
    /// The elements of each flag that are on.
    pub flags: Vec<(&'a str, u32)>,
}

/// Commands in device memory.
pub struct Chain {
    first: Vec<u32>,
    session: Arc<Shared>,
    _blocks: Blocks,
}

/// Blocks that are free after their last use.
struct Blocks(Arc<dyn Host>, Vec<Block>);

impl Blocks {
    fn add(&mut self, words: &[u32]) -> Result<Block> {
        let (device, host) = self.0.alloc(words.len())?;
        let block = Block {
            device,
            host,
            words: words.len(),
        };
        self.1.push(block);
        for (at, &word) in words.iter().enumerate() {
            block.store(at, word);
        }
        barrier();
        Ok(block)
    }
}

impl Drop for Blocks {
    fn drop(&mut self) {
        for &block in &self.1 {
            self.0.free(block);
        }
    }
}

struct Running {
    task: Box<dyn Task>,
    start: Instant,
    used: Instant,
    /// The device did not cancel the task.
    stuck: bool,
}

#[derive(Default)]
struct State {
    running: Option<Running>,
    /// A fault for the next caller.
    fault: Option<String>,
    closed: bool,
}

struct Shared {
    host: Arc<dyn Host>,
    stay: Stay,
    cores: usize,
    words: usize,
    state: Mutex<State>,
    wake: Condvar,
    unused: Block,
    command: Block,
    shared: Block,
    done: Block,
    /// A command of zeros. The kernel waits after it.
    rest: Block,
    /// The command that stops the kernel.
    last: Vec<u32>,
    _blocks: Blocks,
}

fn lock(state: &Mutex<State>) -> MutexGuard<'_, State> {
    state.lock().unwrap_or_else(|e| e.into_inner())
}

fn address(at: u64) -> Result<[u32; ROW_WORDS]> {
    if !at.is_multiple_of(ADDRESS_UNIT) {
        return Err(format!("{at:#x} is not a multiple of {ADDRESS_UNIT}"));
    }
    let row = at / ADDRESS_UNIT;
    Ok([row as u32, (row >> 32) as u32])
}

fn set_address(words: &mut [u32], at: u32, device: u64) -> Result<()> {
    words[at as usize..][..ROW_WORDS].copy_from_slice(&address(device)?);
    Ok(())
}

/// Encodes one command step, allocating each entry's tensor table.
pub(crate) fn encode_step(
    commands: &Commands,
    entries: &[Entry],
    mut alloc_table: impl FnMut(&[u32]) -> Result<u64>,
) -> Result<Vec<u32>> {
    let mut words = vec![0; commands.words as usize];
    (words[START], words[CONTINUE]) = (1, 1);
    for entry in entries {
        let name = entry.name;
        let command = commands
            .commands
            .iter()
            .find(|c| c.name == name)
            .ok_or_else(|| format!("{name} is not a command"))?;
        let tensors = command.inputs.len() + command.outputs.len() + command.remote.len();
        if entry.tensors.len() != tensors {
            return Err(format!("{name} has {tensors} tensors"));
        }
        let mut table = Vec::new();
        for &tensor in &entry.tensors {
            table.extend(address(tensor).map_err(|e| format!("{name}: {e}"))?);
        }
        table.resize(command.rows as usize * ROW_WORDS, 0);
        for &word in &command.select {
            words[word as usize] = 1;
        }
        if words[command.table as usize..][..ROW_WORDS] != [0; ROW_WORDS] {
            return Err(format!("{name} is in one step two times"));
        }
        set_address(&mut words, command.table, alloc_table(&table)?)?;
        for &(flag, element) in &entry.flags {
            let found = command.flags.iter().find(|f| f.name == flag);
            let found = found.filter(|f| element < f.count);
            let found = found.ok_or_else(|| format!("{name} has no flag {flag}[{element}]"))?;
            words[(found.word + element) as usize] = 1;
        }
    }
    Ok(words)
}

/// The number of the command before stop `at`.
pub(crate) fn mark(at: usize) -> u32 {
    LAST + 1 + at as u32
}

/// The command that ends a shot.
pub(crate) fn end_shot(commands: &Commands, first_pa: u64) -> Result<Vec<u32>> {
    let next = commands.next.ok_or("the kernel needs command_chain=1")?;
    let mut words = vec![0; commands.words as usize];
    (words[START], words[NUMBER]) = (1, LAST);
    set_address(&mut words, next, first_pa)?;
    Ok(words)
}

/// Whether the rows of `done` all have this number.
pub(crate) fn all_have(done: &[u32], words: usize, number: u32) -> bool {
    done.chunks(words).all(|row| row[NUMBER] == number)
}

/// Encodes a self-resetting chain. The host starts `stops`.
pub(crate) fn encode_shot(
    commands: &Commands,
    steps: &[Vec<Entry>],
    stops: &[usize],
    first_pa: u64,
    mut alloc_block: impl FnMut(&[u32]) -> Result<u64>,
) -> Result<(Vec<u32>, Vec<Vec<u32>>)> {
    let next = commands.next.ok_or("the kernel needs command_chain=1")?;
    let words = commands.words as usize;
    if steps.is_empty() || words <= NUMBER {
        return Err("a single-shot chain needs one step or more".into());
    }
    let mut following = first_pa;
    let mut first = Vec::new();
    let mut starts = vec![Vec::new(); stops.len()];
    for (at, step) in steps.iter().enumerate().rev() {
        let mut cmd = encode_step(commands, step, &mut alloc_block)?;
        let is_last = at + 1 == steps.len();
        if is_last {
            cmd[CONTINUE] = 0;
            cmd[NUMBER] = LAST;
        }
        if let Some(stop) = stops.iter().position(|&s| s == at + 1) {
            cmd[NUMBER] = mark(stop);
        }
        set_address(&mut cmd, next, following)?;
        if let Some(stop) = stops.iter().position(|&s| s == at) {
            starts[stop] = cmd.clone();
            cmd[START] = 0;
        }
        if at > 0 {
            following = alloc_block(&cmd)?;
        } else {
            first = cmd;
        }
    }
    Ok((first, starts))
}

impl Shared {
    /// Starts the kernel if it does not run.
    fn start(&self, state: &mut State) -> Result<()> {
        if state.running.is_none() {
            self.rest.store(START, 0);
            self.command.store(START, 0);
            barrier();
            let outputs = [self.command, self.shared, self.done];
            let task = self.host.launch(&[self.unused], &outputs)?;
            let start = Instant::now();
            state.running = Some(Running {
                task,
                start,
                used: start,
                stuck: false,
            });
        }
        Ok(())
    }

    /// Gives a command to the kernel, with the start last.
    fn send(&self, words: &[u32]) {
        for core in 0..self.cores {
            self.done.store(core * self.words + NUMBER, 0);
        }
        for (at, &word) in words.iter().enumerate().skip(1) {
            self.command.store(at, word);
        }
        barrier();
        self.command.store(START, words[START]);
        barrier();
    }

    fn is_complete(&self) -> bool {
        let number = |core| self.done.load(core * self.words + NUMBER);
        (0..self.cores).all(|core| number(core) == LAST)
    }

    fn stop(&self, state: &mut State) -> Result<()> {
        let Some(running) = &state.running else {
            return Ok(());
        };
        if running.stuck {
            return self.stop_stuck(state, self.stay.run);
        }
        self.send(&self.last);
        self.end(state, self.stay.run)
    }

    /// Stops a stuck kernel once its timed-out chain completes.
    fn stop_stuck(&self, state: &mut State, limit: Duration) -> Result<()> {
        let start = Instant::now();
        while let Some(running) = &state.running {
            if running.task.is_done() {
                state.running = None;
                return Ok(());
            }
            if self.is_complete() {
                self.send(&self.last);
                let wait = limit.max(Duration::from_millis(RESET_MIN_MS));
                return self
                    .end(state, wait)
                    .map_err(|_| "the device did not stop the resident kernel".into());
            }
            if start.elapsed() >= limit {
                return Err("the device did not stop the resident kernel".into());
            }
            std::thread::yield_now();
        }
        Ok(())
    }

    /// Waits for the task to end.
    fn end(&self, state: &mut State, limit: Duration) -> Result<()> {
        let Some(running) = &mut state.running else {
            return Ok(());
        };
        let ended = running.task.wait(limit);
        running.stuck = !running.task.is_done();
        if !running.stuck {
            state.running = None;
        }
        ended
    }

    /// Clears faults and stops or reaps a timed-out task.
    fn reset(&self, state: &mut State) -> Result<()> {
        state.fault = None;
        let Some(running) = &state.running else {
            return Ok(());
        };
        if running.stuck {
            let limit = self.stay.run.max(Duration::from_millis(RESET_MIN_MS));
            return self.stop_stuck(state, limit);
        }
        self.stop(state)
    }

    fn run(&self, chain: &Chain) -> Result<()> {
        let mut state = lock(&self.state);
        if let Some(fault) = state.fault.take() {
            return Err(fault);
        }
        if let Some(r) = &state.running
            && (r.stuck || r.task.is_done() || r.start.elapsed() >= self.stay.most)
        {
            self.stop(&mut state)?;
        }
        self.start(&mut state)?;
        self.send(&chain.first);
        let start = Instant::now();
        while !self.is_complete() {
            let time = start.elapsed();
            let is_done = state.running.as_ref().is_none_or(|r| r.task.is_done());
            if is_done || time > self.stay.run {
                if !is_done {
                    // Let a late chain copy rest and exit.
                    self.rest.store(START, 1);
                    barrier();
                }
                self.end(&mut state, Duration::ZERO)?;
                return Err("the resident kernel stopped during a chain".into());
            }
            if time < self.stay.spin {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
        barrier();
        if let Some(running) = &mut state.running {
            running.used = Instant::now();
        }
        self.wake.notify_one();
        Ok(())
    }

    /// Stops the kernel when its time ends.
    fn watch(&self) {
        let mut state = lock(&self.state);
        while !state.closed {
            let now = Instant::now();
            let end = state.running.as_ref().filter(|r| !r.stuck);
            let end = end.map(|r| self.stay.end(r.start, r.used));
            state = match end {
                None => self.wake.wait(state).unwrap_or_else(|e| e.into_inner()),
                Some(end) if now < end => {
                    let waited = self.wake.wait_timeout(state, end - now);
                    waited.unwrap_or_else(|e| e.into_inner()).0
                }
                Some(_) => {
                    state.fault = self.stop(&mut state).err();
                    state
                }
            };
        }
        let _ = self.stop(&mut state);
    }
}

/// A resident kernel and the host side of its commands.
pub struct Session {
    shared: Arc<Shared>,
    commands: Commands,
    next: u32,
    watch: Option<JoinHandle<()>>,
}

impl Session {
    /// `commands` are from a kernel with `command_chain=1` on `cores` cores.
    pub fn new(host: Arc<dyn Host>, commands: Commands, cores: usize, stay: Stay) -> Result<Self> {
        let stay = stay.check_bounds()?;
        let next = commands.next.ok_or("the kernel needs command_chain=1")?;
        let words = commands.words as usize;
        if cores == 0 || words <= NUMBER {
            return Err(format!("a command of {words} words on {cores} cores"));
        }
        let mut blocks = Blocks(host.clone(), Vec::new());
        let mut block = |words: usize| blocks.add(&vec![0; words]);
        let (unused, command, shared) = (block(8)?, block(words)?, block(words)?);
        let (done, rest) = (block(cores * words)?, block(words)?);
        let mut last = vec![0; words];
        last[START] = 1;
        set_address(&mut last, next, rest.device)?;
        for (at, &word) in last[next as usize..][..ROW_WORDS].iter().enumerate() {
            rest.store(next as usize + at, word);
        }
        barrier();
        let shared = Arc::new(Shared {
            host,
            stay,
            cores,
            words,
            state: Mutex::default(),
            wake: Condvar::new(),
            unused,
            command,
            shared,
            done,
            rest,
            last,
            _blocks: blocks,
        });
        let own = shared.clone();
        let watch = std::thread::Builder::new().name("ax8860-session".into());
        let watch = watch
            .spawn(move || own.watch())
            .map_err(|e| e.to_string())?;
        Ok(Self {
            shared,
            commands,
            next,
            watch: Some(watch),
        })
    }

    pub fn commands(&self) -> &Commands {
        &self.commands
    }

    pub fn stay(&self) -> Stay {
        self.shared.stay
    }

    /// Commands of one step run in the block order.
    pub fn chain(&self, steps: &[Vec<Entry>]) -> Result<Chain> {
        let mut blocks = Blocks(self.shared.host.clone(), Vec::new());
        let mut following = self.shared.rest;
        let mut number = LAST;
        let mut first = Vec::new();
        for (at, step) in steps.iter().enumerate().rev() {
            first = encode_step(&self.commands, step, |t| Ok(blocks.add(t)?.device))?;
            set_address(&mut first, self.next, following.device)?;
            first[NUMBER] = std::mem::take(&mut number);
            if at > 0 {
                following = blocks.add(&first)?;
            }
        }
        if first.is_empty() {
            return Err("a chain needs one step or more".into());
        }
        Ok(Chain {
            first,
            session: self.shared.clone(),
            _blocks: blocks,
        })
    }

    /// Runs a chain of this session to its end.
    pub fn run(&self, chain: &Chain) -> Result<()> {
        if !Arc::ptr_eq(&chain.session, &self.shared) {
            return Err("the chain is from a different session".into());
        }
        self.shared.run(chain)
    }

    /// Whether other kernels can run.
    pub fn is_idle(&self) -> bool {
        lock(&self.shared.state).running.is_none()
    }

    /// Whether a timed-out task still runs on the device.
    pub fn is_stuck(&self) -> bool {
        let mut state = lock(&self.shared.state);
        if let Some(r) = &state.running
            && r.stuck
            && r.task.is_done()
        {
            state.running = None;
        }
        state.running.as_ref().is_some_and(|r| r.stuck)
    }

    /// Clears faults and stops or reaps a timed-out task.
    pub fn reset(&self) -> Result<()> {
        let mut state = lock(&self.shared.state);
        self.shared.reset(&mut state)
    }

    /// Stops the kernel. The next chain starts it again.
    pub fn stop(&self) -> Result<()> {
        let mut state = lock(&self.shared.state);
        let fault = state.fault.take();
        self.shared.stop(&mut state)?;
        fault.map_or(Ok(()), Err)
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        lock(&self.shared.state).closed = true;
        self.shared.wake.notify_one();
        if let Some(watch) = self.watch.take() {
            let _ = watch.join();
        }
    }
}
