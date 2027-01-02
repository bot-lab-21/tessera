//! Counters and gauges, declared at their call sites, gathered here.

use std::collections::BTreeMap;
use std::fmt::Write;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

#[doc(hidden)]
pub use tessera_registry::register;

mod shared;
pub use shared::{keep, share, share_every};

tessera_registry::registry! {
    /// Every counter and gauge, keyed by metric name.
    pub static METRICS: ByName<Metric>;
}

tessera_registry::registry! {
    /// Every histogram, keyed by metric name.
    pub static HISTOGRAMS: ByName<Histogram>;
}

/// A label that groups metrics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Group(pub &'static str);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Counter,
    Gauge,
}

/// One value, read without a lock. Metrics may tear.
pub struct Metric {
    pub group: &'static str,
    pub name: &'static str,
    pub help: &'static str,
    pub kind: Kind,
    value: AtomicU64,
}

impl Metric {
    pub const fn new(
        kind: Kind,
        group: &'static str,
        name: &'static str,
        help: &'static str,
    ) -> Self {
        let value = AtomicU64::new(0);
        Self {
            group,
            name,
            help,
            kind,
            value,
        }
    }

    pub fn add(&self, n: u64) {
        self.value.fetch_add(n, Relaxed);
    }

    pub fn sub(&self, n: u64) {
        self.value.fetch_sub(n, Relaxed);
    }

    pub fn set(&self, n: u64) {
        self.value.store(n, Relaxed);
    }

    pub fn get(&self) -> u64 {
        self.value.load(Relaxed)
    }
}

/// Counts per upper bound. Text shows `value / scale`.
pub struct Histogram {
    pub name: &'static str,
    pub help: &'static str,
    scale: u64,
    bounds: &'static [u64],
    /// One cell per bound, then the overflow cell.
    counts: &'static [AtomicU64],
    sum: AtomicU64,
}

impl Histogram {
    /// `counts` holds one more cell than `bounds`. `bounds` must rise.
    pub const fn new(
        name: &'static str,
        help: &'static str,
        scale: u64,
        bounds: &'static [u64],
        counts: &'static [AtomicU64],
    ) -> Self {
        assert!(counts.len() == bounds.len() + 1 && scale > 0);
        let mut i = 1;
        while i < bounds.len() {
            assert!(bounds[i - 1] < bounds[i]);
            i += 1;
        }
        Self {
            name,
            help,
            scale,
            bounds,
            counts,
            sum: AtomicU64::new(0),
        }
    }

    pub fn observe(&self, value: u64) {
        let cell = self.bounds.partition_point(|&b| b < value);
        self.counts[cell].fetch_add(1, Relaxed);
        self.sum.fetch_add(value, Relaxed);
    }

    pub fn count(&self) -> u64 {
        self.counts.iter().map(|c| c.load(Relaxed)).sum()
    }

    pub fn sum(&self) -> u64 {
        self.sum.load(Relaxed)
    }

    pub fn scale(&self) -> u64 {
        self.scale
    }

    /// Count cells, then the sum.
    fn cells(&self) -> Vec<u64> {
        let counts = self.counts.iter().map(|c| c.load(Relaxed));
        counts.chain([self.sum()]).collect()
    }

    fn write(&self, out: &mut String, kept: &BTreeMap<u32, shared::Cells>) {
        let (name, help) = (self.name, self.help);
        let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} histogram");
        self.series(out, ["", ""], &self.cells());
        for (rank, cells) in kept {
            let cells = cells.get(name).filter(|c| c.len() == self.counts.len() + 1);
            if let Some(cells) = cells {
                let lead = format!("rank=\"{rank}\",");
                self.series(out, [&lead, &format!("{{rank=\"{rank}\"}}")], cells);
            }
        }
    }

    /// Writes one series. `marks` label the buckets, then the totals.
    fn series(&self, out: &mut String, [lead, tail]: [&str; 2], cells: &[u64]) {
        let (name, scale) = (self.name, self.scale as f64);
        let (counts, sum) = cells.split_at(self.counts.len());
        let mut seen = 0;
        for (cell, count) in counts.iter().enumerate() {
            seen += count;
            match self.bounds.get(cell) {
                Some(&b) => {
                    let le = b as f64 / scale;
                    let _ = writeln!(out, "{name}_bucket{{{lead}le=\"{le}\"}} {seen}");
                }
                None => {
                    let _ = writeln!(out, "{name}_bucket{{{lead}le=\"+Inf\"}} {seen}");
                }
            }
        }
        let sum = sum[0] as f64 / scale;
        let _ = writeln!(out, "{name}_sum{tail} {sum}\n{name}_count{tail} {seen}");
    }
}

/// Every histogram and metric as Prometheus text.
pub fn text() -> String {
    let kept = shared::kept();
    let mut out = String::new();
    for h in histograms() {
        h.write(&mut out, &kept);
    }
    for m in metrics() {
        let kind = match m.kind {
            Kind::Counter => "counter",
            Kind::Gauge => "gauge",
        };
        let (name, help, value) = (m.name, m.help, m.get());
        let _ = writeln!(
            out,
            "# HELP {name} {help}\n# TYPE {name} {kind}\n{name} {value}"
        );
        for (rank, cells) in &kept {
            if let Some([value]) = cells.get(name).map(Vec::as_slice) {
                let _ = writeln!(out, "{name}{{rank=\"{rank}\"}} {value}");
            }
        }
    }
    out
}

/// Every metric, sorted by group, then name.
pub fn metrics() -> Vec<&'static Metric> {
    let mut all: Vec<_> = METRICS.iter().map(|e| &e.value).collect();
    all.sort_by_key(|m| (m.group, m.name));
    all
}

/// Every histogram, sorted by name.
pub fn histograms() -> Vec<&'static Histogram> {
    let mut all: Vec<_> = HISTOGRAMS.iter().map(|e| &e.value).collect();
    all.sort_by_key(|h| h.name);
    all
}

/// Process-global snapshot of one group's counters for delta reporting.
pub struct CounterWindow {
    group: &'static str,
    start: Vec<(&'static str, u64)>,
}

impl CounterWindow {
    /// Captures every `Kind::Counter` in `group`.
    pub fn start(group: &Group) -> Self {
        Self {
            group: group.0,
            start: Self::read(group.0),
        }
    }

    /// Per-counter deltas since `start`, keyed by metric name.
    pub fn finish(self) -> BTreeMap<&'static str, u64> {
        Self::read(self.group)
            .into_iter()
            .zip(self.start)
            .map(|((name, end), (_, begin))| (name, end.saturating_sub(begin)))
            .collect()
    }

    fn read(group: &str) -> Vec<(&'static str, u64)> {
        METRICS
            .iter()
            .filter(|m| m.group == group && m.kind == Kind::Counter)
            .map(|m| (m.name, m.get()))
            .collect()
    }
}

/// Declares a group: `declare_registry!(NAME = "name")`.
#[macro_export]
macro_rules! declare_registry {
    ($(#[$doc:meta])* $vis:vis $name:ident = $label:literal) => {
        $(#[$doc])*
        $vis const $name: $crate::metrics::Group = $crate::metrics::Group($label);
    };
}

/// Adds a metric, or a histogram.
#[macro_export]
macro_rules! declare_metric {
    ($(#[$doc:meta])* $vis:vis $name:ident = $metric:literal, $help:literal, $scale:expr, $bounds:expr) => {
        $crate::metrics::register! {
            $(#[$doc])*
            $vis $name in [$crate::metrics::HISTOGRAMS]: ByName<$crate::metrics::Histogram>,
            $metric => {
                const BOUNDS: &[u64] = &$bounds;
                static COUNTS: [::std::sync::atomic::AtomicU64; BOUNDS.len() + 1] =
                    [const { ::std::sync::atomic::AtomicU64::new(0) }; BOUNDS.len() + 1];
                $crate::metrics::Histogram::new($metric, $help, $scale, BOUNDS, &COUNTS)
            }
        }
    };
    ($(#[$doc:meta])* $vis:vis $name:ident in $group:ident = $kind:ident $metric:literal, $help:literal) => {
        $crate::metrics::register! {
            $(#[$doc])*
            $vis $name in [$crate::metrics::METRICS]: ByName<$crate::metrics::Metric>,
            $metric => $crate::metrics::Metric::new(
                $crate::metrics::Kind::$kind,
                $group.0,
                $metric,
                $help,
            )
        }
    };
}
crate::declare_registry!(pub REQUESTS = "requests");
crate::declare_metric!(
    pub WAITING in REQUESTS = Gauge "tessera:requests_waiting",
    "Answers waiting for a slot."
);
crate::declare_metric!(
    pub RUNNING in REQUESTS = Gauge "tessera:requests_running",
    "Answers that hold a slot."
);
crate::declare_metric!(
    pub PROMPT in REQUESTS = Counter "tessera:prompt_tokens_total",
    "Prompt tokens of admitted answers."
);
crate::declare_metric!(
    pub MADE in REQUESTS = Counter "tessera:generation_tokens_total",
    "Tokens the answers made."
);
crate::declare_metric!(
    pub PROMPT_CACHED in REQUESTS = Counter "tessera:prompt_tokens_cached_total",
    "Prompt tokens served from cached KV."
);
crate::declare_metric!(
    pub PREEMPTIONS in REQUESTS = Counter "tessera:preemptions_total",
    "Running answers paused to free KV pages."
);
crate::declare_metric!(
    pub MARK_HITS in REQUESTS = Counter "tessera:prefix_mark_hits_total",
    "Prompts that started on a saved prefix."
);
crate::declare_metric!(
    pub MARK_SAVES in REQUESTS = Counter "tessera:prefix_mark_saves_total",
    "Prompt prefixes saved."
);
crate::declare_metric!(
    pub MARK_BYTES in REQUESTS = Gauge "tessera:prefix_mark_bytes",
    "Host bytes the saved prefixes hold."
);
crate::declare_metric!(
    pub QUEUE_WAIT = "tessera:request_queue_wait_seconds",
    "Seconds requests waited before slot admission.",
    1_000_000,
    [
        1_000,
        5_000,
        10_000,
        50_000,
        100_000,
        250_000,
        500_000,
        1_000_000,
        2_500_000,
        5_000_000,
        10_000_000,
        30_000_000,
        60_000_000,
    ]
);
crate::declare_metric!(
    pub LAUNCH = "tessera:launch_seconds",
    "Seconds per waited rank launch, with `ranks:launch_times`.",
    1_000_000,
    [
        1_000,
        2_500,
        5_000,
        10_000,
        25_000,
        50_000,
        100_000,
        250_000,
        500_000,
        1_000_000,
        2_500_000,
        5_000_000,
        10_000_000,
    ]
);
crate::declare_metric!(
    pub LAUNCH_GAP = "tessera:launch_gap_seconds",
    "Seconds between waited rank launches, with `ranks:launch_times`.",
    1_000_000,
    [
        100,
        250,
        500,
        1_000,
        2_500,
        5_000,
        10_000,
        25_000,
        50_000,
        100_000,
        250_000,
        1_000_000,
        10_000_000,
    ]
);
crate::declare_metric!(
    pub SUM_WAIT = "tessera:launch_sum_wait_seconds",
    "Seconds sums waited for peers per waited launch, with `ranks:sum_times`.",
    1_000_000,
    [
        100,
        250,
        500,
        1_000,
        2_500,
        5_000,
        10_000,
        25_000,
        50_000,
        100_000,
        250_000,
        1_000_000,
        10_000_000,
    ]
);
crate::declare_metric!(
    pub SUM_MOVE = "tessera:launch_sum_move_seconds",
    "Seconds sums moved data per waited launch, with `ranks:sum_times`.",
    1_000_000,
    [
        100,
        250,
        500,
        1_000,
        2_500,
        5_000,
        10_000,
        25_000,
        50_000,
        100_000,
        250_000,
        1_000_000,
        10_000_000,
    ]
);

/// Per-instance contribution to one gauge, zeroed on drop.
pub struct GaugeSlot {
    metric: &'static Metric,
    prev: AtomicUsize,
}

impl GaugeSlot {
    pub const fn new(metric: &'static Metric) -> Self {
        Self {
            metric,
            prev: AtomicUsize::new(0),
        }
    }

    /// Applies an atomic delta to `next`.
    pub fn set(&self, next: usize) {
        let prev = self.prev.swap(next, Relaxed);
        if next > prev {
            self.metric.add((next - prev) as u64);
        } else if prev > next {
            self.metric.sub((prev - next) as u64);
        }
    }
}

impl Drop for GaugeSlot {
    fn drop(&mut self) {
        self.set(0);
    }
}

/// Per-scheduler contribution to `RUNNING` and `WAITING`.
pub struct LoadGauge {
    running: GaugeSlot,
    waiting: GaugeSlot,
}

impl Default for LoadGauge {
    fn default() -> Self {
        Self {
            running: GaugeSlot::new(&RUNNING),
            waiting: GaugeSlot::new(&WAITING),
        }
    }
}

impl LoadGauge {
    /// Updates this scheduler's `RUNNING` and `WAITING` contributions.
    pub fn set(&mut self, (running, waiting): (usize, usize), admitted: usize) {
        self.running.set(running + admitted);
        self.waiting.set(waiting);
    }
}

/// Decrements `RUNNING` when a single-slot request finishes.
pub struct RunningGuard(bool);

/// Counts an accepted prompt and marks one request running.
pub fn enter_request(prompt_tokens: usize, active: bool) -> RunningGuard {
    if active {
        PROMPT.add(prompt_tokens as u64);
        RUNNING.add(1);
    }
    RunningGuard(active)
}

impl Drop for RunningGuard {
    fn drop(&mut self) {
        if self.0 {
            RUNNING.sub(1);
        }
    }
}

/// Keeps one queued job counted in `WAITING` until dropped.
pub struct QueuedGuard(());

impl QueuedGuard {
    /// Marks one job waiting in a queue.
    pub fn enter() -> Self {
        WAITING.add(1);
        Self(())
    }
}

impl Drop for QueuedGuard {
    fn drop(&mut self) {
        WAITING.sub(1);
    }
}
