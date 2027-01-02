//! One launch for several graphs, with host work between them.

use crate::axcl::lock;
use crate::driver::Driver;
use crate::graph::LaunchOf;
use crate::program::{Block, Shot, all_spans, check_refused, record_refused};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

type Result<T> = std::result::Result<T, String>;

/// Most time for one graph of a line.
const LIMIT: Duration = Duration::from_secs(20);

/// Where the kernel of a line is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum At {
    /// The line does not run, or ends without the host.
    Free,
    /// The graph runs.
    Runs(usize),
    /// The graph is complete. The kernel waits for the host.
    Waits(usize),
    /// The graph did not end in time.
    Lost(usize),
}

/// A kernel that waits for the host between its graphs.
pub(crate) trait Stops {
    fn stops(&self) -> usize;
    fn run(&self) -> Result<()>;
    /// Whether the kernel is at a stop.
    fn is_at(&self, stop: usize) -> Result<bool>;
    /// Starts the graph after a stop.
    fn release(&self, stop: usize) -> Result<()>;
    /// Ends the kernel at a stop.
    fn end(&self) -> Result<()>;
    /// Most time for one graph.
    fn limit(&self) -> Duration {
        LIMIT
    }
}

/// Graphs in one shot, with stops between them.
pub(crate) struct Line<S: Stops> {
    shot: S,
    graphs: usize,
    at: At,
    /// The graphs that ran in the last round.
    reached: usize,
}

impl<S: Stops> Line<S> {
    pub fn new(shot: S) -> Self {
        let graphs = shot.stops() + 1;
        Self {
            shot,
            graphs,
            at: At::Free,
            reached: graphs,
        }
    }

    pub fn reached(&self) -> usize {
        self.reached
    }

    #[cfg(test)]
    pub fn at(&self) -> At {
        self.at
    }

    fn runs(&mut self, graph: usize) {
        self.reached = graph + 1;
        self.at = match graph + 1 == self.graphs {
            true => At::Free,
            false => At::Runs(graph),
        };
    }

    /// Launches the kernel with the first graph.
    pub fn start(&mut self) -> Result<()> {
        if self.at != At::Free {
            return Err("the line runs already".into());
        }
        self.shot.run()?;
        self.runs(0);
        Ok(())
    }

    /// Waits until the current graph is complete.
    pub fn wait(&mut self) -> Result<()> {
        let late = |graph| Err(format!("graph {graph} of a line did not end"));
        let graph = match self.at {
            At::Runs(graph) => graph,
            At::Lost(graph) => return late(graph),
            At::Free | At::Waits(_) => return Ok(()),
        };
        let start = Instant::now();
        while !self.shot.is_at(graph)? {
            if start.elapsed() > self.shot.limit() {
                self.at = At::Lost(graph);
                return late(graph);
            }
            std::hint::spin_loop();
        }
        self.at = At::Waits(graph);
        Ok(())
    }

    /// Starts the next graph.
    pub fn next(&mut self) -> Result<()> {
        self.wait()?;
        let At::Waits(graph) = self.at else {
            return Err("the line does not wait".into());
        };
        self.shot.release(graph)?;
        self.runs(graph + 1);
        Ok(())
    }

    /// Ends the kernel before the next graph.
    pub fn cancel(&mut self) -> Result<()> {
        self.wait()?;
        if let At::Waits(_) = self.at {
            self.shot.end()?;
            self.at = At::Free;
        }
        Ok(())
    }
}

impl<S: Stops> Drop for Line<S> {
    fn drop(&mut self) {
        if let Err(e) = self.cancel() {
            eprintln!("warning: an NPU line did not stop: {e}");
        }
    }
}

/// Finds graphs that run again in the same order.
pub(crate) struct Trail<T> {
    now: Vec<T>,
    seen: Vec<Vec<T>>,
    again: Option<Vec<T>>,
}

impl<T> Default for Trail<T> {
    fn default() -> Self {
        Self {
            now: Vec::new(),
            seen: Vec::new(),
            again: None,
        }
    }
}

impl<T: Clone + PartialEq> Trail<T> {
    /// Ends the sequence.
    pub fn cut(&mut self) {
        let now = std::mem::take(&mut self.now);
        if now.len() < 2 {
            return;
        }
        if self.seen.contains(&now) {
            self.again = Some(now);
        } else {
            self.seen.push(now);
        }
    }

    /// Adds a graph. Gives a repeated sequence that starts here.
    pub fn add(&mut self, graph: T) -> Option<Vec<T>> {
        if let Some(at) = self.now.iter().position(|g| *g == graph) {
            self.now.drain(..at);
            self.cut();
        }
        let again = self.again.take_if(|a| a[0] == graph);
        self.now.push(graph);
        again
    }

    /// Forgets sequences with a graph that is not `alive`.
    pub fn retain(&mut self, alive: impl Fn(&T) -> bool) {
        self.seen.retain(|s| s.iter().all(&alive));
    }
}

#[derive(Clone)]
struct Key(Weak<Kept>);

impl PartialEq for Key {
    fn eq(&self, other: &Self) -> bool {
        self.0.ptr_eq(&other.0)
    }
}

/// Graphs that ran again, with their line if possible.
struct Known(Vec<Key>, Option<Arc<Mutex<Line<Shot>>>>);

/// The launches of a graph, with its lines.
#[derive(Default)]
pub(crate) struct Kept {
    pub launches: Vec<LaunchOf>,
    starts: Mutex<Vec<Known>>,
}

impl Kept {
    pub fn new(launches: Vec<LaunchOf>) -> Self {
        Self {
            launches,
            starts: Mutex::default(),
        }
    }

    fn knows(&self, graphs: &[Key]) -> bool {
        lock(&self.starts).iter().any(|k| k.0 == graphs)
    }

    fn add(&self, known: Known) {
        let mut starts = lock(&self.starts);
        starts.retain(|k| k.0.iter().all(|g| g.0.strong_count() > 0));
        starts.push(known);
    }
}

/// Puts `graphs` in lines that fit on the device.
fn add_lines(driver: &Driver, graphs: &[Arc<Kept>]) {
    if graphs.len() < 2 {
        return;
    }
    let keys = graphs.iter().map(|g| Key(Arc::downgrade(g))).collect();
    match join(driver, graphs) {
        Ok(shot) => {
            let line = Arc::new(Mutex::new(Line::new(shot)));
            graphs[0].add(Known(keys, Some(line)));
        }
        Err(e) => {
            graphs[0].add(Known(keys, None));
            if graphs.len() == 2 {
                eprintln!("warning: 2 NPU graphs stay separate: {e}");
            }
            let (first, second) = graphs.split_at(graphs.len() / 2);
            add_lines(driver, first);
            add_lines(driver, second);
        }
    }
}

struct Live {
    line: Weak<Mutex<Line<Shot>>>,
    graphs: Vec<Key>,
    next: usize,
}

/// The line on a card, and the graphs before it.
#[derive(Default)]
pub(crate) struct Lines {
    trail: Mutex<Trail<Key>>,
    live: Mutex<Option<Live>>,
}

/// Puts `graphs` in one shot, with stops between them.
pub(crate) fn join(driver: &Driver, graphs: &[Arc<Kept>]) -> Result<Shot> {
    let free_gen = driver.free_gen();
    let (mut breaks, mut count) = (Vec::new(), 0);
    let (mut resolved, mut tracked) = (Vec::new(), Vec::new());
    for graph in graphs {
        if count > 0 {
            breaks.push(count);
        }
        count += graph.launches.len();
        for (kernel, ins, outs) in &graph.launches {
            let (addresses, spans) = driver.resolve_tensors_tracked(kernel, ins, outs)?;
            resolved.push(addresses);
            tracked.push(spans);
        }
    }
    let launches = || graphs.iter().flat_map(|g| &g.launches);
    let set = Block::new(driver, launches(), &breaks, true)?.set();
    if let Some(error) = check_refused(driver, &set) {
        return Err(error);
    }
    let mut error = String::new();
    for once in [false, true] {
        let block = Block::new(driver, launches(), &breaks, once)?;
        match block.shot_model(driver)? {
            Ok(model) => {
                let (steps, stops) = (block.steps(&resolved), block.steps_at(&breaks));
                let spans = all_spans(&tracked);
                return Shot::from_model(driver, model, &steps, &stops, spans, free_gen);
            }
            Err(e) => error = e,
        }
    }
    record_refused(driver, set, error.clone());
    Err(error)
}

impl Lines {
    /// Waits for the line. `false` without one.
    pub fn wait(&self) -> Result<bool> {
        let line = lock(&self.live).as_ref().and_then(|l| l.line.upgrade());
        match line {
            Some(line) => lock(&line).wait().map(|()| true),
            None => Ok(false),
        }
    }

    /// Ends the line before other work.
    pub fn stop(&self) -> Result<()> {
        lock(&self.trail).cut();
        let live = lock(&self.live).take();
        match live.and_then(|l| l.line.upgrade()) {
            Some(line) => lock(&line).cancel(),
            None => Ok(()),
        }
    }

    /// Starts the next graph if it is `key`.
    fn go_on(&self, key: &Key) -> Result<bool> {
        let mut live = lock(&self.live);
        let Some(Live { line, graphs, next }) = live.as_mut() else {
            return Ok(false);
        };
        if graphs[*next] != *key {
            return Ok(false);
        }
        lock(&*line.upgrade().ok_or("the line is missing")?).next()?;
        *next += 1;
        if *next == graphs.len() {
            *live = None;
        }
        Ok(true)
    }

    /// Runs `graph` in a line, or gives `false`.
    pub fn replay(&self, driver: &Driver, graph: &Arc<Kept>) -> Result<bool> {
        let key = Key(Arc::downgrade(graph));
        if self.go_on(&key)? {
            return Ok(true);
        }
        if lock(&self.live).is_some() {
            self.stop()?;
        }
        let found = {
            let mut trail = lock(&self.trail);
            trail.retain(|g| g.0.strong_count() > 0);
            trail.add(key)
        };
        if let Some(graphs) = found
            && !graph.knows(&graphs)
        {
            let all: Option<Vec<_>> = graphs.iter().map(|g| g.0.upgrade()).collect();
            add_lines(driver, &all.ok_or("a graph is missing")?);
        }
        let known = lock(&graph.starts);
        // Prefer the line that ran furthest last time.
        let lines = known.iter().filter_map(|k| {
            let line = k.1.as_ref()?;
            Some((lock(line).reached(), &k.0, line))
        });
        let best = lines.max_by_key(|(reached, graphs, _)| (*reached, graphs.len()));
        let Some((2.., graphs, line)) = best else {
            return Ok(false);
        };
        lock(line).start()?;
        lock(&self.trail).cut();
        *lock(&self.live) = Some(Live {
            line: Arc::downgrade(line),
            graphs: graphs.clone(),
            next: 1,
        });
        Ok(true)
    }
}
