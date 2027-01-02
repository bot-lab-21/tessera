//! Estimated cycles of copies that load, arrange and store tiles.

/// Bytes of one beat.
pub(crate) const BEAT: usize = 32;
/// Bytes of DRAM time after each line.
const LINE_GAP: usize = 28;
/// Least DRAM time of a line, in bytes.
const LINE_LEAST: usize = 126;
/// Bytes that DRAM moves in a cycle.
const DRAM_BYTES: usize = 216;
/// Most bytes in stores that are not complete.
const STORE_BUFFER: usize = 65536;

/// Costs that the knobs of a kernel set.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Costs {
    /// Start cycles of one unit job.
    pub job: usize,
    /// Cycles to copy the program of one unit job.
    pub code: usize,
    /// Cycles from one segment to the next.
    pub segment: usize,
    /// More cycles for each segment of a loop.
    pub pass: usize,
}

/// Cycles of one tile, without the start of jobs.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Tile {
    pub loads: usize,
    pub load: usize,
    pub stores: usize,
    pub store: usize,
    /// Jobs and beats of the units that arrange data.
    pub jobs: usize,
    pub beats: usize,
    /// Bytes that the tile loads and stores.
    pub bytes: usize,
}

/// Cycles to load `bytes` in lines of `line` bytes.
pub(crate) fn load(bytes: usize, line: usize) -> usize {
    bytes.div_ceil(line) * (line + LINE_GAP).max(LINE_LEAST) / BEAT
}

/// As `load`, for `jobs` stores that can overlap.
pub(crate) fn store(jobs: usize, bytes: usize, line: usize) -> usize {
    let beats = bytes.div_ceil(line) * line.div_ceil(BEAT);
    let same = 1 + STORE_BUFFER / BEAT * jobs / beats;
    beats.max(load(bytes, line) / same)
}

impl Tile {
    /// Cycles of `steps` tiles, with `unrolled` in the program.
    pub fn cycles(&self, costs: Costs, cores: usize, [steps, bufs, unrolled]: [usize; 3]) -> usize {
        let load = self.loads * costs.job + self.load;
        let store = self.stores * costs.job + self.store;
        let unit = (self.jobs * costs.job + self.beats) / 4;
        let dram = self.bytes * cores / DRAM_BYTES;
        let all = load + store + unit;
        let slow = load.max(store).max(unit).max(dram);
        // Each segment waits for its program and its last store.
        let code = unrolled * (self.jobs + 2) * costs.code;
        let pass = if steps > unrolled { costs.pass } else { 0 };
        let wait = all.max(slow) - slow + costs.segment + pass;
        steps * slow + steps.div_ceil(bufs) * wait + code
    }
}

/// The fastest size from `most` down, and its cycles.
pub(crate) fn fastest(most: usize, cycles: impl Fn(usize) -> Option<usize>) -> Option<[usize; 2]> {
    let mut best: Option<[usize; 2]> = None;
    let mut size = most;
    while size > 0 {
        if let Some(cycles) = cycles(size)
            && best.is_none_or(|[_, least]| cycles < least)
        {
            best = Some([size, cycles]);
        }
        size /= 2;
    }
    best
}
