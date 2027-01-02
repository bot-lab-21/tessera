//! Kernels that run equal blocks of steps in passes.

use crate::kernel::{AxKernel, KeptKernel, KeptOut, LANES};
use crate::source::{Axk, Const};
use crate::time::Passes;
use tessera_lower::Tree;

/// Start of the programs in OCM.
const PROGRAMS: usize = 0xbc00;
/// Default OCM bytes for the program of one core.
const PROGRAM_BYTES: usize = 0x65c00 - PROGRAMS;
/// OCM bytes for the tensors of a default program.
pub const OCM_BYTES: usize = 0x6f_8000 - 0x65c00;
/// OCM bytes for the programs of all cores.
const ALL_BYTES: usize = 0x70_0000 - PROGRAMS;
/// Words of a row in `step_tbl`.
const ROW_WORDS: usize = 8;
const ROW_BYTES: usize = ROW_WORDS * size_of::<i32>();

/// OCM that the programs can use.
#[derive(Clone, Copy, Debug)]
pub enum Range {
    Default,
    All,
}

/// The steps of a kernel that includes `steps.axk`.
pub struct Steps {
    /// Full blocks and steps of each core.
    pub cores: Vec<(usize, usize)>,
    /// Most steps in one block.
    pub sub: usize,
    /// Most steps in one segment.
    pub bufs: usize,
    /// Equal parts of a block that passes can divide.
    pub parts: usize,
    /// Bytes between blocks for each of 3 tensors.
    pub strides: [usize; 3],
    /// Bytes between parts for each of 3 tensors.
    pub part_strides: [usize; 3],
    /// Least program bytes of one step.
    pub step_bytes: usize,
}

impl Steps {
    fn part_steps(&self) -> usize {
        self.sub / self.parts
    }

    /// Parts of one pass. It divides a block equally.
    fn group(&self) -> usize {
        let mut most = (self.bufs / self.part_steps()).max(1);
        while !most.is_multiple_of(self.parts) && !self.parts.is_multiple_of(most) {
            most -= 1;
        }
        most
    }

    /// Passes of a core: a loop has at least 3.
    fn looped(&self, blocks: usize) -> usize {
        let passes = blocks * self.parts / self.group();
        if passes > 2 { passes } else { 1 }
    }

    /// Most passes of one core.
    pub fn passes(&self) -> usize {
        let passes = self.cores.iter().map(|&(blocks, _)| self.looped(blocks));
        passes.fold(1, usize::max)
    }

    /// Most steps in the program of one core.
    pub fn unrolled(&self) -> usize {
        let pass = self.group() * self.part_steps();
        let steps = self.cores.iter().map(|&(blocks, steps)| {
            let again = (self.looped(blocks) - 1) * pass;
            steps - again.min(steps)
        });
        steps.fold(0, usize::max)
    }

    /// Whether the program of each core can fit in `range`.
    fn fits(&self, range: Range) -> bool {
        let most = match range {
            Range::Default => PROGRAM_BYTES,
            Range::All => ALL_BYTES / self.cores.len(),
        };
        self.unrolled().saturating_mul(self.step_bytes) <= most
    }

    /// Byte offsets of `pass` in the 3 tensors.
    fn offsets(&self, pass: usize) -> Option<[i32; 3]> {
        let parts = pass * self.group();
        let (block, part) = (parts / self.parts, parts % self.parts);
        let mut offsets = [0; 3];
        for (i, offset) in offsets.iter_mut().enumerate() {
            let bytes = block.checked_mul(self.strides[i])?;
            *offset = i32::try_from(bytes.checked_add(part * self.part_strides[i])?).ok()?;
        }
        Some(offsets)
    }

    /// Offsets of each pass, the next row, and stop flags.
    fn table(&self) -> Option<Vec<i32>> {
        let (group, passes) = (self.group(), self.passes());
        // The last offsets are the largest.
        self.offsets(passes)?;
        let mut words = Vec::with_capacity((passes + 1) * ROW_WORDS);
        for pass in 0..=passes {
            words.extend(self.offsets(pass)?);
            words.push(i32::try_from((pass + 1) * ROW_BYTES).ok()?);
            for core in 0..ROW_WORDS - 4 {
                let own = self
                    .cores
                    .get(core)
                    .map_or(0, |(blocks, _)| blocks * self.parts / group);
                words.push(i32::from(pass >= own));
            }
        }
        Some(words)
    }

    /// The kernel for `params`, and the passes of each core.
    pub fn build(
        &self,
        tree: &Tree,
        range: Range,
        kernel: &Axk,
        params: &[(&'static str, usize)],
        consts: &[(&'static str, Const)],
    ) -> Option<(&'static str, Passes)> {
        if !self.fits(range) {
            return None;
        }
        let mut params = params.to_vec();
        params.extend([
            ("bufs", self.bufs),
            ("group", self.group()),
            ("block_parts", self.parts),
        ]);
        let mut consts = consts.to_vec();
        consts.push(("step_tbl", Const::Words(self.table()?)));
        let text = kernel.exact_with(tree, &params, &consts)?;
        let passes = self.cores.iter().map(|&(blocks, _)| self.looped(blocks));
        Some((text, passes.collect::<Vec<_>>().into()))
    }
}

/// The largest `[width, bufs, rows]` that `build` accepts for `tree`.
pub fn largest_tiles<R>(
    tree: &Tree,
    [width, step]: [usize; 2],
    bufs: usize,
    rows: impl Fn(usize, usize) -> usize,
    build: impl Fn(Range, [usize; 3]) -> Option<R>,
) -> Option<R> {
    if tree.lanes != LANES {
        return None;
    }
    let ranges = [Range::Default, Range::All];
    ranges
        .into_iter()
        .find_map(|range| largest_in([width, step], bufs, &rows, |tiles| build(range, tiles)))
}

fn largest_in<R>(
    [width, step]: [usize; 2],
    bufs: usize,
    rows: impl Fn(usize, usize) -> usize,
    build: impl Fn([usize; 3]) -> Option<R>,
) -> Option<R> {
    let mut width = width;
    loop {
        let mut bufs = bufs;
        while bufs > 0 {
            let mut most = rows(width, bufs);
            while most > 0 {
                if let Some(found) = build([width, bufs, most]) {
                    return Some(found);
                }
                most /= 2;
            }
            bufs /= 2;
        }
        if width <= step {
            return None;
        }
        width = (width / 2).next_multiple_of(step);
    }
}

/// Part `core` of `n` units on `cores` cores.
pub fn core_part(n: usize, cores: usize, core: usize) -> usize {
    (core + 1) * n / cores - core * n / cores
}

impl AxKernel {
    /// This kernel with segments that run `passes` times.
    pub fn repeats(self, passes: Passes) -> KeptKernel {
        KeptKernel {
            base: self,
            kept_out: KeptOut::None,
            skip_tail: 0,
            passes,
            commit_text: None,
        }
    }
}
