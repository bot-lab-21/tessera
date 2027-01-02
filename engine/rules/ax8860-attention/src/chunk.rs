//! Attention for many rows, with one loop for all tiles.

use crate::dual_attend::byte_values;
use crate::passes::{Reach, core_rows};
use crate::tiles::{Bank, later_tiles, tile_table};
use crate::{ATTEND_INCLUDES, PRODUCT_KEYS};
use tessera_ax8860_axk::{Axk, Const, KeptKernel, Part, Passes, load_cases, pick_cores};
use tessera_lower::{Kernel, Launch, Load, Shape, Step, Tree, plan_target};

static KERNEL: Axk = Axk::including(include_str!("chunk.axk"), ATTEND_INCLUDES);
/// Keys that one line of a mask has.
const MASK_KEYS: usize = 64;
/// Words of a table row.
const STEP_WORDS: usize = 8;
/// Least ids of one product.
const ID_STEP: usize = 16;
/// OCM bytes of one core.
const OCM_BYTES: usize = 7 << 20;
/// Largest number of picked keys for ids of two bytes.
const MOST_PICK_KEYS: usize = 1 << 16;

tessera_lower::knob_table! {
    kernel "ax8860_attend_chunk" as ChunkTune;
    // Loop over rows: 0 never, 1 if faster, 2 always.
    looped = 1, knob 0..=2;
    // Fewest rows that use the loop.
    least_rows = 64, knob 1..=u32::MAX as u64;
    // Fewest rows with picked keys that use the loop.
    pick_rows = 48, knob 1..=u32::MAX as u64;
    // Most rows of one block.
    rows = 32, knob 2..=u32::MAX as u64;
    // Fewest rows of one block to try.
    small_rows = 16, knob 2..=u32::MAX as u64;
    // Most window tiles of one pass.
    products = 4, knob 1..=1024;
    // Most window tiles of one pass with picked tiles.
    near_products = 1, knob 1..=1024;
    // Most picked tiles of one pass.
    pick_products = 8, knob 1..=1024;
    // Parts of the heads in one pass.
    turns = 2, knob 1..=64;
    // Rows that make their masks together.
    mask_rows = 8, knob 1..=u32::MAX as u64;
    // Groups of these rows in one pass.
    mask_turns = 2, knob 1..=64;
    // Most fp32 tiles in OCM.
    long_tiles = 2, knob 1..=1024;
    // Maximum cores for one launch.
    max_cores = 4, knob 1..=4;
}

/// Constants of a kernel, by name.
type Tables = Vec<(&'static str, Const)>;

/// A kernel with a time for each of its loops.
#[derive(Clone, Debug, Kernel)]
#[launch(
    name = self.run.name(),
    sizes = self.run.sizes(),
    work = self.run.base.work,
    guess = self.run.guess(),
    shape = Shape::grid((1, 1), 1),
    needs = self.run.needs(),
    accepts = self.run.accepts(input, form),
    emits = self.run.emits(form),
    emits_at = self.run.emits_at(output, form),
    source = self.run.source(),
    launches = launches,
    load = load,
)]
pub(crate) struct TimedKernel {
    pub run: KeptKernel,
    /// Kernels whose times add up, for each case.
    pub timed: Vec<Vec<Part>>,
}

fn launches(k: &TimedKernel, step: &Step) -> Vec<Launch> {
    k.run.launches(step)
}

fn load(k: &TimedKernel, _: usize) -> Option<Load> {
    Some(load_cases(&k.timed))
}

/// A text, its timed cases and its fp32 scratch elements.
pub(crate) struct Built {
    pub text: &'static str,
    pub timed: Vec<Vec<Part>>,
    pub scratch: usize,
}

/// Keys that a list gives to each row.
pub(crate) struct Picks {
    pub count: usize,
    pub stride: usize,
    /// Keys of a slot.
    pub keys: usize,
    /// Positions of one key.
    pub ratio: usize,
}

pub(crate) struct Chunk<'a> {
    /// Parameters that the loop does not change.
    pub params: Vec<(&'static str, usize)>,
    pub scale: f32,
    pub batch: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub k_width: usize,
    pub out_width: usize,
    /// The values are the keys.
    pub one_bank: bool,
    pub bank: &'a Bank,
    /// Earlier keys that a row reads. 0 = all.
    pub window: usize,
    /// Positions of the first row. `None`: a full bank.
    pub starts: Option<std::ops::Range<usize>>,
    /// Slot rows and row bytes of keys and values.
    pub rows: [(usize, usize); 2],
    /// Bytes of one row of queries and of results.
    pub ends: [usize; 2],
    pub picks: Option<(Picks, usize)>,
    pub tree: &'a Tree<'a>,
}

/// The first row of each block. Each block is full.
fn blocks(rows: std::ops::Range<usize>, size: usize) -> Vec<usize> {
    let last = rows.end - size;
    rows.step_by(size).map(|first| first.min(last)).collect()
}

impl Chunk<'_> {
    /// A table row for each block, and the most blocks.
    fn steps(
        &self,
        cores: usize,
        size: usize,
        end: usize,
        row: impl Fn(usize) -> Option<[i32; 4]>,
    ) -> Option<(Vec<i32>, usize)> {
        let of = core_rows(self.batch, cores);
        let of: Vec<_> = of.into_iter().map(|rows| blocks(rows, size)).collect();
        let most = of.iter().map(Vec::len).max()?;
        let row_bytes = STEP_WORDS * size_of::<i32>();
        let mut words = Vec::new();
        for firsts in of {
            for i in 0..most + end {
                let words_of = row(*firsts.get(i).or(firsts.last())?)?;
                words.extend(words_of);
                let next = i32::try_from((i + 1) * row_bytes).ok()?;
                // The row after the last block stops the loop.
                words.extend([0, 0, next, i32::from(i >= firsts.len())]);
            }
        }
        Some((words, most))
    }

    /// Bytes of the large tensors of one pass.
    fn pass_bytes(&self, rows: usize, tiles: usize) -> usize {
        let (lines, some) = (rows * self.heads, tiles * PRODUCT_KEYS);
        let wide = self.out_width.next_multiple_of(PRODUCT_KEYS);
        let sides = 2 - usize::from(self.one_bank);
        let scores = lines * some * (4 * self.k_width.div_ceil(384) + 4 + 2);
        let banks = some * self.kv_heads * 2 * (sides * self.k_width.max(self.out_width) + wide);
        let values = lines * (4 * self.out_width + 4 * wide * some.div_ceil(384));
        scores + banks + values + lines * 2 * self.k_width
    }

    fn mask_bytes(&self) -> usize {
        let keys = self.picks.as_ref().map_or(0, |(p, _)| p.keys);
        keys.next_multiple_of(MASK_KEYS) * 2
    }

    /// Whether to use the loop if it fits.
    pub(crate) fn always(&self) -> bool {
        ChunkTune::at(&self.tree.knobs, plan_target(self.tree, self.batch)).looped() > 1
    }

    /// Kernels with different blocks that fit.
    pub(crate) fn build(&self) -> Vec<Built> {
        let tree = self.tree;
        let tune = ChunkTune::at(&tree.knobs, plan_target(tree, self.batch));
        let cores = pick_cores(self.batch, 1, tune.max_cores());
        let own = self.batch / cores;
        let picked = self.picks.as_ref().map(|(p, _)| p);
        let can_pick = |p: &Picks| {
            (PRODUCT_KEYS..=MOST_PICK_KEYS).contains(&p.keys)
                && p.keys.is_multiple_of(ID_STEP)
                && p.count > 0
                && self.one_bank
        };
        let least = match picked {
            _ if self.always() => 1,
            None => tune.least_rows(),
            Some(_) => tune.pick_rows(),
        };
        if tune.looped() == 0 || self.batch < least.max(2 * cores) || !picked.is_none_or(can_pick) {
            return Vec::new();
        }
        let mut built = Vec::new();
        // The masks do not depend on the blocks.
        let mut masks = None;
        let mut size = own.min(tune.rows());
        let mut next = tune.rows();
        built.extend(self.fit(&tune, cores, size, &mut masks));
        while next >= tune.small_rows().max(2) {
            if next < size {
                size = next;
                built.extend(self.fit(&tune, cores, size, &mut masks));
            }
            next /= 2;
        }
        built
    }

    /// The kernel with the most tiles that fit.
    fn fit(
        &self,
        tune: &ChunkTune,
        cores: usize,
        size: usize,
        masks: &mut Option<&'static str>,
    ) -> Option<Built> {
        let reach = Reach {
            bank: self.bank,
            earlier: (self.window > 0).then_some(self.window),
            batch: self.batch,
            starts: self.starts.clone(),
        };
        let (banks, each) = reach.split(size);
        let near_tiles = match reach.earlier {
            None => self.bank.keys,
            Some(w) => self.bank.keys.min(PRODUCT_KEYS - 1 + w + each),
        };
        let near_tiles = banks * near_tiles.div_ceil(PRODUCT_KEYS);
        let pick_tiles = self
            .picks
            .as_ref()
            .map_or(0, |(p, _)| banks * p.keys.div_ceil(PRODUCT_KEYS));
        let most = near_tiles.min(match pick_tiles {
            0 => tune.products(),
            _ => tune.near_products(),
        });
        let (consts, passes, mask_passes) = self.consts(tune, cores, size)?;
        let most_masks = mask_passes.iter().copied().fold(0, usize::max);
        let mask_passes: Passes = mask_passes.into();
        let mut params = self.params.clone();
        params.extend([
            ("n_cores", cores),
            ("rows", size),
            ("turns_most", tune.turns()),
            ("long_tiles", tune.long_tiles()),
            ("mask_rows", self.mask_block(tune, cores).0),
            ("mask_turns", self.mask_block(tune, cores).1),
            ("passes", passes),
            ("mask_passes", most_masks),
        ]);
        let most = [most, pick_tiles.min(tune.pick_products())];
        let (text, tiles) = self.most_tiles(&params, &consts, size, most)?;
        let rows = core_rows(self.batch, cores);
        let blocks_of: Vec<_> = rows.iter().map(|own| blocks(own.clone(), size)).collect();
        // The loop has one pass more for the last results.
        let runs = reach.passes(cores, |core, start, tiles_of| {
            let mut turns = 1;
            for &first in &blocks_of[core] {
                let near = tiles_of(&(first..first + size)).div_ceil(tiles[0]);
                let place = start + first % reach.slot_rows();
                turns += near.max(self.far_turns(&reach, place, size, tiles[1]));
            }
            turns as f64
        });
        let main = |text| Part {
            text,
            runs: vec![1],
            passes: runs,
        };
        let mut scratch = 0;
        let timed = if self.picks.is_some() {
            let part =
                |part| KERNEL.exact_with(self.tree, &with_tiles(&params, tiles, part), &consts);
            if masks.is_none() {
                *masks = part(1);
            }
            scratch = (self.batch * self.mask_bytes()).div_ceil(size_of::<f32>());
            vec![
                main(part(2)?),
                Part {
                    text: (*masks)?,
                    runs: vec![1],
                    passes: mask_passes,
                },
            ]
        } else {
            vec![main(text)]
        };
        Some(Built {
            text,
            timed: vec![timed],
            scratch,
        })
    }

    /// Runs of a block over its picked tiles.
    fn far_turns(&self, reach: &Reach, first: usize, size: usize, tiles: usize) -> usize {
        let Some((p, _)) = &self.picks else { return 0 };
        let (banks, each) = reach.split(size);
        let keys = p.keys.min((first + each) / p.ratio);
        (banks * keys.div_ceil(PRODUCT_KEYS)).div_ceil(tiles)
    }

    /// The text with the most tiles for the OCM.
    fn most_tiles(
        &self,
        params: &[(&'static str, usize)],
        consts: &Tables,
        size: usize,
        mut tiles: [usize; 2],
    ) -> Option<(&'static str, [usize; 2])> {
        let side = usize::from(tiles[1] > 0);
        while tiles[side] > 0 {
            if self.pass_bytes(size, tiles[0] + tiles[1]) <= OCM_BYTES {
                let p = with_tiles(params, tiles, 0);
                if let Some(text) = KERNEL.exact_with(self.tree, &p, consts) {
                    return Some((text, tiles));
                }
            }
            tiles[side] -= 1;
        }
        None
    }

    /// Rows of a mask group, and groups of a pass.
    fn mask_block(&self, tune: &ChunkTune, cores: usize) -> (usize, usize) {
        let own = self.batch / cores;
        let rows = tune.mask_rows().min(own);
        (rows, tune.mask_turns().min(own / rows))
    }

    fn consts(
        &self,
        tune: &ChunkTune,
        cores: usize,
        size: usize,
    ) -> Option<(Tables, usize, Vec<usize>)> {
        let word = |v: usize| i32::try_from(v).ok();
        let id_bytes = size_of::<u32>();
        // Mask offsets have 7 low zero bits for fp32.
        let (steps, passes) = self.steps(cores, size, 0, |first| {
            let mask = first * self.mask_bytes();
            word(mask)?;
            Some([
                word(first * self.ends[0])?,
                word(first * self.ends[1])?,
                word(first * id_bytes)?,
                (mask as f32).to_bits().cast_signed(),
            ])
        })?;
        let near = tile_table(self.bank, [self.rows[0], self.rows[1], (0, 0)])?;
        let (mask_rows, mask_turns) = self.mask_block(tune, cores);
        let stride = self.picks.as_ref().map_or(0, |(p, _)| p.stride);
        let group = mask_rows * mask_turns;
        let (masks, _) = self.steps(cores, group, 1, |first| {
            Some([
                word(first * stride * id_bytes)?,
                word(first * id_bytes)?,
                word(first * self.mask_bytes())?,
                0,
            ])
        })?;
        let own = core_rows(self.batch, cores);
        let mask_passes = own.into_iter().map(|rows| blocks(rows, group).len());
        let (near, far) = match &self.picks {
            None => (near.clone(), near),
            Some((p, bytes)) => {
                let bank = Bank {
                    slots: self.bank.slots,
                    keys: p.keys,
                    ring: false,
                };
                let far = tile_table(&bank, [(p.keys, *bytes), (0, 0), (0, 0)])?;
                later_tiles(near, far, p.ratio)?
            }
        };
        let consts = vec![
            ("scale", Const::Value(self.scale)),
            ("byte_values", Const::Words(byte_values())),
            ("tile_tbl", Const::Words(near)),
            ("pick_tbl", Const::Words(far)),
            ("step_tbl", Const::Words(steps)),
            ("mask_tbl", Const::Words(masks)),
            ("no_ids", Const::Words(vec![-1; ID_STEP])),
        ];
        Some((consts, passes, mask_passes.collect()))
    }
}

fn with_tiles(
    params: &[(&'static str, usize)],
    tiles: [usize; 2],
    part: usize,
) -> Vec<(&'static str, usize)> {
    let own = [
        ("products", tiles[0]),
        ("pick_products", tiles[1].max(1)),
        ("part", part),
    ];
    [params, &own].concat()
}
