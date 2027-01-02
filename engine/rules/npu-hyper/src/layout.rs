//! Cores, tiles, loops and constants of the kernels.

use tessera_ax8860_axk::{AxKernel, Axk, Const, KeptKernel, KeptOut};
use tessera_composites::hyper::{Gates, Squash};
use tessera_lower::Tree;

/// Cores of the device.
const CORES: usize = 4;
/// Elements of a full beat pair.
pub(crate) const STEP: usize = 16;
/// Words in a line of the step table.
const WORDS: usize = 8;

pub type Params = Vec<(&'static str, usize)>;
pub type Consts = Vec<(&'static str, Const)>;

/// The knobs of a kernel that splits rows or columns.
pub struct Limits {
    pub tile_n: usize,
    pub tile_m: usize,
    pub column_rows: usize,
    pub max_cores: usize,
}

/// Table lines: byte offsets, next line, two end flags.
fn steps(rows: usize, cores: usize, tile_m: usize, strides: &[usize]) -> Option<Vec<i32>> {
    let least = rows / cores / tile_m;
    let most = rows.div_ceil(cores) / tile_m;
    let mut words = Vec::with_capacity((most + 1) * WORDS);
    for pass in 0..=most {
        let mut line = [0; WORDS];
        for (word, stride) in line.iter_mut().zip(strides) {
            *word = (pass * tile_m).checked_mul(*stride)?;
        }
        line[5] = (pass + 1) * size_of::<[i32; WORDS]>();
        line[6] = usize::from(pass >= least);
        line[7] = usize::from(pass > least);
        for word in line {
            words.push(i32::try_from(word).ok()?);
        }
    }
    Some(words)
}

/// The text with the largest blocks, and its passes.
pub(crate) fn largest(
    kernel: &Axk,
    tree: &Tree,
    (params, consts): (&Params, &Consts),
    [rows, cores]: [usize; 2],
    tile_m: usize,
    strides: &[usize],
) -> Option<(&'static str, usize)> {
    let own = rows.div_ceil(cores);
    let mut tile_m = tile_m.min(own);
    while tile_m > 0 {
        let passes = own / tile_m;
        let mut consts = consts.clone();
        if passes > 1 {
            let words = steps(rows, cores, tile_m, strides)?;
            consts.push(("step_words", Const::Words(words)));
        }
        let params = [&params[..], &[("tile_m", tile_m)]].concat();
        if let Some(text) = kernel.exact_with(tree, &params, &consts) {
            return Some((text, passes.max(1)));
        }
        tile_m /= 2;
    }
    None
}

/// A kernel that runs its equal blocks `passes` times.
pub(crate) fn looped(base: AxKernel, passes: usize) -> KeptKernel {
    KeptKernel {
        base,
        kept_out: KeptOut::None,
        skip_tail: 0,
        passes,
        commit_text: None,
    }
}

/// The text with the largest tiles, and its passes.
pub fn fit(
    kernel: &Axk,
    tree: &Tree,
    [rows, n]: [usize; 2],
    (mut params, consts): (Params, Consts),
    limits: &Limits,
    full_rows: bool,
    strides: &[usize],
) -> Option<(&'static str, usize)> {
    let many = limits.max_cores >= CORES;
    let by_columns = many && !full_rows && rows < limits.column_rows && n >= CORES * STEP;
    let cores = if by_columns || (many && rows >= CORES) {
        CORES
    } else {
        1
    };
    let (columns, row_cores) = match by_columns {
        true => (n / cores / STEP * STEP, 1),
        false => (n.next_multiple_of(STEP), cores),
    };
    params.extend([
        ("n_cores", cores),
        ("rows", rows),
        ("n", n),
        ("by_columns", usize::from(by_columns)),
    ]);
    let least = if full_rows { columns } else { STEP };
    let mut tile = match full_rows {
        true => columns,
        false => limits.tile_n.min(columns).next_multiple_of(STEP),
    };
    while tile >= least {
        let all = [&params[..], &[("tile_n", tile)]].concat();
        let split = [rows, row_cores];
        let built = largest(kernel, tree, (&all, &consts), split, limits.tile_m, strides);
        if built.is_some() {
            return built;
        }
        tile = tile / 2 / STEP * STEP;
    }
    None
}

/// Constants of `mag * sigmoid(rate * x) + shift`.
pub(crate) fn squash_consts(squash: Squash) -> Consts {
    vec![
        (
            "log_rate",
            Const::Value(-squash.rate * std::f32::consts::LOG2_E),
        ),
        ("mag", Const::Value(squash.mag)),
        ("shift", Const::Value(squash.shift)),
    ]
}

/// Parameters and constants that read `gates`.
pub(crate) fn gate_params(gates: &Gates) -> (Params, Consts) {
    let params = vec![
        ("stride", gates.stride),
        ("start", gates.start),
        ("sigmoid", usize::from(gates.squash.is_some())),
    ];
    (params, gates.squash.map(squash_consts).unwrap_or_default())
}
