//! Row sets: a routed down projection as input rows.

#[cfg(test)]
mod rowset_test;

use super::*;

/// Header side: input rows, a width pattern a matrix.
pub const ROW_SIDE: u32 = 3;

/// Side flag: a tile holds sixteen runs of sixteen columns.
pub const ROW_MAP: u32 = 1 << 16;

/// A matrix's pattern bytes: each row's start and width.
pub const ROW_PATTERN: usize = 8 * ENTRY;

/// Expands `$each` over the row layout's shared functions.
// Bodies use only kernel operations. Strings name kernel helpers.
#[macro_export]
macro_rules! trellis_row_fns {
    ($each:ident) => {
        $each! {
            /// The tile of coded column `col` in its row.
            "trellis_row_tile"
            fn row_tile(out: u32, side: u32, col: u32) -> u32 {
                if (side & 0x10000) != 0 {
                    (out / 2048) * ((col / 16) % 8) + col / 2048
                } else {
                    col / 256
                }
            }

            /// Stream position of coded column `col` in its tile.
            "trellis_row_slot"
            fn row_slot(side: u32, col: u32) -> u32 {
                if (side & 0x10000) != 0 {
                    16 * ((col / 128) % 16) + col % 16
                } else {
                    col % 256
                }
            }

            /// The coded column at stream position `j` of `tile`.
            "trellis_row_col"
            fn row_col(out: u32, side: u32, tile: u32, j: u32) -> u32 {
                let q = out / 2048;
                if (side & 0x10000) != 0 {
                    128 * (16 * (tile % q) + j / 16) + 16 * (tile / q) + j % 16
                } else {
                    256 * tile + j
                }
            }

            /// The pattern entry of `row` in `matrix`.
            "trellis_row_entry"
            fn row_entry(matrix: u32, row: u32) -> u32 {
                matrix * 128 + row % 128
            }

            /// The byte of `tile` of `row`, from its matrix's start.
            "trellis_row_byte"
            fn row_byte(block: u32, start: u32, k: u32, row: u32, tile: u32) -> u64 {
                (row / 128) as u64 * block as u64 + (start + tile * 32 * k) as u64
            }
        }
    };
}

crate::trellis_row_fns!(host_fns);

/// Input rows of tiles: a width for each row.
pub struct TrellisRows {
    pub name: &'static str,
    pub codebook: Codebook,
}

/// Where a row set's parts start, in bytes.
pub struct RowParts {
    /// Each matrix's first row. Its blocks follow one another.
    pub matrices: Vec<usize>,
    /// The exact rows' ids, a u32 each.
    pub ids: usize,
    /// The exact rows' residuals, `out` f16 each.
    pub residual: usize,
}

/// A row set's shape and tables, checked.
struct RowSet {
    shape: Shape,
    /// Each matrix's first byte, and a block's bytes.
    at: Vec<(usize, usize)>,
    /// Exact rows before each matrix, then their total.
    first: Vec<usize>,
    ids: usize,
    residual: usize,
}

/// The patterns' start, after the matrix table.
fn patterns(matrices: usize) -> usize {
    MIX_TABLE + MIX_ROW * matrices
}

/// Starts of the exact counts, ids, residuals and bodies.
fn sections(matrices: usize, exact: usize, out: usize) -> [usize; 4] {
    let counts = patterns(matrices) + ROW_PATTERN * matrices;
    if exact == 0 {
        return [counts, counts, counts, counts.next_multiple_of(16)];
    }
    let ids = counts + 4 * (matrices + 1);
    let residual = (ids + 4 * exact).next_multiple_of(16);
    let body = (residual + 2 * exact * out).next_multiple_of(16);
    [counts, ids, residual, body]
}

/// Bytes a row takes for each bit of width.
fn unit(out: usize) -> usize {
    (out / 256) * 32
}

/// The f16 at byte `at`, widened.
fn half(bytes: &[u8], at: usize) -> f32 {
    F16(u16::from_le_bytes([bytes[at], bytes[at + 1]])).to_f32()
}

/// Code `j` of a tile `k4 / 4` bits wide.
fn code_wide(book: Codebook, k4: u32, tile: &[u8], j: u32) -> f32 {
    let (bits, group) = (book.state_bits(), book.group());
    // `start`, with the width a table gave.
    let first = (k4 * group / 4 * (j / group + 1) + 64 * k4 - bits) % (64 * k4);
    let state = window(k4, tile, first) >> (32 - bits);
    book.weight_at(state, if group > 1 { j % group } else { 0 })
}

impl RowSet {
    /// The tables, if `bytes` hold a valid row set.
    fn read(book: Codebook, bytes: &[u8]) -> Option<Self> {
        let shape = Shape::read_checked(bytes)?;
        let matrices = read_u32(bytes, HEAD)? as usize;
        let exact = read_u32(bytes, HEAD + 4)? as usize;
        let step = match shape.side {
            ROW_SIDE => 256,
            s if s == (ROW_SIDE | ROW_MAP) => 2048,
            _ => return None,
        };
        let whole = |n: usize, by: usize| n > 0 && n.is_multiple_of(by);
        (matrices > 0 && whole(shape.inp, ENTRY) && whole(shape.out, step)).then_some(())?;
        let tables = matrices.checked_mul(MIX_ROW + ROW_PATTERN)?;
        let held = exact.checked_mul(shape.out)?.checked_mul(2)?;
        (tables <= bytes.len() && held <= bytes.len()).then_some(())?;
        let [counts, ids, residual, body] = sections(matrices, exact, shape.out);
        (body <= bytes.len()).then_some(())?;
        let mut at = Vec::with_capacity(matrices);
        for m in 0..matrices {
            // A block's rows follow one another.
            let mut next = 0usize;
            for row in 0..ENTRY {
                let entry = patterns(matrices) + ROW_PATTERN * m + 8 * row;
                let (start, k) = (read_u32(bytes, entry)?, read_u32(bytes, entry + 4)?);
                form_for(k, book)?;
                (start as usize == next).then_some(())?;
                next += unit(shape.out) * k as usize;
            }
            let entry = MIX_TABLE + MIX_ROW * m;
            let (lo, hi) = (read_u32(bytes, entry)?, read_u32(bytes, entry + 4)?);
            (read_u32(bytes, entry + 8)? as usize == next).then_some(())?;
            let offset = usize::try_from(u64::from(lo) | u64::from(hi) << 32).ok()?;
            let end = offset.checked_add(next.checked_mul(shape.inp / ENTRY)?)?;
            (offset >= body && offset.is_multiple_of(16) && end <= bytes.len()).then_some(())?;
            at.push((offset, next));
        }
        let mut first = vec![0; matrices + 1];
        if exact > 0 {
            for (m, f) in first.iter_mut().enumerate() {
                *f = read_u32(bytes, counts + 4 * m)? as usize;
            }
            (first[0] == 0 && first[matrices] == exact && first.is_sorted()).then_some(())?;
        }
        let set = Self {
            shape,
            at,
            first,
            ids,
            residual,
        };
        // Ids rise inside a matrix.
        for m in 0..matrices {
            let rows: Vec<usize> = set.exact(bytes, m).map(|x| x.0).collect();
            let rising = rows.windows(2).all(|w| w[0] < w[1]);
            (rising && rows.last().is_none_or(|id| *id < set.shape.inp)).then_some(())?;
        }
        Some(set)
    }

    /// The set's matrix count.
    fn matrices(&self) -> usize {
        self.first.len() - 1
    }

    /// Elements of all its matrices.
    fn elements(&self) -> usize {
        self.matrices() * self.shape.inp * self.shape.out
    }

    /// The first byte and width of `row` of matrix `m`.
    fn row(&self, bytes: &[u8], m: usize, row: usize) -> (usize, usize) {
        let [m32, row32] = [m, row].map(|v| v as u32);
        let entry = patterns(self.matrices()) + 8 * row_entry(m32, row32) as usize;
        let word = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().expect("4 bytes"));
        let (start, k) = (word(entry), word(entry + 4));
        let (at, block) = self.at[m];
        let from = row_byte(block as u32, start, k, row32, 0) as usize;
        (at + from, k as usize)
    }

    /// Matrix `m`'s exact rows: each id and residual start.
    fn exact(&self, bytes: &[u8], m: usize) -> impl Iterator<Item = (usize, usize)> {
        (self.first[m]..self.first[m + 1]).map(move |x| {
            let at = self.ids + 4 * x;
            let id = u32::from_le_bytes(bytes[at..at + 4].try_into().expect("4 bytes"));
            (id as usize, self.residual + 2 * x * self.shape.out)
        })
    }

    /// `T[row][col]` of matrix `m`, residual included.
    fn value(&self, book: Codebook, bytes: &[u8], [m, row, col]: [usize; 3]) -> f32 {
        let (at, k) = self.row(bytes, m, row);
        let (side, [out, c]) = (self.shape.side, [self.shape.out, col].map(|v| v as u32));
        let tile = at + row_tile(out, side, c) as usize * 32 * k;
        let codes = &bytes[tile..tile + 32 * k];
        let code = code_wide(book, 4 * k as u32, codes, row_slot(side, c));
        let found = self.exact(bytes, m).find(|x| x.0 == row);
        code + found.map_or(0.0, |x| half(bytes, x.1 + 2 * col))
    }

    /// `T[row]` of matrix `m` into `dst`, residual included.
    fn coded(&self, book: Codebook, bytes: &[u8], [m, row]: [usize; 2], dst: &mut [f32]) {
        let (at, k) = self.row(bytes, m, row);
        let (side, out, group) = (self.shape.side, self.shape.out as u32, book.group());
        for tile in 0..self.shape.out / 256 {
            let codes = &bytes[at + tile * 32 * k..at + (tile + 1) * 32 * k];
            let w = stream(4 * k, group as usize, codes, |s, sub| {
                book.weight_at(s, sub)
            });
            for (j, v) in w.iter().enumerate() {
                dst[row_col(out, side, tile as u32, j as u32) as usize] = *v;
            }
        }
        if let Some((_, from)) = self.exact(bytes, m).find(|x| x.0 == row) {
            for (n, v) in dst.iter_mut().enumerate() {
                *v += half(bytes, from + 2 * n);
            }
        }
    }

    /// A set of some matrices and whole blocks of rows.
    fn part(&self, bytes: &[u8], [mf, mc]: [usize; 2], [rf, rc]: [usize; 2]) -> Vec<u8> {
        let out = self.shape.out;
        let mut widths = Vec::with_capacity(ENTRY * mc);
        let (mut exact, mut kept) = (Vec::new(), Vec::new());
        for m in mf..mf + mc {
            widths.extend((0..ENTRY).map(|row| self.row(bytes, m, row).1 as u32));
            let before = kept.len();
            kept.extend(
                self.exact(bytes, m)
                    .filter(|x| (rf..rf + rc).contains(&x.0)),
            );
            exact.push((kept.len() - before) as u32);
        }
        let (mut buf, parts) = alloc_rows([rc, out], self.shape.side, &widths, &exact);
        for (to, m) in parts.matrices.iter().zip(mf..) {
            let (at, block) = self.at[m];
            let (from, len) = (at + rf / ENTRY * block, rc / ENTRY * block);
            buf[*to..to + len].copy_from_slice(&bytes[from..from + len]);
        }
        for (x, (id, at)) in kept.into_iter().enumerate() {
            let to = parts.ids + 4 * x;
            buf[to..to + 4].copy_from_slice(&((id - rf) as u32).to_le_bytes());
            let to = parts.residual + 2 * out * x;
            buf[to..to + 2 * out].copy_from_slice(&bytes[at..at + 2 * out]);
        }
        buf
    }
}

impl TrellisRows {
    /// Matrix `m`'s rows: `suh[c] (H T_r)[c] svh[r]`.
    pub fn decode(&self, bytes: &[u8], m: usize, [suh, svh]: [&[f32]; 2]) -> Option<Vec<f32>> {
        let set = RowSet::read(self.codebook, bytes)?;
        let (inp, out) = (set.shape.inp, set.shape.out);
        (m < set.matrices() && suh.len() == out && svh.len() == inp).then_some(())?;
        let mut rows = vec![0.0; inp * out];
        spread(&mut rows, out, |row, dst| {
            set.coded(self.codebook, bytes, [m, row], dst);
            for block in 0..out / ENTRY {
                hadamard(dst, ENTRY * block, 1);
            }
            for (o, s) in dst.iter_mut().zip(suh) {
                *o *= *s * svh[row];
            }
        });
        Some(rows)
    }
}

impl Form for TrellisRows {
    coded_form!(base);
    /// A set's whole matrices, or whole blocks of rows.
    fn shares(&self, shape: &[usize], axis: usize, count: usize) -> bool {
        (axis == 0 && shape.len() > 2) || (axis + 1 == shape.len() && count.is_multiple_of(ENTRY))
    }
    /// An upper bound: 8-bit codes, every row exact.
    fn bytes(&self, elements: usize) -> usize {
        let each = MIX_ROW + ROW_PATTERN + 4;
        let tables = each * (elements / 32768 + 1) + 4 * (elements / 256 + 1);
        (MIX_TABLE + tables).next_multiple_of(16) + 3 * elements + 32
    }
    fn checks_bytes(&self) -> bool {
        true
    }
    fn count(&self, bytes: &[u8]) -> Option<usize> {
        Some(RowSet::read(self.codebook, bytes)?.elements())
    }
    fn fits_size(&self, elements: usize, bytes: usize) -> bool {
        let min = MIX_TABLE.next_multiple_of(16) + elements / 8;
        bytes >= min && bytes <= self.bytes(elements)
    }
    fn fits_shape(&self, shape: &[usize], bytes: &[u8]) -> bool {
        let (count, out, inp) = match *shape {
            [count, out, inp] => (count, out, inp),
            [out, inp] => (1, out, inp),
            _ => return false,
        };
        let set = RowSet::read(self.codebook, bytes);
        set.is_some_and(|s| (s.matrices(), s.shape.out, s.shape.inp) == (count, out, inp))
    }
    fn fits(&self, elements: usize, bytes: &[u8]) -> bool {
        self.fits_size(elements, bytes.len()) && self.count(bytes) == Some(elements)
    }
    fn offset(&self, index: usize) -> usize {
        if index == 0 { 0 } else { self.bytes(index) }
    }
    /// At the nominal four bits a code.
    fn elements(&self, offset: usize) -> usize {
        offset.saturating_sub(MIX_TABLE.next_multiple_of(16)) * 2
    }
    fn element_bytes(&self) -> f64 {
        0.5
    }
    /// Random codes: the codebook's widths in turn, by row.
    fn draw(&self, shape: &[usize], word: &mut dyn FnMut() -> u32) -> Option<Vec<u8>> {
        let ([count, out, inp], _) = draw_dims(shape, word)?;
        let whole = |n: usize, by: usize| n > 0 && n.is_multiple_of(by);
        (count > 0 && whole(inp, ENTRY) && whole(out, 256)).then_some(())?;
        let map = if out.is_multiple_of(2048) { ROW_MAP } else { 0 };
        let known: Vec<u32> = (1..=8)
            .filter(|k| form_for(*k, self.codebook).is_some())
            .collect();
        (!known.is_empty()).then_some(())?;
        let widths: Vec<u32> = (0..count * ENTRY)
            .map(|row| known[row % known.len()])
            .collect();
        Some(drawn_rows([inp, out], ROW_SIDE | map, &widths, word))
    }
    fn unpack(&self, bytes: &[u8], index: usize) -> f32 {
        let set = RowSet::read(self.codebook, bytes).expect("a row set");
        let (col, row) = (index / set.shape.inp, index % set.shape.inp);
        let at = [col / set.shape.out, row, col % set.shape.out];
        set.value(self.codebook, bytes, at)
    }
    fn unpack_all(&self, bytes: &[u8]) -> Vec<f32> {
        let set = RowSet::read(self.codebook, bytes).expect("a row set");
        let (inp, out) = (set.shape.inp, set.shape.out);
        let mut t = vec![0.0; set.elements()];
        spread(&mut t, inp * out, |m, piece| {
            let mut values = vec![0.0; out];
            for row in 0..inp {
                set.coded(self.codebook, bytes, [m, row], &mut values);
                for (n, v) in values.iter().enumerate() {
                    piece[n * inp + row] = *v;
                }
            }
        });
        t
    }
    /// Whole matrices of a set, or whole blocks of rows.
    fn share(
        &self,
        bytes: &[u8],
        [outer, _, inner]: [usize; 3],
        [first, count]: [usize; 2],
    ) -> Option<Vec<u8>> {
        let set = RowSet::read(self.codebook, bytes)?;
        let (inp, out, held) = (set.shape.inp, set.shape.out, set.matrices());
        let end = first.checked_add(count).filter(|_| count > 0)?;
        if (outer, inner) == (1, inp * out) {
            return (end <= held).then(|| set.part(bytes, [first, count], [0, inp]));
        }
        let blocks = first.is_multiple_of(ENTRY) && count.is_multiple_of(ENTRY);
        let rows = (outer, inner) == (held * out, 1) && blocks && end <= inp;
        rows.then(|| set.part(bytes, [0, held], [first, count]))
    }
}

/// The coded column at stream position `j` of `tile`.
pub fn row_column(out: usize, side: u32, tile: usize, j: usize) -> usize {
    let [out, tile, j] = [out, tile, j].map(|v| v as u32);
    row_col(out, side, tile, j) as usize
}

/// A row set's buffer and where its parts start.
// `widths`: 128 for each matrix. `exact`: each matrix's exact rows.
pub fn alloc_rows(
    [inp, out]: [usize; 2],
    side: u32,
    widths: &[u32],
    exact: &[u32],
) -> (Vec<u8>, RowParts) {
    assert!(inp > 0 && inp.is_multiple_of(ENTRY), "rows in blocks");
    assert!(widths.len().is_multiple_of(ENTRY), "a width each block row");
    let held = widths.len() / ENTRY;
    assert!(exact.is_empty() || exact.len() == held, "exact rows");
    let total: usize = exact.iter().map(|n| *n as usize).sum();
    let [counts, ids, residual, body] = sections(held, total, out);
    let bits: usize = widths.iter().map(|k| *k as usize).sum();
    let codes = inp / ENTRY * unit(out) * bits;
    let mut bytes = alloc_packed(inp, out, side, body + codes - HEAD);
    bytes[HEAD..HEAD + 4].copy_from_slice(&(held as u32).to_le_bytes());
    bytes[HEAD + 4..HEAD + 8].copy_from_slice(&(total as u32).to_le_bytes());
    let (mut at, mut matrices) = (body, Vec::with_capacity(held));
    for (m, pattern) in widths.chunks(ENTRY).enumerate() {
        let mut next = 0usize;
        for (row, k) in pattern.iter().enumerate() {
            let entry = patterns(held) + ROW_PATTERN * m + 8 * row;
            let start = u32::try_from(next).expect("a block under 4 GiB");
            bytes[entry..entry + 4].copy_from_slice(&start.to_le_bytes());
            bytes[entry + 4..entry + 8].copy_from_slice(&k.to_le_bytes());
            next += unit(out) * *k as usize;
        }
        let block = u32::try_from(next).expect("a block under 4 GiB");
        let entry = MIX_TABLE + MIX_ROW * m;
        bytes[entry..entry + 8].copy_from_slice(&(at as u64).to_le_bytes());
        bytes[entry + 8..entry + 12].copy_from_slice(&block.to_le_bytes());
        matrices.push(at);
        at += inp / ENTRY * next;
    }
    if total > 0 {
        let mut before = 0u32;
        for (m, n) in exact.iter().chain(&[0u32]).enumerate() {
            let at = counts + 4 * m;
            bytes[at..at + 4].copy_from_slice(&before.to_le_bytes());
            before += n;
        }
    }
    let parts = RowParts {
        matrices,
        ids,
        residual,
    };
    (bytes, parts)
}

/// Byte size of a row set with `exact` exact rows.
fn rowset_bytes([inp, out]: [usize; 2], widths: &[u32], exact: usize) -> usize {
    let body = sections(widths.len() / ENTRY, exact, out)[3];
    let bits: usize = widths.iter().map(|k| *k as usize).sum();
    body + inp / ENTRY * unit(out) * bits
}

/// Opens a row set's size table.
pub const ROW_TABLE: u32 = u32::MAX;

/// Sizes any cut: patterns, running exact counts, ids.
pub fn row_table(widths: &[u32], first: &[u32], ids: &[u32]) -> Vec<u32> {
    let held = (widths.len() / ENTRY) as u32;
    [&[ROW_TABLE, held], widths, first, ids].concat()
}

/// Bytes of `table`'s matrices `m` cut to rows `r`.
pub fn table_bytes(
    table: &[u32],
    [m_first, m_count]: [usize; 2],
    [r_first, r_count]: [usize; 2],
    out: usize,
) -> Option<usize> {
    let (held, rest) = table.get(1..)?.split_first()?;
    let (widths, rest) = rest.split_at_checked(*held as usize * ENTRY)?;
    let (first, ids) = rest.split_at_checked(*held as usize + 1)?;
    let m_end = m_first.checked_add(m_count)?;
    let picked = widths.get(m_first * ENTRY..m_end * ENTRY)?;
    let own = ids.get(*first.get(m_first)? as usize..*first.get(m_end)? as usize)?;
    let rows = r_first..r_first.checked_add(r_count)?;
    let exact = own.iter().filter(|id| rows.contains(&(**id as usize)));
    Some(rowset_bytes([r_count, out], picked, exact.count()))
}

/// A row set of codes from `word`, no exact rows.
fn drawn_rows(
    [inp, out]: [usize; 2],
    side: u32,
    widths: &[u32],
    word: &mut dyn FnMut() -> u32,
) -> Vec<u8> {
    let (mut bytes, parts) = alloc_rows([inp, out], side, widths, &[]);
    bytes[parts.matrices[0]..].fill_with(|| word() as u8);
    bytes
}

/// The row-set forms for `$each`, each with its `form_kind`.
#[macro_export]
macro_rules! trellis_rowsets {
    ($each:ident) => {
        $each! {
            (Mul1, "_mul1", TRELLIS_ROWS_MUL1, 72),
        }
    };
}

macro_rules! define_rowsets {
    ($(($book:ident, $suffix:literal, $rows:ident, $kind:literal),)*) => {
        $(
            #[doc = concat!("exlr8 input rows, a width a row, ", stringify!($book), ".")]
            pub const $rows: TrellisRows = TrellisRows {
                name: concat!("trellis_rows", $suffix),
                codebook: Codebook::$book,
            };
            form!(concat!("trellis_rows", $suffix) => $rows);
        )*

        /// The row-set form in `codebook`.
        pub fn rows_for(codebook: Codebook) -> Option<&'static TrellisRows> {
            match codebook {
                $(Codebook::$book => Some(&$rows),)*
                _ => None,
            }
        }
    };
}

crate::trellis_rowsets!(define_rowsets);
