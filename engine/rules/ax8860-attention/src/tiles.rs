//! The table of the 128-key tiles that `tiles.axk` loops over.

use crate::PRODUCT_KEYS;

/// Larger than each position. Its words are exact in fp32.
const FAR: f32 = 33_554_432.0;

/// A kept bank of keys.
pub(crate) struct Bank {
    pub slots: usize,
    /// Rows of a slot that can have keys.
    pub keys: usize,
    pub ring: bool,
}

/// `rows` has the slot rows and row bytes.
pub(crate) fn tile_table(bank: &Bank, rows: [(usize, usize); 3]) -> Option<Vec<i32>> {
    let per_slot = bank.keys.div_ceil(PRODUCT_KEYS);
    let bits = |v: usize| i32::try_from((v as f32).to_bits()).ok();
    let tiles = bank.slots * per_slot;
    // The kernel keeps a tile number in 16 bits.
    u16::try_from(tiles.next_multiple_of(8)).ok()?;
    let mut words = Vec::new();
    for slot in 0..bank.slots {
        for tile in 0..per_slot {
            let new = tile * PRODUCT_KEYS;
            let first = new.min(bank.keys.saturating_sub(PRODUCT_KEYS));
            for (stride, bytes) in rows {
                let at = (slot * stride + first).checked_mul(bytes)?;
                words.push(i32::try_from(at).ok()?);
            }
            words.extend([
                bits(first)?,
                bits(slot)?,
                bits(new)?,
                bits(PRODUCT_KEYS.min(bank.keys - new))?,
                0,
            ]);
        }
    }
    // The keys of an end row are out of range.
    let first = if bank.ring { -FAR } else { FAR };
    let end = [
        0,
        0,
        0,
        first.to_bits() as i32,
        0,
        FAR.to_bits() as i32,
        0,
        1,
    ];
    words.resize((tiles.next_multiple_of(8) + 1) * end.len(), 0);
    for row in words.chunks_mut(end.len()).skip(tiles) {
        row.copy_from_slice(&end);
    }
    Some(words)
}
