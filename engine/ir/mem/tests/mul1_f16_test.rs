//! The mul1-f16 codebook against FORMAT.md's values, table and K6 tile.

use sha2::{Digest, Sha256};
use tessera_mem::trellis::{Codebook, MUL1_SCALE, form_for, packed};

/// mul1-f16 matches the format's values, table and K6 tile.
#[test]
fn mul1_f16_format() {
    let want = [(0, -510), (1, 95), (0x1234, -85), (0x7FFF, 288)];
    let more = [(0x8000, -128), (0xBEEF, 24), (0xFFFF, -96)];
    for (state, int) in want.into_iter().chain(more) {
        let got = Codebook::Mul1F16.weight_at(state, 0);
        assert_eq!(got, int as f32 * MUL1_SCALE, "{state:#x}");
    }
    let hex = |b: &[u8]| -> String {
        Sha256::digest(b)
            .iter()
            .map(|x| format!("{x:02x}"))
            .collect()
    };
    let mut table = Vec::new();
    for state in 0..=0xFFFF {
        let int = Codebook::Mul1F16.weight_at(state, 0) / MUL1_SCALE;
        table.extend((int as i16).to_le_bytes());
    }
    let sum = "85abd370a7531193db8b9df21a70a0a4dd870464ea74d7f33fff5db3213b929b";
    assert_eq!(hex(&table), sum);
    let tile: Vec<u8> = (0..32 * 6).map(|j| (37 * j + 11) as u8).collect();
    let t = form_for(6, Codebook::Mul1F16)
        .unwrap()
        .unpack_all(&packed(16, 16, 1, &tile));
    let rows: Vec<u8> = (0..256)
        .flat_map(|i| t[i % 16 * 16 + i / 16].to_le_bytes())
        .collect();
    assert_eq!(&hex(&rows)[..16], "8194763e86479b2e");
    assert!(form_for(6, Codebook::Mul1).is_some());
}
