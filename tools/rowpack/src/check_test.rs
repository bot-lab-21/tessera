use crate::check::{Rows, live_codes};
use tessera_mem::trellis::{self, Codebook, ROW_MAP, ROW_SIDE};

const OUT: usize = 2048;
const ROWS: usize = 256;

/// The check's own decode agrees with the engine's, both orders.
#[test]
fn decode_agrees() {
    let pattern: Vec<u32> = (0..128).map(|p| 2 + p % 5).collect();
    let widths: Vec<u8> = (0..ROWS).map(|r| pattern[r % 128] as u8).collect();
    let columns: Vec<f32> = (0..OUT).map(|c| [1.25, -0.5, 2.0][c % 3]).collect();
    let rows: Vec<f32> = (0..ROWS).map(|r| 0.25 + r as f32 / 64.0).collect();
    let exact = [3i64, 200];
    // Each F16 bit pattern with its value.
    let halves = [(0x3C00u16, 1.0f32), (0xBC00, -1.0), (0x3800, 0.5), (0, 0.0)];
    let residual: Vec<f32> = (0..2 * OUT).map(|n| halves[n % 4].1).collect();
    let form = trellis::rows_for(Codebook::Mul1).unwrap();
    for flag in [0, ROW_MAP] {
        let side = ROW_SIDE | flag;
        let (mut set, parts) = trellis::alloc_rows([ROWS, OUT], side, &pattern, &[2]);
        let mut codes = vec![Vec::new(); 7];
        let mut at = parts.matrices[0];
        for k in &widths {
            let bytes = OUT / 256 * 32 * usize::from(*k);
            let row: Vec<u8> = (at..at + bytes).map(|i| (i * 131 % 251) as u8).collect();
            set[at..at + bytes].copy_from_slice(&row);
            codes[usize::from(*k)].extend(row);
            at += bytes;
        }
        for (x, id) in exact.iter().enumerate() {
            set[parts.ids + 4 * x..][..4].copy_from_slice(&(*id as u32).to_le_bytes());
        }
        for n in 0..2 * OUT {
            let bits = halves[n % 4].0.to_le_bytes();
            set[parts.residual + 2 * n..][..2].copy_from_slice(&bits);
        }
        let map: Vec<i64> = (0..OUT)
            .map(|n| trellis::row_column(OUT, side, n / 256, n % 256) as i64)
            .collect();
        let own = Rows {
            hidden: OUT,
            widths: &widths,
            codes: &codes,
            map: &map,
            exact: &exact,
            residual: &residual,
            scales: [&columns, &rows],
        };
        let engine = form.decode(&set, 0, [&columns, &rows]).unwrap();
        let (own, peak) = (
            own.decoded(),
            engine.iter().fold(0f32, |m, v| m.max(v.abs())),
        );
        let off = own.iter().zip(&engine).map(|(a, b)| (a - b).abs());
        assert!(
            off.fold(0f32, f32::max) <= 1e-5 * peak && peak > 1.0,
            "{flag}"
        );
    }
}

/// A coded shared tensor with no live byte is refused.
#[test]
fn zero_shared_refused() {
    let name = "model.layers.3.mlp.shared_experts.down_proj.weight";
    let why = live_codes(name, &[0, 0, 0]).unwrap_err();
    assert!(why.contains("all zeros") && why.contains(name), "{why}");
    assert!(live_codes(name, &[0, 1, 0]).is_ok());
}
