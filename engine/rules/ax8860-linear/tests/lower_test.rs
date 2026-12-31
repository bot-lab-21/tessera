use ax_sim::timing::{Costs, simulate};
use ax_tinyc::asm::write_axmodel;
use ax_tinyc::compile::{Format, MatMul};
use tessera_ax8860_axk::testutil::{Parity, bf16_pins};
use tessera_ax8860_linear::{monokernel::*, pack::*, tiling::*};
use tessera_graph::{Dim, DimName::Rows};
use tessera_testkit::graphs::chain;

fn noise(n: usize, mut seed: u32) -> Vec<f32> {
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        out.push((seed >> 8) as f32 / (1 << 23) as f32 - 1.0);
    }
    out
}

#[test]
fn lowered_kernels_multiply() {
    // The second product goes back to `k` outputs.
    for (m, k, n) in [(1, 2048, 1024), (5, 528, 400), (48, 8192, 144)] {
        let g = chain(&[Dim::bounded(Rows, 64)], k, n, 1);
        let mut parity = Parity::new(&g, bf16_pins());
        let x = parity.inputs(&[(Rows, m)]);
        let error = parity.step(&[(Rows, m)], &x, &["ax8860_matmul"; 2]);
        assert!(error < 4e-3, "{m}x{k}x{n}: {error}");
    }
}

#[test]
fn stitches_two_stages() {
    let w = noise(128, 3);
    assert!(sqnr_db(&w, &unpack_w4_s4(&pack_w4_s4(&w, 4, 32).unwrap())) > 18.0);
    let (_, table, _) = pack_code2(&w, 4, 32, [-3, -1, 1, 3]).unwrap();
    let matmul = MatMul {
        cores: 4,
        batch: 64,
        inputs: 2048,
        outputs: 4096,
        format: Format::S8 { scale: 1.0 },
        codes: Some(table),
    };
    let total = |m| {
        simulate(&write_axmodel(m).unwrap(), &Costs::AX8860P)
            .unwrap()
            .total
    };
    let stages = ["gate", "up"].map(|name| StageSpec {
        name: name.into(),
        input: "x".into(),
        weight: format!("w_{name}"),
        output: format!("y_{name}"),
        matmul,
    });
    let both = stitch_monokernel("gate_up", &stages).unwrap();
    // One launch, not two.
    assert!(total(&both) < 2.0 * total(&matmul.module().unwrap()) - 80_000.0);
    assert_eq!(split_batches(130, 2048, 4096, 1).unwrap().len(), 4);
}
