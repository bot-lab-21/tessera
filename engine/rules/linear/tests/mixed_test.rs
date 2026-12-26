//! Packed expert sets and their load widths.

use tessera_graph::DimName::Rows;
use tessera_graph::PathSeg;
use tessera_linear as _;
use tessera_lower::form::{F32_FORM, named};
use tessera_lower::{Compute, Device, Pins, Weight, lower};
use tessera_mem::trellis::alloc_mixed;
use tessera_rule_cases::testing::trellis::{gpu_platform, low, pinned};
use tessera_run::open;
use tessera_run::testing::host;
use tessera_testkit::graphs::picked_trellis;

#[test]
fn picked_device_trips() {
    let g = picked_trellis([4, 2, 256, 128], false, true, 0);
    let load = |arch, form| {
        let gpu = gpu_platform(["rocm", arch, arch], 64, 1e12, [65536; 2], false);
        let plan = low(&g, 1, &pinned(&gpu, Compute::Exact, form));
        let step = plan.steps.iter().find(|s| s.rule == "picked").unwrap();
        (step.kernel.identity(), step.kernel.load(0).unwrap())
    };
    let (scalar, one) = load("gfx1100", "trellis_k2_mul1");
    let (wide, four) = load("gfx950", "trellis_k2_mul1");
    assert_ne!(scalar, wide);
    assert_eq!(one.trips, 256.0);
    assert_eq!(four.trips, 64.0);
    assert_eq!(one.reads, four.reads);
    assert_eq!(load("gfx950", "bf16").1.trips, one.trips);
}

#[test]
fn widened_mixed_loads() {
    let [experts, top_k, inp, out] = [4, 2, 256, 128];
    let g = picked_trellis([experts, top_k, inp, out], false, false, 0);
    let mix = named("trellis_mix").unwrap();
    let widths = vec![2, 3, 2, 4];
    let mut pins = Pins::all(F32_FORM).pin("w", mix);
    std::sync::Arc::make_mut(&mut pins.mixed).insert("w".into(), widths.clone());
    let plan = lower(&g, 0, &[(Rows, 1)], &Device::guess(&host()).pinned(pins)).unwrap();
    let w = (g.weights.iter())
        .position(|w| PathSeg::dotted(&w.path) == "w")
        .unwrap() as u32;
    let slot = plan.weights.iter().find(|l| l.weight == w).unwrap().slot;
    assert_ne!(slot.form.name(), mix.name(), "the host widens the set");
    let (bytes, _) = alloc_mixed(inp as usize, out as usize, 1, &widths);
    let mut runner = open(plan, &host()).unwrap();
    runner.load_weight(w, &Weight::Packed(mix, bytes)).unwrap();
}
