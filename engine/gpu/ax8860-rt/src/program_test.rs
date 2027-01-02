use crate::driver::{Driver, KernelHandle, simulate};
use crate::line::Stops;
use crate::program::{Shot, ShotModel, layout};
use crate::session::Entry;
use npu_tinyc::compile::Source;
use std::sync::Arc;

/// A kernel that applies `op` to its input twice.
pub(crate) fn with_itself(op: &str) -> String {
    format!(
        "kernel {op}\ncores 4\ninput x bf16[4, 64]\noutput y bf16[4, 64]\n\
         segment {{\n a = load x[core, :]\n y[core, :] = store teng.{op}(a, a)\n}}\n"
    )
}

/// A kernel that fills the on-chip memory.
pub(crate) fn large(name: &str) -> String {
    let text = format!("kernel {name}\nprogram_bytes 8192");
    with_itself("mul")
        .replace("kernel mul", &text)
        .replace("segment {", "segment {\nbuffer most u8[7000000]")
}

/// Verifies cache miss, hit, and corrupt-entry rebuild.
pub(crate) fn compile_roundtrip(drv: &Driver, text: &str, tag: &str) -> KernelHandle {
    let dir = tessera_testkit::Scratch::new(tag);
    let at = dir.join("k.axmodel");
    let save = |p: &std::path::Path, b: &[u8]| std::fs::write(p, b);
    let miss = crate::compile_cached(drv, text, Some(&at), save).unwrap();
    let hit = crate::compile_cached(drv, text, Some(&at), |_, _| panic!("hit")).unwrap();
    std::fs::write(&at, b"bad").unwrap();
    let fix = crate::compile_cached(drv, text, Some(&at), save).unwrap();
    assert!(drv.kernel_source(&miss).is_some() && drv.kernel_source(&hit).is_some());
    assert!(drv.kernel_source(&fix).is_some());
    hit
}

#[test]
fn layers_share_kernels() {
    let layers = [4, 1, 2, 1, 3].repeat(3);
    let kernels = [&[0, 5][..], &layers, &[6, 0]].concat();
    let layout = layout(&kernels, &[], false);
    assert_eq!(layout.block, [0, 5, 4, 1, 2, 1, 3, 6]);
    // The last kernel is before its place in the block.
    assert_eq!(layout.steps.len(), 4);
    let mut order = Vec::new();
    for step in &layout.steps {
        assert!(step.is_sorted_by(|a, b| a.0 < b.0));
        order.extend(
            step.iter()
                .map(|&(command, launch)| (layout.block[command], launch)),
        );
    }
    let launches: Vec<_> = kernels.into_iter().zip(0..).collect();
    assert_eq!(order, launches);
}

#[test]
fn shot_chains_replay() {
    simulate();
    let driver = Driver::open(0).unwrap();
    let [a, b, c] = [(); 3].map(|()| driver.alloc_cmm(512, false).unwrap());
    let [pa, pb, pc] = [a, b, c].map(|p| driver.phys_addr(p).unwrap());
    let [add, mul] = ["add", "mul"].map(|op| Source::parse(&with_itself(op)).unwrap());
    let src = Source::resident("plan", &[&add, &mul]).unwrap();
    let e = |name, x, y| Entry {
        name,
        tensors: vec![x, y],
        flags: Vec::new(),
    };
    let model = Arc::new(ShotModel::compile(&driver, &src).unwrap());
    let steps = [
        vec![e("k0", pa, pb), e("k1", pb, pc)],
        vec![e("k0", pc, pa)],
    ];
    let multi = Shot::from_model(&driver, Arc::clone(&model), &steps, &[], Vec::new(), 0).unwrap();
    let single =
        Shot::from_model(&driver, model, &[vec![e("k0", pa, pb)]], &[], Vec::new(), 0).unwrap();
    assert!(Arc::ptr_eq(multi.model(), single.model()));
    let fill = |v: f32| v.to_le_bytes()[2..].repeat(256);
    let check = |ptr: u64, want: f32| {
        let mut out = [0u8; 512];
        driver.download(ptr, &mut out).unwrap();
        assert_eq!(out[..], fill(want)[..]);
    };
    for v in [1.5, 2.0] {
        driver.upload(a, &fill(v)).unwrap();
        multi.run().unwrap();
        check(a, 8.0 * v * v);
    }
    single.run().unwrap();
    check(b, 64.0);
    // Captures that cannot fit in one resident block split cleanly.
    let k = driver.compile(&with_itself("add")).unwrap();
    let [p, p2] = ["p", "p2"].map(|name| driver.compile(&large(name)).unwrap());
    let step = |h: &_, x, y| (Clone::clone(h), vec![x], vec![y]);
    let run_chk = |g: &_, ptr, v, want| {
        driver.upload(a, &fill(v)).unwrap();
        driver.replay(g).unwrap();
        check(ptr, want);
    };
    let ab = || [step(&k, a, b), step(&k, b, a)];
    let bc = || [step(&k, b, c), step(&k, c, b)];
    let mut seq: Vec<_> = ab().into_iter().chain(ab()).collect();
    seq.push(step(&p, a, b));
    seq.extend(bc().into_iter().chain(bc()));
    seq.extend([step(&p2, b, a), step(&k, a, b)]);
    let g2 = driver.graph(seq).unwrap();
    assert!(g2.resident_chunks() == 2 && g2.split_reason().is_some());
    run_chk(&g2, b, 0.25, 131_072.0);
    let sep = driver.graph(vec![step(&p, a, b), step(&k, b, a)]).unwrap();
    assert!(!sep.is_resident() && sep.separate_reason().is_some());
    run_chk(&sep, a, 2.0, 8.0);
}
