use crate::driver::{Driver, simulate};
use crate::program::{Shot, ShotModel, layout};
use crate::session::Entry;
use npu_tinyc::compile::Source;
use std::sync::Arc;

#[test]
fn layers_share_kernels() {
    let layers = [4, 1, 2, 1, 3].repeat(3);
    let kernels = [&[0, 5][..], &layers, &[6, 0]].concat();
    let layout = layout(&kernels);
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
    let make = |op| {
        let body = format!(
            "kernel {op}\ncores 4\ninput x bf16[4, 64]\noutput y bf16[4, 64]\n\
             segment {{\n a = load x[core, :]\n y[core, :] = store teng.{op}(a, a)\n}}\n"
        );
        Source::parse(&body).unwrap()
    };
    let (add, mul) = (make("add"), make("mul"));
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
    let multi = Shot::from_model(&driver, Arc::clone(&model), &steps, Vec::new(), 0).unwrap();
    let single = Shot::from_model(&driver, model, &[vec![e("k0", pa, pb)]], Vec::new(), 0).unwrap();
    assert!(Arc::ptr_eq(multi.model(), single.model()));
    let fill = |v: f32| v.to_le_bytes()[2..].repeat(256);
    let check = |ptr: u64, want: f32| {
        let mut out = [0u8; 512];
        driver.download(ptr, &mut out).unwrap();
        assert_eq!(out[..], fill(want)[..]);
    };
    driver.upload(a, &fill(1.5)).unwrap();
    multi.run().unwrap();
    check(a, 18.0);
    driver.upload(a, &fill(2.0)).unwrap();
    multi.run().unwrap();
    single.run().unwrap();
    check(a, 32.0);
    check(b, 64.0);
    driver.upload(a, &fill(3.0)).unwrap();
    single.run().unwrap();
    check(b, 6.0);
    // Captures that cannot fit in one resident block split cleanly.
    let body = "cores 4\ninput x bf16[4, 64]\noutput y bf16[4, 64]\n\
                segment {\na = load x[core, :]\ny[core, :] = store teng.add(a, a)\n}\n";
    let mul_body = body
        .replace("teng.add", "teng.mul")
        .replace("segment {", "segment {\nbuffer most u8[7000000]");
    let k = driver.compile(&format!("kernel plain\n{body}")).unwrap();
    let q = driver.compile(&format!("kernel plain2\n{body}")).unwrap();
    let p = driver
        .compile(&format!("kernel big\nprogram_bytes 8192\n{mul_body}"))
        .unwrap();
    let step = |h: &_, x, y| (Clone::clone(h), vec![x], vec![y]);
    let run_chk = |g: &_, ptr, v, want| {
        driver.upload(a, &fill(v)).unwrap();
        driver.replay(g).unwrap();
        check(ptr, want);
    };
    let p2 = driver
        .compile(&format!("kernel b2\nprogram_bytes 8192\n{mul_body}"))
        .unwrap();
    let ab = || [step(&k, a, b), step(&k, b, a)];
    let bc = || [step(&k, b, c), step(&k, c, b)];
    let mut seq: Vec<_> = ab().into_iter().chain(ab()).collect();
    seq.push(step(&p, a, b));
    seq.extend(bc().into_iter().chain(bc()));
    seq.extend([step(&p2, b, a), step(&k, a, b)]);
    let g2 = driver.graph(seq).unwrap();
    assert_eq!(g2.resident_chunks(), 2);
    run_chk(&g2, b, 0.25, 131_072.0);
    let g = driver
        .graph(vec![
            step(&k, a, b),
            step(&k, b, a),
            step(&p, a, b),
            step(&q, b, c),
            step(&q, c, b),
        ])
        .unwrap();
    assert!(g.resident_chunks() == 2 && g.split_reason().is_some());
    run_chk(&g, b, 1.5, 144.0);
    let sep = driver.graph(vec![step(&p, a, b), step(&k, b, a)]).unwrap();
    assert!(!sep.is_resident() && sep.separate_reason().is_some());
    run_chk(&sep, a, 2.0, 8.0);
    let _ = [a, b, c].map(|p| driver.free_cmm(p));
}
