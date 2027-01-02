use crate::known::{arc_b70, ax8860p, generic, known, m3_pro, m4, strix_halo};
use crate::nvidia::{gb10, scaled};
use crate::{Chip, Const, Fit, Limit, Pool, Tag};
use tessera_work::{Load, Ops};

/// One-instruction e4m3 costs a chip fewer ops.
#[test]
fn priced_per_chip() {
    let trip = Ops {
        f16: 1.0,
        e4m3: 1.0,
        e2m1: 1.0,
        ..Ops::default()
    };
    let (native, plain) = (trip.priced(true), trip.priced(false));
    assert_eq!((native.f16, native.e4m3, native.e2m1), (0.0, 0.0, 0.0));
    assert!(native.int < plain.int && native.float < plain.float);
    assert_eq!((plain.int, plain.float), (13.0, 5.0));
}

/// A stream of `bytes`, one float per thread per trip.
fn stream(bytes: f64, threads: usize) -> Load {
    let trip = Ops {
        loads: 1.0,
        fresh: 1.0,
        ..Ops::default()
    };
    Load {
        threads,
        group: 256,
        trips: bytes / 4.0 / threads as f64,
        trip,
        reads: vec![bytes],
        flight: 4.0,
        ..Load::default()
    }
}

/// One constant of a chip, by name.
fn constant(chip: &dyn Chip, name: &str) -> Const {
    chip.constants()
        .into_iter()
        .find(|(k, _)| *k == name)
        .unwrap()
        .1
}

#[test]
fn gb10_streams_and_stalls() {
    let chip = gb10();
    // Every resident warp reading: the bus is the limit.
    let wide = chip.estimate(&stream(512e6, 48 * 1536));
    assert_eq!(wide.limit, Limit::Read);
    assert!((wide.seconds - 512e6 / 255e9).abs() < 1e-4, "{wide:?}");
    // One group per multiprocessor keeps too little in flight.
    let thin = chip.estimate(&stream(512e6, 48 * 32));
    let flow = 48.0 * 32.0 * 4.0 / 433e-9;
    assert!((thin.seconds - 512e6 / flow).abs() < 1e-4, "{thin:?}");
    assert!(thin.seconds > 4.0 * wide.seconds);
    // A buffer that fits the cache never waits on memory.
    assert_eq!(chip.estimate(&stream(8e6, 48 * 1536)).limit, Limit::Cache);
    // Streamed in, the same weights wait on the bus.
    let streamed = chip.estimate_streamed(&stream(8e6, 48 * 1536), &[8e6]);
    assert_eq!(streamed.limit, Limit::Read);
    let bus = 8e6 / 255e9;
    assert!((streamed.seconds - bus).abs() < 1e-5, "{streamed:?}");
    // Two sub-fill weights fuse cheaper than two launches.
    let half = chip.estimate_streamed(&stream(0.5e6, 48 * 1536), &[0.5e6]);
    let both = chip.estimate_streamed(&stream(1.0e6, 48 * 1536), &[0.5e6, 0.5e6]);
    assert!(both.seconds < 2.0 * half.seconds, "{both:?} vs {half:?}");
    // Serial loads wait on the cache after the bus.
    let mut serial = stream(8e6, 48 * 1536);
    serial.trip.serial = true;
    let turns = chip.estimate_streamed(&serial, &[8e6]);
    let cached = 8e6 / constant(&chip, "cached").value;
    assert!(turns.seconds >= streamed.seconds + cached, "{turns:?}");
    // Chips scaled from the GB10 keep their warm estimates.
    let rtx = scaled("cuda NVIDIA GeForce RTX 5090", 120, 170, 1792e9, 0);
    for load in [stream(8e6, 170 * 1536), serial] {
        assert_eq!(rtx.estimate_streamed(&load, &[8e6]), rtx.estimate(&load));
        let mut plain = load.clone();
        plain.trip.serial = false;
        assert_eq!(rtx.estimate(&load), rtx.estimate(&plain));
    }
    let constants = chip.constants();
    let measured = constants.iter().filter(|(_, c)| c.tag == Tag::Measured);
    assert!(measured.count() > constants.len() / 2);
}

fn fit() -> Fit {
    Fit {
        floor: 3e-6,
        spawn: 1e-10,
        step: 20e-9,
        curve: 60e-9,
        rate: 400e9,
        wait: 300e-9,
        near: 40e-9,
        cache: 8e6,
        cached: 250e9,
        read: 125e9,
        scan: 100e9,
        write: 110e9,
        ..Fit::default()
    }
}

fn pool() -> Pool {
    fit().pool("a test pool")
}

#[test]
fn pool_limits_follow() {
    let chip = pool();
    let float = Ops {
        float: 1.0,
        ..Ops::default()
    };
    let spin = |threads| Load {
        threads,
        group: 256,
        trips: 4096.0,
        trip: float,
        ..Load::default()
    };
    // A few threads wait on their own chain of ops.
    let few = chip.estimate(&spin(256));
    assert_eq!(few.limit, Limit::Chain);
    assert!((few.seconds - (3e-6 + 256.0 * 1e-10 + 4096.0 * 20e-9)).abs() < 1e-9);
    // A million threads wait on the whole chip.
    let many = chip.estimate(&spin(1 << 20));
    assert_eq!(many.limit, Limit::Compute);
    assert_eq!(chip.estimate(&stream(512e6, 1 << 20)).limit, Limit::Read);
    // Few threads wait on each load: 500,000 waits apiece.
    let starved = chip.estimate(&stream(512e6, 256)).seconds;
    assert!((starved - 500e3 * 300e-9).abs() < 1e-3, "{starved}");
    let empty = chip.estimate(&Load {
        threads: 1,
        ..Load::default()
    });
    assert_eq!(empty.limit, Limit::Start);
}

#[test]
fn known_chips_stream() {
    for (chip, rate) in [
        (m3_pro(), 1.28e11),
        (strix_halo(), 2.23e11),
        (arc_b70(), 4.2846e11),
        (ax8860p(), 2.04e11),
    ] {
        let wide = chip.estimate(&stream(512e6, 1 << 16));
        assert_eq!(wide.limit, Limit::Read, "{}", chip.name);
        assert!((wide.seconds - 512e6 / rate).abs() < 2e-4, "{wide:?}");
        // One thread along its own stretch waits on every line.
        let mut alone = stream(512e6, 1);
        (alone.trip.fresh, alone.flight) = (1.0 / 16.0, 64.0);
        assert_eq!(chip.estimate(&alone).limit, Limit::Chain);
    }
    assert_eq!(known("cuda NVIDIA GB10").unwrap().name(), gb10().name);
    assert_eq!(known("metal Apple M3 Pro").unwrap().name(), m3_pro().name);
    assert_eq!(known("metal Apple M4").unwrap().name(), m4().name);
    assert_eq!(
        known("rocm Radeon 8060S").unwrap().name(),
        strix_halo().name
    );
    assert_eq!(
        known("rocm Radeon 8060S Graphics").unwrap().name(),
        "rocm Radeon 8060S Graphics"
    );
    let b70 = "intel Intel(R) Arc(TM) Pro B70 Graphics";
    assert_eq!(known(b70).unwrap().name(), arc_b70().name);
    assert!(known("intel Intel(R) Arc(TM) A770 Graphics").is_none());
    let ax = known("ax8860 AX8860P").unwrap();
    let ax2 = generic("ax8860", "neutron-v7", "ax8860 Dual", 8, 480e9, 0).unwrap();
    let val = |c: &dyn Chip, k| constant(c, k).value;
    assert_eq!(ax.name(), ax8860p().name);
    assert_eq!(
        (val(&*ax, "cache"), val(&*ax, "tile"), val(&*ax, "floor")),
        (1.92e6, 40.0e12, 3.0e-6)
    );
    assert_eq!((val(&*ax2, "read"), val(&*ax2, "tile")), (408e9, 80e12));
    let m4_pro = generic("metal", "apple9", "metal Apple M4 Pro", 20, 2.73e11, 32768).unwrap();
    assert_eq!(constant(&*m4_pro, "tensor").value, 0.0);
    // Family 17 runs tensor ops well past its 16-bit tiles.
    let m5 = generic("metal", "applegpu_g17s", "metal M5", 40, 6.14e11, 32768).unwrap();
    let mut tiled = stream(1e3, 40 * 1024);
    (tiled.trips, tiled.trip.bf16_flops) = (1024.0, 4096.0);
    let mut tensor = tiled.clone();
    (tensor.trip.bf16_flops, tensor.trip.tensor_flops) = (0.0, 4096.0);
    assert!(m5.estimate(&tensor).seconds * 2.0 < m5.estimate(&tiled).seconds);
    assert!(known("rocm HIP device 0").is_none());
    let gpu = generic("cuda", "sm_90", "cuda Test", 188, 1.79e12, 48 * 1024).unwrap();
    assert_eq!(gpu.name(), "cuda Test");
    let wide = gpu.estimate(&stream(512e6, 188 * 1536));
    assert_eq!(wide.limit, Limit::Read);
    assert!(wide.seconds < gb10().estimate(&stream(512e6, 48 * 1536)).seconds);
    let rocm = generic("rocm", "gfx1151", "rocm Test", 40, 2.56e11, 64 * 1024).unwrap();
    let rocm_empty = rocm.estimate(&Load {
        threads: 1,
        ..Load::default()
    });
    assert!(rocm_empty.seconds > 7e-6, "rocm floor: {rocm_empty:?}");
    assert!(generic("cuda", "sm_86", "cuda Zero", 0, 1e12, 48 * 1024).is_none());
    assert!(generic("cuda", "sm_86", "cuda Zero", 48, 0.0, 48 * 1024).is_none());
    assert!(generic("cpu", "x86_64", "cpu", 8, 1e11, 0).is_none());
}

#[test]
fn clusters_pick_links() {
    use crate::{Cluster, Link, Zone, ZoneKind};
    let mut c = Cluster::default();
    assert_eq!((c.zones.len(), c.kind(0)), (1, ZoneKind::Gpu));
    let host = c.add(Zone {
        name: "host".into(),
        kind: ZoneKind::Cpu,
        parent: None,
    });
    let link = |latency, rate| Link {
        from: 0,
        to: host,
        latency,
        rate,
        tag: Tag::Assumed,
    };
    c.links.push(link(1e-5, 1e10));
    c.links.push(link(1e-3, 1e12));
    assert_eq!(c.transfer(0, 0, 1e9), Some(0.0));
    // Small moves take the quick link, large ones the wide.
    assert_eq!(c.transfer(0, host, 1e4), Some(1e-5 + 1e-6));
    assert_eq!(c.transfer(0, host, 1e9), Some(1e-3 + 1e-3));
    assert_eq!(c.transfer(host, 0, 1.0), None, "links are one way");
}

#[test]
fn ring_rounds() {
    use crate::{Cluster, Link, Zone, ZoneKind};
    let mut c = Cluster::default();
    let gpu = |name: &str| Zone {
        name: name.into(),
        kind: ZoneKind::Gpu,
        parent: None,
    };
    let (b, d) = (c.add(gpu("b")), c.add(gpu("d")));
    // One slow link of 10 us. Two of 1 us.
    for (from, to, latency) in [(0, b, 1e-6), (b, d, 1e-5), (d, 0, 1e-6)] {
        c.links.push(Link {
            from,
            to,
            latency,
            rate: 1e9,
            tag: Tag::Assumed,
        });
    }
    assert_eq!(c.all_reduce(&[0], 3e6), Some(0.0));
    // Four rounds of a third each, on the slow link.
    let ring = c.all_reduce(&[0, b, d], 3e6).unwrap();
    assert!((ring - 4.0 * (1e-5 + 1e-3)).abs() < 1e-9, "{ring}");
    assert_eq!(c.all_reduce(&[0, d, b], 3e6), None);
}

#[test]
fn residency_sets_waves() {
    let fit = Fit {
        tile: 1e15,
        cores: 1.0,
        store: 64e3,
        resident: 1024.0,
        held: 128.0,
        mma: 1e-9,
        spill: 1e-6,
        ..fit()
    };
    let chip = fit.pool("a resident pool");
    let tiled = |group_bytes, held| Load {
        threads: 1024,
        group: 128,
        trips: 100.0,
        trip: Ops {
            tile_flops: 500.0,
            held,
            ..Ops::default()
        },
        group_bytes,
        ..Load::default()
    };
    let wave = 100.0 * 500.0 * 1e-9;
    let start = 3e-6 + 1024.0 * 1e-10;
    let seconds = |bytes, held| chip.estimate(&tiled(bytes, held)).seconds - start;
    // Eight groups fit the store at once, then four.
    assert!((seconds(8e3, 0.0) - wave).abs() < 1e-12);
    assert!((seconds(16e3, 0.0) - 2.0 * wave).abs() < 1e-12);
    // Registers share the store, and past the cap they spill.
    assert!((seconds(8e3, 64.0) - 8.0 * wave).abs() < 1e-12);
    let spilled = 8.0 * 100.0 * (200.0 - 56e3 / 512.0) * 1e-6;
    assert!((seconds(8e3, 200.0) - 8.0 * wave - spilled).abs() < 1e-9);
}

#[test]
fn timings_separate_sizes() {
    use crate::{Sample, Timings};

    let mut timings = Timings::default();
    let s1 = Sample::new("k".into(), 42, vec![2, 64], 128.0, 1e-3);
    let s2 = Sample::new("k".into(), 42, vec![8, 16], 128.0, 9e-3);
    timings.record([("op", s1.clone()), ("op", s2.clone())]);
    assert_eq!(timings.len(), 2);
    let e1 = timings
        .estimate("op", Some(42), &[2, 64], 128.0, false)
        .unwrap();
    let e2 = timings
        .estimate("op", Some(42), &[8, 16], 128.0, false)
        .unwrap();
    assert!((e1 - 1e-3).abs() < 1e-6, "e1={e1}");
    assert!((e2 - 9e-3).abs() < 1e-6, "e2={e2}");
    assert!(timings.known("op", &s1) && timings.known("op", &s2));
    assert!(!timings.known("op", &Sample::new("k".into(), 42, vec![4, 32], 128.0, 0.0)));

    let c1 = Sample::new("k".into(), 42, vec![2, 64], 128.0, 2e-3);
    let c2 = Sample::new("k".into(), 42, vec![8, 16], 128.0, 18e-3);
    timings.record_cold([("op", c1), ("op", c2)]);
    let ec1 = timings
        .estimate("op", Some(42), &[2, 64], 128.0, true)
        .unwrap();
    let ec2 = timings
        .estimate("op", Some(42), &[8, 16], 128.0, true)
        .unwrap();
    assert!((ec1 - 2e-3).abs() < 1e-6, "ec1={ec1}");
    assert!((ec2 - 18e-3).abs() < 1e-6, "ec2={ec2}");

    // Identical samples in distinct family buckets stay separate.
    let mut grouped = Timings::default();
    grouped.record([
        ("fam_a", Sample::new("k".into(), 7, vec![4], 4.0, 1e-3)),
        ("fam_b", Sample::new("k".into(), 7, vec![4], 4.0, 5e-3)),
    ]);
    assert_eq!(grouped.len(), 2);
    assert!(
        (grouped
            .estimate("fam_a", Some(7), &[4], 4.0, false)
            .unwrap()
            - 1e-3)
            .abs()
            < 1e-6
    );
    assert!(
        (grouped
            .estimate("fam_b", Some(7), &[4], 4.0, false)
            .unwrap()
            - 5e-3)
            .abs()
            < 1e-6
    );
}

#[test]
fn nvidia_active_sms() {
    let chip = gb10();
    let mma = |groups: usize, trips: f64| Load {
        threads: groups * 256,
        group: 256,
        trips,
        trip: Ops {
            fp8_flops: 16_384.0,
            ..Ops::default()
        },
        ..Load::default()
    };
    // Full 48-SM wave vs 24-group half-filled wave.
    let full = chip.estimate(&mma(48, 256.0));
    let half = chip.estimate(&mma(24, 512.0));
    assert_eq!(full.limit, Limit::Compute);
    assert_eq!(half.limit, Limit::Compute);
    let full_body = full.seconds - chip.sm.floor.value;
    let half_body = half.seconds - chip.sm.floor.value;
    assert!(
        (half_body / full_body - 2.0).abs() < 1e-6,
        "half={half:?} full={full:?}"
    );
    // Tail wave puts 2 groups on busiest SM.
    let tail = chip.estimate(&mma(49, 256.0));
    assert_eq!(tail.limit, Limit::Compute);
    let tail_body = tail.seconds - chip.sm.floor.value;
    assert!(
        (tail_body / full_body - 2.0).abs() < 1e-6,
        "tail={tail:?} full={full:?}"
    );
}

/// The RTX 3090, from published GA10x hardware numbers.
#[test]
fn ga10x_tracks_published_3090() {
    let chip = generic("cuda", "sm_86", "cuda RTX 3090", 82, 936e9, 99 * 1024).unwrap();
    let one = |name: &str| constant(chip.as_ref(), name);
    assert_eq!(chip.name(), "cuda RTX 3090");
    // No 8-bit matrix unit, and e4m3 widens in software.
    assert_eq!(one("cvt8").value, 0.0);
    assert_eq!(one("fp8").value, 0.0);
    // 256 fma a cycle an SM, f32 accumulate.
    let fp16 = one("fp16").value;
    assert!((fp16 - 512.0 * 82.0 * 1.7e9).abs() < 1e9, "{fp16}");
    // GA10x pairs about 75 KB of L2 with each SM.
    assert_eq!(one("cache").value, 6.15e6);
    // Streaming runs at the bus rate.
    let wide = chip.estimate(&stream(512e6, 82 * 1536));
    assert_eq!(wide.limit, Limit::Read);
    assert!(
        (wide.seconds - 512e6 / (0.85 * 936e9)).abs() < 1e-4,
        "{wide:?}"
    );
    // Tile flops without 8-bit work stay finite: no zero-rate divide.
    let mma = Load {
        threads: 82 * 256,
        group: 256,
        trips: 100.0,
        trip: Ops {
            tile_flops: 2048.0,
            ..Ops::default()
        },
        ..Load::default()
    };
    let tensor = chip.estimate(&mma);
    assert_eq!(tensor.limit, Limit::Compute);
    assert!(tensor.seconds.is_finite(), "{tensor:?}");
    // A scaled GB10 model priced the same mma 2.4x faster.
    let scaled = generic("cuda", "sm_89", "cuda Scaled", 82, 936e9, 99 * 1024).unwrap();
    let wrong = scaled.estimate(&mma);
    assert_eq!(wrong.limit, Limit::Compute);
    assert!(tensor.seconds > 2.0 * wrong.seconds, "{tensor:?} {wrong:?}");
}

/// Scaled models gate the 8-bit paths on the reported capability.
#[test]
fn scaled_gates_eight_bit() {
    let a100 = generic("cuda", "sm_80", "cuda A100", 108, 2.039e12, 163 * 1024).unwrap();
    assert_eq!(constant(a100.as_ref(), "cvt8").value, 0.0);
    assert_eq!(constant(a100.as_ref(), "fp8").value, 0.0);
    let ada = generic("cuda", "sm_89", "cuda RTX 4090", 128, 1.008e13, 99 * 1024).unwrap();
    assert_eq!(constant(ada.as_ref(), "cvt8").value, 1.0);
    assert!(constant(ada.as_ref(), "fp8").value > 0.0);
    // Software e4m3 widening costs three integer ops a convert.
    let decode = Load {
        threads: 256,
        group: 256,
        trips: 1000.0,
        trip: Ops {
            e4m3: 32.0,
            loads: 1.0,
            ..Ops::default()
        },
        ..Load::default()
    };
    let (before, after) = (a100.estimate(&decode), ada.estimate(&decode));
    assert!(before.seconds > after.seconds, "{before:?} {after:?}");
}
