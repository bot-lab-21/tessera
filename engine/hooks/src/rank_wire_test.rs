use crate::Error;
use crate::rank_wire::{count_host_peers, decide_plan};
use tessera_engine_comm::Sockets;
use tessera_lower::Error as Le;
use tessera_run::Error as Re;
use tessera_testkit::tcp_pair;
type P = Result<usize, Error>;
fn vote(r0: (P, P), r1: (P, P)) -> (Result<bool, Error>, Result<bool, Error>) {
    let (a, b) = tcp_pair().unwrap();
    let mut c0 = Sockets::over(0, vec![None, Some(a)]).unwrap();
    let mut c1 = Sockets::over(1, vec![Some(b), None]).unwrap();
    let t = std::thread::spawn(move || decide_plan(Some(&mut c1), r1.0, r1.1));
    (decide_plan(Some(&mut c0), r0.0, r0.1), t.join().unwrap())
}
#[test]
fn ranked_plan_votes() {
    let u = || Err(Error::Lower(Le::Unbound));
    let is_u = |r: Result<bool, Error>| matches!(r, Err(Error::Lower(Le::Unbound)));
    let is_d = |r: Result<bool, Error>| matches!(r, Err(Error::Run(Re::OutputsDisagree)));
    for (r0, r1, w) in [
        ((Ok(10), Ok(15)), (Ok(10), u()), false),
        ((Ok(10), Ok(15)), (u(), Ok(15)), true),
        ((Ok(20), Ok(15)), (Ok(10), u()), false),
        ((Ok(10), Ok(15)), (Ok(20), Ok(15)), true),
    ] {
        let (a, b) = vote(r0, r1);
        assert_eq!((a.unwrap(), b.unwrap()), (w, w));
    }
    let (a, b) = vote((Ok(10), u()), (u(), Ok(15)));
    assert!(is_u(a) && is_u(b));
    let (a, b) = vote((Ok(10), Ok(15)), (u(), u()));
    assert!(is_d(a) && is_u(b));
    let pack = |h: u64| [[0u8; 8], h.to_le_bytes()].concat();
    let peers = |hs: [u64; 4], me| count_host_peers(&hs.map(pack), me);
    assert_eq!((peers([1, 2, 3, 4], 1), peers([9, 9, 7, 7], 9)), (1, 2));
    assert_eq!(count_host_peers(&[pack(5), pack(5)], 5), 2);
}

#[test]
fn hetero_gather_agreement() {
    use crate::Place;
    use crate::place_test::matmul_graph;
    use crate::rank_wire::{placement_fingerprint, ready_handshake};
    use tessera_graph::Placement;
    use tessera_lower::form::BF16_FORM;
    use tessera_lower::{Device, Knobs, Pins, Platform, Wires};

    let (g, pins, wires, def) = (
        matmul_graph(1280, 5120),
        Pins::all(BF16_FORM),
        Wires::default(),
        Knobs::default(),
    );
    let mut d0 = Device::default();
    (d0.platform.backend, d0.platform.arch, d0.platform.name) =
        ("ax8860".into(), "neutron-v7".into(), "AX8860P".into());
    d0.platform.bandwidth = 400e9;
    let d1 = Device::default().on(Platform::preset("cuda", "sm_121").unwrap());
    let (p0, mut p1) = (Place::mesh(2, vec![], true), Place::mesh(2, vec![], true));
    p1.rank = 1;
    // Different local cost models fail loudly at ready.
    let g0 = p0.split_for(&g, &d0, (&pins, &wires, &def)).unwrap();
    let g1 = p1.split_for(&g, &d1, (&pins, &wires, &def)).unwrap();
    assert_eq!(g0.weights[0].ty.placement, Placement::Replicated);
    assert!(matches!(
        g1.weights[0].ty.placement,
        Placement::Split { .. }
    ));
    assert_ne!(placement_fingerprint(&g0), placement_fingerprint(&g1));
    let (a, b) = tcp_pair().unwrap();
    let mut c0 = Sockets::over(0, vec![None, Some(a)]).unwrap();
    let mut c1 = Sockets::over(1, vec![Some(b), None]).unwrap();
    let (r0, r1) = std::thread::scope(|sc| {
        let t = sc.spawn(|| ready_handshake(&mut c1, &g1, 7));
        (ready_handshake(&mut c0, &g0, 7), t.join().unwrap())
    });
    assert!(r0.unwrap_err().to_string().contains("shard:gather_stop_us"));
    assert!(r1.unwrap_err().to_string().contains("shard:gather_stop_us"));
    // Explicit knob aligns heterogeneous ranks cleanly.
    let mut pinned = Knobs::default();
    pinned.parse("shard:gather_stop_us=29").unwrap();
    let h0 = p0.split_for(&g, &d0, (&pins, &wires, &pinned)).unwrap();
    let h1 = p1.split_for(&g, &d1, (&pins, &wires, &pinned)).unwrap();
    assert_eq!(placement_fingerprint(&h0), placement_fingerprint(&h1));
    std::thread::scope(|sc| {
        let t = sc.spawn(|| ready_handshake(&mut c1, &h1, 7).unwrap());
        ready_handshake(&mut c0, &h0, 7).unwrap();
        t.join().unwrap();
    });
}
