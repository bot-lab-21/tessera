use crate::ranks::{Links, Ranks};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};
use tessera_engine::decoder::stepper;
use tessera_engine::form::BF16_FORM;
use tessera_engine::progress::{Event, Progress, Report, State};
use tessera_engine::shared::Swiglu;
use tessera_engine::testing::{float_weights, host_settings, row};
use tessera_engine::{Asks, DType, Engine, Graph, Norm, Pins, Place, Recipe, Settings, Tag};
use tessera_models::decoder;
use tessera_testkit::{tcp_bind, tcp_pair};
/// A faux-weight engine as one of `ranks`.
fn engine(ranks: &Ranks, asks: Option<Asks>) -> Engine {
    let settings = Settings {
        asks,
        ..host_settings()
    };
    opened(ranks, joined(ranks, &settings), &settings).unwrap()
}
pub(crate) fn toy() -> Graph {
    stepper::<Norm, Swiglu>(&decoder::Config::qwen3_small())
}
/// Joins the peers of `ranks` with default knobs.
pub(crate) fn joined(ranks: &Ranks, settings: &Settings) -> Option<Links> {
    let joined = ranks.join(settings, &Default::default(), &Default::default());
    joined.unwrap()
}
/// Rejoins the peers, then opens the faux engine.
fn reopened(ranks: &Ranks) -> Result<Engine, String> {
    let settings = host_settings();
    let links = ranks.rejoin(&settings, &Default::default()).unwrap();
    opened(ranks, links, &settings)
}
/// Opens and loads the faux engine, then syncs ranks.
fn opened(ranks: &Ranks, links: Option<Links>, settings: &Settings) -> Result<Engine, String> {
    let g = toy();
    let stored = float_weights(&g, 3);
    let at = (&Recipe::default(), settings);
    let mut engine = ranks.open(links, g, 16, at)?;
    engine.load(&stored).map_err(|e| e.to_string())?;
    engine.ready().map_err(|e| e.to_string())?;
    Ok(engine)
}
/// Two loopback listeners and their `--peers` value.
fn bound() -> ([TcpListener; 2], String) {
    let listeners = [(); 2].map(|()| tcp_bind().unwrap());
    let addr = |l: &TcpListener| l.local_addr().unwrap().to_string();
    let peers = listeners.each_ref().map(addr).join(",");
    (listeners, peers)
}
/// Rank `rank` of `peers`, without a listener.
fn ranked(rank: &str, peers: &str) -> Ranks {
    let mut ranks = Ranks::default();
    ranks.flag("--rank", rank).unwrap();
    ranks.flag("--peers", peers).unwrap();
    ranks
}
/// Rank 0 and rank 1 of two, on loopback listeners.
pub(crate) fn pair() -> [Ranks; 2] {
    let ([mine, theirs], peers) = bound();
    let at = |rank, listener| {
        let mut ranks = ranked(rank, &peers);
        ranks.listen(listener);
        ranks
    };
    [at("0", mine), at("1", theirs)]
}
/// Runs `work` as both ranks at once, a thread each.
pub(crate) fn both<T: Send>(ranks: [Ranks; 2], work: impl Fn(usize, Ranks) -> T + Sync) -> [T; 2] {
    let work = &work;
    std::thread::scope(|s| {
        let threads = ranks.map(|r| s.spawn(move || work(r.rank() as usize, r)));
        threads.map(|t| t.join().unwrap())
    })
}
/// Rank 0 dismisses its peers. Other ranks follow until then.
pub(crate) fn finish(engine: &mut Engine, rank: usize) {
    let ended = match rank {
        0 => engine.dismiss(),
        _ => engine.follow(),
    };
    ended.unwrap();
}
/// Records progress events.
#[derive(Default)]
pub(crate) struct Spy(Mutex<Vec<Event>>);
impl Spy {
    pub(crate) fn take(&self) -> Vec<Event> {
        std::mem::take(&mut *self.0.lock().unwrap())
    }
}
impl Report for Spy {
    fn report(&self, e: &Event) {
        self.0.lock().unwrap().push(e.clone());
    }
}
#[test]
fn ranks_match() {
    tcp_pair().unwrap();
    let [mine, theirs] = pair();
    let follower = std::thread::spawn(move || engine(&theirs, None).follow().unwrap());
    let asks = Asks::default();
    let mut lead = engine(&mine, Some(asks.clone()));
    let mut alone = engine(&Ranks::default(), None);
    for rows in [vec![row(0, 5, 0), row(1, 7, 0)], vec![row(0, 4, 1)]] {
        assert_eq!(lead.step(&rows).unwrap(), alone.step(&rows).unwrap());
    }
    assert!(lead.kernels().contains_key("all_reduce"));
    // An ask times both ranks until it drops.
    let ask = asks.hold();
    lead.settle().unwrap();
    lead.step(&[row(0, 3, 2)]).unwrap();
    drop(ask);
    lead.settle().unwrap();
    let ranks = lead.ranks().unwrap();
    assert_eq!(ranks.launches, 1);
    assert!(ranks.profiles.iter().all(Option::is_some));
    lead.dismiss().unwrap();
    follower.join().unwrap();
    let mut bad = Ranks::default();
    assert!(bad.flag("--peers", "nowhere").is_none());
    assert!(bad.flag("--rank", "1").is_some() && bad.follows());
    assert!(bad.flag("--sums", "auto").is_some());
    assert!(bad.flag("--moe", "ep+24").is_some() && bad.flag("--moe", "ep+0").is_none());
    assert!(bad.flag("--moe", "tp2+64").is_some() && bad.flag("--moe", "tp2+0").is_none());
    assert!(bad.flag("--moe", "tp0+64").is_none());
    // Place::settle matches narrow activations and keeps explicit wire pins.
    let mut bf16_place = Place::mesh(2, Vec::new(), false).with_link(2e-6, 2.5e10, Tag::Measured);
    assert_eq!(bf16_place.cluster.links[0].tag, Tag::Measured);
    assert_eq!(bf16_place.cluster.links[0].rate, 2.5e10);
    let bf16_pins = Pins::default().activations(BF16_FORM);
    bf16_place.settle(None, &bf16_pins);
    assert_eq!(bf16_place.wire, Some(DType::Bf16));
    let mut pinned = Place::mesh(2, Vec::new(), false).with_wire(Some(DType::F32));
    pinned.settle(None, &bf16_pins);
    assert_eq!(pinned.wire, Some(DType::F32));
}
#[test]
fn sizes_ranks_offline() {
    let guard = tessera_engine::sizer::sizing();
    let mut ranks = ranked("1", "127.0.0.1:1,127.0.0.2:1");
    ranks.flag("--sums", "arx").unwrap();
    assert!(!ranks.follows());
    let settings = host_settings();
    let links = joined(&ranks, &settings);
    let at = (&Recipe::default(), &settings);
    let _engine = ranks.open(links, toy(), 16, at).unwrap();
    assert!(guard.sized().weights > 0);
    // Unequal --parts size differently per rank after copy_topology.
    let size_part = |rank| {
        let (mut prep, mut sizing) = (Ranks::default(), Ranks::default());
        prep.flag("--rank", rank).unwrap();
        prep.flag("--peers", "127.0.0.1:1,127.0.0.2:1").unwrap();
        sizing.flag("--parts", "1,3").unwrap();
        sizing.copy_topology(&prep);
        let g = tessera_engine::sizer::sizing();
        let l = joined(&sizing, &settings);
        let _e = sizing.open(l, toy(), 16, at).unwrap();
        g.sized().weights
    };
    assert!(size_part("1") > size_part("0") && size_part("0") > 0);
}
#[test]
fn ranks_reload_together() {
    let [lead, other] = pair();
    let follower = std::thread::spawn(move || {
        let mut eng = reopened(&other).unwrap();
        let ask = eng.heed().unwrap();
        eng.agree(Ok(())).unwrap().unwrap();
        drop(eng);
        // This rank fails its reload: its links drop unopened.
        drop(other.rejoin(&host_settings(), &Default::default()).unwrap());
        let mut eng = reopened(&other).unwrap();
        eng.follow().unwrap();
        ask
    });
    let mut eng = reopened(&lead).unwrap();
    eng.tune_ranks(b"{}").unwrap();
    assert_eq!(eng.agree(Ok(())).unwrap(), Ok(()));
    drop(eng);
    // One rank's failure fails the others, so all roll back.
    assert!(reopened(&lead).is_err());
    let mut eng = reopened(&lead).unwrap();
    let mut alone = engine(&Ranks::default(), None);
    let rows = [row(0, 5, 0)];
    assert_eq!(eng.step(&rows).unwrap(), alone.step(&rows).unwrap());
    eng.dismiss().unwrap();
    assert_eq!(follower.join().unwrap().as_deref(), Some(&b"{}"[..]));
}
#[test]
fn pair_flags() {
    use tessera_engine::comm::Fabric;
    let (mut r, mut m) = (Ranks::default(), Ranks::default());
    let mut set = |k, v| r.flag(k, v).is_some();
    assert!(!set("--verbs-pair", "1-2,2-3=d:1") && !set("--verbs-pair", "1-1=d:1"));
    assert!(set("--verbs-pair", "1-2,3-4=d:1,e:2") && set("--rank", "2"));
    assert!(r.cabled().is_err() && r.flag("--verbs", "m:1,n:2").is_some());
    assert!(matches!(
        r.cabled(),
        Ok(Some(Fabric::Pair { partner: 1, .. }))
    ));
    assert!(r.flag("--rank", "0").is_some() && matches!(r.cabled(), Ok(Some(Fabric::Mesh(_)))));
    assert!(m.flag("--mentat", "localhost:6379").is_some() && m.validate_mentat().is_ok());
    assert!(m.flag("--verbs-pair", "0-1=d:1").is_some() && m.validate_mentat().is_err());
}
#[test]
fn mentat_flags() {
    use crate::start::Options;
    use tessera_frontend_settings::MentatEnv;
    let mut o = Options::default();
    assert!(o.ranks.flag("--tclass", "256").is_none() && o.ranks.flag("--tclass", "106").is_some());
    assert!(o.flag("--mentat", "localhost:6379".into()).is_some());
    assert!(o.ranks.alone() && o.ranks.count() == 1);
    let set = |o: &mut Options, k, v: &str| o.flag(k, v.into()).is_some();
    assert!(!set(&mut o, "--ranks", "0") && !set(&mut o, "--peer-port", "0"));
    assert!(!set(&mut o, "--mentat-shape", "star") && set(&mut o, "--mentat-shape", "ring"));
    assert!(o.ranks.validate_mentat().is_err());
    for (k, v) in [
        ("--group", "g"),
        ("--ranks", "4"),
        ("--head", "10.0.0.1"),
        ("--peer-port", "29501"),
        ("--join-timeout", "0"),
    ] {
        assert!(o.flag(k, v.into()).is_some(), "{k}");
    }
    let round = |o: &Options| o.ranks.round_limit().get().map(|d| d.as_secs());
    assert!(round(&o).is_none() && set(&mut o, "--join-timeout", "900") && round(&o) == Some(900));
    assert!(!o.ranks.alone() && o.ranks.count() == 4 && o.ranks.validate_mentat().is_ok());
    assert!(o.flag("--rank", "0".into()).is_some() && o.ranks.validate_mentat().is_err());
    let mut env_r = Ranks::default();
    let bad = MentatEnv {
        shape: Some("bad".into()),
        ..Default::default()
    };
    assert!(env_r.apply_mentat(&bad).is_err());
    let good = MentatEnv {
        addr: Some("127.0.0.1".into()),
        group: Some("eg".into()),
        head: Some("10.0.0.1".into()),
        ranks: Some(2),
        shape: Some("mesh".into()),
        port: Some(29502),
        timeout: Some(30),
    };
    assert!(env_r.apply_mentat(&good).is_ok() && !env_r.alone() && env_r.count() == 2);
    let hit = |n| {
        let (s, mut r) = (Arc::new(Spy::default()), Ranks::default());
        assert!(r.flag("--mentat", "bad://addr").is_some() && r.flag("--ranks", n).is_some());
        let started = r.start_mentat("d", &host_settings(), &Progress::new(s.clone()));
        assert!(started.is_err());
        let events = s.take();
        assert!(events.iter().all(|e| &*e.name == "join ranks"));
        events.iter().map(|e| e.state).collect::<Vec<_>>()
    };
    assert!(hit("2") == [State::Start, State::Stopped] && hit("1").is_empty());
}
#[test]
fn control_kept_with_arx() {
    use crate::ranks::{ControlMode, SharedControl, control_mode};
    use std::{cell::RefCell, rc::Rc, time::Duration};
    use tessera_engine::comm::{
        Blocking, CONTROL_CAPACITY, CONTROL_MAX_INLINE, ControlTransport, Memory, Transport,
        exchange_regions,
    };
    assert_eq!(control_mode(false, false), ControlMode::HostOnly);
    assert_eq!(control_mode(false, true), ControlMode::FullFabric);
    assert_eq!(control_mode(true, true), ControlMode::ControlFabric);
    assert_eq!(control_mode(true, false), ControlMode::HostOnly);
    let w = Duration::from_secs(10);
    let f = Memory::ranks(2, &exchange_regions(2, CONTROL_CAPACITY));
    let s = Memory::ranks(2, &exchange_regions(2, CONTROL_CAPACITY * 2));
    std::thread::scope(|sc| {
        for (r, (fl, sl)) in f.into_iter().zip(s).enumerate() {
            sc.spawn(move || {
                let fast = Blocking::new(fl, CONTROL_CAPACITY, w);
                let slow = Blocking::new(sl, CONTROL_CAPACITY * 2, w);
                let ctl = ControlTransport::new(fast, slow, CONTROL_MAX_INLINE).unwrap();
                let sh: Rc<RefCell<Box<dyn Transport>>> = Rc::new(RefCell::new(Box::new(ctl)));
                let [mut a, mut b] = [SharedControl(sh.clone()), SharedControl(sh)];
                assert_eq!(a.exchange(&[r as u8]).unwrap(), vec![vec![0], vec![1]]);
                let size = CONTROL_MAX_INLINE + 64;
                let big = vec![9u8; [size, 0][r]];
                assert_eq!(b.exchange(&big).unwrap()[0].len(), size);
            });
        }
    });
}
#[test]
fn syncs_memory_checks_config() {
    use crate::ranks::{MemoryBounds, check_config};
    use crate::start::Options;
    let s = host_settings();
    let mb = |d: u64, h: u64| MemoryBounds {
        device_memory_bytes: d << 30,
        host_memory_bytes: h << 30,
    };
    let (b0, b1, want) = (mb(96, 128), mb(128, 96), mb(96, 96));
    let base = || Options {
        slots: 8,
        max_model_len: 131072,
        kv_cache_tokens: Some(2097152),
        kv_dtype: Some("nvfp4".into()),
        ..Options::default()
    };
    let run_sync = |ranks: [Ranks; 2]| {
        let agreed = both(ranks, |i, mut r| {
            let got = r.sync_memory("demo", &s, &Default::default(), [b0, b1][i]);
            check_config(&mut joined(&r, &s), &base()).unwrap();
            got.unwrap()
        });
        assert_eq!(agreed, [want, want]);
    };
    run_sync(pair());
    // Production path: bind and drop listeners across sync_memory and join.
    let peers = bound().1;
    let unbound = ["0", "1"].map(|rank| ranked(rank, &peers));
    assert_eq!(unbound[0].fabric_kind(), None);
    run_sync(unbound);
    // Any manual flag mismatch fails fast, naming the differing field.
    let run_pair = |o0: Options, o1: Options| {
        let own = [o0, o1];
        let [e0, e1] = both(pair(), |i, r| check_config(&mut joined(&r, &s), &own[i]));
        (e0, e1)
    };
    assert!(matches!(run_pair(base(), base()), (Ok(()), Ok(()))));
    // PeerLink keeps default KV and folds opt-in clamps.
    let cfg = crate::ranks::RankConfig::from_options(&base());
    let opt = crate::ranks::RankConfig {
        clamp_kv: true,
        ..cfg.clone()
    };
    let ex = |m0: Option<(&crate::ranks::RankConfig, Option<usize>)>,
              m1: Option<(&crate::ranks::RankConfig, Option<usize>)>| {
        let [mut p0, mut p1] = pair();
        std::thread::scope(|sc| {
            let h = sc.spawn(|| {
                p1.meet_peers(&Default::default())
                    .unwrap()
                    .unwrap()
                    .exchange_kv(m1)
            });
            (
                p0.meet_peers(&Default::default())
                    .unwrap()
                    .unwrap()
                    .exchange_kv(m0),
                h.join().unwrap(),
            )
        })
    };
    assert_eq!(
        ex(Some((&cfg, None)), Some((&cfg, None))),
        (Ok(None), Ok(None))
    );
    assert_eq!(
        ex(Some((&opt, None)), Some((&opt, None))),
        (Ok(None), Ok(None))
    );
    assert_eq!(
        ex(Some((&opt, None)), Some((&opt, Some(1_966_080)))),
        (Ok(Some(1_966_080)), Ok(Some(1_966_080)))
    );
    let below = ex(Some((&opt, None)), Some((&opt, Some(65_536))));
    assert!(
        below.0.unwrap_err().contains("max_model_len")
            && below.1.unwrap_err().contains("max_model_len")
    );
    for (theirs, want) in [
        (None, "rank 1"),
        (
            Some((
                &crate::ranks::RankConfig {
                    kv_cache_tokens: Some(4_046_848),
                    ..cfg.clone()
                },
                None,
            )),
            "kv_cache_tokens",
        ),
        (Some((&opt, None)), "clamp_kv"),
    ] {
        let (e0, e1) = ex(Some((&cfg, None)), theirs);
        assert!(e0.unwrap_err().contains(want) && e1.unwrap_err().contains(want));
    }
    let [mut p0, mut p1] = pair();
    let gone = std::thread::spawn(move || drop(p1.meet_peers(&Default::default()).unwrap()));
    let err = p0
        .meet_peers(&Default::default())
        .unwrap()
        .unwrap()
        .exchange_kv(Some((&cfg, None)))
        .unwrap_err();
    gone.join().unwrap();
    assert!(err.contains("preflight exchange"));
    type Mut = fn(&mut Options);
    for (field, mutate) in [
        ("slots", (|o| o.slots = 16) as Mut),
        ("max_model_len", |o| o.max_model_len = 65536),
        ("kv_cache_tokens", |o| o.kv_cache_tokens = Some(4046848)),
        ("kv_dtype", |o| o.kv_dtype = Some("bf16".into())),
        ("clamp_kv", |o| o.clamp_kv = true),
    ] {
        let mut o1 = base();
        mutate(&mut o1);
        let (e0, e1) = run_pair(base(), o1);
        for err in [e0, e1] {
            assert!(err.unwrap_err().contains(field), "{field}");
        }
    }
}
