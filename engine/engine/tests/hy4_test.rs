//! Hy4 step parity with Engram PLE, and the vision graph.

use tessera_engine::hy4::{Config, Engram, PlainLatent, program, stepper};
use tessera_engine::testing::{argmax_rows, engram_tables, host_settings, open_target, row};
use tessera_engine::{PleStore, Row, Tensor};
use tessera_testkit::{Noise, Scratch, weights};

#[test]
fn step_matches_forward_engram() {
    let dir = Scratch::new("hy4-parity");
    let mut cfg = Config::hy4_small();
    cfg.engram = Some(Engram {
        layers: vec![0, 1],
        heads: 4,
        head_dim: 4,
        tables: Default::default(),
    });
    let ple_cfg = engram_tables(&dir, 2);
    let fwd = program::<PlainLatent>(&cfg);
    let step = stepper::<PlainLatent>(&cfg);
    let w = weights(&fwd, &mut Noise(17));
    let seq = [1u32, 4, 2, 7, 5, 3];
    let ctx = seq.len();
    let mut ref_ple = PleStore::open(ple_cfg.clone()).unwrap();
    let all_rows: Vec<Row> = (0..ctx).map(|p| row(0, seq[p], p as u32)).collect();
    let ple_flat = ref_ple.fill(&all_rows, ctx).unwrap();
    let ple_fwd = Tensor::f32(vec![1, ctx, 32], ple_flat.floats().unwrap().to_vec());
    let want = fwd_argmax(&cfg, &w, &seq, Some(ple_fwd));
    let mut eng = open_target(&step, &w, 16, &host_settings());
    eng.set_ple(PleStore::open(ple_cfg).unwrap());
    assert_eq!(eng.step(&all_rows[..4]).unwrap(), want[..4]);
    for t in 4..ctx {
        assert_eq!(eng.step(&all_rows[t..t + 1]).unwrap()[0], want[t]);
    }
}

/// Forward argmax ids of `seq`, with PLE rows if given.
fn fwd_argmax(cfg: &Config, w: &[Tensor], seq: &[u32], ple: Option<Tensor>) -> Vec<u32> {
    let fwd = program::<PlainLatent>(cfg);
    let ctx = seq.len();
    let mut ins = vec![
        Tensor::u32(vec![1, ctx], seq.to_vec()),
        Tensor::u32(vec![1, ctx], (0..ctx as u32).collect()),
    ];
    ins.extend(ple);
    let out = tessera_interp::run(&fwd, w, 0, &ins).unwrap();
    argmax_rows(out[0].floats().unwrap(), cfg.stack.vocab as usize)
}

/// Dense and paged group sparse steppers match forward past candidate_topk.
#[test]
fn sparse_step_matches_forward() {
    for (paged, ctx, seed, chunks) in [
        (false, 16usize, 41u64, &[10usize][..]),
        (true, 40usize, 43u64, &[16usize, 16][..]),
    ] {
        let mut cfg = Config::hy4_small_sparse();
        cfg.stack.max_context = if paged { 128 } else { 16 };
        let step = stepper::<PlainLatent>(&cfg);
        let w = weights(&program::<PlainLatent>(&cfg), &mut Noise(seed));
        let seq: Vec<u32> = (0..ctx).map(|i| ((i * 5 + 1) % 31) as u32).collect();
        let want = fwd_argmax(&cfg, &w, &seq, None);
        let rows: Vec<Row> = (0..ctx).map(|p| row(0, seq[p], p as u32)).collect();
        let mut eng = if paged {
            let mut r = tessera_engine::Recipe::default();
            r.share_kept(128);
            tessera_engine::testing::open_engine(&step, &w, 128, &r, &host_settings())
        } else {
            open_target(&step, &w, 16, &host_settings())
        };
        let mut at = 0;
        for &n in chunks {
            assert_eq!(eng.step(&rows[at..at + n]).unwrap(), want[at..at + n]);
            at += n;
        }
        for t in at..ctx {
            assert_eq!(eng.step(&rows[t..t + 1]).unwrap()[0], want[t]);
        }
    }
}

#[test]
fn hy4_vision_runs() {
    use tessera_engine::hy4::{VisionConfig, vision_program};
    use tessera_engine::progress::Progress;
    use tessera_engine::{Linear, Model, Recipe, Weight};
    let vc = VisionConfig::small();
    let g = vision_program::<Linear>(&vc);
    let ws: Vec<Weight> = g
        .weights
        .iter()
        .map(|w| {
            let shape: Vec<usize> =
                w.ty.shape
                    .0
                    .iter()
                    .map(|d| d.value(&g.dims, &|_| None).unwrap() as usize)
                    .collect();
            Weight::Floats(Tensor::f32(
                shape.clone(),
                vec![0.01f32; shape.iter().product()],
            ))
        })
        .collect();
    let host = host_settings();
    let mut model =
        Model::open_loaded(g, &Recipe::default(), &host, &ws, &Progress::default()).unwrap();
    let d = vc.patch_dim() as usize;
    let ins = [
        Tensor::f32(vec![2, 4, d], vec![0.1f32; 8 * d]),
        Tensor::u32(vec![2, 4, 4], vec![1u32; 32]),
        Tensor::f32(vec![2, 4, 4], vec![0.25f32; 32]),
        Tensor::u32(vec![2, 4, 2], (0..8).flat_map(|_| [0u32, 8]).collect()),
    ];
    assert_eq!(
        model.run(&ins).unwrap()[0].floats().unwrap().len(),
        2 * vc.out_hidden as usize
    );
}

fn open_rank(
    graph: fn() -> tessera_graph::Graph,
    links: Option<[tessera_engine::comm::Sockets; 2]>,
    recipe: &tessera_lower::Recipe,
    ctx: usize,
) -> tessera_engine::Engine {
    use tessera_engine::comm::Transport;
    use tessera_engine::testing::{float_weights, two_place};
    let settings = host_settings();
    let g = graph();
    let stored = float_weights(&g, 3);
    let mut eng = match links {
        Some([sums, ctl]) => {
            let ctl: Box<dyn Transport> = Box::new(ctl);
            tessera_engine::Engine::open_ranked(
                g,
                ctx,
                (recipe, &settings),
                two_place(false),
                sums,
                ctl,
            )
            .unwrap()
        }
        None => tessera_engine::Engine::open(g, ctx, recipe, &settings).unwrap(),
    };
    eng.load(&stored).unwrap();
    eng
}

fn with_pair(
    graph: fn() -> tessera_graph::Graph,
    recipe: &tessera_lower::Recipe,
    ctx: usize,
    body: impl FnOnce(&mut tessera_engine::Engine, &mut tessera_engine::Engine),
) {
    let [[s0, s1], [c0, c1]] = tessera_engine::testing::loopback_links();
    let cloned = recipe.clone();
    let follower = std::thread::spawn(move || {
        open_rank(graph, Some([s1, c1]), &cloned, ctx)
            .follow()
            .unwrap();
    });
    let mut lead = open_rank(graph, Some([s0, c0]), recipe, ctx);
    let mut alone = open_rank(graph, None, recipe, ctx);
    body(&mut lead, &mut alone);
    lead.dismiss().unwrap();
    follower.join().unwrap();
}

#[test]
fn ranks_snap_floor() {
    use tessera_models::qwen4_exp;
    for (floor, saved) in [(u32::MAX, false), (0, true)] {
        let mut shape = tessera_lower::Knobs::default();
        shape.parse(&format!("kv:snap_floor_mib={floor}")).unwrap();
        let recipe = tessera_lower::Recipe {
            shape,
            ..tessera_lower::Recipe::default()
        };
        with_pair(
            || qwen4_exp::stepper::<qwen4_exp::Moe>(&qwen4_exp::Config::tiny()),
            &recipe,
            16,
            |lead, _| {
                let got = [
                    lead.copy_state(0, 4, true).unwrap(),
                    lead.copy_state(0, 4, false).unwrap(),
                    lead.copy_state(0, 2, true).unwrap(),
                ];
                assert_eq!(got, [saved, saved, true]);
            },
        );
    }
}

#[test]
fn ranks_coalesce() {
    use tessera_engine::testing::{collect_ids, req};
    use tessera_engine::{Batch, Engine, Fair};
    let mut shape = tessera_lower::Knobs::default();
    shape.parse("batch:rows=4").unwrap();
    shape.parse("coalesce:min_prefix=4").unwrap();
    let recipe = tessera_lower::Recipe {
        shape,
        ..tessera_lower::Recipe::default()
    };
    let graph = || {
        let mut c = Config::hy4_small();
        c.stack.max_seqs = 4;
        stepper::<PlainLatent>(&c)
    };
    let pfx: Vec<u32> = (0..12).map(|i| (i * 3) % 29 + 1).collect();
    let run = |e: &mut Engine| {
        let mut b = Batch::new(e, Box::new(Fair));
        b.reuse();
        let taken: Vec<_> = [40u32, 45]
            .into_iter()
            .map(|t| {
                let mut toks = pfx.clone();
                toks.extend([t, t + 1]);
                let (tx, rx) = std::sync::mpsc::channel();
                b.submit(req(&toks, 3), Box::new(move |ev| tx.send(ev).is_ok()));
                rx
            })
            .collect();
        while b.step().unwrap() {}
        taken
            .into_iter()
            .map(|r| collect_ids(&r.try_iter().collect::<Vec<_>>()))
            .collect::<Vec<_>>()
    };
    with_pair(graph, &recipe, 32, |lead, alone| {
        let got = run(lead);
        assert_eq!(got, run(alone));
        assert_eq!((got[0].len(), got[1].len()), (3, 3));
    });
}

#[test]
fn ranks_reuse_snap() {
    use tessera_engine_hooks::{Hooks, Kept, SlotSnaps, release_snaps};
    use tessera_models::qwen4_exp;
    let mk_recipe = |floor: u32| {
        let mut shape = tessera_lower::Knobs::default();
        shape.parse(&format!("kv:snap_floor_mib={floor}")).unwrap();
        tessera_lower::Recipe {
            shape,
            ..tessera_lower::Recipe::default()
        }
    };
    let graph = || qwen4_exp::stepper::<qwen4_exp::Moe>(&qwen4_exp::Config::tiny());
    let prompt: Vec<u32> = (1..=6).collect();
    for (f0, f1, want_saved) in [(u32::MAX, 0, false), (0, u32::MAX, false), (0, 0, true)] {
        let [[s0, s1], [c0, c1]] = tessera_engine::testing::loopback_links();
        let (r0, r1) = (mk_recipe(f0), mk_recipe(f1));
        let run_rank = move |links, r: &tessera_lower::Recipe, p: &[u32]| {
            let mut eng = open_rank(graph, Some(links), r, 16);
            let mut snaps = SlotSnaps::new(1);
            let mut kept = Kept::new(1, 16);
            let saved = Hooks::copy_state(&mut eng, 0, 4, true).unwrap();
            snaps.save(true, &mut eng, 0, (p.len(), p.len())).unwrap();
            let got = snaps.take(0);
            kept.finish_exact_snaps(0, p.to_vec(), got, p.len());
            release_snaps(&mut eng, Some(&mut kept), 0);
            let adopt = kept.admit_any(p, p.len() - 1, (true, 0)).unwrap();
            (saved, adopt.slot, adopt.skip)
        };
        let p1 = prompt.clone();
        let fol = std::thread::spawn(move || run_rank([s1, c1], &r1, &p1));
        let lead_res = run_rank([s0, c0], &r0, &prompt);
        let fol_res = fol.join().unwrap();
        assert_eq!(lead_res, fol_res);
        assert_eq!(lead_res.0, want_saved);
    }
}
