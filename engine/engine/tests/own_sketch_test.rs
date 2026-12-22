//! Two-rank `ranks:own_sketch` parity against one rank.

use tessera_engine::Engine;
use tessera_engine::testing::{float_weights, host_settings, loopback_links, row, two_place};
use tessera_graph::Graph;
use tessera_lower::{Recipe, Settings};

#[test]
fn own_sketch_parity() {
    let ergo = || {
        let mut c = tessera_models::ergo::Config::ergo_small();
        (c.stack.hidden, c.stack.head_dim, c.stack.ffn) = (128, 32, 512);
        (c.dense_ffn, c.shared_ffn, c.experts) = (128, 128, 4);
        tessera_models::ergo::stepper_rotated(&c)
    };
    let cfg = || Settings {
        profile: Some(1),
        ..host_settings()
    };
    // Sign weights hold units, the stored pack form.
    let stored = |g: &Graph| {
        let mut all = float_weights(g, 3);
        for (w, of) in all.iter_mut().zip(&g.weights) {
            let signs = tessera_graph::PathSeg::dotted(&of.path).ends_with("signs_out");
            if let (true, tessera_lower::Weight::Floats(t)) = (signs, w) {
                let unit: Vec<f32> = t
                    .floats()
                    .unwrap()
                    .iter()
                    .map(|v| 1f32.copysign(*v))
                    .collect();
                *t = tessera_engine::Tensor::f32(t.shape.clone(), unit);
            }
        }
        all
    };
    let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
    let phase = std::cell::Cell::new(0u64);
    // Logit error and sum count. `split` takes two halves.
    let run = |block: u64, split: bool| {
        let n = if split { 8 } else { 4 };
        let mut r = Recipe::default();
        r.shape.set("ranks:own_rows", 4).unwrap();
        r.shape.set("batch:rows", n as u64).unwrap();
        if split {
            r.shape.set("ranks:split_rows", 8).unwrap();
        }
        if block > 0 {
            r.shape.set("ranks:own_sketch", block).unwrap();
        }
        if phase.get() > 0 {
            r.shape.set("ranks:phase_heavy", phase.get()).unwrap();
        }
        let [[s0, s1], [c0, c1]] = loopback_links();
        let theirs = r.clone();
        let peer = std::thread::spawn(move || {
            let (g, place) = (ergo(), two_place(true));
            let w = stored(&g);
            let mut e =
                Engine::open_ranked(g, 16, (&theirs, &cfg()), place, s1, Box::new(c1)).unwrap();
            e.ready().unwrap();
            e.load(&w).unwrap();
            e.follow().unwrap();
        });
        let (g, place) = (ergo(), two_place(true));
        let w = stored(&g);
        let mut lead = Engine::open_ranked(g, 16, (&r, &cfg()), place, s0, Box::new(c0)).unwrap();
        lead.ready().unwrap();
        lead.load(&w).unwrap();
        let g = ergo();
        let w = stored(&g);
        let mut alone = Engine::open(g, 16, &r, &cfg()).unwrap();
        alone.load(&w).unwrap();
        let tokens = [5, 7, 9, 2, 4, 6, 8, 3];
        let rows: Vec<_> = (0..n).map(|i| row(0, tokens[i], i as u32)).collect();
        let got = lead.last_logits(&rows).unwrap().0;
        let want = alone.last_logits(&rows).unwrap().0;
        let diff: Vec<f32> = got.iter().zip(&want).map(|(x, y)| x - y).collect();
        let off = norm(&diff) / norm(&want);
        assert!(lead.kernels().contains_key("gather_rows"));
        lead.dismiss().unwrap();
        peer.join().unwrap();
        let ranks = lead.ranks().unwrap();
        let spent = &ranks.profiles[0].as_ref().unwrap().spent;
        let sums = ["reduce_scatter", "all_reduce"]
            .into_iter()
            .map(|k| spent.get(k).map_or(0, |s| s.count))
            .sum::<u64>();
        (off, sums)
    };
    for split in [false, true] {
        let [plain, exact, cut] = [0, 1, 4].map(|block| run(block, split));
        assert!(plain.0 < 1e-5 && exact.0 < 1e-5, "{plain:?} {exact:?}");
        // Thirty-two means a pick: error near an eighth.
        assert!(cut.0 > 1e-3 && cut.0 < 0.2, "{split} {cut:?}");
        assert!(
            exact.1 > plain.1 && cut.1 == exact.1,
            "{split} {plain:?} {exact:?} {cut:?}"
        );
    }
    // Grouped sums keep the two-half result at any cut.
    for heavy in [1, 2, 4] {
        phase.set(heavy);
        let [plain, exact] = [0, 1].map(|block| run(block, true));
        assert!(
            plain.0 < 1e-5 && exact.0 < 1e-5,
            "{heavy} {plain:?} {exact:?}"
        );
    }
}
