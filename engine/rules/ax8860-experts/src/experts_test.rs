use crate::experts::max_rank_dist;

#[test]
fn rank_dist_sums_one() {
    for (all, count, distinct) in [(64, 16, 56), (256, 64, 100), (384, 96, 200), (128, 4, 60)] {
        let sum: f64 = max_rank_dist(all, count, distinct)
            .iter()
            .map(|&(_, p)| p)
            .sum();
        assert!((sum - 1.0).abs() < 1e-9, "{all}/{count}/{distinct}: {sum}");
    }
}
