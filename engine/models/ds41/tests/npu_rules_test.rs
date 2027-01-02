//! NPU rules for the small model and its drafter.

use tessera_ax8860_axk::testutil::assert_covered;
use tessera_graph::DimName::{Context, Picks, Rows, Seqs};
use tessera_models_ds41::ds41::{Config, Moe, dspark, stepper};
use tessera_rules as _;

#[test]
fn small_npu_rules() {
    let cfg = Config::ds41_small();
    let drafter = dspark::Config::small(&cfg);
    for g in [stepper::<Moe>(&cfg), dspark::stepper::<Moe>(&drafter)] {
        for rows in [1, 5] {
            assert_covered(&g, &[(Seqs, 2), (Rows, rows), (Context, 16), (Picks, 1)]);
        }
    }
}
