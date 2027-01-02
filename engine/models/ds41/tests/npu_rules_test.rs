//! NPU rules for the small model and its drafter.

use tessera_ax8860_axk::testutil::{assert_covered, device};
use tessera_graph::DimName::{Context, Picks, Rows, Segments, Seqs};
use tessera_graph::Role;
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::kernels::CopyBytes;
use tessera_lower::{Backend, PEEK, Pins, Source, Wants, lower_upto};
use tessera_models_ds41::ds41::{Config, Moe, dspark, stepper};
use tessera_rules as _;

#[test]
fn small_npu_rules() {
    let mut cfg = Config::ds41_small();
    cfg.stack.taps = vec![2, 3];
    let drafter = dspark::Config::small(&cfg);
    let (gt, gd) = (stepper::<Moe>(&cfg), dspark::stepper::<Moe>(&drafter));
    for g in [&gt, &gd] {
        for rows in [1, 5] {
            assert_covered(g, &[(Seqs, 2), (Rows, rows), (Context, 16), (Picks, 1)]);
        }
    }
    for act in [BF16_FORM, F32_FORM] {
        let dev = device(Pins::all(BF16_FORM).activations(act).kept(BF16_FORM));
        let sz = [
            (Seqs, 1),
            (Rows, 6),
            (Context, 16),
            (Segments, 1),
            (PEEK, 1),
        ];
        let w = Wants::roles(&gt, 0, &[Role::Logits, Role::Taps]);
        let p = lower_upto(&gt, 0, w, &sz, &[Context, Segments], &dev).unwrap();
        assert!(
            p.promotes > 0
                && p.steps[p.promote()]
                    .iter()
                    .all(|s| s.kernel.name() == CopyBytes::NAME)
        );
        for s in p
            .steps
            .iter()
            .filter(|s| !s.kernel.crosses() && !s.launches().is_empty())
        {
            assert!(
                matches!(s.kernel.source(), Source::Fixed { text, .. } if !text[Backend::Ax8860].is_empty())
            );
        }
    }
}
