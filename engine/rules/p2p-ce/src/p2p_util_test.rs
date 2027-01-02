//! Unit tests for `p2p_util`.

use crate::p2p_util::hc_post_fusable;
use tessera_mem::DType;
use tessera_run::HcPostSum;

#[test]
fn hc_post_gate() {
    let mk = |rows, hc, hidden, wire| HcPostSum {
        from: 1,
        hyper: 2,
        inj: 3,
        out: 4,
        rows,
        hc,
        hidden,
        flags: 0,
        wire,
        io_bf16: false,
    };
    assert!(
        hc_post_fusable(&mk(2, 4, 6144, DType::F32)) && hc_post_fusable(&mk(2, 4, 4, DType::F32))
    );
    for (r, h, w, d) in [
        (2, 4, 6143, DType::F32),
        (2, 4, 1, DType::F32),
        (2, 4, 0, DType::F32),
        (2, 4, usize::MAX, DType::F32),
        (0, 4, 6144, DType::F32),
        (2, 0, 6144, DType::F32),
        (2, 4, 6144, DType::F16),
        (1 << 21, 4, 4096, DType::F32),
    ] {
        assert!(!hc_post_fusable(&mk(r, h, w, d)));
    }
}
