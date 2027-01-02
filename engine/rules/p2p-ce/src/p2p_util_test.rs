//! Tests for stateless P2P area, scheduling, and wire helpers.

use crate::p2p_util::{
    ack_offset_for, area_bytes_for, fused_by_wire, hc_post_fusable, norm_flags,
    resident_ranges_for, touched_ranges_for,
};
use tessera_mem::DType::{Bf16, F16, F32, Fp8};
use tessera_run::HcPostSum;

#[test]
fn p2p_util_checks() {
    let (a, b) = (Some("sum_norm"), Some("sum_norm_bf16"));
    assert_eq!(fused_by_wire(&a, &b, F32), a.as_ref());
    assert_eq!(fused_by_wire(&a, &b, Bf16), b.as_ref());
    assert_eq!(fused_by_wire(&a, &b, F16), None);
    assert_eq!(fused_by_wire(&a, &b, Fp8), None);
    assert_eq!(fused_by_wire(&None::<&str>, &b, Bf16), b.as_ref());
    (0..4u32).for_each(|x| assert_eq!(norm_flags(x & 1 != 0, x & 2 != 0), x));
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
    assert!(hc_post_fusable(&mk(2, 4, 6144, F32)) && hc_post_fusable(&mk(2, 4, 4, F32)));
    for hd in [6143, 0, usize::MAX] {
        assert!(!hc_post_fusable(&mk(2, 4, hd, F32)));
    }
    assert!(!hc_post_fusable(&mk(0, 4, 6144, F32)) && !hc_post_fusable(&mk(2, 0, 6144, F32)));
    assert!(!hc_post_fusable(&mk(2, 4, 6144, F16)) && !hc_post_fusable(&mk(1 << 21, 4, 4096, F32)));
    let (mb, sb) = (16 << 20, (16 << 20) + 4096);
    let (area, pay, ack) = (area_bytes_for(4, sb), 64 << 10, ack_offset_for(4, sb));
    let tch = touched_ranges_for(4, pay, mb);
    let sum = |v: &[(usize, usize)]| v.iter().map(|&(_, l)| l).sum::<usize>();
    assert_eq!(sum(&resident_ranges_for(4, pay, 4096, mb)), sum(&tch));
    for pg in [4 << 10, 64 << 10, 2 << 20] {
        let rs = resident_ranges_for(4, pay, pg, mb);
        let lim = area.next_multiple_of(pg);
        assert!(!rs.is_empty() && rs.windows(2).all(|p| p[0].0 + p[0].1 < p[1].0));
        assert!(
            rs.iter()
                .all(|&(o, l)| o % pg == 0 && l % pg == 0 && o + l <= lim)
        );
        assert!(
            tch.iter()
                .all(|&(o, l)| rs.iter().any(|&(x, n)| x <= o && o + l <= x + n))
        );
        let wh = resident_ranges_for(4, mb, pg, mb);
        assert!(wh.len() < tch.len() && wh.iter().any(|&(x, n)| x <= ack && ack + 4096 <= x + n));
    }
}
