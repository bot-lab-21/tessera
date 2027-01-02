use super::*;

fn feed(sam: &mut SuffixSam, h: &mut Vec<u32>, toks: &[u32], cap: usize) {
    for &tok in toks {
        let pos = h.len() as u32;
        h.push(tok);
        sam.extend_capped(tok, pos, cap);
    }
}

#[test]
fn frozen_sam_miss() {
    const CAP: usize = 24;
    let (mut sam, mut h) = (SuffixSam::new(), Vec::new());
    let prefix: Vec<u32> = (100..122).collect();
    feed(&mut sam, &mut h, &prefix, CAP);
    assert!(sam.nodes.len() + 2 > CAP);
    let frozen = sam.nodes.len();
    assert_eq!(sam.last_len, 22);

    for tok in [999u32, 998, 997] {
        feed(&mut sam, &mut h, &[tok], CAP);
        assert_eq!(sam.nodes.len(), frozen);
        assert_eq!((sam.last, sam.last_len), (0, 0));
        assert!(sam.find_match(&h, &[], 22, (2, 0), None).is_none());
    }
}

#[test]
fn frozen_sam_match() {
    const CAP: usize = 24;
    let (mut sam, mut h) = (SuffixSam::new(), Vec::new());
    let prefix: Vec<u32> = (100..122).collect();
    feed(&mut sam, &mut h, &prefix, CAP);
    let frozen = sam.nodes.len();
    assert!(frozen + 2 > CAP);

    feed(&mut sam, &mut h, &[999, 105, 106, 107], CAP);
    assert_eq!(sam.nodes.len(), frozen);

    let want_empty = SamMatch {
        len: 3,
        pos: 7,
        alt_pos: None,
        occ: 1,
        agree: 0,
    };
    assert_eq!(sam.find_match(&h, &[], 22, (2, 0), None), Some(want_empty));

    let want_extra = SamMatch {
        len: 5,
        pos: 9,
        alt_pos: None,
        occ: 1,
        agree: 0,
    };
    assert_eq!(
        sam.find_match(&h, &[108, 109], 22, (2, 0), None),
        Some(want_extra)
    );
    assert!(sam.find_match(&h, &[108, 999], 22, (2, 0), None).is_none());
}

#[test]
fn frozen_sam_partial() {
    const CAP: usize = 24;
    let (mut sam, mut h) = (SuffixSam::new(), Vec::new());
    let prefix: Vec<u32> = (10..32).collect();
    feed(&mut sam, &mut h, &prefix, CAP);
    assert!(sam.nodes.len() + 2 > CAP);

    feed(&mut sam, &mut h, &[999, 13, 14, 15], CAP);
    assert_eq!(sam.last_len, 3);
    assert_eq!(sam.nodes[sam.last as usize].len, 6);

    let want_partial = SamMatch {
        len: 3,
        pos: 5,
        alt_pos: None,
        occ: 1,
        agree: 0,
    };
    assert_eq!(
        sam.find_match(&h, &[], 22, (2, 0), None),
        Some(want_partial)
    );

    let want_ext = SamMatch {
        len: 4,
        pos: 6,
        alt_pos: None,
        occ: 1,
        agree: 0,
    };
    assert_eq!(sam.find_match(&h, &[16], 22, (2, 0), None), Some(want_ext));

    sam.clear();
    assert_eq!((sam.last, sam.last_len, sam.nodes.len()), (0, 0, 1));
    assert!(sam.find_match(&h, &[], 22, (2, 0), None).is_none());
}

#[test]
fn frozen_sam_link_hop() {
    const CAP: usize = 24;
    let (mut sam, mut h) = (SuffixSam::new(), Vec::new());
    feed(&mut sam, &mut h, &[7, 1, 2, 3, 4, 8, 1, 2, 3, 5], CAP);
    for tok in 100u32..140 {
        if sam.nodes.len() + 2 > CAP {
            break;
        }
        feed(&mut sam, &mut h, &[tok], CAP);
    }
    assert!(sam.nodes.len() + 2 > CAP);
    let pl = h.len();

    feed(&mut sam, &mut h, &[999, 7, 1, 2, 3, 5], CAP);
    assert_eq!(sam.last_len, 4);
    assert_eq!(sam.nodes[sam.last as usize].len, 10);

    let want = SamMatch {
        len: 4,
        pos: 9,
        alt_pos: None,
        occ: 1,
        agree: 0,
    };
    assert_eq!(sam.find_match(&h, &[], pl, (2, 0), None), Some(want));
}
