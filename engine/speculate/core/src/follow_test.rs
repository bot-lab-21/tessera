use crate::follow::{BATCH_GROW_TAG, bad_markers, decode_grow, decode_told, encode_grow};
use tessera_engine_comm::{Reader, Writer};
use tessera_engine_hooks::{Error, Request, ThinkLimit, TokenSeq};

fn decode_grow_msg(bytes: &[u8]) -> Option<(usize, usize, bool)> {
    let mut r = Reader(bytes);
    (r.u32()? == BATCH_GROW_TAG)
        .then(|| decode_grow(&mut r))
        .flatten()
}

#[test]
fn grow_and_request_codec() {
    let grow = encode_grow(4, 150, true);
    assert_eq!(
        decode_told(&grow, decode_grow_msg).unwrap(),
        Some((4, 150, true))
    );
    let opt = encode_grow(2, 200, false);
    assert_eq!(
        decode_told(&opt, decode_grow_msg).unwrap(),
        Some((2, 200, false))
    );
    let mut bad_req = grow.clone();
    bad_req[12] = 2;
    assert!(matches!(
        decode_told(&bad_req, decode_grow_msg),
        Err(Error::Wire)
    ));
    assert!(matches!(
        decode_told(&grow[..grow.len() - 1], decode_grow_msg),
        Err(Error::Wire)
    ));
    let mut extra = grow;
    extra.push(0);
    assert!(matches!(
        decode_told(&extra, decode_grow_msg),
        Err(Error::Wire)
    ));
    let bad_tag = 99u32.to_le_bytes();
    assert!(matches!(
        decode_told(&bad_tag, decode_grow_msg),
        Err(Error::Wire)
    ));
    assert!(decode_told(&[], decode_grow_msg).unwrap().is_none());
    let big = (1usize << 32) + 1;
    let req = Request {
        tokens: vec![1, 2],
        max_tokens: big,
        min_tokens: big + 2,
        logprobs: Some(big + 6),
        ..Default::default()
    };
    let mut rw = Writer(Vec::new());
    req.encode(&mut rw);
    let rdec = Request::decode(&mut Reader(&rw.0)).unwrap();
    assert_eq!(rdec.max_tokens, u32::MAX as usize);
    assert_eq!(rdec.min_tokens, u32::MAX as usize);
    assert_eq!(rdec.logprobs, Some(u32::MAX as usize));
    let bad_tok = TokenSeq {
        ids: [1, 2, 3, 4],
        len: 5,
    };
    let bad_req = Request {
        tokens: vec![1, 2],
        think: Some(ThinkLimit {
            open: bad_tok,
            close: TokenSeq::one(2),
            budget: 8,
            inside: false,
        }),
        ..Default::default()
    };
    assert!(bad_markers(&bad_req));
}
