use super::Admitted;
use super::tuned::{Policy, lone};
use super::wire::{WireMsg, decode_msg, encode_grow, encode_round};
use crate::dual::DualSelector;
use crate::solo::decode_told;
use crate::spec_len::SpecLen;
use crate::suffix::SuffixCfg;
use tessera_engine_comm::{Reader, Writer};
use tessera_engine_hooks::{Error, ExactAdopt, Request};
use tessera_speculate_core::adaptive::ModeTokens;

#[test]
fn grow_wire_codec() {
    let grow = encode_grow(4, 150, true);
    assert!(matches!(
        decode_told(&grow, decode_msg).unwrap(),
        Some(WireMsg::Grow {
            need: 4,
            pct: 150,
            required: true
        })
    ));
    let big = (1usize << 32) + 1;
    let mut mtoks = ModeTokens::default();
    mtoks.backticks.insert(9, "```".to_owned());
    (mtoks.tool_open, mtoks.tool_close) = (vec![3, 4], vec![5]);
    let sel = DualSelector::new(SpecLen::fixed(1), SpecLen::fixed(2))
        .with_dwell(big + 1)
        .with_probe(big + 4)
        .with_mode_tokens(mtoks.clone());
    let mut sw = Writer(Vec::new());
    sel.encode(&mut sw);
    let sdec = DualSelector::decode(&mut Reader(&sw.0)).unwrap();
    assert_eq!((sdec.dwell, sdec.probe_every), (big + 1, big + 4));
    assert_eq!(sdec.mode_tokens(), mtoks);
    let policy = Policy {
        chunk: 64,
        prefill_rows: 0,
        pool: [150, 4],
        lone: lone(&|_, _| None),
        probe: 16,
        suffix: SuffixCfg::OFF,
        gumbel: false,
        draft_temp_cap_milli: 0,
        draft_off: false,
        headroom: 64,
    };
    let (spec, toks) = (SpecLen::fixed(2), ModeTokens::default());
    for frame in [
        encode_round(7, &[1], &[], None, policy, &[], None),
        encode_round(7, &[], &[], None, policy, &[1, 2], Some((&spec, &toks))),
    ] {
        for cut in 1..frame.len() {
            assert!(matches!(
                decode_told(&frame[..cut], decode_msg),
                Err(Error::Wire)
            ));
        }
    }
    let mut oom = Writer(Vec::new());
    oom.u32(2).u32(7).u32s(&[]).u32(u32::MAX);
    assert!(matches!(decode_told(&oom.0, decode_msg), Err(Error::Wire)));
    let mk_adm = |skip, request| Admitted {
        slot: 0,
        adopt: ExactAdopt::plain(0, skip),
        request,
        sink: None,
        guided: false,
        mrope_delta: 0,
    };
    for adm in [
        mk_adm(0, Request::default()),
        mk_adm(
            2,
            Request {
                tokens: vec![1, 2],
                ..Default::default()
            },
        ),
    ] {
        let frame = encode_round(7, &[], &[adm], None, policy, &[], None);
        assert!(matches!(decode_told(&frame, decode_msg), Err(Error::Wire)));
    }
    let zero_chunk = Policy { chunk: 0, ..policy };
    let zframe = encode_round(7, &[], &[], None, zero_chunk, &[], None);
    assert!(matches!(decode_told(&zframe, decode_msg), Err(Error::Wire)));
}
