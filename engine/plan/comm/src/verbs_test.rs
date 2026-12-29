use crate::RoundLimit;

#[test]
fn round_limit_defaults() {
    let get = |secs| RoundLimit::from_secs(secs).get().map(|d| d.as_secs());
    assert_eq!(RoundLimit::default(), RoundLimit::from_secs(300));
    assert_eq!([get(50), get(900), get(0)], [Some(300), Some(900), None]);
    let msg = RoundLimit::from_secs(900).late(1, 6).to_string();
    assert!(msg.ends_with("round 6 within 900 s (--join-timeout)"));
}
