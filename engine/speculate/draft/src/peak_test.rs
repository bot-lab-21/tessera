use crate::peak::probe_row_grid;
use crate::speculate::{Drafter, tap_row_bucket};
use crate::speculate_test::{loaded, spec};
use crate::warm::tap_buckets_desc;
use tessera_engine::Settings;
use tessera_models::dflash;

#[test]
fn peak_bucket_sound() {
    let seen = |d: &Drafter| {
        let r = &d.core.runner;
        r.base().planned().max(r.held().total())
    };
    let pk = |d: &Drafter| d.peak_bytes(Some(1024));
    assert_eq!((tap_row_bucket(135), tap_row_bucket(24576)), (256, 24576));
    assert_eq!(Drafter::tap_bucket(7, 24576, 65536), 24576);
    let desc = tap_buckets_desc(5, 24576, 65536);
    assert!(desc.first() == Some(&24576) && desc.contains(&12288));
    let s = Settings::default();
    let mk = |slots, sw| {
        let mut c = dflash::Config::toy(&spec(16, 16, 2, true), 4, 0, slots, 1024);
        c.sliding_window = sw;
        loaded(&dflash::stepper::<()>(&c), 1024, 4, 19, &s)
    };
    let (mut sw, mut full, mut w) = (mk(4, Some(8)), mk(4, None), mk(32, Some(8)));
    let (p0, p1, p2) = (pk(&sw), pk(&full), pk(&w));
    assert!(p0 == sw.peak_bytes(Some(512)) && p0 < p1);
    let caps = (w.sliding_solo_cap(1024), w.solo_prefill_cap(1024, 1024));
    assert_eq!(caps, (Some(256), 256));
    assert!(w.batch_row_cap(1024) > 256 && p2 == w.peak_bytes(Some(512)));
    for (d, p) in [(&mut sw, p0), (&mut full, p1), (&mut w, p2)] {
        d.warm(1024).unwrap();
        assert!(p >= seen(d));
    }
    let df = probe_row_grid(24576, 32768, false);
    let mt = probe_row_grid(24576, 32768, true);
    assert!([3072, 6144, 12288, 24576].iter().all(|m| df.contains(m)));
    assert!(!mt.contains(&3072) && mt.contains(&4096));
}
