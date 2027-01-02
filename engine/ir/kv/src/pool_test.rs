use crate::{Error, Evict, Oldest, Pool, Tag};

const T: Tag = Tag(0);

fn mk(pages: usize, rows: usize) -> Pool {
    Pool::new(pages, rows, Box::new(Oldest::default()))
}

#[test]
fn admission_snapshot_and_oldest() {
    let mut p = mk(4, 2);
    let a = p.reserve(T, 1, 6).unwrap();
    assert_eq!(p.reserve(T, 1, 4), Err(Error::NoRoom(2)));
    let s = p.stats();
    assert_eq!((s.size, s.active, s.worst), (8, 2, 6));
    p.retain(a).unwrap();
    let s = p.stats();
    assert_eq!((s.live_runs, s.kept_runs, s.active, s.idle), (0, 1, 0, 2));
    p.release(a).unwrap();
    p.reserve(T, 1, 8).unwrap();

    let mut p = mk(4, 2);
    let run = p.reserve(T, 1, 2).unwrap();
    let (snap, before) = (p.clone(), p.digest());
    p.widen(run, 4).unwrap();
    p.grow(run, 4).unwrap();
    assert_ne!(p.digest(), before);
    assert_eq!(snap.digest(), before);

    let mut policy = Oldest::default();
    for at in [2, 0, 1] {
        policy.retained(at);
    }
    policy.used(2);
    assert_eq!(policy.victim(), Some(2));
    policy.gone(2);
    assert_eq!(policy.victim(), Some(0));
}

#[test]
fn shared_writes_and_cow() {
    let mut p = mk(8, 2);
    let a = p.reserve(T, 3, 6).unwrap();
    let b = p.fork(a, 3, 6).unwrap();
    let [first, last] = p.pages(a).unwrap()[..] else {
        panic!("two pages")
    };
    let copies = p.grow(b, 4).unwrap();
    assert_eq!((copies.len(), copies[0].from, copies[0].rows), (1, last, 1));
    assert_eq!(p.pages(b).unwrap(), [first, copies[0].to]);
    assert_eq!(p.grow(a, 4).unwrap(), []);

    let mut p = mk(3, 2);
    let a = p.reserve(T, 5, 6).unwrap();
    p.retain(a).unwrap();
    let b = p.fork(a, 3, 4).unwrap();
    let tail = *p.pages(b).unwrap().last().unwrap();
    assert_eq!(p.grow(b, 4).unwrap(), []);
    assert_eq!(*p.pages(b).unwrap().last().unwrap(), tail);
}

#[test]
fn retained_fork_and_adopt() {
    let mut p = mk(4, 2);
    let a = p.reserve(T, 3, 8).unwrap();
    p.grow(a, 8).unwrap();
    p.truncate(a, 3).unwrap();
    p.retain(a).unwrap();
    let b = p.fork(a, 3, 4).unwrap();
    assert_eq!(p.pages(b), p.pages(a));
    p.release(b).unwrap();
    p.reserve(T, 8, 8).unwrap();
    assert_eq!(p.pages(a), Err(Error::Unknown(a)));

    let mut p = mk(2, 4);
    let a = p.reserve(T, 3, 4).unwrap();
    p.reserve(T, 3, 4).unwrap();
    p.retain(a).unwrap();
    assert_eq!(p.fork(a, 2, 4), Err(Error::NoRoom(1)));
    let page = p.pages(a).unwrap().to_vec();
    let b = p.adopt(a, 2, 4).unwrap();
    assert_eq!(p.adopt(b, 2, 4), Err(Error::Live(b)));
    assert_eq!((p.pages(b).unwrap(), p.rows(b)), (&page[..], Ok(2)));
    assert_eq!(p.rows(a), Err(Error::Unknown(a)));
    p.grow(b, 4).unwrap();
}

/// Random calls on small pools. The pool checks itself.
#[test]
fn random_calls() {
    for pages in [4, 6, 8, 12] {
        for mut seed in 1..=4u64 {
            let (mut p, mut runs) = (mk(pages, 4), Vec::new());
            for _ in 0..1000 {
                seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let pick = (seed >> 33) as usize;
                let run = runs.get(pick / 8 % runs.len().max(1)).copied();
                let before = p.digest();
                let done = match (pick % 8, run) {
                    (7, Some(r)) => p.widen(r, 8 + pick % 17),
                    (1, Some(r)) => p.fork(r, pick % 9, 16).map(|r| runs.push(r)),
                    (2, Some(r)) => p.grow(r, pick % 17).map(drop),
                    (3, Some(r)) => p.truncate(r, pick % 9),
                    (4, Some(r)) => p.retain(r),
                    (5, Some(r)) => p.release(r).map(|()| runs.retain(|o| *o != r)),
                    (6, Some(r)) => p.adopt(r, pick % 9, 16).map(|n| {
                        runs.retain(|o| *o != r);
                        runs.push(n);
                    }),
                    _ => p.reserve(T, pick % 9, 8 + pick % 9).map(|r| runs.push(r)),
                };
                if done.is_err() {
                    assert_eq!(p.digest(), before);
                }
            }
        }
    }
}

#[test]
fn widen_and_widen_all() {
    let mut p = mk(3, 4);
    let (a, b) = (p.reserve(T, 4, 4).unwrap(), p.reserve(T, 4, 4).unwrap());
    p.widen(a, 8).unwrap();
    p.grow(a, 8).unwrap();
    assert_eq!(p.widen(b, 8), Err(Error::NoRoom(1)));
    p.release(a).unwrap();
    p.widen(b, 12).unwrap();
    p.grow(b, 12).unwrap();

    let mut p = mk(3, 4);
    let (a, b) = (p.reserve(T, 4, 4).unwrap(), p.reserve(T, 4, 4).unwrap());
    assert!(p.can_widen(a, 8));
    let before = p.digest();
    assert_eq!(p.widen_all(&[(a, 8), (b, 8)]), Err(Error::NoRoom(2)));
    assert_eq!(p.digest(), before);
    p.release(b).unwrap();
    assert!(p.can_widen(a, 12));
    p.widen_all(&[(a, 8)]).unwrap();
    assert_eq!(p.grow(a, 8).unwrap(), []);
}

#[test]
fn expand_shrink_and_freed() {
    let mut p = mk(2, 4);
    let a = p.reserve(T, 4, 8).unwrap();
    assert_eq!(p.reserve(T, 4, 4), Err(Error::NoRoom(1)));
    let orig = p.pages(a).unwrap().to_vec();
    p.expand(4);
    assert_eq!((p.pages_total(), p.pages(a).unwrap()), (4, &orig[..]));
    let b = p.reserve(T, 4, 8).unwrap();
    p.grow(a, 8).unwrap();
    p.grow(b, 8).unwrap();
    assert!(!p.shrink(2));
    p.release(a).unwrap();
    p.retain(b).unwrap();
    assert!(!p.shrink(2));
    p.release(b).unwrap();
    assert!(p.shrink(2));
    assert_eq!((p.pages_total(), p.stats().size), (2, 8));
    p.reserve(T, 4, 8).unwrap();

    let mut p = mk(4, 2);
    for _ in 0..2 {
        for _ in 0..100 {
            let run = p.reserve(T, 2, 8).unwrap();
            p.grow(run, 8).unwrap();
            p.truncate(run, 2).unwrap();
            p.retain(run).unwrap();
            p.release(run).unwrap();
        }
        assert_eq!(p.take_freed(), [1, 2, 3, 0]);
    }
}
