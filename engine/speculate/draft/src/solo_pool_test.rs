//! Unit tests for rank-agreed solo KV pool growth and rollback.

use crate::solo_pool::{PoolCap, PoolOps, SoloMeta, SoloPool};
use std::sync::mpsc;
use tessera_engine_hooks::Error;
use tessera_engine_hooks::lanes::Lanes;

struct FakeOps {
    lanes: Option<Lanes>,
    ctx: usize,
    max_pages: usize,
    fail_above: Option<usize>,
    fatal: bool,
    tx: mpsc::Sender<usize>,
    rx: mpsc::Receiver<usize>,
    barrier: Option<(mpsc::Sender<u8>, mpsc::Receiver<u8>)>,
}

impl PoolOps for FakeOps {
    fn max_pool_pages(&self) -> usize {
        self.max_pages
    }
    fn slots(&self) -> usize {
        1
    }
    fn ranked(&self) -> bool {
        true
    }
    fn lanes(&self) -> Option<&Lanes> {
        self.lanes.as_ref()
    }
    fn lanes_mut(&mut self) -> Option<&mut Lanes> {
        self.lanes.as_mut()
    }
    fn sync_min(&mut self, value: usize) -> Result<usize, Error> {
        self.tx.send(value).unwrap();
        Ok(value.min(self.rx.recv().unwrap()))
    }
    fn resize_kv_pool(&mut self, target_pages: usize) -> Result<usize, Error> {
        let Some(lanes) = &mut self.lanes else {
            return Ok(0);
        };
        let cur = lanes.pages();
        let local_fail = target_pages > cur && self.fail_above.is_some_and(|c| target_pages > c);
        let tag = match (local_fail, self.fatal) {
            (false, _) => 0u8,
            (true, false) => 1,
            (true, true) => 2,
        };
        let fail_tag = match &self.barrier {
            Some((btx, brx)) => {
                btx.send(tag).unwrap();
                tag.max(brx.recv().unwrap())
            }
            None => tag,
        };
        if fail_tag == 2 {
            return Err(Error::Run(tessera_run::Error::Inconsistent));
        }
        if fail_tag == 1 {
            return Err(Error::Run(tessera_run::Error::OverBudget {
                planned: target_pages as u64,
                budget: cur as u64,
            }));
        }
        lanes.set_pool(target_pages);
        Ok(target_pages)
    }
}

type RankOut = (Result<bool, Error>, usize);

fn run_pair(
    start: (usize, usize),
    fail_above: Option<usize>,
    fatal: bool,
    barrier: bool,
    need: usize,
) -> (RankOut, RankOut) {
    let ((tx0, rx1), (tx1, rx0)) = (mpsc::channel(), mpsc::channel());
    let (b0, b1) = match barrier {
        true => {
            let ((s0, r1), (s1, r0)) = (mpsc::channel(), mpsc::channel());
            (Some((s0, r0)), Some((s1, r1)))
        }
        false => (None, None),
    };
    let mk = |init, fail, fat, (tx, rx), barrier| FakeOps {
        lanes: Some(Lanes::new(16, 4, 1, init)),
        ctx: 64,
        max_pages: 4,
        fail_above: fail,
        fatal: fat,
        tx,
        rx,
        barrier,
    };
    let mut a = mk(start.0, None, false, (tx0, rx0), b0);
    let mut b = mk(start.1, fail_above, fatal, (tx1, rx1), b1);
    let meta = |o: &FakeOps| SoloMeta {
        overlap: false,
        pools: vec![PoolCap::from_parts(o.ctx, o.lanes(), o.max_pages)],
    };
    let (ma, mb) = (meta(&a), meta(&b));
    let metas = vec![ma.encode(), mb.encode()];
    let (metas_b, mb_clone) = (metas.clone(), mb.clone());
    let h = std::thread::spawn(move || {
        let (_, mut pools) = SoloPool::agree_meta(&metas_b, &mb_clone).unwrap();
        (
            pools[0].ensure_ops(&mut b, need),
            b.lanes.as_ref().map_or(0, Lanes::pages),
        )
    });
    let (_, mut pools) = SoloPool::agree_meta(&metas, &ma).unwrap();
    let ra = pools[0].ensure_ops(&mut a, need);
    (
        (ra, a.lanes.as_ref().map_or(0, Lanes::pages)),
        h.join().unwrap(),
    )
}

#[test]
fn tp_peer_oom_retry() {
    // Peer OOM at doubled goal retries exact need across ranks.
    let ((ra, pa), (rb, pb)) = run_pair((2, 2), Some(3), false, false, 40);
    assert_eq!((ra.unwrap(), rb.unwrap(), pa, pb), (true, true, 3, 3));
    // Peer OOM at exact need rolls back leader symmetrically.
    let ((ra, pa), (rb, pb)) = run_pair((2, 2), Some(2), false, false, 40);
    assert_eq!((ra.unwrap(), rb.unwrap(), pa, pb), (false, false, 2, 2));
    // Peer Inconsistent error rolls back leader and propagates Inconsistent.
    let ((ra, pa), (rb, pb)) = run_pair((2, 2), Some(2), true, false, 40);
    assert!(matches!(
        ra,
        Err(Error::Run(tessera_run::Error::Inconsistent))
    ));
    assert!(matches!(
        rb,
        Err(Error::Run(tessera_run::Error::Inconsistent))
    ));
    assert_eq!((pa, pb), (2, 2));
    // Unequal starting pages still enter collective replan without deadlock.
    let ((ra, pa), (rb, pb)) = run_pair((2, 4), None, false, true, 56);
    assert_eq!((ra.unwrap(), rb.unwrap(), pa, pb), (true, true, 4, 4));
    // Collective replan peer OOM retries exact need cleanly.
    let ((ra, pa), (rb, pb)) = run_pair((2, 2), Some(3), false, true, 40);
    assert_eq!((ra.unwrap(), rb.unwrap(), pa, pb), (true, true, 3, 3));
}

#[test]
fn tp_agree_meta_layouts() {
    let mk = |ov, l: Option<Lanes>, c| SoloMeta {
        overlap: ov,
        pools: vec![PoolCap::from_parts(c, l.as_ref(), 4)],
    };
    let agree = |ov: (bool, bool), la: Option<Lanes>, ca: usize, lb: Option<Lanes>, cb: usize| {
        let (ma, mb) = (mk(ov.0, la, ca), mk(ov.1, lb, cb));
        let metas = vec![ma.encode(), mb.encode()];
        (
            SoloPool::agree_meta(&metas, &ma),
            SoloPool::agree_meta(&metas, &mb),
        )
    };
    // Mixed paged and dense ranks agree on current rows.
    let (ra, rb) = agree((true, false), Some(Lanes::new(16, 4, 1, 2)), 64, None, 64);
    let ((oa, pa), (ob, pb)) = (ra.unwrap(), rb.unwrap());
    assert_eq!(
        (oa, ob, pa[0].max_ctx, pb[0].max_ctx),
        (false, false, 32, 32)
    );
    // All-dense ranks with unequal contexts agree on the minimum.
    let (ra, rb) = agree((true, true), None, 64, None, 32);
    let ((oa, pa), (ob, pb)) = (ra.unwrap(), rb.unwrap());
    assert_eq!((oa, ob, pa[0].max_ctx, pb[0].max_ctx), (true, true, 32, 32));
    // Incompatible paged layouts fail symmetrically on both ranks.
    let (ra, rb) = agree(
        (true, true),
        Some(Lanes::new(64, 1, 1, 1)),
        64,
        Some(Lanes::new(16, 4, 1, 4)),
        64,
    );
    assert!(matches!(ra, Err(Error::RowPlace)));
    assert!(matches!(rb, Err(Error::RowPlace)));
    // Mismatched pool counts fail with a wire error.
    let (ma, mb) = (
        mk(true, None, 64),
        SoloMeta {
            overlap: true,
            pools: vec![],
        },
    );
    let metas = vec![ma.encode(), mb.encode()];
    assert!(matches!(
        SoloPool::agree_meta(&metas, &ma),
        Err(Error::Wire)
    ));
}
