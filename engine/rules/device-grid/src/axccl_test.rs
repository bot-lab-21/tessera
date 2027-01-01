use crate::axccl::{equal_gather, equal_parts, open_handshake};
use std::sync::{Arc, Barrier, Mutex};
use tessera_ax8860_rt::ccl::ROOT_INFO_BYTES;
use tessera_engine_comm::{Error as CommError, Transport};
use tessera_resident::Error;

struct Hub {
    barrier: Barrier,
    slots: Mutex<Vec<Vec<u8>>>,
}

struct MockRank {
    rank: u32,
    ranks: u32,
    hub: Arc<Hub>,
}

impl Transport for MockRank {
    fn rank(&self) -> u32 {
        self.rank
    }
    fn ranks(&self) -> u32 {
        self.ranks
    }
    fn exchange(&mut self, mine: &[u8]) -> Result<Vec<Vec<u8>>, CommError> {
        self.hub.slots.lock().unwrap()[self.rank as usize] = mine.to_vec();
        self.hub.barrier.wait();
        let out = self.hub.slots.lock().unwrap().clone();
        self.hub.barrier.wait();
        Ok(out)
    }
}

fn run_pair(
    f: impl Fn(usize, &mut MockRank) -> Result<usize, Error> + Send + Sync,
) -> (Vec<bool>, Vec<Vec<u8>>) {
    let hub = Arc::new(Hub {
        barrier: Barrier::new(2),
        slots: Mutex::new(vec![Vec::new(); 2]),
    });
    std::thread::scope(|s| {
        let hs: Vec<_> = (0..2)
            .map(|r| {
                let mut tr = MockRank {
                    rank: r as u32,
                    ranks: 2,
                    hub: Arc::clone(&hub),
                };
                let f = &f;
                s.spawn(move || {
                    let ok = f(r, &mut tr).is_ok();
                    let sync = tr.exchange(&[r as u8]).unwrap();
                    (ok, sync.concat())
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).unzip()
    })
}

fn peer(card: u32, dev: i32) -> [u8; 8] {
    let mut b = [0u8; 8];
    b[..4].copy_from_slice(&card.to_le_bytes());
    b[4..].copy_from_slice(&dev.to_le_bytes());
    b
}

fn fail<T>() -> Result<T, Error> {
    Err(Error::Plan("fail".into()))
}

#[test]
fn open_lockstep_parts() {
    let (ok, sync) = run_pair(|r, tr| {
        open_handshake(
            tr,
            || Ok(peer(1, r as i32)),
            || Ok([7; ROOT_INFO_BYTES]),
            || Ok(()),
            |_, _, rk| Ok(rk),
        )
    });
    assert_eq!((ok, sync), (vec![true, true], vec![vec![0, 1]; 2]));

    // Rank 0 or rank 1 missing libaxccl stays in lockstep.
    let (ok, sync) = run_pair(|r, tr| {
        open_handshake(
            tr,
            || Ok(peer(1, r as i32)),
            fail,
            || Ok(()),
            |_, _, rk| Ok(rk),
        )
    });
    assert_eq!((ok, sync), (vec![false, false], vec![vec![0, 1]; 2]));
    let (ok, sync) = run_pair(|r, tr| {
        open_handshake(
            tr,
            || Ok(peer(1, r as i32)),
            || Ok([7; ROOT_INFO_BYTES]),
            fail,
            |_, _, rk| Ok(rk),
        )
    });
    assert_eq!((ok, sync), (vec![false, false], vec![vec![0, 1]; 2]));

    // Rank 1 failing init_rank forces rank 0 fallback in lockstep.
    let (ok, sync) = run_pair(|r, tr| {
        open_handshake(
            tr,
            || Ok(peer(1, r as i32)),
            || Ok([7; ROOT_INFO_BYTES]),
            || Ok(()),
            |_, _, rk| if rk == 0 { Ok(rk) } else { fail() },
        )
    });
    assert_eq!((ok, sync), (vec![false, false], vec![vec![0, 1]; 2]));

    // Unequal parts reject identically across every rank.
    assert_eq!(equal_parts(3, 1, &[2, 1, 3]), None);
    assert_eq!(equal_parts(3, 1, &[2, 2, 2]), Some(2));
    assert_eq!(equal_gather(3, 1, 6), Some(2));
    assert_eq!(equal_gather(3, 2, 6), None);
}
