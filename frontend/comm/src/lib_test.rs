use crate::{shm, sockets_within, transient};
use std::io::{self, ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::AtomicBool;
use std::time::Duration;
use tessera_engine::comm::{Error, Shm, Sockets, Transport};
use tessera_testkit::{tcp_bind, tcp_connect};

/// A rank 0 listener, its address, and two-rank addresses.
fn bound() -> (TcpListener, SocketAddr, [SocketAddr; 2]) {
    let listener = tcp_bind().unwrap();
    let addr = listener.local_addr().unwrap();
    (listener, addr, [addr, addr])
}

/// Connects to `addr` and names rank 1.
fn rank1(addr: SocketAddr) -> TcpStream {
    let mut stream = tcp_connect(addr).unwrap();
    stream.write_all(&1u32.to_le_bytes()).unwrap();
    stream
}

/// Accepts rank 1 on `listener` in a thread.
fn accept0(
    listener: TcpListener,
    addrs: Vec<SocketAddr>,
    wait: Duration,
) -> std::thread::JoinHandle<Result<Sockets, Error>> {
    std::thread::spawn(move || sockets_within(0, listener, &addrs, wait, None))
}

/// Rank 1 skips a stale file for rank 0's.
#[test]
fn shm_joins() {
    let path = tessera_testkit::scratch(&format!("join-{}", std::process::id()));
    let stale = std::fs::File::create(&path).unwrap();
    stale.set_len(Shm::room(2, 16) as u64 + 2).unwrap();
    std::thread::scope(|s| {
        let late = s.spawn(|| shm(&path, 1, 2, 16).unwrap());
        std::thread::sleep(Duration::from_millis(20));
        let mut first = shm(&path, 0, 2, 16).unwrap();
        let mut late = late.join().unwrap();
        let a = s.spawn(move || first.exchange(&[7]).unwrap());
        assert_eq!(late.exchange(&[8]).unwrap(), [vec![7], vec![8]]);
        assert_eq!(a.join().unwrap(), [vec![7], vec![8]]);
    });
    assert!(!path.exists());
}

/// Handshake rejects sandbox errors and aborts.
#[test]
fn sockets_fast_fails() {
    for (kind, want) in [
        (ErrorKind::ConnectionRefused, true),
        (ErrorKind::Interrupted, true),
        (ErrorKind::PermissionDenied, false),
        (ErrorKind::AddrNotAvailable, false),
        (ErrorKind::NetworkUnreachable, false),
        (ErrorKind::HostUnreachable, false),
        (ErrorKind::TimedOut, false),
    ] {
        assert_eq!(transient(&io::Error::from(kind)), want);
    }
    let (listener, _, addrs) = bound();
    let abort = AtomicBool::new(true);
    let aborted = sockets_within(0, listener, &addrs, Duration::from_millis(30), Some(&abort));
    assert!(matches!(aborted, Err(Error::Io(e)) if e.kind() == ErrorKind::ConnectionAborted));
}

/// A stray connection is dropped and the real rank joins.
#[test]
fn stray_bytes_dropped() {
    let (listener, addr, addrs) = bound();
    let acceptor = accept0(listener, addrs.to_vec(), Duration::from_secs(10));
    let mut stray = tcp_connect(addr).unwrap();
    stray.write_all(b"GET /health HTTP/1.1\r\n\r\n").unwrap();
    let _ = stray.read(&mut [0u8; 1]);
    let _rank1 = rank1(addr);
    assert!(acceptor.join().unwrap().is_ok());
}

/// A silent connection cannot block the real ranks.
#[test]
fn silent_stray_dropped() {
    let (listener, addr, addrs) = bound();
    let acceptor = accept0(listener, addrs.to_vec(), Duration::from_secs(5));
    let _silent = tcp_connect(addr).unwrap();
    std::thread::sleep(Duration::from_millis(300));
    let _rank1 = rank1(addr);
    assert!(acceptor.join().unwrap().is_ok());
}

/// Strays alone leave the accept timeout naming the missing rank.
#[test]
fn only_strays_times_out() {
    let (listener, addr, addrs) = bound();
    let mut stray = tcp_connect(addr).unwrap();
    stray.write_all(b"GET /health HTTP/1.1\r\n\r\n").unwrap();
    let Err(Error::Io(e)) = sockets_within(0, listener, &addrs, Duration::from_millis(200), None)
    else {
        panic!("expected accept timeout");
    };
    assert_eq!(e.kind(), ErrorKind::TimedOut);
    let msg = e.to_string();
    let want = "rank 0 timed out after 200ms accepting peers on";
    assert!(msg.contains(want), "{msg}");
    assert!(msg.contains(&format!("rank 1 at {addr}")), "{msg}");
}

/// A rank that already joined stays a fatal fit error.
#[test]
fn duplicate_rank_fatal() {
    let (listener, addr, _) = bound();
    let acceptor = accept0(listener, vec![addr, addr, addr], Duration::from_secs(10));
    let _first = rank1(addr);
    std::thread::sleep(Duration::from_millis(100));
    // A second rank 1 means two ranks share one number.
    let _second = rank1(addr);
    assert!(matches!(acceptor.join().unwrap(), Err(Error::Fit(_))));
}

/// Connect timeout names the rank and peer.
#[test]
fn timeout_diagnostics() {
    let short = Duration::from_millis(30);
    let closed = tcp_bind().unwrap();
    let closed_addr = closed.local_addr().unwrap();
    drop(closed);
    let l1 = tcp_bind().unwrap();
    let a1 = l1.local_addr().unwrap();
    let Err(Error::Io(e)) = sockets_within(1, l1, &[closed_addr, a1], short, None) else {
        panic!("expected connect timeout");
    };
    assert_eq!(e.kind(), ErrorKind::TimedOut);
    let msg = e.to_string();
    let want = format!("rank 1 timed out after 30ms connecting to rank 0 at {closed_addr}");
    assert!(msg.contains(&want), "{msg}");
}
