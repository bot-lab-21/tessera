use super::{BASE, MAX_RANKS, area_bytes_for, create, fill, fs, join};

#[test]
fn shared_slots() {
    use std::os::unix::fs::PermissionsExt;
    let stride = 8192;
    let (name, creator) = create(2, stride, 4096).unwrap();
    let path = name.0.clone();
    let meta = fs::metadata(&path).unwrap();
    assert_eq!(meta.permissions().mode() & 0o777, 0o600);
    assert!(join(path.as_bytes(), stride).is_err());
    let peer = join(path.as_bytes(), 2 * stride).unwrap();
    drop(name);
    assert!(!std::path::Path::new(&path).exists());
    unsafe {
        for p in [0, stride] {
            assert_eq!(peer.base().add(p).read(), 0);
            let ack = peer.base().add(p + 4096).cast::<u64>();
            assert_eq!(ack.read(), BASE - 1);
            assert_eq!(ack.add(1).read(), BASE - 1);
            assert_eq!(ack.add(2).read(), 0);
        }
        creator.base().add(stride).write(42);
        drop(creator);
        assert_eq!(peer.base().add(stride).read(), 42);
    }
}

#[test]
fn device_offsets() {
    let mut table = [0; MAX_RANKS];
    for ranks in 2..=MAX_RANKS {
        let stride = area_bytes_for(ranks as u32, super::super::SLOT_BYTES).next_multiple_of(4096);
        fill(&mut table[..ranks], 1 << 34, stride);
        assert_eq!(table[0], 1 << 34);
        assert!(
            table[..ranks]
                .windows(2)
                .all(|w| w[1] - w[0] == stride as u64)
        );
        assert!(table[ranks..].iter().all(|&p| p == 0));
    }
}
