//! CUDA peer slots in registered shared memory.

use super::{BASE, CommError, Device, Error, MAX_RANKS, Transport, ack_offset_for, area_bytes_for};
use std::fs::{self, OpenOptions};
use std::io;
use std::os::fd::AsRawFd;
use std::os::unix::fs::OpenOptionsExt;
use std::sync::atomic::{AtomicU64, Ordering};
use tessera_hostmem::Mapped;

unsafe extern "C" {
    fn posix_fallocate(fd: i32, offset: i64, len: i64) -> i32;
}

struct Name(String);

impl Drop for Name {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn create(ranks: u32, stride: usize, offset: usize) -> Result<(Name, Mapped), CommError> {
    assert!(offset.is_multiple_of(8) && offset + ranks as usize * 8 <= stride);
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let seq = NEXT.fetch_add(1, Ordering::Relaxed);
    let path = format!("/dev/shm/tessera-p2p-{}-{seq}.shm", std::process::id());
    let file = OpenOptions::new()
        .create_new(true)
        .mode(0o600)
        .read(true)
        .write(true)
        .open(&path)?;
    let name = Name(path);
    let total = ranks as usize * stride;
    // Reserve tmpfs space before touching pages to avoid SIGBUS.
    let rc = unsafe { posix_fallocate(file.as_raw_fd(), 0, total as i64) };
    if rc != 0 {
        return Err(io::Error::from_raw_os_error(rc).into());
    }
    let map = Mapped::over(file, total)?;
    // Initialize every page before sharing the path.
    unsafe {
        map.base().write_bytes(0, total);
        for p in 0..ranks as usize {
            let ack = map.base().add(p * stride + offset).cast::<u64>();
            for i in 0..ranks as usize {
                ack.add(i).write(BASE - 1);
            }
        }
    }
    Ok((name, map))
}

fn join(path: &[u8], total: usize) -> Result<Mapped, CommError> {
    let path = std::str::from_utf8(path).map_err(|_| CommError::Fit("invalid shm path".into()))?;
    if !path.starts_with("/dev/shm/tessera-p2p-")
        || path.trim_start_matches("/dev/shm/").contains('/')
    {
        return Err(CommError::Fit("missing or invalid p2p shm path".into()));
    }
    let file = OpenOptions::new().read(true).write(true).open(path)?;
    if file.metadata()?.len() != total as u64 {
        return Err(CommError::Fit("p2p shm size mismatch".into()));
    }
    Mapped::over(file, total)
}

pub(super) struct ShmArea<D: Device> {
    ctx: D,
    map: Mapped,
    acks: usize,
}

impl<D: Device> Drop for ShmArea<D> {
    fn drop(&mut self) {
        self.ctx.unregister(self.map.base());
    }
}

impl<D: Device> ShmArea<D> {
    pub(super) fn read_acks(&self, raw: &mut [u8]) {
        assert!(raw.len() <= MAX_RANKS * 8);
        for (i, bytes) in raw.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            // GPU peers publish aligned system-scope stores.
            let ack = unsafe {
                self.map
                    .base()
                    .add(self.acks + 8 * i)
                    .cast::<u64>()
                    .read_volatile()
            };
            bytes.copy_from_slice(&ack.to_ne_bytes());
        }
    }
}

fn fill(table: &mut [u64], base: u64, stride: usize) {
    for (p, ptr) in table.iter_mut().enumerate() {
        *ptr = base + (p * stride) as u64;
    }
}

pub(super) fn register<D: Device>(
    ctx: &D,
    boot: &mut dyn Transport,
    slot_bytes: usize,
    table: &mut [u64; MAX_RANKS],
    reason: Error,
) -> Result<ShmArea<D>, Error> {
    let (rank, ranks) = (boot.rank(), boot.ranks());
    let ack_off = ack_offset_for(ranks, slot_bytes);
    let stride = area_bytes_for(ranks, slot_bytes).next_multiple_of(4096);
    let total = ranks as usize * stride;
    let area = open(boot, stride, ack_off, |map| {
        let base = ctx.register(map.base(), total)?;
        fill(&mut table[..ranks as usize], base, stride);
        Ok(ShmArea {
            ctx: ctx.clone(),
            map,
            acks: rank as usize * stride + ack_off,
        })
    })?;
    if rank == 0 {
        eprintln!(
            "rank 0: p2p IPC unavailable ({reason}), using zero-copy host-mapped P2P (shm, {} MiB)",
            total.div_ceil(1 << 20)
        );
    }
    Ok(area)
}

pub(super) fn open<T>(
    boot: &mut dyn Transport,
    stride: usize,
    offset: usize,
    register: impl FnOnce(Mapped) -> Result<T, Error>,
) -> Result<T, Error> {
    let (rank, ranks) = (boot.rank(), boot.ranks());
    let total = ranks as usize * stride;
    let owner = (rank == 0).then(|| create(ranks, stride, offset));
    let path = match &owner {
        Some(Ok((name, _))) => name.0.as_bytes(),
        _ => &[],
    };
    let paths = boot.exchange(path)?;
    let (_name, map) = match owner {
        Some(Ok((name, map))) => (Some(name), Ok(map)),
        Some(Err(e)) => (None, Err(e)),
        None => (None, join(paths.first().map_or(&[], Vec::as_slice), total)),
    };
    let local = map.map_err(Error::from).and_then(register);
    super::area::agree(boot, local, "peer p2p shm registration failed")
}

#[cfg(test)]
mod shm_test;
