//! Peer memory setup and rank agreement.

use super::fused::Peers;
#[cfg(target_os = "linux")]
use super::shm;
use super::{
    BASE, CommError, Device, DeviceBuffer, Error, Gpu, MAX_RANKS, P2pKnobs, Transport,
    ack_offset_for, area_bytes_for, bytes_of, resident_payload, resident_ranges_for,
    slot_bytes_for,
};
use tessera_gpukit::device::IpcHandle;

pub(super) fn agree<T>(
    boot: &mut dyn Transport,
    local: Result<T, Error>,
    failure: &str,
) -> Result<T, Error> {
    let verdicts = boot.exchange(&[u8::from(local.is_ok())])?;
    let value = local?;
    if verdicts.len() != boot.ranks() as usize || verdicts.iter().any(|v| v.as_slice() != [1]) {
        return Err(CommError::Fit(failure.into()).into());
    }
    Ok(value)
}

pub(super) enum Area<D: Device> {
    Ipc {
        _peers: Peers<D>,
        buffer: DeviceBuffer<D>,
    },
    #[cfg(target_os = "linux")]
    Shm(shm::ShmArea<D>),
}

impl<D: Device> Area<D> {
    pub(super) fn open(
        ctx: &D,
        boot: &mut dyn Transport,
        resolved: &P2pKnobs,
        max_floats: usize,
        table: &mut [u64; MAX_RANKS],
    ) -> Result<Self, Error> {
        let (rank, ranks) = (boot.rank(), boot.ranks());
        let max_bytes = max_floats * 4;
        let slot_bytes = slot_bytes_for(max_floats);
        let bytes = area_bytes_for(ranks, slot_bytes);
        let ack_off = ack_offset_for(ranks, slot_bytes);
        let residency = ctx.residency();
        let page = residency.map_or(1, |r| r.page(bytes));
        let pinning = residency.filter(|_| resolved.resident);
        // Page padding keeps every residency range aligned in bounds.
        let area = DeviceBuffer::alloc(ctx, bytes.next_multiple_of(page))?;
        area.zero()?;
        let ack_stride = if D::BACKEND == Gpu::Intel { 8 } else { 1 };
        let acks = vec![BASE - 1; ranks as usize * ack_stride];
        ctx.upload(area.device_ptr() + ack_off as u64, bytes_of(&acks))?;
        ctx.finish()?;

        let exported = ctx
            .ipc()
            .ok_or_else(|| D::error("this device has no GPU IPC".into()))
            .and_then(|ipc| Ok((ipc, ipc.export(area.device_ptr())?)));
        let raw_handles = boot.exchange(exported.as_ref().map_or(&[], |(_, h)| &h.0[..]))?;
        let (ipc, _) = exported?;
        if raw_handles.len() != ranks as usize {
            return Err(Error::Comm(CommError::Fit("handle count mismatch".into())));
        }
        if let Some(p) = raw_handles.iter().position(|raw| raw.len() != 64) {
            return Err(Error::Comm(CommError::Fit(format!("rank {p} handle size"))));
        }
        table[rank as usize] = area.device_ptr();
        let mut peers = Peers {
            ctx: ctx.clone(),
            opened: Vec::with_capacity(ranks as usize - 1),
            resident: Vec::new(),
        };
        let mut open_err: Option<Error> = None;
        let mut residency_err = None;
        for (p, raw) in raw_handles.iter().enumerate() {
            if p == rank as usize {
                continue;
            }
            let bytes: [u8; 64] = raw.as_slice().try_into().expect("64-byte handle");
            let ptr = match ipc.import(IpcHandle(bytes)) {
                Ok(ptr) => ptr,
                Err(e) => {
                    open_err = Some(e.into());
                    break;
                }
            };
            peers.opened.push(ptr);
            table[p] = ptr;
            // Best effort: residency must never fail the transport.
            if let Some(residency) = pinning.filter(|_| residency_err.is_none()) {
                let payload = resident_payload(resolved.one_shot_max);
                for (off, len) in resident_ranges_for(ranks, payload, page, max_bytes) {
                    let at = ptr + off as u64;
                    residency_err = residency.make_resident(at, len).err();
                    if residency_err.is_some() {
                        break;
                    }
                    peers.resident.push((at, len));
                }
            }
        }
        // Every rank reports open status so auto fallback stays synced.
        let verdicts = boot.exchange(&[u8::from(open_err.is_none())])?;
        if open_err.is_some()
            || verdicts.len() != ranks as usize
            || verdicts.iter().any(|v| v.as_slice() != [1])
        {
            let err =
                open_err.unwrap_or_else(|| CommError::Fit("peer IPC open failed".into()).into());
            #[cfg(target_os = "linux")]
            if D::BACKEND == Gpu::Cuda {
                drop(peers);
                // Close every import before freeing exported memory.
                boot.exchange(&[])?;
                drop(area);
                return shm::register(ctx, boot, slot_bytes, table, err).map(Self::Shm);
            }
            return Err(err);
        }
        if let Some(e) = residency_err {
            eprintln!("rank {rank}: peer residency unavailable, first-touch faults stay: {e}");
        }
        Ok(Self::Ipc {
            _peers: peers,
            buffer: area,
        })
    }
}
