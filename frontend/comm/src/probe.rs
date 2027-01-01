//! Probes peer hardware and link speed for collective defaults.

use crate::Sums;
use crate::roce::fabric_rate;
use std::fs;
use std::time::Instant;
use tessera_engine::comm::{Error, Fabric, Transport};
use tessera_engine::{Backend, Settings, Tag};

/// Maximum ranks supported by direct GPU P2P and arx.
const MAX_FAST_RANKS: usize = 8;
/// Fallback per-lane RDMA rate (100 Gb/s) when sysfs lacks it.
const DEFAULT_RDMA_RATE: f64 = 1.25e10;
/// Conservative direct GPU P2P rate (PCIe Gen4 x16 unidirectional).
const P2P_RATE: f64 = 2.5e10;
const P2P_LATENCY: f64 = 2e-6;
const RDMA_GPU_LATENCY: f64 = 5e-6;
const RDMA_HOST_LATENCY: f64 = 1.5e-5;
/// Payload size for the host transport bandwidth probe.
const PROBE_BYTES: usize = 64 << 10;
/// Non-zero host identity used when all peer sockets are loopback.
const LOOPBACK_HOST: u64 = 0x100b_ac40_100b_ac40;

const BACKEND_NONE: u8 = 0;
const BACKEND_METAL: u8 = 1;
const BACKEND_CUDA: u8 = 2;
const BACKEND_ROCM: u8 = 3;
const BACKEND_INTEL: u8 = 4;
const BACKEND_AX8860: u8 = 5;

/// Physical transport and link speed resolved for a rank mesh.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinkInfo {
    /// Resolved collective transport kind.
    pub sums: Sums,
    /// Seconds per hop before payload bytes count.
    pub latency: f64,
    /// Unidirectional bytes per second per link.
    pub rate: f64,
    /// Where `latency` and `rate` came from.
    pub tag: Tag,
}

impl Default for LinkInfo {
    fn default() -> Self {
        Self {
            sums: Sums::Host,
            latency: 1e-4,
            rate: 1e9,
            tag: Tag::Assumed,
        }
    }
}

impl LinkInfo {
    /// Human-readable speed and source tag for startup logs.
    pub fn describe(&self) -> String {
        let gbs = self.rate / 1e9;
        let us = self.latency * 1e6;
        let tag = match self.tag {
            Tag::Measured => "measured",
            Tag::Inferred => "inferred",
            Tag::Assumed => "assumed",
        };
        format!("{gbs:.2} GB/s, {us:.1} us, {tag}")
    }
}

/// Hardware facts one rank exchanges before opening collectives.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PeerCap {
    /// Host identity hash. Zero means unknown.
    pub host: u64,
    /// Encoded GPU backend.
    pub backend: u8,
    /// GPU device ordinal selected by this rank.
    pub device: u32,
    /// Whether an RDMA fabric is configured.
    pub fabric: bool,
    /// Sysfs aggregate RDMA rate in bytes/s, or 0 if unknown.
    pub rdma_rate: f64,
}

impl PeerCap {
    const BYTES: usize = 22;

    /// Gathers this rank's local hardware facts.
    pub fn local(rank: u32, settings: &Settings, fabric: Option<&Fabric>, loopback: bool) -> Self {
        let host = host_id(loopback);
        let backend = encode_backend(settings.gpu());
        let device = settings.device.unwrap_or(rank as usize) as u32;
        let rdma_rate = fabric.and_then(fabric_rate).unwrap_or(0.0);
        Self {
            host,
            backend,
            device,
            fabric: fabric.is_some(),
            rdma_rate,
        }
    }

    /// Encodes this record into 22 little-endian bytes.
    pub(crate) fn to_bytes(self) -> [u8; Self::BYTES] {
        let mut out = [0u8; Self::BYTES];
        out[0..8].copy_from_slice(&self.host.to_le_bytes());
        out[8] = self.backend;
        out[9] = u8::from(self.fabric);
        out[10..14].copy_from_slice(&self.device.to_le_bytes());
        out[14..22].copy_from_slice(&self.rdma_rate.to_bits().to_le_bytes());
        out
    }

    /// Decodes a 22-byte capability record.
    pub(crate) fn from_bytes(raw: &[u8]) -> Option<Self> {
        if raw.len() != Self::BYTES {
            return None;
        }
        let host = u64::from_le_bytes(raw[0..8].try_into().ok()?);
        let backend = raw[8];
        let fabric = raw[9] != 0;
        let device = u32::from_le_bytes(raw[10..14].try_into().ok()?);
        let rdma_rate = f64::from_bits(u64::from_le_bytes(raw[14..22].try_into().ok()?));
        Some(Self {
            host,
            backend,
            device,
            fabric,
            rdma_rate,
        })
    }
}

/// Exchanges `PeerCap` across all ranks in lockstep.
pub fn exchange_caps(
    met: &mut dyn Transport,
    settings: &Settings,
    fabric: Option<&Fabric>,
    loopback: bool,
) -> Result<Vec<PeerCap>, Error> {
    let mine = PeerCap::local(met.rank(), settings, fabric, loopback);
    let raw = met.exchange(&mine.to_bytes())?;
    let mut caps = Vec::with_capacity(raw.len());
    for (r, bytes) in raw.iter().enumerate() {
        let cap = PeerCap::from_bytes(bytes)
            .ok_or_else(|| Error::Fit(format!("rank {r} sent invalid capability record")))?;
        caps.push(cap);
    }
    Ok(caps)
}

/// Selects the collective transport from `want` and peer hardware.
pub fn choose_sums(want: Sums, caps: &[PeerCap]) -> Sums {
    if want != Sums::Auto {
        return want;
    }
    let ranks = caps.len();
    if ranks < 2 {
        return Sums::Host;
    }
    if caps.iter().all(|c| c.fabric) {
        let persistent = caps
            .iter()
            .all(|c| matches!(c.backend, BACKEND_CUDA | BACKEND_ROCM));
        if persistent {
            return if ranks <= MAX_FAST_RANKS {
                Sums::Arx
            } else {
                Sums::Grid
            };
        }
        return Sums::Host;
    }
    let first = caps[0];
    let same_host = first.host != 0 && caps.iter().all(|c| c.host == first.host);
    let p2p_gpu = matches!(
        first.backend,
        BACKEND_CUDA | BACKEND_ROCM | BACKEND_INTEL | BACKEND_AX8860
    ) && caps.iter().all(|c| c.backend == first.backend);
    let mut distinct = true;
    for i in 0..ranks {
        for j in (i + 1)..ranks {
            if caps[i].device == caps[j].device {
                distinct = false;
            }
        }
    }
    if ranks <= MAX_FAST_RANKS && same_host && p2p_gpu && distinct {
        Sums::P2p
    } else {
        Sums::Host
    }
}

/// Link model for `sums`, or `None` for TCP probing.
pub(crate) fn static_link(
    sums: Sums,
    caps: &[PeerCap],
    fabric: Option<&Fabric>,
) -> Option<LinkInfo> {
    match sums {
        Sums::P2p => Some(LinkInfo {
            sums,
            latency: P2P_LATENCY,
            rate: P2P_RATE,
            tag: Tag::Assumed,
        }),
        Sums::Arx | Sums::Grid => {
            let (rate, tag) = rdma_speed(caps, fabric);
            Some(LinkInfo {
                sums,
                latency: RDMA_GPU_LATENCY,
                rate,
                tag,
            })
        }
        Sums::Host | Sums::Auto => fabric.map(|f| {
            let (rate, tag) = rdma_speed(caps, Some(f));
            LinkInfo {
                sums: Sums::Host,
                latency: RDMA_HOST_LATENCY,
                rate,
                tag,
            }
        }),
    }
}

/// Resolves link latency and rate, probing TCP when needed.
pub fn resolve_link(
    met: &mut dyn Transport,
    sums: Sums,
    caps: &[PeerCap],
    fabric: Option<&Fabric>,
) -> Result<LinkInfo, Error> {
    match static_link(sums, caps, fabric) {
        Some(info) => Ok(info),
        None => measure_link(met),
    }
}

/// Measures host transport latency and rate, agreed across ranks.
pub(crate) fn measure_link(met: &mut dyn Transport) -> Result<LinkInfo, Error> {
    met.exchange(&[0u8; 1])?;
    let t0 = Instant::now();
    met.exchange(&[0u8; 1])?;
    met.exchange(&[0u8; 1])?;
    let lat = (t0.elapsed().as_secs_f64() / 2.0).max(1e-6);

    let payload = vec![0u8; PROBE_BYTES];
    let t1 = Instant::now();
    met.exchange(&payload)?;
    let transfer = (t1.elapsed().as_secs_f64() - lat).max(1e-6);
    let rate = (PROBE_BYTES as f64 / transfer).clamp(1e6, 1e12);

    let mut mine = [0u8; 16];
    mine[0..8].copy_from_slice(&lat.to_bits().to_le_bytes());
    mine[8..16].copy_from_slice(&rate.to_bits().to_le_bytes());
    let all = met.exchange(&mine)?;
    let mut worst_lat = lat;
    let mut worst_rate = rate;
    for msg in &all {
        if msg.len() == 16 {
            let l = f64::from_bits(u64::from_le_bytes(msg[0..8].try_into().expect("8 bytes")));
            let r = f64::from_bits(u64::from_le_bytes(msg[8..16].try_into().expect("8 bytes")));
            if l.is_finite() && l > worst_lat {
                worst_lat = l;
            }
            if r.is_finite() && r > 0.0 && r < worst_rate {
                worst_rate = r;
            }
        }
    }
    Ok(LinkInfo {
        sums: Sums::Host,
        latency: worst_lat,
        rate: worst_rate,
        tag: Tag::Measured,
    })
}

fn rdma_speed(caps: &[PeerCap], fabric: Option<&Fabric>) -> (f64, Tag) {
    if !caps.is_empty() && caps.iter().all(|c| c.rdma_rate > 0.0) {
        let mut min_rate = f64::INFINITY;
        for cap in caps {
            if cap.rdma_rate < min_rate {
                min_rate = cap.rdma_rate;
            }
        }
        return (min_rate, Tag::Inferred);
    }
    let lanes = fabric.map_or(1, Fabric::lanes).max(1) as f64;
    (lanes * DEFAULT_RDMA_RATE, Tag::Assumed)
}

fn encode_backend(gpu: Option<Backend>) -> u8 {
    match gpu {
        None => BACKEND_NONE,
        Some(Backend::Metal) => BACKEND_METAL,
        Some(Backend::Cuda) => BACKEND_CUDA,
        Some(Backend::Rocm) => BACKEND_ROCM,
        Some(Backend::Intel) => BACKEND_INTEL,
        Some(Backend::Ax8860) => BACKEND_AX8860,
    }
}

fn host_id(loopback: bool) -> u64 {
    for path in [
        "/proc/sys/kernel/random/boot_id",
        "/etc/machine-id",
        "/var/lib/dbus/machine-id",
    ] {
        if let Ok(text) = fs::read_to_string(path) {
            let trimmed = text.trim();
            if !trimmed.is_empty() {
                return fnv64(trimmed.as_bytes()).max(1);
            }
        }
    }
    if loopback { LOOPBACK_HOST } else { 0 }
}

fn fnv64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}
