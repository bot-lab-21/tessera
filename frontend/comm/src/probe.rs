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
    /// Sysfs unidirectional PCIe P2P bytes/s, or 0 if unknown.
    pub p2p_rate: f64,
}

impl PeerCap {
    const BYTES: usize = 30;

    /// Gathers this rank's local hardware facts.
    pub fn local(rank: u32, settings: &Settings, fabric: Option<&Fabric>, loopback: bool) -> Self {
        let host = host_id(loopback);
        let backend = encode_backend(settings.gpu());
        let device = settings.device.unwrap_or(rank as usize) as u32;
        let rdma_rate = fabric.and_then(fabric_rate).unwrap_or(0.0);
        let p2p_rate = pcie_p2p_rate(backend, device).unwrap_or(0.0);
        Self {
            host,
            backend,
            device,
            fabric: fabric.is_some(),
            rdma_rate,
            p2p_rate,
        }
    }

    /// Encodes this record into 30 little-endian bytes.
    pub(crate) fn to_bytes(self) -> [u8; Self::BYTES] {
        let mut out = [0u8; Self::BYTES];
        out[0..8].copy_from_slice(&self.host.to_le_bytes());
        out[8] = self.backend;
        out[9] = u8::from(self.fabric);
        out[10..14].copy_from_slice(&self.device.to_le_bytes());
        out[14..22].copy_from_slice(&self.rdma_rate.to_bits().to_le_bytes());
        out[22..30].copy_from_slice(&self.p2p_rate.to_bits().to_le_bytes());
        out
    }

    /// Decodes a 30-byte capability record.
    pub(crate) fn from_bytes(raw: &[u8]) -> Option<Self> {
        if raw.len() != Self::BYTES {
            return None;
        }
        let host = u64::from_le_bytes(raw[0..8].try_into().ok()?);
        let backend = raw[8];
        let fabric = raw[9] != 0;
        let device = u32::from_le_bytes(raw[10..14].try_into().ok()?);
        let rdma_rate = f64::from_bits(u64::from_le_bytes(raw[14..22].try_into().ok()?));
        let p2p_rate = f64::from_bits(u64::from_le_bytes(raw[22..30].try_into().ok()?));
        Some(Self {
            host,
            backend,
            device,
            fabric,
            rdma_rate,
            p2p_rate,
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
        Sums::P2p => {
            let (rate, tag) = p2p_speed(caps);
            Some(LinkInfo {
                sums,
                latency: P2P_LATENCY,
                rate,
                tag,
            })
        }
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

fn p2p_speed(caps: &[PeerCap]) -> (f64, Tag) {
    if !caps.is_empty()
        && caps
            .iter()
            .all(|c| c.p2p_rate.is_finite() && c.p2p_rate > 0.0)
    {
        let min_rate = caps
            .iter()
            .map(|c| c.p2p_rate)
            .fold(f64::INFINITY, f64::min);
        return (min_rate, Tag::Inferred);
    }
    (P2P_RATE, Tag::Assumed)
}

enum Visible {
    Ordinal(usize),
    Bdf(String),
    Any,
    None,
}

fn resolve_visible(device: u32, visible: Option<&str>) -> Visible {
    let Some(raw) = visible else {
        return Visible::Ordinal(device as usize);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Visible::None;
    }
    let Some(entry) = trimmed.split(',').map(str::trim).nth(device as usize) else {
        return Visible::None;
    };
    if let Ok(phys) = entry.parse::<usize>() {
        return Visible::Ordinal(phys);
    }
    if entry.contains(':') {
        return Visible::Bdf(entry.to_ascii_lowercase());
    }
    Visible::Any
}

/// Parses a PCIe sysfs speed string into GT/s.
pub(crate) fn parse_pcie_gt(text: &str) -> Option<f64> {
    let mut words = text.split_whitespace();
    let val: f64 = words.next()?.parse().ok()?;
    let unit = words.next()?;
    if !val.is_finite() || val <= 0.0 || !unit.starts_with("GT/s") {
        return None;
    }
    Some(val)
}

/// Converts PCIe `(gt_per_s, lanes)` into unidirectional P2P bytes/s.
pub(crate) fn pcie_effective_rate(gt: f64, width: u32) -> Option<f64> {
    if !gt.is_finite() || gt <= 0.0 || width == 0 {
        return None;
    }
    let eff = if gt <= 5.5 {
        0.80 * 0.85
    } else if gt <= 40.0 {
        (128.0 / 130.0) * 0.84
    } else {
        (242.0 / 256.0) * 0.88
    };
    Some((gt * 1e9 * f64::from(width) / 8.0) * eff)
}

fn read_pcie_link(dir: &std::path::Path) -> Option<(f64, u32)> {
    let speed = fs::read_to_string(dir.join("max_link_speed"))
        .or_else(|_| fs::read_to_string(dir.join("current_link_speed")))
        .ok()
        .and_then(|s| parse_pcie_gt(&s))?;
    let parse_w = |s: String| s.trim().parse::<u32>().ok().filter(|&w| w > 0);
    let max_w = fs::read_to_string(dir.join("max_link_width"))
        .ok()
        .and_then(parse_w);
    let cur_w = fs::read_to_string(dir.join("current_link_width"))
        .ok()
        .and_then(parse_w);
    let width = match (max_w, cur_w) {
        (Some(m), Some(c)) => m.min(c),
        (Some(m), None) => m,
        (None, Some(c)) => c,
        (None, None) => return None,
    };
    Some((speed, width))
}

/// Effective unidirectional PCIe P2P bytes/s for one sysfs device path.
pub(crate) fn pcie_dir_rate(dev_dir: &std::path::Path) -> Option<f64> {
    let (mut gt, mut width) = read_pcie_link(dev_dir)?;
    let canon = fs::canonicalize(dev_dir).unwrap_or_else(|_| dev_dir.to_path_buf());
    if let Some(parent) = canon.parent()
        && let Some((pgt, pw)) = read_pcie_link(parent)
    {
        gt = gt.min(pgt);
        width = width.min(pw);
    }
    pcie_effective_rate(gt, width)
}

fn nvidia_minor_bdf(proc_nv: &std::path::Path, minor: usize) -> Option<String> {
    let mut dirs: Vec<_> = fs::read_dir(proc_nv).ok()?.flatten().collect();
    dirs.sort_by_key(|e| e.file_name());
    for entry in dirs {
        let info = fs::read_to_string(entry.path().join("information")).ok()?;
        let found = info.lines().find_map(|l| {
            let (k, v) = l.split_once(':')?;
            (k.trim() == "Device Minor").then(|| v.trim().parse::<usize>().ok())?
        });
        if found == Some(minor) {
            let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
            return Some(
                name.strip_prefix("0000")
                    .filter(|r| r.len() >= 12 && r.starts_with("0000:"))
                    .unwrap_or(&name)
                    .to_string(),
            );
        }
    }
    None
}

/// Infers unidirectional PCIe P2P bytes/s from sysfs and procfs roots.
pub(crate) fn pcie_p2p_rate_in(
    sysfs: &std::path::Path,
    proc_nv: &std::path::Path,
    backend: u8,
    device: u32,
    visible: Option<&str>,
) -> Option<f64> {
    let vendor = match backend {
        BACKEND_CUDA => "0x10de",
        BACKEND_ROCM => "0x1002",
        BACKEND_INTEL => "0x8086",
        _ => return None,
    };
    let vis = resolve_visible(device, visible);
    if let (BACKEND_CUDA, Visible::Ordinal(phys)) = (backend, &vis)
        && let Some(bdf) = nvidia_minor_bdf(proc_nv, *phys)
    {
        let p = sysfs.join(&bdf);
        if let Some(rate) = pcie_dir_rate(&p) {
            return Some(rate);
        }
    }
    let mut gpus: Vec<(String, std::path::PathBuf)> = fs::read_dir(sysfs)
        .ok()?
        .flatten()
        .filter_map(|e| {
            let p = e.path();
            let v = fs::read_to_string(p.join("vendor")).ok()?;
            let c = fs::read_to_string(p.join("class")).ok()?;
            let ok = v.trim().eq_ignore_ascii_case(vendor) && c.trim().starts_with("0x03");
            ok.then(|| (e.file_name().to_string_lossy().to_ascii_lowercase(), p))
        })
        .collect();
    gpus.sort_by(|a, b| a.0.cmp(&b.0));
    match vis {
        Visible::Ordinal(phys) => pcie_dir_rate(&gpus.get(phys)?.1),
        Visible::Bdf(want) => {
            let suff = format!(":{want}");
            let (_, p) = gpus
                .iter()
                .find(|(b, _)| *b == want || b.ends_with(&suff))?;
            pcie_dir_rate(p)
        }
        Visible::Any => gpus
            .iter()
            .filter_map(|(_, p)| pcie_dir_rate(p))
            .reduce(f64::min),
        Visible::None => None,
    }
}

#[allow(
    clippy::disallowed_methods,
    reason = "CUDA/ROCm visible-device env for PCIe sysfs lookup"
)]
fn pcie_p2p_rate(backend: u8, device: u32) -> Option<f64> {
    let env_name = match backend {
        BACKEND_CUDA => "CUDA_VISIBLE_DEVICES",
        BACKEND_ROCM => "ROCR_VISIBLE_DEVICES",
        BACKEND_INTEL => "ZE_AFFINITY_MASK",
        _ => return None,
    };
    let visible = std::env::var(env_name).ok().or_else(|| {
        (backend == BACKEND_ROCM)
            .then(|| std::env::var("HIP_VISIBLE_DEVICES").ok())
            .flatten()
    });
    pcie_p2p_rate_in(
        std::path::Path::new("/sys/bus/pci/devices"),
        std::path::Path::new("/proc/driver/nvidia/gpus"),
        backend,
        device,
        visible.as_deref(),
    )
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
