//! Which GPU backend this build dispatches to.

use crate::device::Device;
use crate::launch::Launch;
pub use tessera_platform::backend::Backend;
use tessera_platform::pressure::{Pressure, Snapshot, Unshared};

/// Work generic over one backend's context type.
pub trait OnGpu {
    type Out;
    fn on<D: Device + Launch<Kernel = <D as Device>::Kernel>>(self) -> Self::Out;
}

/// Runs `work` on the context type `gpu` names, if built.
pub fn dispatch<W: OnGpu>(gpu: Option<Backend>, work: W) -> Result<W::Out, W> {
    match gpu {
        #[cfg(target_os = "macos")]
        Some(Backend::Metal) => Ok(work.on::<crate::metal::Context>()),
        #[cfg(feature = "cuda")]
        Some(Backend::Cuda) => Ok(work.on::<crate::cuda::Context>()),
        #[cfg(feature = "rocm")]
        Some(Backend::Rocm) => Ok(work.on::<crate::rocm::Context>()),
        #[cfg(feature = "intel")]
        Some(Backend::Intel) => Ok(work.on::<crate::intel::Context>()),
        #[cfg(feature = "ax8860")]
        Some(Backend::Ax8860) => Ok(work.on::<crate::ax8860::Context>()),
        _ => Err(work),
    }
}

/// The backend this build uses, if any.
pub fn available() -> Option<Backend> {
    if cfg!(target_os = "macos") {
        return Some(Backend::Metal);
    }
    // Runtimes load only at dispatch, unless both are built.
    match (cfg!(feature = "cuda"), cfg!(feature = "rocm")) {
        (true, true) if !cuda_ready() && rocm_ready() => Some(Backend::Rocm),
        (true, _) => Some(Backend::Cuda),
        (false, true) => Some(Backend::Rocm),
        (false, false) if cfg!(feature = "intel") => Some(Backend::Intel),
        (false, false) if cfg!(feature = "ax8860") => Some(Backend::Ax8860),
        (false, false) => None,
    }
}

/// Whether `backend` can run kernels here.
pub fn ready(backend: Backend) -> bool {
    match backend {
        // Hosted macOS runners lack a working Metal device.
        Backend::Metal => cfg!(target_os = "macos") && !ci(),
        Backend::Cuda => cuda_ready(),
        Backend::Rocm => rocm_ready(),
        Backend::Intel => intel_ready(),
        Backend::Ax8860 => ax8860_ready(),
    }
}

/// This build's backend, when it can run kernels here.
pub fn picked() -> Option<Backend> {
    available().filter(|b| ready(*b))
}

/// Whether this build can dispatch to `backend`.
pub fn built(backend: Backend) -> bool {
    match backend {
        Backend::Metal => cfg!(target_os = "macos"),
        Backend::Cuda => cfg!(feature = "cuda"),
        Backend::Rocm => cfg!(feature = "rocm"),
        Backend::Intel => cfg!(feature = "intel"),
        Backend::Ax8860 => cfg!(feature = "ax8860"),
    }
}

/// A GPU on this host whose backend this build lacks.
pub fn unbuilt() -> Option<Backend> {
    Backend::ALL
        .iter()
        .copied()
        .find(|b| !built(*b) && present(*b))
}

/// Whether the driver files of a `backend` GPU exist.
fn present(backend: Backend) -> bool {
    let any = |paths: &[&str]| paths.iter().any(|p| std::path::Path::new(p).exists());
    match backend {
        Backend::Metal => cfg!(target_os = "macos"),
        #[cfg(windows)]
        #[allow(
            clippy::disallowed_methods,
            reason = "SystemRoot locates the OS driver, it is not a tessera setting"
        )]
        Backend::Cuda => {
            std::path::Path::new(&std::env::var_os("SystemRoot").unwrap_or("C:\\Windows".into()))
                .join("System32/nvcuda.dll")
                .exists()
        }
        #[cfg(not(windows))]
        Backend::Cuda => any(&["/dev/nvidiactl", "/proc/driver/nvidia/version"]),
        Backend::Rocm => any(&["/dev/kfd"]),
        // Common Intel display devices must not stop a CPU run.
        Backend::Intel => false,
        Backend::Ax8860 => any(&["/opt/lib/libax_interpreter.so"]),
    }
}

/// Why each built GPU runtime failed to load.
pub fn missing() -> Option<String> {
    if picked().is_some() {
        return None;
    }
    #[allow(unused_mut)]
    let mut why: Vec<String> = Vec::new();
    #[cfg(feature = "cuda")]
    if let Err(e) = crate::cuda::driver::init() {
        why.push(e.to_string());
    }
    #[cfg(feature = "rocm")]
    if let Err(e) = crate::rocm::cached_context() {
        why.push(e.to_string());
    }
    #[cfg(feature = "ax8860")]
    if let Err(e) = crate::ax8860::cached_context() {
        why.push(e.to_string());
    }
    (!why.is_empty()).then(|| why.join("; "))
}

/// Host memory pressure and other users of device `ordinal`.
#[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
pub fn pressure(gpu: Option<Backend>, ordinal: usize) -> Snapshot {
    match gpu {
        #[cfg(feature = "cuda")]
        Some(Backend::Cuda) => crate::cuda::driver::nvml::Gpu(ordinal).snapshot(),
        _ => Unshared.snapshot(),
    }
}

/// Whether a CUDA driver loads and `cuInit` succeeds.
fn cuda_ready() -> bool {
    #[cfg(feature = "cuda")]
    return crate::cuda::driver::init().is_ok();
    #[cfg(not(feature = "cuda"))]
    false
}

/// Whether a HIP runtime loads and sees a device.
fn rocm_ready() -> bool {
    #[cfg(feature = "rocm")]
    return crate::rocm::cached_context().is_ok();
    #[cfg(not(feature = "rocm"))]
    false
}

fn intel_ready() -> bool {
    #[cfg(feature = "intel")]
    return crate::intel::cached_context().is_ok();
    #[cfg(not(feature = "intel"))]
    false
}

fn ax8860_ready() -> bool {
    #[cfg(feature = "ax8860")]
    return crate::ax8860::cached_context().is_ok();
    #[cfg(not(feature = "ax8860"))]
    false
}

/// Parses a CUDA target into `(major, minor, suffix)`.
pub fn cuda_arch(target: &str) -> Result<(u32, u32, &'static str), crate::Error> {
    parse_cuda_arch(target)
        .ok_or_else(|| crate::Error::Cuda(format!("invalid CUDA target {target:?}")))
}

fn parse_cuda_arch(target: &str) -> Option<(u32, u32, &'static str)> {
    let raw = target.trim();
    if raw.is_empty() || !raw.is_ascii() {
        return None;
    }
    let stripped = raw
        .strip_prefix("compute_")
        .or_else(|| raw.strip_prefix("sm_"))
        .unwrap_or(raw);
    let (body, suffix) = match stripped.as_bytes().last().copied() {
        Some(b'a') => (&stripped[..stripped.len() - 1], "a"),
        Some(b'f') => (&stripped[..stripped.len() - 1], "f"),
        _ => (stripped, ""),
    };
    if !body.bytes().all(|b| b.is_ascii_digit() || b == b'.') {
        return None;
    }
    let (major, minor) = match body.split_once('.') {
        Some((hi, lo)) => (hi.parse::<u32>(), lo.parse::<u32>()),
        None if body.len() >= 2 => {
            let (hi, lo) = body.split_at(body.len() - 1);
            (hi.parse::<u32>(), lo.parse::<u32>())
        }
        None => return None,
    };
    let (Ok(major), Ok(minor)) = (major, minor) else {
        return None;
    };
    if major == 0 || minor > 9 {
        return None;
    }
    // Blackwell targets require arch-specific PTX for MXFP8 MMA.
    let suffix = match suffix.is_empty() && major >= 12 {
        true => "a",
        false => suffix,
    };
    Some((major, minor, suffix))
}

/// Whether a hosted CI runner is running this process.
#[allow(clippy::disallowed_methods, reason = "the one variable tests read")]
fn ci() -> bool {
    std::env::var_os("CI").is_some()
}
