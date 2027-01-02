//! Shared AX8860P NPU driver and CMM allocator.

#[cfg(feature = "ax8860")]
pub(crate) mod axcl;
#[cfg(feature = "ax8860")]
mod axcl_copy;
#[cfg(feature = "ax8860")]
mod axcl_stage;
#[cfg(feature = "ax8860")]
pub mod ccl;
#[cfg(feature = "ax8860")]
pub mod driver;
#[cfg(feature = "ax8860")]
pub mod graph;
#[cfg(feature = "ax8860")]
mod line;
#[cfg(feature = "ax8860")]
pub mod program;
#[cfg(feature = "ax8860")]
mod queue;
#[cfg(feature = "ax8860")]
pub mod session;
#[cfg(all(feature = "ax8860", any(test, feature = "testutil")))]
mod simulate;

#[cfg(all(test, feature = "ax8860"))]
mod axcl_test;
#[cfg(all(test, feature = "ax8860"))]
mod ccl_test;
#[cfg(all(test, feature = "ax8860"))]
mod driver_test;
#[cfg(all(test, feature = "ax8860"))]
mod line_test;
#[cfg(all(test, feature = "ax8860"))]
mod program_test;
#[cfg(all(test, feature = "ax8860"))]
mod session_test;

/// Compiler identity hashed into on-disk kernel cache keys.
#[cfg(feature = "ax8860")]
pub const COMPILER: &str = "open-npu-tinyc-0.8.1";

/// Loads cached `.axmodel` bytes, rebuilding on miss or error.
#[cfg(feature = "ax8860")]
pub fn compile_cached(
    drv: &driver::Driver,
    source: &str,
    path: Option<&std::path::Path>,
    store: impl FnOnce(&std::path::Path, &[u8]) -> std::io::Result<()>,
) -> Result<driver::KernelHandle, String> {
    let Some(path) = path else {
        return drv.compile(source);
    };
    let parsed = (!source.starts_with(".axasm"))
        .then(|| npu_tinyc::compile::Source::parse(source))
        .transpose()?;
    if let Ok(bytes) = std::fs::read(path)
        && !bytes.is_empty()
    {
        if let Ok(kernel) = drv.load_axmodel_src(&bytes, parsed.clone()) {
            return Ok(kernel);
        }
        let _ = std::fs::remove_file(path);
    }
    let module = match &parsed {
        Some(src) => src.module(&[])?,
        None => npu_tinyc::asm::parse(source)?,
    };
    let bytes = npu_tinyc::asm::write_axmodel(&module)?;
    if !bytes.is_empty() {
        let _ = store(path, &bytes);
    }
    drv.load_axmodel_src(&bytes, parsed)
}
