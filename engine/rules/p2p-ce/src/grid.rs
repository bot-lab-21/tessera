//! Launch, timing and staging helpers shared by persistent-grid collectives.

use tessera_gpukit::device::{Device, overlap};
use tessera_gpukit::launch::{KernelArgs, Launch};
use tessera_lower::Knobs;
use tessera_resident::Error;

/// Binds device `chip` with no row scope for resident collectives.
pub fn chip_knobs(knobs: &Knobs, chip: &str) -> Knobs {
    knobs.for_plan(None, chip)
}

/// Bytes of `prim::Timing` (`enabled`, `waited`, `moved`, `t0`, `t1`).
pub const TIMING_BYTES: usize = 40;

pub fn write_timed<D: Device>(ctx: &D, ptr: u64, on: bool) {
    let _ = ctx.upload(ptr, &u64::from(on).to_ne_bytes());
}

/// Reads `[waited, moved]` ticks at `ptr`, returning seconds since `last`.
pub fn read_ticks<D: Device>(ctx: &D, ptr: u64, last: &mut [u64; 2]) -> Result<[f64; 2], Error> {
    ctx.finish()?;
    let mut raw = [0u8; 16];
    ctx.download(ptr, &mut raw)?;
    let words = raw.as_chunks::<8>().0;
    let now = [u64::from_ne_bytes(words[0]), u64::from_ne_bytes(words[1])];
    let ticks = ctx.ticks();
    let spent = [0, 1].map(|i| now[i].wrapping_sub(last[i]) as f64 / ticks);
    *last = now;
    Ok(spent)
}

/// True when `dst` overlaps ahead of `src`.
pub fn forward_overlap(src: u64, dst: u64, len: u64) -> bool {
    src < dst && dst - src < len
}

/// Moves overlapping forward source into destination before chunked writes.
pub fn stage_forward_overlap<D>(
    ctx: &D,
    kernel: &<D as Device>::Kernel,
    (threads, pdl, chunked): (u32, bool, bool),
    (from, to, bytes): (u64, u64, u64),
) -> Result<u64, Error>
where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
{
    if !chunked || !forward_overlap(from, to, bytes) {
        return Ok(from);
    }
    let mut args = KernelArgs::new();
    args.u64(from).u64(to).u64(bytes);
    overlap(ctx, pdl);
    ctx.launch(kernel, (1, 1, 1), (threads, 1, 1), 0, &mut args)?;
    Ok(to)
}
