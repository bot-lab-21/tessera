//! A three-phase all-reduce in one persistent grid per rank.

use crate::Args;
use std::error::Error;
use std::time::{Duration, Instant};
use tessera_device::layout::{Item, NONE, Ref};
use tessera_device::{Options, flatten};
use tessera_device_grid::p2p::P2p;
use tessera_engine_comm::{Link, ShmLink, Transport, VerbsLink};
use tessera_frontend_comm::{CAPACITY, Sums, meet, shared, shm};
use tessera_gpukit::backend::OnGpu;
use tessera_gpukit::device::{CaptureOpts, Device, DeviceBuffer, cached_context, capture, graphs};
use tessera_gpukit::launch::Launch;
use tessera_graph::DType;
use tessera_resident::proxy::Op;
use tessera_resident::{LanePlan, Plan, PoolPlan, Resident, USER};
use tessera_run::{SliceOp, Sum};

const STUB: &str = include_str!("all_reduce_stub.cu");
/// Floats per part, and threads per block.
const ELEMENTS: u32 = 4096;
const THREADS: u32 = 256;
const TIMEOUT: Duration = Duration::from_secs(30);
/// Under GB10 MPS, two 48-block grids ran one after another.
const MPS: u32 = 4;

type Outcome = Result<(), Box<dyn Error>>;

/// Runs `rounds` sums on the GPU the settings pick.
pub fn run(args: &Args, rounds: u32) -> Outcome {
    let settings = tessera_frontend_settings::read();
    if args.sums == Sums::P2p {
        tessera_run::select(settings.device.unwrap_or(args.rank as usize));
    }
    let stub = Stub(args, rounds);
    let gpu = settings.gpu().filter(|b| {
        b.persistent() || (args.sums == Sums::P2p && *b == tessera_gpukit::backend::Backend::Intel)
    });
    tessera_gpukit::backend::dispatch(gpu, stub)
        .unwrap_or_else(|_| Err("the stub needs a CUDA, ROCm or Intel GPU".into()))
}

struct Stub<'a>(&'a Args, u32);

impl OnGpu for Stub<'_> {
    type Out = Outcome;

    fn on<D: Device + Launch<Kernel = <D as Device>::Kernel>>(self) -> Outcome {
        let ctx = cached_context::<D>()?;
        match self.0.sums {
            Sums::P2p | Sums::Arx => sum_stub(ctx, self.0, self.1),
            _ => on(ctx, self.0, self.1),
        }
    }
}

/// Runs `rounds` direct P2P or arx sums of `args.size` floats.
fn sum_stub<D>(ctx: &D, args: &Args, rounds: u32) -> Outcome
where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
{
    let (rank, ranks, n) = (args.rank, args.ranks as u32, args.size as usize);
    let mut boot: Box<dyn Transport> = match &args.shm {
        Some(path) => Box::new(shm(path, rank, ranks, CAPACITY)?),
        None => Box::new(meet(rank, &args.addrs, args.listen)?),
    };
    let mut sum: Box<dyn Sum> = match args.sums {
        Sums::P2p => Box::new(P2p::on(ctx, &mut *boot, &args.shape)?.with_schedule(args.sched)),
        Sums::Arx => {
            let fabric = args
                .fabric
                .as_ref()
                .ok_or("--sums arx needs --verbs or --ring")?;
            let settings = tessera_frontend_settings::read();
            tessera_frontend_comm::arx_sums(
                &mut *boot,
                fabric,
                &settings,
                &args.shape,
                &Default::default(),
            )?
        }
        _ => unreachable!(),
    };
    let wire = args.sum_wire.unwrap_or_else(|| sum.wire());
    let close = |got: f32, want: f32| match wire {
        DType::Bf16 | DType::F16 => (got - want).abs() <= want.abs() * 0.02 + 1e-2,
        DType::Fp8 => (got - want).abs() <= want.abs() * 0.12 + 2.0,
        _ => got == want,
    };
    let bytes = n * 4;
    let from = DeviceBuffer::alloc(ctx, bytes)?;
    let to = DeviceBuffer::alloc(ctx, bytes)?;
    let mine: Vec<f32> = (0..n)
        .map(|i| ((rank + 1) * (i as u32 % 97)) as f32)
        .collect();
    from.write_f32(&mine)?;
    to.zero()?;
    for _ in 0..5 {
        sum.sum(from.device_ptr(), to.device_ptr(), n, wire)?;
    }
    ctx.finish()?;
    sum.check()?;
    boot.exchange(&[])?;
    let start = Instant::now();
    for _ in 0..rounds {
        sum.sum(from.device_ptr(), to.device_ptr(), n, wire)?;
    }
    ctx.finish()?;
    sum.check()?;
    let elapsed = start.elapsed().as_secs_f64();
    let mut got = vec![0f32; n];
    to.read_f32(&mut got)?;
    let triangle = (ranks * (ranks + 1) / 2) as f32;
    // Every rank must hold the same bits.
    let bits: Vec<u8> = got.iter().flat_map(|v| v.to_le_bytes()).collect();
    let sums = boot.exchange(&bits)?;
    let mut wrong = sums.iter().filter(|s| **s != sums[0]).count();
    for (i, &v) in got.iter().enumerate() {
        let want = (i % 97) as f32 * triangle;
        wrong += usize::from(!close(v, want));
    }
    // Verify in-place all-reduce.
    sum.sum(to.device_ptr(), to.device_ptr(), n, wire)?;
    ctx.finish()?;
    sum.check()?;
    to.read_f32(&mut got)?;
    for (i, &v) in got.iter().enumerate() {
        let want = (i % 97) as f32 * triangle * ranks as f32;
        wrong += usize::from(!close(v, want));
    }
    // Verify CUDA/HIP graph capture and repeated replay.
    if ctx.graphs().is_some() && sum.capturable() {
        let graph = capture(
            ctx,
            CaptureOpts::default(),
            || -> Result<(), Box<dyn Error>> {
                sum.sum(from.device_ptr(), to.device_ptr(), n, wire)?;
                sum.sum(to.device_ptr(), to.device_ptr(), n, wire)?;
                Ok(())
            },
        )?;
        for _ in 0..4 {
            graphs(ctx)?.replay(&graph)?;
        }
        ctx.finish()?;
        sum.check()?;
        to.read_f32(&mut got)?;
        for (i, &v) in got.iter().enumerate() {
            let want = (i % 97) as f32 * triangle * ranks as f32;
            wrong += usize::from(!close(v, want));
        }
    }
    // Verify multi-row all-gather (direct and graphed).
    let rows = if n >= 4 && n.is_multiple_of(4) { 4 } else { 1 };
    let total = n * ranks as usize;
    let g_out = DeviceBuffer::alloc(ctx, total * 4)?;
    g_out.zero()?;
    let g_ok = sum.gather(from.device_ptr(), g_out.device_ptr(), n, total, rows)?;
    if g_ok {
        ctx.finish()?;
        sum.check()?;
        let mut g_got = vec![0f32; total];
        g_out.read_f32(&mut g_got)?;
        let local_w = n / rows;
        let cols = total / rows;
        for r in 0..rows {
            for k in 0..ranks as usize {
                for c in 0..local_w {
                    let src_i = r * local_w + c;
                    let want = ((k as u32 + 1) * (src_i as u32 % 97)) as f32;
                    let got_v = g_got[r * cols + k * local_w + c];
                    wrong += usize::from(got_v != want);
                }
            }
        }
        if ctx.graphs().is_some() && sum.capturable() {
            g_out.zero()?;
            let graph = capture(
                ctx,
                CaptureOpts::default(),
                || -> Result<(), Box<dyn Error>> {
                    sum.sum(from.device_ptr(), to.device_ptr(), n, wire)?;
                    let ok = sum.gather(from.device_ptr(), g_out.device_ptr(), n, total, rows)?;
                    if !ok {
                        return Err("gather declined inside graph".into());
                    }
                    Ok(())
                },
            )?;
            for _ in 0..4 {
                graphs(ctx)?.replay(&graph)?;
            }
            ctx.finish()?;
            sum.check()?;
            g_out.read_f32(&mut g_got)?;
            for r in 0..rows {
                for k in 0..ranks as usize {
                    for c in 0..local_w {
                        let src_i = r * local_w + c;
                        let want = ((k as u32 + 1) * (src_i as u32 % 97)) as f32;
                        let got_v = g_got[r * cols + k * local_w + c];
                        wrong += usize::from(got_v != want);
                    }
                }
            }
        }
    }
    wrong += check_owned(
        ctx,
        &mut *boot,
        &mut *sum,
        &from,
        (rank, ranks, n, rounds),
        (wire, args.sums),
    )?;
    wrong += check_bf16(ctx, &mut *boot, &mut *sum, (rank, ranks, n), wire)?;
    let us = elapsed * 1e6 / f64::from(rounds);
    let gbs = (bytes as f64 * f64::from(ranks - 1)) / (us * 1e3);
    let kind = match args.sums {
        Sums::Arx => "arx",
        _ => "p2p",
    };
    eprintln!(
        "rank {rank}: {kind} {rounds} sums of {n} floats ({bytes} B, {:?}, {:?}), {wrong} wrong; \
         {us:.2} us/sum, {gbs:.2} GB/s out",
        wire, args.sched
    );
    drop(sum);
    boot.exchange(&[])?;
    match wrong {
        0 => Ok(()),
        _ => Err(format!("{wrong} sums are wrong").into()),
    }
}

/// Verifies and times `reduce_scatter` and `gather_rows`, direct and graphed.
fn check_owned<D>(
    ctx: &D,
    boot: &mut dyn Transport,
    sum: &mut dyn Sum,
    from: &DeviceBuffer<D>,
    (rank, ranks, n, rounds): (u32, u32, usize, u32),
    (wire, sums): (DType, Sums),
) -> Result<usize, Box<dyn Error>>
where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
{
    if !n.is_multiple_of(ranks as usize) {
        return Ok(0);
    }
    let close = |got: f32, want: f32| match wire {
        DType::Bf16 | DType::F16 => (got - want).abs() <= want.abs() * 0.02 + 1e-2,
        DType::Fp8 => (got - want).abs() <= want.abs() * 0.12 + 2.0,
        _ => got == want,
    };
    let part = n / ranks as usize;
    let start = rank as usize * part;
    let triangle = (ranks * (ranks + 1) / 2) as f32;
    let rs_out = DeviceBuffer::alloc(ctx, part * 4)?;
    let gr_out = DeviceBuffer::alloc(ctx, n * 4)?;
    rs_out.zero()?;
    gr_out.zero()?;
    let (fp, rp, gp) = (from.device_ptr(), rs_out.device_ptr(), gr_out.device_ptr());
    let rs_op = SliceOp {
        from: fp,
        to: rp,
        start,
        len: part,
        total: n,
        wire,
        bf16: false,
    };
    if !sum.reduce_scatter(rs_op)? {
        return Ok(0);
    }
    let mut wrong = 0usize;
    let check_buf =
        |buf: &DeviceBuffer<D>, len: usize, base: usize| -> Result<usize, Box<dyn Error>> {
            let mut got = vec![0f32; len];
            buf.read_f32(&mut got)?;
            Ok(got
                .iter()
                .enumerate()
                .filter(|(j, v)| !close(**v, ((base + j) % 97) as f32 * triangle))
                .count())
        };
    ctx.finish()?;
    sum.check()?;
    wrong += check_buf(&rs_out, part, start)?;
    let (rs_us, rs_g_us) = time_op(ctx, boot, sum, rounds, |s| s.reduce_scatter(rs_op))?;
    wrong += check_buf(&rs_out, part, start)?;
    let gr_op = SliceOp {
        from: rp,
        to: gp,
        start,
        len: part,
        total: n,
        wire,
        bf16: false,
    };
    let gr_ok = sum.gather_rows(gr_op)?;
    let (mut gr_us, mut gr_g_us) = (0.0, 0.0);
    if gr_ok {
        ctx.finish()?;
        sum.check()?;
        wrong += check_buf(&gr_out, n, 0)?;
        (gr_us, gr_g_us) = time_op(ctx, boot, sum, rounds, |s| s.gather_rows(gr_op))?;
        wrong += check_buf(&gr_out, n, 0)?;
        // Verify peer-only overlap: from aliases a peer's output slice.
        if ranks > 1 && sums == Sums::Arx {
            let peer = ((rank + 1) % ranks) as usize;
            let mut mine_rs = vec![0f32; part];
            rs_out.read_f32(&mut mine_rs)?;
            let mut aliased = vec![0f32; n];
            aliased[peer * part..(peer + 1) * part].copy_from_slice(&mine_rs);
            gr_out.write_f32(&aliased)?;
            let peer_ptr = gp + (peer * part * 4) as u64;
            let peer_op = SliceOp {
                from: peer_ptr,
                ..gr_op
            };
            if sum.gather_rows(peer_op)? {
                ctx.finish()?;
                sum.check()?;
                wrong += check_buf(&gr_out, n, 0)?;
            }
        }
    }
    eprintln!(
        "rank {rank}: own_rs ({rs_us:.2} us direct, {rs_g_us:.2} us graph) \
         gather_rows={gr_ok} ({gr_us:.2} us direct, {gr_g_us:.2} us graph), {wrong} wrong"
    );
    Ok(wrong)
}

fn to_bf16(v: f32) -> u16 {
    let b = v.to_bits();
    ((b.wrapping_add(0x7FFF + ((b >> 16) & 1))) >> 16) as u16
}

fn from_bf16(h: u16) -> f32 {
    f32::from_bits(u32::from(h) << 16)
}

/// Verifies BF16-I/O sum, gather, reduce_scatter, and gather_rows.
fn check_bf16<D>(
    ctx: &D,
    boot: &mut dyn Transport,
    sum: &mut dyn Sum,
    (rank, ranks, n): (u32, u32, usize),
    wire: DType,
) -> Result<usize, Box<dyn Error>>
where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
{
    let close = |got: f32, want: f32| match wire {
        DType::Fp8 => (got - want).abs() <= want.abs() * 0.12 + 2.0,
        _ => (got - want).abs() <= want.abs() * 0.02 + 1e-2,
    };
    let read_bf16 = |buf: &DeviceBuffer<D>, len: usize| -> Result<Vec<f32>, Box<dyn Error>> {
        let mut raw = vec![0u8; len * 2];
        buf.read_bytes(&mut raw)?;
        Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| from_bf16(u16::from_le_bytes(c)))
            .collect())
    };
    let src_raw: Vec<u8> = (0..n)
        .flat_map(|i| to_bf16(((rank + 1) * (i as u32 % 97)) as f32).to_le_bytes())
        .collect();
    let from = DeviceBuffer::alloc(ctx, n * 2)?;
    let to = DeviceBuffer::alloc(ctx, n * 2)?;
    from.write_bytes(&src_raw)?;
    to.zero()?;
    if !sum.sum_bf16(from.device_ptr(), to.device_ptr(), n, wire)? {
        return Ok(0);
    }
    ctx.finish()?;
    sum.check()?;
    let mut got_raw = vec![0u8; n * 2];
    to.read_bytes(&mut got_raw)?;
    let peers = boot.exchange(&got_raw)?;
    let mut wrong = peers.iter().filter(|p| **p != peers[0]).count();
    let triangle = (ranks * (ranks + 1) / 2) as f32;
    for (i, v) in read_bf16(&to, n)?.into_iter().enumerate() {
        wrong += usize::from(!close(v, (i % 97) as f32 * triangle));
    }
    // Verify in-place BF16 sum and CUDA-graphed replay.
    sum.sum_bf16(to.device_ptr(), to.device_ptr(), n, wire)?;
    ctx.finish()?;
    sum.check()?;
    for (i, v) in read_bf16(&to, n)?.into_iter().enumerate() {
        wrong += usize::from(!close(v, (i % 97) as f32 * triangle * ranks as f32));
    }
    if ctx.graphs().is_some() && sum.capturable() {
        let graph = capture(
            ctx,
            CaptureOpts::default(),
            || -> Result<(), Box<dyn Error>> {
                sum.sum_bf16(from.device_ptr(), to.device_ptr(), n, wire)?;
                Ok(())
            },
        )?;
        for _ in 0..3 {
            graphs(ctx)?.replay(&graph)?;
        }
        ctx.finish()?;
        sum.check()?;
        for (i, v) in read_bf16(&to, n)?.into_iter().enumerate() {
            wrong += usize::from(!close(v, (i % 97) as f32 * triangle));
        }
    }
    // Verify BF16 multi-row all-gather.
    let rows = if n >= 4 && n.is_multiple_of(4) { 4 } else { 1 };
    let total = n * ranks as usize;
    let g_out = DeviceBuffer::alloc(ctx, total * 2)?;
    g_out.zero()?;
    if sum.gather_bf16(from.device_ptr(), g_out.device_ptr(), n, total, rows)? {
        ctx.finish()?;
        sum.check()?;
        let got = read_bf16(&g_out, total)?;
        let (lw, cols) = (n / rows, total / rows);
        for r in 0..rows {
            for k in 0..ranks as usize {
                for c in 0..lw {
                    let want = from_bf16(to_bf16(
                        ((k as u32 + 1) * ((r * lw + c) as u32 % 97)) as f32,
                    ));
                    wrong += usize::from(got[r * cols + k * lw + c] != want);
                }
            }
        }
    }
    // Verify BF16 reduce_scatter and gather_rows.
    if n.is_multiple_of(ranks as usize) {
        let part = n / ranks as usize;
        let start = rank as usize * part;
        let rs_out = DeviceBuffer::alloc(ctx, part * 2)?;
        let gr_out = DeviceBuffer::alloc(ctx, n * 2)?;
        rs_out.zero()?;
        gr_out.zero()?;
        let rs_op = SliceOp {
            from: from.device_ptr(),
            to: rs_out.device_ptr(),
            start,
            len: part,
            total: n,
            wire,
            bf16: true,
        };
        if sum.reduce_scatter(rs_op)? {
            ctx.finish()?;
            sum.check()?;
            for (j, v) in read_bf16(&rs_out, part)?.into_iter().enumerate() {
                wrong += usize::from(!close(v, ((start + j) % 97) as f32 * triangle));
            }
            let gr_op = SliceOp {
                from: rs_out.device_ptr(),
                to: gr_out.device_ptr(),
                start,
                len: part,
                total: n,
                wire,
                bf16: true,
            };
            if sum.gather_rows(gr_op)? {
                ctx.finish()?;
                sum.check()?;
                for (j, v) in read_bf16(&gr_out, n)?.into_iter().enumerate() {
                    wrong += usize::from(!close(v, (j % 97) as f32 * triangle));
                }
            }
        }
    }
    eprintln!("rank {rank}: bf16_io n={n} ({wire:?}), {wrong} wrong");
    Ok(wrong)
}

/// Times `rounds` direct and CUDA-graphed runs of one collective.
fn time_op<D, F>(
    ctx: &D,
    boot: &mut dyn Transport,
    sum: &mut dyn Sum,
    rounds: u32,
    mut call: F,
) -> Result<(f64, f64), Box<dyn Error>>
where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
    F: FnMut(&mut dyn Sum) -> Result<bool, tessera_run::Error>,
{
    for _ in 0..5 {
        call(sum)?;
    }
    ctx.finish()?;
    boot.exchange(&[])?;
    let t0 = Instant::now();
    for _ in 0..rounds {
        call(sum)?;
    }
    ctx.finish()?;
    sum.check()?;
    let direct = t0.elapsed().as_secs_f64() * 1e6 / f64::from(rounds);
    if ctx.graphs().is_none() || !sum.capturable() {
        return Ok((direct, 0.0));
    }
    let graph = capture(
        ctx,
        CaptureOpts::default(),
        || -> Result<(), Box<dyn Error>> {
            if !call(sum)? {
                return Err("collective declined inside graph".into());
            }
            Ok(())
        },
    )?;
    for _ in 0..5 {
        graphs(ctx)?.replay(&graph)?;
    }
    ctx.finish()?;
    boot.exchange(&[])?;
    let tg = Instant::now();
    for _ in 0..rounds {
        graphs(ctx)?.replay(&graph)?;
    }
    ctx.finish()?;
    sum.check()?;
    Ok((direct, tg.elapsed().as_secs_f64() * 1e6 / f64::from(rounds)))
}

fn on<D>(ctx: &D, args: &Args, rounds: u32) -> Outcome
where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
{
    let (rank, ranks) = (args.rank, args.ranks as u32);
    let bytes = ELEMENTS * 4;
    let out = DeviceBuffer::alloc(ctx, (rounds * bytes) as usize)?;
    let item = Item {
        at: Ref::at(USER, 0),
        kind: 1,
        elem: 0,
        dims: 2,
        shape: [rounds, ELEMENTS, 1, 1],
        share: [0; 4],
        form: NONE,
        forms: 0,
        unused: 0,
    };
    let plan = Plan {
        pools: vec![PoolPlan {
            depth: 2,
            one_way: false,
            group: (0..ranks).collect(),
            send_bytes: bytes,
            recv_bytes: bytes,
        }],
        lanes: vec![LanePlan {
            op: Op::Sum,
            elem: 0,
            pool: 0,
            block: 0,
        }],
        items: vec![item],
        forms: Vec::new(),
        kept: Vec::new(),
        pages: Vec::new(),
        arenas: vec![out.device_ptr()],
        threads: THREADS,
        shared: 0,
        share: if args.shm.is_some() { ranks * MPS } else { 1 },
    };
    let options = Options {
        backend: D::BACKEND,
        remote_kv: false,
        marks: false,
    };
    let text = flatten("all_reduce_stub.cu", STUB, &|_| None, &options)?.text;
    let regions = plan.regions();
    let sums = match &args.shm {
        Some(path) => {
            let file = shared(path, rank, ranks, ShmLink::room(ranks, &regions))?;
            let link = ShmLink::over(rank, ranks, file, &regions)?;
            timed(ctx, &text, link, &plan, rounds)?
        }
        None => {
            let fabric = args
                .fabric
                .as_ref()
                .ok_or("the stub over sockets needs --verbs")?;
            let mut boot = meet(rank, &args.addrs, args.listen)?;
            let pinning = tessera_run::pinning(&tessera_frontend_settings::read());
            let link = VerbsLink::connect(
                rank,
                ranks,
                fabric,
                &regions,
                bytes as usize,
                &mut boot,
                pinning,
            )?;
            let timing = timed(ctx, &text, link, &plan, rounds)?;
            // Ranks keep their links until every peer is done.
            boot.exchange(&[])?;
            timing
        }
    };
    let mut got = vec![0f32; (rounds * ELEMENTS) as usize];
    out.read_f32(&mut got)?;
    let triangle = (ranks * (ranks + 1) / 2) as f32;
    let mut wrong = 0;
    for (at, v) in got.iter().enumerate() {
        let (round, i) = (at as u32 / ELEMENTS, at as u32 % ELEMENTS);
        let want = (i % 97) as f32 * triangle + (ranks * round) as f32;
        wrong += usize::from(*v != want);
    }
    let [one, all] = sums.map(|d| d.as_secs_f64() * 1e6);
    let trip = (all - one) / f64::from(rounds.max(2) - 1);
    eprintln!(
        "rank {rank}: {rounds} sums of {ELEMENTS} floats, {wrong} wrong; \
         one launch {one:.0} us, {all:.0} us in all, {trip:.1} us per round trip"
    );
    match wrong {
        0 => Ok(()),
        _ => Err(format!("{wrong} sums are wrong").into()),
    }
}

/// Launch times for one round, then for `rounds`.
fn timed<D, L>(
    ctx: &D,
    text: &str,
    link: L,
    plan: &Plan,
    rounds: u32,
) -> Result<[Duration; 2], Box<dyn Error>>
where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
    L: Link + 'static,
{
    let rank = link.rank();
    let mut grid = Resident::open(ctx, text, "all_reduce_stub", link, plan)?;
    eprintln!("rank {rank}: {} blocks of {THREADS} threads", grid.grid());
    grid.launch(&[ELEMENTS, 1], TIMEOUT)?;
    let mut times = [Duration::ZERO; 2];
    for (time, count) in times.iter_mut().zip([1, rounds]) {
        let start = Instant::now();
        grid.launch(&[ELEMENTS, count], TIMEOUT)?;
        *time = start.elapsed();
    }
    grid.close()?;
    Ok(times)
}
