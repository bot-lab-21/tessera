//! Stream-ordered multi-card collectives over `libaxccl.so`.

use tessera_ax8860_rt::ccl::{
    AxCclComm, CclDType, ROOT_INFO_BYTES, check_available, check_peers, encode_peer, root_info,
};
use tessera_engine_comm::{Error as CommError, Transport};
use tessera_gpukit::ax8860::Context;
use tessera_gpukit::device::{Device, cached_context};
use tessera_mem::DType;
use tessera_resident::Error;
use tessera_run::Error as RunError;
use tessera_run::rank::{GatherOp, Sum};

fn err(msg: impl Into<String>) -> Error {
    Error::Plan(msg.into())
}

fn ccl_err(msg: String) -> RunError {
    RunError::Sums(Box::new(std::io::Error::other(msg)))
}

fn dtype(bf16: bool) -> CclDType {
    if bf16 { CclDType::Bf16 } else { CclDType::Fp32 }
}

fn agree<T>(boot: &mut dyn Transport, local: Result<T, Error>, failure: &str) -> Result<T, Error> {
    let verdicts = boot
        .exchange(&[u8::from(local.is_ok())])
        .map_err(|e: CommError| err(e.to_string()))?;
    let value = local?;
    if verdicts.len() != boot.ranks() as usize || verdicts.iter().any(|v| v.as_slice() != [1]) {
        return Err(err(failure));
    }
    Ok(value)
}

pub(crate) fn equal_gather(world: usize, rows: usize, total: usize) -> Option<usize> {
    (rows == 1 && world > 0 && total.is_multiple_of(world)).then_some(total / world)
}

pub(crate) fn equal_parts(world: usize, rows: usize, widths: &[usize]) -> Option<usize> {
    let &first = widths.first()?;
    (rows == 1 && widths.len() == world && widths.iter().all(|&w| w == first)).then_some(first)
}

/// Lockstep AXCCL open handshake keeping all ranks synchronized on error.
pub(crate) fn open_handshake<C>(
    boot: &mut dyn Transport,
    peer: impl FnOnce() -> Result<[u8; 8], Error>,
    get_root: impl FnOnce() -> Result<[u8; ROOT_INFO_BYTES], Error>,
    check_api: impl FnOnce() -> Result<(), Error>,
    init: impl FnOnce(&[u8; ROOT_INFO_BYTES], usize, usize) -> Result<C, Error>,
) -> Result<C, Error> {
    let (rank, ranks) = (boot.rank() as usize, boot.ranks() as usize);
    let mine = peer();
    let peers = boot
        .exchange(mine.as_ref().map_or(&[], |b| &b[..]))
        .map_err(|e: CommError| err(e.to_string()))?;
    let mine = mine?;
    check_peers(mine, &peers, ranks).map_err(err)?;

    let (local_api, msg): (Result<(), Error>, Vec<u8>) = if rank == 0 {
        match get_root() {
            Ok(bytes) => (Ok(()), bytes.to_vec()),
            Err(e) => (Err(e), Vec::new()),
        }
    } else {
        match check_api() {
            Ok(()) => (Ok(()), vec![1]),
            Err(e) => (Err(e), vec![0]),
        }
    };
    let all = boot
        .exchange(&msg)
        .map_err(|e: CommError| err(e.to_string()))?;
    local_api?;
    let peers_ok = all.len() == ranks
        && all.first().is_some_and(|b| b.len() == ROOT_INFO_BYTES)
        && all[1..].iter().all(|b| b.as_slice() == [1]);
    if !peers_ok {
        return Err(err("axccl unavailable on one or more ranks"));
    }
    let mut root = [0u8; ROOT_INFO_BYTES];
    root.copy_from_slice(&all[0]);
    agree(boot, init(&root, ranks, rank), "peer axccl init failed")
}

/// Multi-card AXCCL collective runner for one host device.
struct AxCcl {
    // Drop `comm` before `ctx` so context stays live.
    comm: AxCclComm,
    ctx: Context,
}

impl AxCcl {
    fn open(boot: &mut dyn Transport) -> Result<Self, Error> {
        let ctx_res = cached_context::<Context>().map_err(|e| err(e.to_string()));
        let comm = open_handshake(
            boot,
            || encode_peer(ctx_res.as_ref().map_err(|e| err(e.to_string()))?.driver()).map_err(err),
            || root_info().map_err(err),
            || check_available().map_err(err),
            |root, ranks, rank| {
                let drv = ctx_res.as_ref().expect("checked in peer step").driver();
                AxCclComm::init_rank(drv, root, ranks, rank).map_err(err)
            },
        )?;
        Ok(Self {
            comm,
            ctx: ctx_res?.clone(),
        })
    }

    fn run_allreduce(&self, from: u64, to: u64, len: usize, bf16: bool) -> Result<(), RunError> {
        if len == 0 {
            return Ok(());
        }
        let elem = if bf16 { 2 } else { 4 };
        if from != to {
            self.ctx
                .copy_d2d(to, from, len * elem)
                .map_err(|e| ccl_err(e.to_string()))?;
        }
        self.comm
            .all_reduce(self.ctx.driver(), to, to, len, dtype(bf16))
            .map_err(ccl_err)
    }

    fn run_gather(
        &self,
        from: u64,
        to: u64,
        count: Option<usize>,
        bf16: bool,
    ) -> Result<bool, RunError> {
        let Some(count) = count else {
            return Ok(false);
        };
        if count == 0 {
            return Ok(true);
        }
        self.comm
            .all_gather(self.ctx.driver(), from, to, count, dtype(bf16))
            .map_err(ccl_err)?;
        Ok(true)
    }
}

impl Sum for AxCcl {
    fn sum(&mut self, from: u64, to: u64, len: usize, _wire: DType) -> Result<(), RunError> {
        self.run_allreduce(from, to, len, false)
    }

    fn sum_bf16(&mut self, from: u64, to: u64, len: usize, _wire: DType) -> Result<bool, RunError> {
        self.run_allreduce(from, to, len, true)?;
        Ok(true)
    }

    fn wire(&self) -> DType {
        DType::Bf16
    }

    fn gather(
        &mut self,
        from: u64,
        to: u64,
        _part: usize,
        total: usize,
        rows: usize,
    ) -> Result<bool, RunError> {
        self.run_gather(
            from,
            to,
            equal_gather(self.comm.world_size(), rows, total),
            false,
        )
    }

    fn gather_bf16(
        &mut self,
        from: u64,
        to: u64,
        _part: usize,
        total: usize,
        rows: usize,
    ) -> Result<bool, RunError> {
        self.run_gather(
            from,
            to,
            equal_gather(self.comm.world_size(), rows, total),
            true,
        )
    }

    fn gather_parts(&mut self, op: GatherOp<'_>) -> Result<bool, RunError> {
        self.run_gather(
            op.from,
            op.to,
            equal_parts(self.comm.world_size(), op.rows, op.widths),
            op.bf16,
        )
    }

    fn check(&mut self) -> Result<(), RunError> {
        self.ctx.finish().map_err(|e| ccl_err(e.to_string()))?;
        self.comm.check_async().map_err(ccl_err)
    }
}

/// Opens `AxCcl` on the process's cached NPU context.
pub fn open(boot: &mut dyn Transport) -> Result<Box<dyn Sum>, Error> {
    Ok(Box::new(AxCcl::open(boot)?))
}
