//! Coalesced CUDA multi-Householder Gated DeltaProduct decode kernel.

use tessera_cuda_delta::kit::{accepts_io, delta_args, emits_io};
use tessera_device::{Backend, cuda_prefixed, needs};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Draft, GUESS, Keeping, Kernel, KernelRef, Launch, Needs, Read, Shape, Source, Step, Tree,
    load_key,
};

const CO_KERNEL: &str = include_str!("delta_hh_co.cu");
const CO_TILE_W: usize = 32;
const CO_MAX_GRID_X: usize = (1 << 31) - 1;

tessera_device::device_module!(co_source_text = Cuda("delta_hh_co.cu", CO_KERNEL, crate::CO_LOCAL));

tessera_lower::knob_table! {
    kernel "cuda_delta_hh_co" as CoTune;
    enabled = 0, knob 0..=1;
    enabled = 1, chip "sm_120";
    enabled = 1, chip "sm_121";
    max_rows = 64, knob 0..=u32::MAX as u64;
    max_rows = 192, chip "sm_120";
    max_rows = 192, chip "sm_121";
    warps = 4, knob 2..=4;
    groups = 4, knob 1..=12;
    groups = 5, chip "sm_120";
    groups = 5, chip "sm_121";
    fast_exp = 0, knob 0..=1;
    fast_exp = 1, chip "sm_120";
    fast_exp = 1, chip "sm_121";
    evict = 0, knob 0..=2;
    evict = 2, chip "sm_120";
    evict = 2, chip "sm_121";
    lds4 = 0, knob 0..=1;
    lds4 = 1, chip "sm_120";
    lds4 = 1, chip "sm_121";
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct CoCfg {
    warps: usize,
    groups: usize,
    fast_exp: bool,
    evict: usize,
    lds4: bool,
}

impl CoCfg {
    fn from_tune(t: CoTune) -> Self {
        Self {
            warps: if t.warps() <= 2 { 2 } else { 4 },
            groups: t.groups(),
            fast_exp: t.fast_exp() != 0,
            evict: t.evict(),
            lds4: t.lds4() != 0,
        }
    }

    fn threads(self) -> usize {
        self.warps * 32
    }

    fn fixed_hh(hh: usize) -> usize {
        if (2..=4).contains(&hh) { hh } else { 0 }
    }

    fn smem(self, hh: usize, commit: bool) -> usize {
        let slots = Self::fixed_hh(hh);
        let k_slots = if slots > 0 { slots } else { 4 };
        if commit {
            256 * self.warps + k_slots * 512
        } else {
            384 * self.warps + (k_slots + 1) * 512
        }
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_delta_hh",
    sizes = [self.site.seqs, self.site.rows.most(), self.site.heads, self.site.width],
    work = self.site.out() * self.site.key_width * self.site.householder * 4,
    guess = GUESS * 0.25,
    accepts = co_accepts,
    emits = co_emits,
    needs = co_needs(self),
    order = Order::PerConfig,
    source = co_source(self),
    launches = co_launches,
    commit = co_commit,
    load_key = co_load_key(self),
    no_spare, pdl,
)]
struct CudaDeltaHhCo {
    site: tessera_sites::Delta,
    keeping: Keeping,
    io_flags: u8,
    state_fmt: u8,
    cfg: CoCfg,
}

fn co_needs(k: &CudaDeltaHhCo) -> Needs {
    let commit = k.keeping == Keeping::Commits;
    needs(
        Backend::Cuda,
        k.cfg.smem(k.site.householder, commit),
        k.cfg.threads(),
    )
}

fn co_source(k: &CudaDeltaHhCo) -> Source {
    const NAMES: [&str; 8] = [
        "cuda_delta_hh_co128",
        "cuda_delta_hh_co128_bf16",
        "cuda_delta_hh_co128_commit",
        "cuda_delta_hh_co128_commit_bf16",
        "cuda_delta_hh_co128_w2",
        "cuda_delta_hh_co128_w2_bf16",
        "cuda_delta_hh_co128_w2_commit",
        "cuda_delta_hh_co128_w2_commit_bf16",
    ];
    let commit = k.keeping == Keeping::Commits;
    let io_mask = usize::from(if commit {
        k.io_flags & 0x1e
    } else {
        k.io_flags & 0x3f
    });
    let idx = (usize::from(k.cfg.warps == 2) << 2)
        | (usize::from(commit) << 1)
        | usize::from(io_mask != 0);
    let c = k.cfg;
    let defs = [
        ("CDH_CO_WARPS", (c.warps != 4).then_some(c.warps)),
        ("CDH_CO_GROUPS", (c.groups != 4).then_some(c.groups)),
        ("CDH_CO_FAST_EXP", c.fast_exp.then_some(1)),
        ("CDH_CO_EVICT", (c.evict > 0).then_some(c.evict)),
        ("CDH_CO_LDS4", c.lds4.then_some(1)),
        ("CDH_CO_IO_MASK", (io_mask != 0).then_some(io_mask)),
        (
            "CDH_CO_HH",
            Some(CoCfg::fixed_hh(k.site.householder)).filter(|&v| v != 0),
        ),
        (
            "CDH_CO_STATE_FMT",
            (k.state_fmt != 0).then_some(usize::from(k.state_fmt)),
        ),
    ]
    .into_iter()
    .filter_map(|(name, val)| val.map(|v| (name, v)));
    Source::cuda(cuda_prefixed(co_source_text(), defs), NAMES[idx])
}

fn co_accepts(k: &CudaDeltaHhCo, input: usize, form: &dyn Stored) -> bool {
    if input == 7 {
        crate::accepts_state(k.state_fmt, form)
    } else {
        accepts_io(k.io_flags, input, form)
    }
}

fn co_emits(k: &CudaDeltaHhCo, form: &dyn Stored) -> bool {
    emits_io(k.io_flags, form)
}

fn co_launches(k: &CudaDeltaHhCo, step: &Step) -> Vec<Launch> {
    let (d, rows) = (&k.site, k.keeping.rows(k.site.rows));
    let store = usize::from(k.keeping != Keeping::Peeks)
        | (usize::from(k.io_flags) << 1)
        | (d.householder << 8);
    let blocks = d.seqs.min(rows.most().max(1)) * d.heads * (d.width / CO_TILE_W);
    vec![Launch {
        args: delta_args(d, k.keeping, step, store),
        shape: Shape::grid((blocks, 1), k.cfg.threads()),
    }]
}

fn co_commit(k: &CudaDeltaHhCo) -> Option<KernelRef> {
    k.keeping.twin(|keeping| CudaDeltaHhCo { keeping, ..*k })
}

fn co_load_key(k: &CudaDeltaHhCo) -> u64 {
    let d = &k.site;
    let dims = (d.seqs, d.rows, d.heads, d.kv_heads, d.key_width, d.width);
    load_key((
        4u8,
        dims,
        d.householder,
        k.keeping as u8,
        k.io_flags,
        k.state_fmt,
        k.cfg,
    ))
}

/// Proposes the coalesced multi-Householder decode kernel when enabled.
pub(crate) fn propose_co(
    tree: &Tree,
    site: tessera_sites::Delta,
    io_flags: u8,
    reads: &[Read],
    plan: tessera_lower::module::Target<'_>,
) -> Option<Vec<Draft>> {
    let rows = site.rows.most();
    let tune = CoTune::at(&tree.knobs, plan);
    if tune.enabled() == 0
        || site.key_width != 128
        || rows == 0
        || rows > tune.max_rows()
        || rows > u32::MAX as usize
        || site.seqs == 0
        || site.heads == 0
        || site.width == 0
        || site.width > u32::MAX as usize
        || !site.width.is_multiple_of(CO_TILE_W)
        || !site.heads.is_multiple_of(site.kv_heads)
    {
        return None;
    }
    let pairs = site.seqs.checked_mul(site.heads)?;
    let active_pairs = site.seqs.min(rows).checked_mul(site.heads)?;
    if active_pairs.checked_mul(site.width / CO_TILE_W)? > CO_MAX_GRID_X {
        return None;
    }
    let _ = pairs
        .checked_mul(site.key_width)?
        .checked_mul(site.width)?
        .checked_mul(4)?;
    let _ = rows
        .checked_mul(site.heads)?
        .checked_mul(site.householder)?
        .checked_mul(site.key_width.max(site.width))?
        .checked_mul(4)?;
    let kernel = CudaDeltaHhCo {
        site,
        keeping: tree.keeping(),
        io_flags,
        state_fmt: crate::state_fmt(tree, site.state),
        cfg: CoCfg::from_tune(tune),
    };
    Some(vec![Draft::new(kernel, reads.to_vec(), site.out())])
}
