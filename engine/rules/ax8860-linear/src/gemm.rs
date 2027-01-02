//! General TENG FP32 and BF16 matmul lowering rule.

use tessera_ax8860_axk::{AxKernel, Axk, Const, KeptKernel, KeptOut, LACKS, is_bf16};
use tessera_graph::Op;
use tessera_lower::{Draft, T, Term, Tree, plan_target};
use tessera_sites::Matmul;

static KERNEL: Axk = Axk::new(include_str!("gemm.axk"));
/// Inner tile alignment in elements.
const K_STEP: usize = 16;
/// Alignment handled by `ax8860_matmul`.
const MATMUL_ALIGN: usize = 16;
/// Output columns per `conv.bf16` chunk.
const CONV_N: usize = 128;
/// Inner alignment for `conv.bf16`.
const CONV_STEP: usize = 16;
/// Maximum inner elements per `conv.bf16` pass.
const CONV_K_MAX: usize = 384;
/// Output columns per TENG reduction group.
const N_STEP: usize = 8;
/// FP32 column alignment for 16-byte SDMA stores.
const FP32_COL_ALIGN: usize = 4;
/// Default OCM bytes for one core's program.
const PROG_DEFAULT: usize = 0x65c00 - 0xbc00;
/// Maximum OCM bytes for all cores' programs.
const PROG_ALL: usize = 0x70_0000 - 0xbc00;
/// Words of one row in `step_tbl`.
const STEP_WORDS: usize = 8;
const STEP_BYTES: usize = STEP_WORDS * size_of::<i32>();
/// Minimum passes needed to emit a loop.
const MIN_LOOP_PASSES: usize = 3;

tessera_lower::knob_table! {
    kernel "ax8860_gemm" as GemmTune;
    // Output rows sharing one weight tile per segment.
    tile_m = 64, knob 1..=1024;
    // Output columns per segment in conv or de-interleave.
    tile_n = 512, knob 8..=8192;
    // Output columns per segment in large-K TENG mode.
    teng_tile_n = 64, knob 8..=2048;
    // Maximum K using wide `tile_n` in TENG mode.
    teng_wide_k = 128, knob 0..=65536;
    // Inner elements loaded per K pass.
    tile_k = 1024, knob 16..=65536;
    // Maximum inner elements loaded per K pass in conv mode.
    conv_tile_k = 256, knob 16..=384;
    // Batches grouped into one segment when looped.
    seg_batches = 8, knob 1..=1024;
    // Core split axis: 0 auto, 1 rows, 2 cols.
    split_cols = 0, knob 0..=2;
    // Use exact BF16-split de-interleave for small K.
    small_k_deint = 1, knob 0..=1;
    // BF16 split terms for FP32 small-K de-interleave.
    deint_terms = 3, knob 1..=3;
    // Use exact BF16-split conv.bf16 for aligned FP32/mixed matmuls.
    fp32_conv = 1, knob 0..=1;
    // Minimum rows per batch to enable FP32 split-conv mode.
    fp32_conv_min_m = 2, knob 1..=1024;
    // Minimum per-core rows * cols to enable FP32 split-conv mode.
    fp32_conv_min_mn = 384, knob 1..=16384;
    // Split precision level for FP32 split-conv mode.
    fp32_conv_terms = 2, knob 1..=3;
    // Rotate K-block start per core for DRAM channel balance.
    kb_rotate = 1, knob 0..=1;
    // Double-buffer weight loads across K blocks.
    double_buf = 1, knob 0..=1;
    // Least program bytes of one unit job.
    job_bytes = 32, knob 1..=4096;
    // Output rows needed to split across cores in row mode.
    core_rows = 4, knob 1..=1024;
    // Maximum Neutron cores for one launch.
    max_cores = 4, knob 1..=4;
}

/// Bounds zeroing padded tail elements beyond `width % tile`.
fn tail_bounds(width: usize, tile: usize) -> (Vec<i32>, Vec<i32>) {
    let rem = width % tile;
    let tail = if rem == 0 { tile } else { rem };
    let pad = tail.next_multiple_of(K_STEP);
    let mut hi = Vec::with_capacity(pad);
    let mut lo = Vec::with_capacity(pad);
    for idx in 0..pad {
        let bound = if idx < tail { f32::INFINITY } else { 0.0 };
        hi.push(bound.to_bits().cast_signed());
        lo.push((-bound).to_bits().cast_signed());
    }
    (hi, lo)
}

/// De-interleave permutation (`bf16[128, 128]` packed) and row selector (`fp32[k, 16]`).
fn deint_consts(k: usize) -> (Vec<i32>, Vec<i32>) {
    let g_cols = CONV_N / k;
    let mut p_words = vec![0u32; CONV_N * CONV_N / 2];
    let bf16_one = 0x3f80u32;
    for kk in 0..k {
        for c in 0..g_cols {
            let idx = (kk * g_cols + c) * CONV_N + (c * k + kk);
            p_words[idx / 2] |= bf16_one << (16 * (idx % 2));
        }
    }
    let p_i32 = p_words.into_iter().map(u32::cast_signed).collect();
    let mut xm = vec![0i32; k * K_STEP];
    let one_bits = 1.0f32.to_bits().cast_signed();
    for kk in 0..k {
        xm[kk * K_STEP + kk] = one_bits;
    }
    (p_i32, xm)
}

/// Units that the cores and pass loop divide.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Split {
    Batches = 0,
    BatchRows = 1,
    Rows = 2,
    Cols = 3,
}

#[derive(Clone, Copy)]
struct Shape {
    rows: usize,
    m: usize,
    batches: usize,
    n: usize,
    k: usize,
    x_div: usize,
    w_div: usize,
    fx: usize,
    fw: usize,
    fo: usize,
}

/// Part `core` of `units` across `active` cores.
fn core_part(units: usize, active: usize, core: usize) -> usize {
    (core + 1) * units / active - core * units / active
}

struct CorePlan {
    blocks: usize,
    steps: usize,
    ends: [usize; 3],
}

struct StepPlan {
    cores: Vec<CorePlan>,
    sub: usize,
    bufs: usize,
    parts: usize,
    strides: [usize; 3],
    part_strides: [usize; 3],
    step_bytes: usize,
    allow_loop: bool,
}

impl StepPlan {
    fn part_steps(&self) -> usize {
        self.sub / self.parts
    }

    fn group(&self) -> usize {
        let mut most = (self.bufs / self.part_steps().max(1)).max(1);
        while !most.is_multiple_of(self.parts) && !self.parts.is_multiple_of(most) {
            most -= 1;
        }
        most
    }

    fn looped(&self, blocks: usize) -> usize {
        if !self.allow_loop {
            return 1;
        }
        let passes = blocks * self.parts / self.group();
        if passes >= MIN_LOOP_PASSES { passes } else { 1 }
    }

    /// Passes of each core.
    fn core_passes(&self) -> Vec<usize> {
        self.cores.iter().map(|c| self.looped(c.blocks)).collect()
    }

    fn passes(&self) -> usize {
        self.core_passes().into_iter().fold(1, usize::max)
    }

    fn fits(&self, all_ocm: bool, n_cores: usize) -> bool {
        let most = if all_ocm {
            PROG_ALL / n_cores
        } else {
            PROG_DEFAULT
        };
        let group = self.group();
        self.cores.iter().all(|c| {
            let again = (self.looped(c.blocks) - 1) * group * self.part_steps();
            (c.steps - again.min(c.steps)).saturating_mul(self.step_bytes) <= most
        })
    }

    fn table(&self) -> Option<Vec<i32>> {
        let (group, passes) = (self.group(), self.passes());
        if passes <= 1 {
            return Some(vec![0; STEP_WORDS]);
        }
        for core in &self.cores {
            if self.looped(core.blocks) > 1
                && core.ends.into_iter().any(|end| u32::try_from(end).is_err())
            {
                return None;
            }
        }
        let mut words = Vec::with_capacity((passes + 1) * STEP_WORDS);
        for pass in 0..passes {
            let (block, part) = (pass * group / self.parts, pass * group % self.parts);
            for (stride, each) in self.strides.into_iter().zip(self.part_strides) {
                let offset = block
                    .checked_mul(stride)?
                    .checked_add(part.checked_mul(each)?)?;
                words.push(u32::try_from(offset).ok()?.cast_signed());
            }
            words.push(u32::try_from((pass + 1) * STEP_BYTES).ok()?.cast_signed());
            for core in 0..STEP_WORDS - 4 {
                let own = self
                    .cores
                    .get(core)
                    .map_or(0, |c| c.blocks * self.parts / group);
                words.push(i32::from(pass >= own));
            }
        }
        words.extend([0, 0, 0, 0, 1, 1, 1, 1]);
        Some(words)
    }
}

fn col_step_for(s: Shape, use_conv: usize, use_deint: bool, tune: &GemmTune) -> usize {
    if use_conv == 1 {
        CONV_N
    } else if use_deint {
        CONV_N / s.k
    } else if use_conv == 2 {
        let max_c = tune.max_cores().max(1);
        if s.n >= CONV_N * max_c {
            CONV_N
        } else if s.fo == 1 && s.n >= FP32_COL_ALIGN * 2 {
            (s.n / max_c)
                .max(FP32_COL_ALIGN)
                .next_multiple_of(FP32_COL_ALIGN)
        } else {
            N_STEP
        }
    } else if s.fo == 1 && s.n < N_STEP * tune.max_cores() && s.n >= FP32_COL_ALIGN * 2 {
        FP32_COL_ALIGN
    } else {
        N_STEP
    }
}

fn axis_cores(units: usize, tune: &GemmTune) -> usize {
    let max_c = tune.max_cores().clamp(1, 4);
    if max_c > 1 && units >= tune.core_rows().max(2) {
        max_c.min(units)
    } else {
        1
    }
}

fn row_split_axis(s: Shape, tune: &GemmTune) -> (Split, usize) {
    let bc = axis_cores(s.batches, tune);
    let rc = if s.x_div == 1 {
        axis_cores(s.w_div, tune)
    } else {
        1
    };
    let all_c = axis_cores(s.rows, tune);
    let long = s.w_div.div_ceil(tune.tile_m()) >= s.batches;
    let (looped, lc) = if s.x_div == 1 && s.w_div > 1 && (long || rc > bc) {
        (Split::BatchRows, rc)
    } else {
        (Split::Batches, bc)
    };
    if lc < all_c {
        (Split::Rows, all_c)
    } else {
        (looped, lc)
    }
}

#[derive(Clone, Copy)]
struct TileCfg {
    split: Split,
    active: usize,
    col_step: usize,
    use_conv: usize,
    use_deint: bool,
    tm: usize,
    tn: usize,
    tk: usize,
    bufs: usize,
}

fn build_step_plan(s: Shape, c: TileCfg, tune: &GemmTune) -> StepPlan {
    let (split, active, col_step, use_conv, use_deint, tm, tn, tk, bufs) = (
        c.split,
        c.active,
        c.col_step,
        c.use_conv,
        c.use_deint,
        c.tm,
        c.tn,
        c.tk,
        c.bufs,
    );
    let (bx, bo, bw) = (2 + 2 * s.fx, 2 + 2 * s.fo, 2 + 2 * s.fw);
    let n_blks = s.n.div_ceil(tn);
    let t_blks = s.w_div.div_ceil(tm);
    let col_blks = s.n.div_ceil(col_step);
    let span = |a: usize, b: usize, bytes: usize| a.saturating_mul(b).saturating_mul(bytes);
    let cores: Vec<CorePlan> = (0..active)
        .map(|core| match split {
            Split::Batches => {
                let own = core_part(s.batches, active, core);
                let blocks = own / s.x_div;
                let b_end = core * s.batches / active + blocks * s.x_div;
                let x_rows = b_end.saturating_mul(s.w_div).div_ceil(s.x_div);
                let ends = [
                    span(x_rows, s.k, bx),
                    span(b_end.saturating_mul(s.w_div), s.n, bo),
                    span(b_end.saturating_mul(s.n), s.k, bw),
                ];
                CorePlan {
                    blocks,
                    steps: own * t_blks * n_blks,
                    ends,
                }
            }
            Split::BatchRows => {
                let own = core_part(s.w_div, active, core);
                let blocks = own / tm;
                let r_hi = (s.batches - 1)
                    .saturating_mul(s.w_div)
                    .saturating_add(core * s.w_div / active + blocks * tm);
                let ends = [
                    span(r_hi, s.k, bx),
                    span(r_hi, s.n, bo),
                    span(s.batches.saturating_mul(s.n), s.k, bw),
                ];
                CorePlan {
                    blocks,
                    steps: own.div_ceil(tm) * s.batches * n_blks,
                    ends,
                }
            }
            Split::Rows => CorePlan {
                blocks: 0,
                steps: core_part(s.rows, active, core).div_ceil(tm) * n_blks,
                ends: [0, 0, 0],
            },
            Split::Cols => {
                let n0 = (core * col_blks / active * col_step).min(s.n);
                let n1 = ((core + 1) * col_blks / active * col_step).min(s.n);
                let n_own = n1.saturating_sub(n0);
                let blocks = n_own / tn;
                let n_end = n0 + blocks * tn;
                let ends = [
                    span(s.m, s.k, bx),
                    span(
                        (s.rows - 1).saturating_mul(s.n).saturating_add(n_end),
                        1,
                        bo,
                    ),
                    span(
                        (s.batches - 1).saturating_mul(s.n).saturating_add(n_end),
                        s.k,
                        bw,
                    ),
                ];
                CorePlan {
                    blocks,
                    steps: n_own.div_ceil(tn) * s.batches * t_blks,
                    ends,
                }
            }
        })
        .collect();
    let (sub, strides, parts, part_strides) = match split {
        Split::Batches => {
            let each = s.x_div * t_blks;
            let equal = each == 1 && s.n.is_multiple_of(tn);
            (
                each * n_blks,
                [
                    s.w_div * s.k * bx,
                    s.x_div * s.w_div * s.n * bo,
                    s.x_div * s.n * s.k * bw,
                ],
                if equal { n_blks } else { 1 },
                [0, tn * bo, tn * s.k * bw],
            )
        }
        Split::BatchRows => {
            let equal = s.batches == 1 && s.n.is_multiple_of(tn);
            (
                s.batches * n_blks,
                [tm * s.k * bx, tm * s.n * bo, 0],
                if equal { n_blks } else { 1 },
                [0, tn * bo, tn * s.k * bw],
            )
        }
        Split::Cols => (
            s.batches * t_blks,
            [0, tn * bo, tn * s.k * bw],
            1,
            [0, 0, 0],
        ),
        Split::Rows => (1, [0, 0, 0], 1, [0, 0, 0]),
    };
    let n_step = if use_conv >= 1 {
        CONV_N
    } else if use_deint {
        CONV_N / s.k
    } else {
        N_STEP
    };
    let groups = tn.min(s.n).div_ceil(n_step);
    let jobs = if use_conv >= 1 {
        4 * groups
    } else if use_deint {
        8 + 4 * tm * s.k
    } else {
        3 * tm * groups
    };
    StepPlan {
        cores,
        sub: sub.max(1),
        bufs: bufs.max(1),
        parts: parts.max(1),
        strides,
        part_strides,
        step_bytes: jobs * s.k.div_ceil(tk) * tune.job_bytes(),
        allow_loop: true,
    }
}

struct Built {
    text: &'static str,
    /// Passes of each core.
    passes: Vec<usize>,
    tm: usize,
    tn: usize,
    tk: usize,
}

#[derive(Clone, Copy)]
struct Variant {
    split: Split,
    active: usize,
    use_conv: usize,
    use_deint: bool,
    allow_loop: bool,
}

fn compile_variant(
    tree: &Tree,
    s: Shape,
    v: Variant,
    col_step: usize,
    tune: &GemmTune,
) -> Option<Built> {
    let (split, active, use_conv, use_deint, allow_loop) =
        (v.split, v.active, v.use_conv, v.use_deint, v.allow_loop);
    let n_cores = if active > 1 { 4 } else { 1 };
    let n_own_max = if split == Split::Cols {
        s.n.div_ceil(col_step).div_ceil(active) * col_step
    } else {
        s.n
    };
    let r_own_max = match split {
        Split::BatchRows => s.w_div.div_ceil(active),
        Split::Rows => s.rows.div_ceil(active),
        _ => s.w_div,
    };
    let n_step = if use_conv >= 1 {
        CONV_N
    } else if use_deint {
        CONV_N / s.k
    } else {
        N_STEP
    };
    let tn_cfg = if use_conv == 1 {
        tune.tile_n()
    } else if use_conv == 2 {
        CONV_N
    } else if use_deint {
        tune.tile_n().max(n_own_max.min(2560))
    } else if s.k <= tune.teng_wide_k() {
        tune.tile_n()
    } else {
        tune.teng_tile_n()
    };
    let tile_n_want = tn_cfg
        .min(n_own_max.next_multiple_of(n_step))
        .next_multiple_of(n_step);
    let max_m = tune.tile_m().min(s.w_div).min(r_own_max).max(1);
    let t_blks = s.w_div.div_ceil(max_m);
    let want_bufs = match split {
        Split::Batches => tune.seg_batches().min(s.batches.div_ceil(active)).max(1) * t_blks,
        Split::BatchRows if use_deint && s.batches == 1 => {
            let blocks = r_own_max / max_m;
            let limit = if blocks >= MIN_LOOP_PASSES {
                blocks / MIN_LOOP_PASSES
            } else {
                r_own_max.div_ceil(max_m)
            };
            tune.seg_batches().min(limit).max(1)
        }
        Split::BatchRows if !allow_loop => {
            let steps = r_own_max.div_ceil(max_m) * s.batches * s.n.div_ceil(tile_n_want);
            tune.seg_batches().min(steps).max(1)
        }
        Split::BatchRows => tune.seg_batches().min(s.batches).max(1),
        Split::Cols => tune.seg_batches().min(s.batches).max(1) * t_blks,
        Split::Rows => 1,
    };
    let k_want = if use_conv >= 1 {
        tune.conv_tile_k().min(tune.tile_k()).min(CONV_K_MAX)
    } else if use_deint {
        K_STEP
    } else {
        tune.tile_k()
    };
    let mut tile_k = k_want
        .min(s.k.next_multiple_of(K_STEP))
        .next_multiple_of(K_STEP);
    let mut dbuf = tune.double_buf();
    loop {
        let mut consts: Vec<(&str, Const)> = Vec::new();
        if use_deint {
            let (p_i32, xm) = deint_consts(s.k);
            let (hi, lo) = tail_bounds(s.k, K_STEP);
            consts.extend([
                ("deint_p", Const::Words(p_i32)),
                ("deint_xm", Const::Words(xm)),
                ("tail_hi", Const::Words(hi)),
                ("tail_lo", Const::Words(lo)),
            ]);
        } else if use_conv == 0 {
            let (hi, lo) = tail_bounds(s.k, tile_k);
            consts.extend([("tail_hi", Const::Words(hi)), ("tail_lo", Const::Words(lo))]);
        }
        let ocm_modes: &[bool] = if split == Split::Rows {
            &[false]
        } else {
            &[false, true]
        };
        for &all_ocm in ocm_modes {
            let mut tn = tile_n_want;
            while tn >= n_step {
                let mut tm = max_m;
                while tm >= 1 {
                    let mut bufs = want_bufs;
                    while bufs >= 1 {
                        let cfg = TileCfg {
                            split,
                            active,
                            col_step,
                            use_conv,
                            use_deint,
                            tm,
                            tn,
                            tk: tile_k,
                            bufs,
                        };
                        let mut plan = build_step_plan(s, cfg, tune);
                        plan.allow_loop = allow_loop;
                        let tbl = match plan.table() {
                            Some(t) => Some(t),
                            None if plan.allow_loop => {
                                plan.allow_loop = false;
                                plan.table()
                            }
                            None => None,
                        };
                        if plan.fits(all_ocm, n_cores)
                            && let Some(tbl) = tbl
                        {
                            let min_loop = if plan.allow_loop { MIN_LOOP_PASSES } else { 0 };
                            let mut c = consts.clone();
                            c.push(("step_tbl", Const::Words(tbl)));
                            let params = [
                                ("n_cores", n_cores),
                                ("active_cores", active),
                                ("split", split as usize),
                                ("group", plan.group()),
                                ("bufs", bufs),
                                ("block_parts", plan.parts),
                                ("min_loop", min_loop),
                                ("rows", s.rows),
                                ("m", s.m),
                                ("batches", s.batches),
                                ("n", s.n),
                                ("k", s.k),
                                ("x_div", s.x_div),
                                ("w_div", s.w_div),
                                ("fp32_x", s.fx),
                                ("fp32_w", s.fw),
                                ("fp32_out", s.fo),
                                ("use_conv", use_conv),
                                ("use_deint", usize::from(use_deint)),
                                ("deint_terms", tune.deint_terms()),
                                ("fp32_conv_terms", tune.fp32_conv_terms()),
                                ("kb_rotate", tune.kb_rotate()),
                                ("double_buf", dbuf),
                                ("col_step", col_step),
                                ("tile_m", tm),
                                ("tile_n", tn),
                                ("tile_k", tile_k),
                            ];
                            if let Some(text) = KERNEL.exact_with(tree, &params, &c) {
                                return Some(Built {
                                    text,
                                    passes: plan.core_passes(),
                                    tm,
                                    tn,
                                    tk: tile_k,
                                });
                            }
                        }
                        if bufs == 1 {
                            break;
                        }
                        bufs /= 2;
                    }
                    if tm == 1 {
                        break;
                    }
                    tm /= 2;
                }
                if tn == n_step {
                    break;
                }
                tn = (tn / 2 / n_step).max(1) * n_step;
            }
        }
        if dbuf == 1 {
            dbuf = 0;
            continue;
        }
        if tile_k <= K_STEP {
            return None;
        }
        tile_k = (tile_k / 2).next_multiple_of(K_STEP);
    }
}

fn compile_with_fallback(tree: &Tree, s: Shape, mut v: Variant, tune: &GemmTune) -> Option<Built> {
    loop {
        let col_step = col_step_for(s, v.use_conv, v.use_deint, tune);
        let act = if v.split == Split::Cols {
            let max_c = tune.max_cores().clamp(1, 4);
            max_c.min(s.n.div_ceil(col_step)).max(1)
        } else {
            v.active
        };
        let cur = Variant { active: act, ..v };
        if let Some(built) = compile_variant(tree, s, cur, col_step, tune) {
            return Some(built);
        }
        if v.use_conv == 2 {
            v.use_conv = 0;
            continue;
        }
        return None;
    }
}

fn make_draft(tree: &Tree, at: T, x: T, w: T, built: Built, s: Shape, out_len: usize) -> Draft {
    let kernel = AxKernel {
        name: "ax8860_gemm",
        text: built.text,
        sizes: vec![s.rows, s.batches, s.n, s.k, built.tm, built.tn, built.tk],
        work: s.rows * s.n * s.k,
        reads: vec![tree.node(x).form, tree.node(w).form],
        writes: vec![tree.node(at).form],
    };
    let kept = KeptKernel {
        base: kernel,
        kept_out: KeptOut::None,
        skip_tail: 0,
        passes: built.passes.into(),
        commit_text: None,
    };
    Draft::new(kept, [x, w], out_len)
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if tree.lanes != 16 {
        return None;
    }
    let node = tree.node(at);
    if node.term != Term::Op(Op::Matmul) {
        return None;
    }
    // Picked expert products use `ax8860_experts`, not general gemm.
    if tree.site::<Matmul>(at).and_then(|s| s.picked).is_some() {
        return None;
    }
    let (x, w) = (node.args[0], *node.args.get(1)?);
    let (xn, wn) = (tree.node(x), tree.node(w));
    if wn.shape.len() < 2 {
        return None;
    }
    let lead = wn.shape.len() - 2;
    let batches: usize = wn.shape[..lead].iter().product();
    let n = wn.shape[lead];
    let k = wn.shape[lead + 1];
    if n == 0 || k == 0 || batches == 0 {
        return None;
    }
    let x_elems = tree.elements(x);
    if !x_elems.is_multiple_of(k) {
        return None;
    }
    let m = x_elems / k;
    let rows = m.max(batches);
    let out_len = rows.checked_mul(n)?;
    if m == 0
        || !rows.is_multiple_of(m)
        || !rows.is_multiple_of(batches)
        || tree.elements(at) != out_len
    {
        return None;
    }
    let (x_div, w_div) = (rows / m, rows / batches);
    // Defer BF16 leaf weights covered by `ax8860_matmul`.
    if tree.leaf(w)
        && matches!(wn.shape.len(), 2 | 3)
        && x_div == 1
        && m.is_multiple_of(batches)
        && is_bf16(wn.form) == Some(true)
        && k.is_multiple_of(MATMUL_ALIGN)
    {
        return None;
    }
    let fp32 = |form| is_bf16(form).map(|short| usize::from(!short));
    let (fx, fw, fo) = (fp32(xn.form)?, fp32(wn.form)?, fp32(node.form)?);
    let s = Shape {
        rows,
        m,
        batches,
        n,
        k,
        x_div,
        w_div,
        fx,
        fw,
        fo,
    };
    let tune = GemmTune::at(&tree.knobs, plan_target(tree, rows));
    let use_deint = !(fx == 0 && fw == 0 && k.is_multiple_of(CONV_STEP))
        && tune.small_k_deint() == 1
        && matches!(k, 2 | 4 | 8)
        && n.is_multiple_of(CONV_N / k);
    let want_conv = if fx == 0 && fw == 0 && k.is_multiple_of(CONV_STEP) {
        1
    } else if !use_deint
        && tune.fp32_conv() == 1
        && k.is_multiple_of(CONV_STEP)
        && w_div >= tune.fp32_conv_min_m()
    {
        let est_n = if n >= CONV_N * tune.max_cores() || w_div < n {
            n.div_ceil(tune.max_cores())
        } else {
            n
        };
        let est_m = if w_div >= n && batches < tune.max_cores() {
            w_div.div_ceil(tune.max_cores())
        } else {
            w_div
        };
        if est_m.saturating_mul(est_n) >= tune.fp32_conv_min_mn() {
            2
        } else {
            0
        }
    } else {
        0
    };
    let (row_sp, row_act) = row_split_axis(s, &tune);
    let all_act = axis_cores(s.rows, &tune);
    let max_c = tune.max_cores().clamp(1, 4);
    let col_step = col_step_for(s, want_conv, use_deint, &tune);
    let can_cols = max_c > 1 && batches < max_c && n.div_ceil(col_step) >= 2;
    let can_rows = row_sp != Split::Rows && (s.batches == 1 || s.w_div > 1);
    let mut drafts = Vec::new();
    let mut push = |split, active| {
        let v = Variant {
            split,
            active,
            use_conv: want_conv,
            use_deint,
            allow_loop: true,
        };
        if let Some(built) = compile_with_fallback(tree, s, v, &tune) {
            let looped = built.passes.iter().any(|&p| p > 1);
            let idx = drafts.len();
            let d = make_draft(tree, at, x, w, built, s, out_len);
            drafts.push(if idx == 0 { d } else { d.choice(idx) });
            if looped {
                let plain_v = Variant {
                    allow_loop: false,
                    ..v
                };
                if let Some(plain) = compile_with_fallback(tree, s, plain_v, &tune) {
                    let idx = drafts.len();
                    let d = make_draft(tree, at, x, w, plain, s, out_len);
                    drafts.push(d.choice(idx));
                }
            }
        }
    };
    match tune.split_cols() {
        1 => {
            push(row_sp, row_act);
            if can_rows {
                push(Split::Rows, all_act);
            }
        }
        2 if can_cols => push(Split::Cols, max_c),
        _ => {
            push(row_sp, row_act);
            if can_cols {
                push(Split::Cols, max_c);
            }
            if can_rows {
                push(Split::Rows, all_act);
            }
        }
    }
    (!drafts.is_empty()).then_some(drafts)
}

tessera_lower::rule!("ax8860_gemm", propose, lacks = LACKS);
