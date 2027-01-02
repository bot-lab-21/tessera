//! Fused hyper-connection update, projection, Sinkhorn and stream mix.

mod match_site;

use crate::FILES;
use crate::layout::{Consts, Params, STEP};
use match_site::{PreSite, match_site};
use tessera_ax8860_axk::{AxKernel, Axk, Const, LACKS, OCM_BYTES, fp32_flag};
use tessera_composites::hyper::Squash;
use tessera_lower::{Draft, T, Tree, form::F32_FORM, plan_target};

static DECODE_KERNEL: Axk = Axk::including(include_str!("decode.axk"), FILES);
const CONV_OUT: usize = 128;
/// Program bytes available per core in default OCM layout.
const PROG_BYTES: usize = 0x65c00 - 0xbc00;
/// Lower bound on program bytes emitted per unrolled segment.
const MIN_SEG_BYTES: usize = 2048;

tessera_lower::knob_table! {
    kernel "npu_hc_pre" as PreTune;
    // Set 0 to fall back to separate rules.
    enable = 1, knob 0..=1;
    // Set 0 to skip leading hc_update fusion.
    update_enable = 1, knob 0..=1;
    // Maximum inputs per bf16 conv pass in decode.
    pass_in = 384, knob 16..=384;
    // Conv passes loaded per SDMA transfer in decode.
    joined = 4, knob 1..=16;
    // Elements per SDMA tile in decode projection.
    tile_n = 4096, knob 16..=65_536;
    // Elements per TENG accumulator tile in decode.
    acc_n = 1024, knob 16..=65_536;
    // Loaded tiles buffered in OCM in decode.
    ahead = 2, knob 1..=16;
    // Rows per segment in decode phases.
    tile_m = 12, knob 1..=1024;
    // Most rows per core for unrolled decode.
    core_rows = 64, knob 0..=u32::MAX as u64;
    // Most rows that also try k-split alongside bf16 conv.
    ksplit_rows = 1, knob 0..=u32::MAX as u64;
    // Widest row that a sum job reads.
    sum_n = 128, knob 16..=65_536;
    // TENG units sharing columns in mix.
    parts = 4, knob 1..=4;
}

/// Shared lowered spec for one `has_update` variant.
struct BuildSpec {
    reads: Vec<T>,
    outs: Vec<(T, usize)>,
    params: Params,
    consts: Consts,
    fh: usize,
    fw: usize,
    has_mix: bool,
    shifted: bool,
    norm: bool,
    has_update: bool,
    emit_h: bool,
}

/// Appends named squash constants (`log_rate`, `mag`, `shift`).
fn push_squash(consts: &mut Consts, names: [&'static str; 3], sq: Squash) {
    consts.extend([
        (names[0], Const::Value(-sq.rate * std::f32::consts::LOG2_E)),
        (names[1], Const::Value(sq.mag)),
        (names[2], Const::Value(sq.shift)),
    ]);
}

/// Picks a balanced bf16 conv pass width across 4 units.
fn balanced_pass(n_own: usize, max_pass: usize) -> usize {
    let cap = (max_pass / STEP * STEP).clamp(STEP, 384);
    let jobs = n_own.div_ceil(cap).next_multiple_of(4);
    n_own.div_ceil(jobs).next_multiple_of(STEP).clamp(STEP, cap)
}

/// Builds reads, outputs, params and constants for one variant.
fn build_spec(tree: &Tree, site: &PreSite, tune: &PreTune, use_update: bool) -> Option<BuildSpec> {
    let (rows, c, k, n) = (site.proj.rows, site.sink.c, site.proj.k, site.proj.n);
    let d = n / c;
    let flag = |t: T| fp32_flag(tree.node(t).form);
    let (fh, fw) = (flag(site.proj.hyper)?, flag(site.proj.w)?);
    let upd = use_update.then_some(site.update.as_ref()).flatten();
    if use_update && upd.is_none() {
        return None;
    }
    let hyper_in = upd.map_or(site.proj.hyper, |u| u.hyper_prev);
    let fh_in = flag(hyper_in)?;
    let has_mix = site.mix.is_some();
    let shifted = site
        .mix
        .as_ref()
        .is_some_and(|m| m.gates.src != site.proj.out);
    let norm = site.mix.as_ref().is_some_and(|m| m.norm.is_some());
    let emit_h = upd.is_some_and(|u| u.emit_h);
    let mut reads = vec![hyper_in, site.proj.w];
    let mut params: Params = vec![
        ("rows", rows),
        ("c", c),
        ("d", d),
        ("k", k),
        ("comb_off", site.sink.comb_off),
        ("steps", site.sink.steps),
        ("padded", usize::from(site.sink.padded)),
        ("rms", usize::from(site.proj.rms.is_some())),
        ("has_mix", usize::from(has_mix)),
        ("shifted", usize::from(shifted)),
        ("primary_mix", usize::from(site.primary_mix)),
        ("emit_proj", usize::from(site.emit_proj)),
        ("n_extra", site.extras.len()),
        ("has_update", usize::from(use_update)),
        ("emit_h", usize::from(emit_h)),
        ("sum_n", tune.sum_n()),
        ("parts", tune.parts().min((d / STEP).max(1))),
        ("fp32_h", fh),
        ("fp32_h_in", fh_in),
        ("fp32_w", fw),
        ("fp32_comb", flag(site.sink.out)?),
        ("fp32_proj", flag(site.proj.out)?),
    ];
    let mut consts: Consts = vec![("sink_eps", Const::Value(site.sink.eps))];
    if let Some(eps) = site.proj.rms {
        consts.extend([
            ("proj_inv_n", Const::Value(1.0 / n as f32)),
            ("proj_eps", Const::Value(eps)),
        ]);
    }
    if let Some(sb) = site.proj.scaled {
        reads.extend([sb.scale, sb.base]);
        params.extend([
            ("span", sb.span),
            ("scales", tree.elements(sb.scale)),
            ("fp32_s", flag(sb.scale)?),
            ("fp32_b", flag(sb.base)?),
        ]);
    }
    if let Some(ref m) = site.mix {
        if shifted {
            reads.push(m.gates.src);
            params.push(("fp32_mg", flag(m.gates.src)?));
        }
        params.extend([
            ("mix_stride", m.gates.stride),
            ("mix_start", m.gates.start),
            ("mix_sig", usize::from(m.gates.squash.is_some())),
            ("fp32_mix", flag(m.out)?),
        ]);
        if let Some(sq) = m.gates.squash {
            push_squash(&mut consts, ["m_log_rate", "m_mag", "m_shift"], sq);
        }
        if let Some((gain, eps)) = m.norm {
            reads.push(gain);
            params.extend([("norm", 1), ("fp32_k", flag(gain)?)]);
            consts.extend([
                ("mix_inv_d", Const::Value(1.0 / d as f32)),
                ("mix_eps", Const::Value(eps)),
            ]);
        }
    }
    if let Some(u) = upd {
        reads.extend([u.y, u.gates.src]);
        params.extend([
            ("upd_mixed", usize::from(u.comb.is_some())),
            ("u_stride", u.gates.stride),
            ("u_start", u.gates.start),
            ("u_sig", usize::from(u.gates.squash.is_some())),
            ("fp32_uy", flag(u.y)?),
            ("fp32_ug", flag(u.gates.src)?),
        ]);
        if let Some(sq) = u.gates.squash {
            push_squash(&mut consts, ["u_log_rate", "u_mag", "u_shift"], sq);
        }
        if let Some(cb) = u.comb {
            reads.push(cb);
            params.push(("fp32_uc", flag(cb)?));
        }
    }
    let extra_names = [
        (
            ["g0_start", "g0_len", "g0_sig", "fp32_g0"],
            ["g0_log_rate", "g0_mag", "g0_shift"],
        ),
        (
            ["g1_start", "g1_len", "g1_sig", "fp32_g1"],
            ["g1_log_rate", "g1_mag", "g1_shift"],
        ),
    ];
    for (i, eg) in site.extras.iter().enumerate() {
        let (pn, cn) = extra_names[i];
        params.extend([
            (pn[0], eg.start),
            (pn[1], eg.len),
            (pn[2], usize::from(eg.squash.is_some())),
            (pn[3], flag(eg.out)?),
        ]);
        if let Some(sq) = eg.squash {
            push_squash(&mut consts, cn, sq);
        }
    }
    let mut outs: Vec<(T, usize)> = if site.primary_mix {
        let mix_out = site.mix.as_ref()?.out;
        vec![(mix_out, rows * d), (site.sink.out, rows * c * c)]
    } else {
        let mut v = vec![(site.sink.out, rows * c * c)];
        if let Some(ref m) = site.mix {
            v.push((m.out, rows * d));
        }
        v
    };
    if site.emit_proj {
        outs.push((site.proj.out, rows * k));
    }
    for eg in &site.extras {
        outs.push((eg.out, rows * eg.len));
    }
    if let Some(u) = upd
        && u.emit_h
    {
        outs.push((u.out, rows * n));
    }
    Some(BuildSpec {
        reads,
        outs,
        params,
        consts,
        fh,
        fw,
        has_mix,
        shifted,
        norm,
        has_update: use_update,
        emit_h,
    })
}

/// Compiles one decode candidate, shrinking tiles until it fits OCM.
fn compile_decode_mode(
    tree: &Tree,
    spec: &BuildSpec,
    tune: &PreTune,
    [rows, d, n]: [usize; 3],
    ex_split: usize,
) -> Option<(&'static str, usize)> {
    let want_keep = spec.has_update && spec.has_mix && spec.shifted && spec.norm && ex_split == 2;
    let c = n / d;
    let row_bytes = if ex_split == 2 {
        let span = if spec.has_update {
            (d / STEP).div_ceil(4) * STEP
        } else {
            (n / STEP).div_ceil(4) * STEP
        };
        if spec.has_update {
            span * (4 * c + 2 + 4 * usize::from(want_keep))
        } else {
            span * 2
        }
    } else if spec.has_update {
        (2 * c + 1) * d.next_multiple_of(STEP) * 2
    } else {
        tune.tile_n().min(n).next_multiple_of(STEP) * 2
    };
    let ocm_m = (OCM_BYTES / row_bytes.max(1)).max(1);
    let max_segs = PROG_BYTES / MIN_SEG_BYTES;
    if want_keep && !spec.emit_h && rows > ocm_m {
        return None;
    }
    let fallback_m = tune.tile_m().min(rows).min(ocm_m).max(1);
    let mut tile_m = if want_keep && rows <= ocm_m {
        rows
    } else {
        fallback_m
    };
    while tile_m > 0 {
        let segs = rows.div_ceil(tile_m) + rows.div_ceil(4).div_ceil(tile_m);
        if segs > max_segs {
            return None;
        }
        if ex_split == 2 {
            let chunk_span = if spec.has_update {
                (d / STEP).div_ceil(4) * STEP
            } else {
                (n / STEP).div_ceil(4) * STEP
            };
            let pass_in = balanced_pass(chunk_span, tune.pass_in());
            let mut joined = tune.joined().max(1);
            loop {
                let all = [
                    &spec.params[..],
                    &[
                        ("ex_split", 2),
                        ("pass_in", pass_in),
                        ("joined", joined),
                        ("ahead", tune.ahead()),
                        ("tile_m", tile_m),
                    ],
                ]
                .concat();
                if let Some(text) = DECODE_KERNEL.exact_with(tree, &all, &spec.consts) {
                    return Some((text, tile_m));
                }
                if joined == 1 {
                    break;
                }
                joined /= 2;
            }
        } else {
            let width = if spec.has_update { d } else { n };
            let mut tile_n = if spec.has_update {
                width.next_multiple_of(STEP)
            } else {
                tune.tile_n().min(width).next_multiple_of(STEP)
            };
            let base_acc = if spec.has_update {
                let q = width.div_ceil(4).next_multiple_of(STEP);
                if q <= tune.acc_n() * 2 {
                    q
                } else {
                    tune.acc_n()
                }
            } else {
                tune.acc_n()
            };
            loop {
                let mut acc_n = base_acc.min(tile_n).next_multiple_of(STEP);
                let load_cnt = if spec.has_update {
                    (n / d) * width.div_ceil(tile_n)
                } else {
                    width.div_ceil(tile_n)
                };
                let ahead = tune.ahead().min(load_cnt).max(1);
                loop {
                    let all = [
                        &spec.params[..],
                        &[
                            ("ex_split", 1),
                            ("tile_n", tile_n),
                            ("acc_n", acc_n),
                            ("ahead", ahead),
                            ("tile_m", tile_m),
                        ],
                    ]
                    .concat();
                    if let Some(text) = DECODE_KERNEL.exact_with(tree, &all, &spec.consts) {
                        return Some((text, tile_m));
                    }
                    if acc_n == STEP {
                        break;
                    }
                    acc_n = (acc_n / 2).next_multiple_of(STEP);
                }
                if tile_n == STEP {
                    break;
                }
                tile_n = (tile_n / 2).next_multiple_of(STEP);
            }
        }
        if want_keep && !spec.emit_h {
            break;
        }
        if tile_m > fallback_m {
            tile_m = fallback_m;
        } else {
            tile_m /= 2;
        }
    }
    None
}

/// Appends drafts for one `has_update` variant.
fn push_variant(
    tree: &Tree,
    site: &PreSite,
    tune: &PreTune,
    use_update: bool,
    drafts: &mut Vec<Draft>,
) {
    let Some(spec) = build_spec(tree, site, tune, use_update) else {
        return;
    };
    let (rows, c, k, n) = (site.proj.rows, site.sink.c, site.proj.k, site.proj.n);
    let d = n / c;
    let read_forms: Vec<_> = spec.reads.iter().map(|&t| tree.node(t).form).collect();
    let base_writes: Vec<_> = spec.outs.iter().map(|&(t, _)| tree.node(t).form).collect();
    let work = rows * k * n
        + rows * c * c * site.sink.steps
        + usize::from(spec.has_mix) * rows * n
        + usize::from(use_update) * rows * n;
    let mut try_ex = |ex: usize, has_scratch: bool| -> bool {
        let Some((text, used_m)) = compile_decode_mode(tree, &spec, tune, [rows, d, n], ex) else {
            return false;
        };
        let need_mix_sq =
            use_update && spec.has_mix && spec.shifted && spec.norm && ex == 2 && used_m >= rows;
        let sc_w = (k + usize::from(site.proj.rms.is_some()) + usize::from(need_mix_sq))
            .next_multiple_of(STEP);
        let scratch = if has_scratch { 4 * rows * sc_w } else { 0 };
        let mut writes = base_writes.clone();
        if scratch > 0 {
            writes.push(F32_FORM);
        }
        let kernel = AxKernel {
            name: "npu_hc_pre",
            text,
            sizes: vec![
                rows,
                c,
                d,
                k,
                site.sink.steps,
                spec.reads.len(),
                spec.outs.len(),
                ex,
                usize::from(use_update),
            ],
            work,
            reads: read_forms.clone(),
            writes,
        };
        let way = drafts.len();
        let mut draft = Draft::new(kernel, spec.reads.clone(), spec.outs[0].1).choice(way);
        for &(out_t, out_len) in &spec.outs[1..] {
            draft = draft.also(out_t, out_len);
        }
        if scratch > 0 {
            draft = draft.scratch(scratch);
        }
        drafts.push(draft);
        true
    };
    let ksplit_cap = tune.ksplit_rows();
    if use_update {
        let d_ok = d >= 4 * STEP
            && d.is_multiple_of(STEP)
            && !(spec.has_mix && !spec.shifted && !spec.emit_h);
        let has_conv = d_ok && spec.fh == 0 && spec.fw == 0 && k <= CONV_OUT && try_ex(2, true);
        if d_ok
            && site.emit_proj
            && k >= 4
            && (!spec.has_mix || spec.emit_h)
            && (!has_conv || rows <= ksplit_cap)
        {
            try_ex(1, false);
        }
    } else {
        let has_conv = spec.fh == 0
            && spec.fw == 0
            && n >= 4 * STEP
            && n.is_multiple_of(STEP)
            && k <= CONV_OUT
            && try_ex(2, true);
        if site.emit_proj && k >= 4 && (!has_conv || rows <= ksplit_cap) {
            try_ex(1, false);
        }
    }
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if tree.lanes != 16 {
        return None;
    }
    let site = match_site(tree, at)?;
    let rows = site.proj.rows;
    let tune = PreTune::at(&tree.knobs, plan_target(tree, rows));
    if tune.enable() == 0 || rows == 0 || rows.div_ceil(4) > tune.core_rows() {
        return None;
    }
    let mut drafts = Vec::new();
    if site.update.is_some() && tune.update_enable() != 0 {
        push_variant(tree, &site, &tune, true, &mut drafts);
    }
    push_variant(tree, &site, &tune, false, &mut drafts);
    (!drafts.is_empty()).then_some(drafts)
}

tessera_lower::rule!("npu_hc_pre", propose, lacks = LACKS);
