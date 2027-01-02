//! The router of experts: top-k ids and their gates.

use tessera_ax8860_axk::{AxKernel, Axk, Const, LACKS, is_bf16, pick_cores};
use tessera_graph::{Act, Stage};
use tessera_kernels::route::{match_bias, route_head, route_take, whole_rows};
use tessera_lower::{Compute, Draft, T, Term, Tree, plan_target, sites};

static KERNEL: Axk = Axk::new(include_str!("route.axk"));
/// Bytes of one OCM beat.
const BEAT_BYTES: usize = 32;
/// Values in a beat of fp32.
const BEAT: usize = BEAT_BYTES / 4;
/// Maximum column width exact in fp32 id conversion.
const MAX_WIDTH: usize = 1 << 22;

tessera_lower::knob_table! {
    kernel "ax8860_route" as RouteTune;
    // Minimum rows to split across 4 cores.
    core_rows = 4, knob 1..=u32::MAX as u64;
    // Maximum cores for one launch.
    max_cores = 4, knob 1..=4;
}

/// How gates come from the picked scores.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Ids = 0,
    Shares = 1,
    Softmax = 2,
}

/// The kernel has no floor of 1e-6 under the root.
const MIN_UP: f32 = 1e30;

/// Optional activation fused before bias and top-k.
#[derive(Clone, Copy, PartialEq, Eq)]
enum PreAct {
    None = 0,
    Sigmoid = 1,
    SqrtSoftplus = 2,
}

/// One router.
#[derive(Clone, Copy)]
struct Site {
    top: sites::Top,
    scores: T,
    /// The bias, and whether the sums are fp32.
    bias: Option<(T, bool)>,
    mode: Mode,
    act: PreAct,
    /// Scale applied to raw logits before `act`.
    inv_temp: f32,
    scale: f32,
    /// A pick of -inf has the score 0.
    empty_zero: bool,
}

fn bits(value: f32) -> i32 {
    value.to_bits().cast_signed()
}

/// Constants for rows of `width` scores.
fn consts(width: usize, scale: f32, inv_temp: f32) -> Vec<(&'static str, Const)> {
    let columns = width.next_multiple_of(BEAT);
    let (mut limits, mut falling) = (vec![], vec![]);
    for column in 0..columns {
        let sign = if column < width { 1.0 } else { -1.0 };
        limits.push(bits(sign * 126f32.exp2()));
        falling.push(bits(width.saturating_sub(column) as f32));
    }
    vec![
        ("limit_words", Const::Words(limits)),
        ("falling_words", Const::Words(falling)),
        ("width_value", Const::Value(width as f32)),
        ("scale_value", Const::Value(scale)),
        ("inv_temp_value", Const::Value(inv_temp)),
    ]
}

fn draft(tree: &Tree, at: T, ids: T, site: Site) -> Option<Draft> {
    let sites::Top { rows, width, k, .. } = site.top;
    // An id has 22 bits below 1.5 * 2^23.
    if width >= MAX_WIDTH || tree.node(ids).form.name() != "u32" {
        return None;
    }
    let fp32 = |t: T| is_bf16(tree.node(t).form).map(|narrow| usize::from(!narrow));
    let write_ids = site.mode == Mode::Ids || tree.root(ids);
    let tune = RouteTune::at(&tree.knobs, plan_target(tree, rows));
    let cores = pick_cores(rows, tune.core_rows(), tune.max_cores());
    let scaled_raw = usize::from((site.inv_temp - 1.0).abs() > f32::EPSILON);
    let mut params = vec![
        ("n_cores", cores),
        ("batch", rows),
        ("width", width),
        ("picks", k),
        ("mode", site.mode as usize),
        ("act", site.act as usize),
        ("scaled_raw", scaled_raw),
        ("empty_zero", usize::from(site.empty_zero)),
        ("write_ids", usize::from(write_ids)),
        ("fp32_scores", fp32(site.scores)?),
    ];
    let mut from = vec![site.scores];
    if let Some((bias, fp32_sums)) = site.bias {
        params.extend([("biased", 1), ("fp32_bias", fp32(bias)?)]);
        params.push(("fp32_sums", usize::from(fp32_sums)));
        from.push(bias);
    }
    if site.mode != Mode::Ids {
        params.push(("fp32_gates", fp32(at)?));
    }
    let consts = consts(width, site.scale, site.inv_temp);
    params.push(("lean", 0));
    let mut found = KERNEL.largest_with(tree, &params, &consts, "rows", rows);
    if found.is_none() {
        params.last_mut()?.1 = 1;
        found = KERNEL.largest_with(tree, &params, &consts, "rows", rows);
    }
    let (text, rows_each) = found?;
    let reads: Vec<_> = from.iter().map(|&t| tree.node(t).form).collect();
    let mut writes = vec![tree.node(at).form];
    if write_ids && site.mode != Mode::Ids {
        writes.push(tree.node(ids).form);
    }
    let two = writes.len() > 1;
    let kernel = AxKernel {
        name: "ax8860_route",
        text,
        sizes: vec![rows, width, k, rows_each],
        work: rows * width * k,
        reads,
        writes,
    };
    let draft = Draft::new(kernel, from, rows * k);
    Some(if two {
        draft.also(ids, rows * k)
    } else {
        draft
    })
}

/// Peels an optional finite non-root `Stage::Scale` off `t`.
fn peel_scale(tree: &Tree, t: T) -> (T, f32) {
    match tree.node(t).term {
        Term::Stage(Stage::Scale(v)) if !tree.root(t) && v.is_finite() => (tree.node(t).args[0], v),
        _ => (t, 1.0),
    }
}

/// Matches a sigmoid or sqrt-softplus chain at `scores`.
fn match_pre_act(tree: &Tree, site: &Site) -> Option<(PreAct, T, f32)> {
    let scores = site.scores;
    if tree.outputs.iter().any(|&(o, _)| o == scores) || tree.readers_of(scores).len() != 2 {
        return None;
    }
    let node = tree.node(scores);
    let (act, raw, inv_temp) = match node.term {
        Term::Stage(Stage::Act(Act::Sigmoid)) => {
            let (raw, inv_temp) = peel_scale(tree, node.args[0]);
            (PreAct::Sigmoid, raw, inv_temp)
        }
        Term::Stage(Stage::Scale(dn)) if dn.is_finite() && dn > 0.0 => {
            let &[s2] = tree.inner(node.args[0], &Term::Stage(Stage::Act(Act::SignedSqrt)))? else {
                return None;
            };
            let s2n = tree.node(s2);
            if tree.root(s2) {
                return None;
            }
            let Term::Stage(Stage::Scale(up)) = s2n.term else {
                return None;
            };
            let unit = f64::from(up) * f64::from(dn) * f64::from(dn);
            if !(up.is_finite() && up >= MIN_UP && (unit - 1.0).abs() < 1e-6) {
                return None;
            }
            let &[s4] = tree.inner(s2n.args[0], &Term::Stage(Stage::Act(Act::Softplus)))? else {
                return None;
            };
            let (raw, inv_temp) = peel_scale(tree, s4);
            (PreAct::SqrtSoftplus, raw, inv_temp)
        }
        _ => return None,
    };
    let ok = whole_rows(tree, &site.top, raw) && is_bf16(tree.node(raw).form).is_some();
    ok.then_some((act, raw, inv_temp))
}

/// The site of gates at `at`, and its ids.
fn gated(tree: &Tree, at: T) -> Option<(Site, T)> {
    let head = route_head(tree, at)?;
    let take = route_take(tree, head.take)?;
    let bias = match_bias(tree, take.top.x, take.scores, take.top.width)?;
    let mode = if head.post_softmax {
        Mode::Softmax
    } else {
        Mode::Shares
    };
    let site = Site {
        top: take.top,
        scores: take.scores,
        bias: bias.map(|(t, _, bf16_sums)| (t, !bf16_sums)),
        mode,
        act: PreAct::None,
        inv_temp: 1.0,
        scale: head.scale,
        empty_zero: true,
    };
    whole_rows(tree, &take.top, take.scores).then_some((site, take.ids))
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if let Some((site, ids)) = gated(tree, at) {
        let mut drafts = vec![draft(tree, at, ids, site)?];
        let scores = tree.node(site.scores);
        // The shares are a softmax of the picked logits.
        if site.mode == Mode::Shares
            && site.bias.is_none()
            && scores.term == Term::Stage(Stage::Softmax)
            && tree.compute_at(site.scores) != Compute::Exact
        {
            let logits = Site {
                scores: scores.args[0],
                mode: Mode::Softmax,
                empty_zero: false,
                ..site
            };
            drafts.extend(draft(tree, at, ids, logits).map(|d| d.choice(1)));
        } else if (tree.compute_at(site.scores) != Compute::Exact
            || is_bf16(tree.node(site.scores).form) == Some(false))
            && let Some((act, raw, inv_temp)) = match_pre_act(tree, &site)
        {
            let fused = Site {
                scores: raw,
                act,
                inv_temp,
                ..site
            };
            drafts.extend(draft(tree, at, ids, fused).map(|d| d.choice(1)));
        }
        return Some(drafts);
    }
    let top: sites::Top = tree.site(at)?;
    let biased = tree.node(top.x).args.iter().find_map(|&scores| {
        let (bias, _, bf16_sums) = match_bias(tree, top.x, scores, top.width)??;
        whole_rows(tree, &top, scores).then_some((scores, Some((bias, !bf16_sums))))
    });
    let (scores, bias) = biased.unwrap_or((top.x, None));
    let site = Site {
        top,
        scores,
        bias,
        mode: Mode::Ids,
        act: PreAct::None,
        inv_temp: 1.0,
        scale: 1.0,
        empty_zero: true,
    };
    whole_rows(tree, &top, scores)
        .then(|| draft(tree, at, at, site))?
        .map(|d| vec![d])
}

tessera_lower::rule!("ax8860_route", propose, lacks = LACKS);
