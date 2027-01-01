//! The router of experts: top-k ids and their gates.

use tessera_ax8860_axk::{AxKernel, Axk, Const, LACKS, is_bf16};
use tessera_graph::Stage;
use tessera_kernels::route::{match_bias, route_head, route_take, whole_rows};
use tessera_lower::{Compute, Draft, T, Term, Tree, sites};

static KERNEL: Axk = Axk::new(include_str!("route.axk"));
/// Bytes of one OCM beat.
const BEAT_BYTES: usize = 32;
/// Values in a beat of fp32.
const BEAT: usize = BEAT_BYTES / 4;
/// Bytes of an id that the kernel makes.
const DIGITS: i32 = 3;

/// How gates come from the picked scores.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Ids = 0,
    Shares = 1,
    Softmax = 2,
}

/// One router.
#[derive(Clone, Copy)]
struct Site {
    top: sites::Top,
    scores: T,
    /// The bias, and whether the sums are fp32.
    bias: Option<(T, bool)>,
    mode: Mode,
    scale: f32,
    /// A pick of -inf has the score 0.
    empty_zero: bool,
}

fn bits(value: f32) -> i32 {
    value.to_bits().cast_signed()
}

/// Constants for rows of `width` scores.
fn consts(width: usize, scale: f32) -> Vec<(&'static str, Const)> {
    let columns = width.next_multiple_of(BEAT);
    let (mut limits, mut falling) = (vec![], vec![]);
    for column in 0..columns {
        let sign = if column < width { 1.0 } else { -1.0 };
        limits.push(bits(sign * 126f32.exp2()));
        falling.push(bits(width.saturating_sub(column) as f32));
    }
    // (id + middle) * shrink, rounded, is id / 256^digit.
    let (mut middles, mut shrinks) = (vec![], vec![]);
    for digit in 0..DIGITS {
        let size = 256f32.powi(digit);
        middles.extend([bits((1.0 - size) / 2.0); BEAT]);
        shrinks.extend([bits(1.0 / size); BEAT]);
    }
    vec![
        ("limit_words", Const::Words(limits)),
        ("falling_words", Const::Words(falling)),
        ("middle_words", Const::Words(middles)),
        ("shrink_words", Const::Words(shrinks)),
        ("width_value", Const::Value(width as f32)),
        ("scale_value", Const::Value(scale)),
    ]
}

fn draft(tree: &Tree, at: T, ids: T, site: Site) -> Option<Draft> {
    let sites::Top { rows, width, k, .. } = site.top;
    // An id has 22 bits below 1.5 * 2^23.
    if width >= 1 << (8 * DIGITS - 2) || tree.node(ids).form.name() != "u32" {
        return None;
    }
    let fp32 = |t: T| is_bf16(tree.node(t).form).map(|narrow| usize::from(!narrow));
    let write_ids = site.mode == Mode::Ids || tree.root(ids);
    let cores = if rows < 4 { 1 } else { 4 };
    let mut params = vec![
        ("n_cores", cores),
        ("batch", rows),
        ("width", width),
        ("picks", k),
        ("mode", site.mode as usize),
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
    let consts = consts(width, site.scale);
    let (text, rows_each) = KERNEL.largest_with(tree, &params, &consts, "rows", rows)?;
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
        scale: 1.0,
        empty_zero: true,
    };
    whole_rows(tree, &top, scores)
        .then(|| draft(tree, at, at, site))?
        .map(|d| vec![d])
}

tessera_lower::rule!("ax8860_route", propose, lacks = LACKS);
