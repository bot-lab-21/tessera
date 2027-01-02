//! Weight streams that repack weights to match their pins.

use super::{Upgrade, fixed_shape, repack_weight};
use crate::names::Rule;
use crate::{Failure, Stream, numbered};
use tessera_checkpoint::Offer;
use tessera_engine::{Graph, PathSeg, Pins, Weight};

fn lcm_usize(mut a: usize, mut b: usize) -> usize {
    let prod = a * b;
    while b != 0 {
        (a, b) = (b, a % b);
    }
    prod / a.max(1)
}

/// Records input-axis alignment for planar upgrades stricter than `block()`.
pub(super) fn apply_share_align(pins: &mut Pins, graph: &Graph, upgrades: &[Option<Upgrade>]) {
    for (i, slot) in upgrades.iter().enumerate() {
        let Some((target, _, (stack, _), _)) = *slot else {
            continue;
        };
        let wide = target.align[1] > target.form.block();
        let want =
            target.form.name() == "mxfp8p" || (stack.is_none() && target.form.name() == "mxfp4p");
        if wide && want {
            let path = PathSeg::dotted(&graph.weights[i].path);
            let map = std::sync::Arc::make_mut(&mut pins.share_align);
            let [out_a, in_a] = map.get(&path).copied().unwrap_or([1, 1]);
            map.insert(path, [out_a, lcm_usize(in_a.max(1), target.align[1])]);
        }
    }
}

/// Streamed weights from any `Offer`, repacking weights to match `pins`.
pub struct Streamed {
    base: crate::arch::Streamed,
    pins: Pins,
}

impl Streamed {
    pub fn new(graph: Graph, offer: Box<dyn Offer>, rules: Vec<Rule>, pins: Pins) -> Self {
        Self {
            base: crate::arch::Streamed {
                graph,
                offer,
                rules,
            },
            pins,
        }
    }
}

impl Stream for Streamed {
    fn stream(
        &self,
        shares: &dyn Fn(u32) -> Option<tessera_engine::WeightShare>,
        take: &mut dyn FnMut(u32, Weight) -> Result<(), Failure>,
    ) -> Result<(), Failure> {
        stream(
            &self.base.graph,
            &*self.base.offer,
            &self.base.rules,
            &self.pins,
            shares,
            take,
        )
    }

    fn offer(&self) -> Option<&dyn Offer> {
        self.base.offer()
    }

    fn decoded_float(&self) -> Vec<bool> {
        self.base.decoded_float()
    }
}

pub(super) fn repack_at(
    graph: &Graph,
    pins: &Pins,
    at: usize,
    w: Weight,
    share: Option<tessera_engine::WeightShare>,
) -> Result<Weight, Failure> {
    let weight = &graph.weights[at];
    let dims = fixed_shape(graph, &weight.ty.shape.0);
    repack_weight(w, dims, share, pins.form(&weight.path))
}

/// Streams weights from `offer`, repacking any weight whose pin differs.
pub fn stream(
    graph: &Graph,
    offer: &dyn Offer,
    rules: &[Rule],
    pins: &Pins,
    shares: &dyn Fn(u32) -> Option<tessera_engine::WeightShare>,
    take: &mut dyn FnMut(u32, Weight) -> Result<(), Failure>,
) -> Result<(), Failure> {
    numbered(graph, offer, &[rules], shares, &mut |at, w| {
        take(at, repack_at(graph, pins, at as usize, w, shares(at))?)
    })
}

/// Wraps any weight stream, repacking weights to match `pins`.
pub(super) struct RepackStream {
    pub(super) inner: Box<dyn Stream>,
    pub(super) graph: Graph,
    pub(super) pins: Pins,
}

impl Stream for RepackStream {
    fn stream(
        &self,
        shares: &dyn Fn(u32) -> Option<tessera_engine::WeightShare>,
        take: &mut dyn FnMut(u32, Weight) -> Result<(), Failure>,
    ) -> Result<(), Failure> {
        self.inner.stream(shares, &mut |at, w| {
            take(
                at,
                repack_at(&self.graph, &self.pins, at as usize, w, shares(at))?,
            )
        })
    }

    fn i64s(&self, name: &str) -> Result<Vec<i64>, Failure> {
        self.inner.i64s(name)
    }

    fn offer(&self) -> Option<&dyn Offer> {
        self.inner.offer()
    }

    fn decoded_float(&self) -> Vec<bool> {
        self.inner.decoded_float()
    }
}

/// Filters `--weight-dtype` to planar forms needed on target.
pub(super) fn planar_draft_spec(
    graph: &Graph,
    pins: &Pins,
    weight: Option<&str>,
    can_lower: &dyn Fn(&'static dyn tessera_engine::form::Load) -> bool,
) -> Option<String> {
    let matmuls = graph.matmul_weights();
    let mut unsupported: Vec<&'static dyn tessera_engine::form::Load> = Vec::new();
    for (idx, w) in graph.weights.iter().enumerate() {
        if (!matmuls[idx] && w.ty.shape.0.len() != 3) || is_draft_head(&w.path) {
            continue;
        }
        let form = pins.form(&w.path);
        if unsupported.iter().all(|f| f.name() != form.name()) && !can_lower(form) {
            unsupported.push(form);
        }
    }
    let keep = |s: &str| {
        s == "mxfp4p"
            || (matches!(s, "nvfp4p" | "mxfp8p" | "w4a8p")
                && unsupported
                    .iter()
                    .any(|f| super::is_repackable_into(f.name(), s)))
    };
    let parts: Vec<_> = weight?
        .split(',')
        .map(str::trim)
        .filter(|s| keep(s))
        .collect();
    (!parts.is_empty()).then(|| parts.join(","))
}

/// Whether `path` is a drafter vocabulary head kept under `keep_head`.
pub(super) fn is_draft_head(path: &[tessera_engine::PathSeg]) -> bool {
    super::is_head(path)
        || matches!(path.last(), Some(tessera_engine::PathSeg::Field(f)) if f == "markov_w2")
}
