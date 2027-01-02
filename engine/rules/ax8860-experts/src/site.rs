//! The picked products that one kernel computes.

use tessera_graph::{Act, Op, Stage};
use tessera_lower::{T, Term, Tree};
use tessera_sites::Matmul;

/// A stored set of matrices and its used rows.
#[derive(Clone, Copy, Debug)]
pub struct Set {
    pub w: T,
    /// Rows of one matrix, and the first used row.
    pub stride: usize,
    pub offset: usize,
    /// The first id, if other ranks have more.
    pub from: Option<usize>,
}

/// Limits of both branches of a SiLU gate.
#[derive(Clone, Copy, Debug)]
pub struct Clamp {
    /// The most of the SiLU result.
    pub gate_top: f32,
    /// The least and the most of the second branch.
    pub up: [f32; 2],
}

/// The full range of finite values.
const OPEN: [f32; 2] = [f32::MIN, f32::MAX];

/// The input of min and max stages, and its limits.
fn limited(tree: &Tree, mut at: T) -> (T, [f32; 2]) {
    let [mut low, mut high] = OPEN;
    loop {
        let node = tree.node(at);
        match node.term {
            Term::Stage(Stage::Min(v)) if v >= low && !tree.root(at) => high = high.min(v),
            Term::Stage(Stage::Max(v)) if v <= high && !tree.root(at) => low = low.max(v),
            _ => return (at, [low, high]),
        }
        at = node.args[0];
    }
}

/// Picked products of rows, with their gate and sum.
#[derive(Clone, Copy, Debug)]
pub struct Experts {
    pub x: T,
    pub ids: T,
    pub rows: usize,
    pub picks: usize,
    /// Matrices in each set.
    pub count: usize,
    /// Inputs and outputs of the first product.
    pub inputs: usize,
    pub middle: usize,
    pub outputs: usize,
    pub first: Set,
    /// The second branch of a SiLU gate.
    pub up: Option<Set>,
    /// Limits of both branches of the gate.
    pub clamp: Option<Clamp>,
    /// The product after the first one.
    pub down: Option<Set>,
    /// The weight of each pick in its row.
    pub gates: Option<T>,
    /// Each pick has its own row of `x`.
    pub own_inputs: bool,
}

/// A picked product with its set and ids.
fn picked(tree: &Tree, at: T) -> Option<(Matmul, Set, T)> {
    let site: Matmul = tree.site(at)?;
    let pick = site.picked?;
    let set = Set {
        w: site.w,
        stride: pick.stride,
        offset: pick.offset,
        from: pick.first,
    };
    Some((site, set, pick.ids))
}

impl Experts {
    /// The products that end at `at`.
    pub fn find(tree: &Tree, at: T) -> Option<Self> {
        let node = tree.node(at);
        let Term::Op(Op::Mix(axis)) = node.term else {
            return Self::unmixed(tree, at);
        };
        let (v, gates) = (node.args[0], *node.args.get(1)?);
        if tree.root(v) || axis as usize + 2 != tree.node(v).shape.len() {
            return None;
        }
        let site = Self::unmixed(tree, v)?;
        let picks = tree.node(v).shape[axis as usize];
        let fits = picks == site.picks && tree.elements(gates) == site.rows * picks;
        fits.then_some(Self {
            gates: Some(gates),
            ..site
        })
    }

    fn unmixed(tree: &Tree, at: T) -> Option<Self> {
        let Some((last, set, ids)) = picked(tree, at) else {
            return Self::gated(tree, at);
        };
        let inner = (!tree.root(last.x)).then(|| Self::first(tree, last.x));
        if let Some(site) = inner.flatten()
            && site.ids == ids
            && last.picked?.repeat == 1
        {
            let same = last.picked?.count == site.count && set.from == site.first.from;
            return same.then_some(Self {
                outputs: last.n,
                down: Some(set),
                ..site
            });
        }
        Self::plain(tree, at)
    }

    /// The products before the last one.
    fn first(tree: &Tree, at: T) -> Option<Self> {
        Self::plain(tree, at).or_else(|| Self::gated(tree, at))
    }

    fn plain(tree: &Tree, at: T) -> Option<Self> {
        let (site, set, ids) = picked(tree, at)?;
        let pick = site.picked?;
        let shape = &tree.node(ids).shape;
        let picks = if shape.len() > 1 { *shape.last()? } else { 1 };
        if picks == 0 || (pick.repeat != 1 && pick.repeat != picks) {
            return None;
        }
        Some(Self {
            x: site.x,
            ids,
            rows: site.m / picks,
            picks,
            count: pick.count,
            inputs: site.k,
            middle: site.n,
            outputs: site.n,
            first: set,
            up: None,
            clamp: None,
            down: None,
            gates: None,
            own_inputs: pick.repeat != picks,
        })
    }

    /// `silu(gate) * up`, in both orders, with optional limits.
    fn gated(tree: &Tree, at: T) -> Option<Self> {
        let node = tree.node(at);
        let (Term::Stage(Stage::Mul), &[a, b]) = (&node.term, &node.args[..]) else {
            return None;
        };
        let silu = Term::Stage(Stage::Act(Act::Silu));
        let (bent, up) = match (tree.inner(a, &silu), tree.inner(b, &silu)) {
            (Some(&[gate]), _) => (gate, b),
            (_, Some(&[gate])) => (gate, a),
            _ => return None,
        };
        let ((bent, [least, most]), (up, range)) = (limited(tree, bent), limited(tree, up));
        // SiLU of a value below `most` is at most `silu(most)`.
        if tree.root(bent) || tree.root(up) || least != f32::MIN || most < 0.0 {
            return None;
        }
        let clamp = (most != f32::MAX || range != OPEN).then(|| Clamp {
            gate_top: most / (1.0 + (-most).exp()),
            up: range,
        });
        let (gate, up) = (Self::plain(tree, bent)?, Self::plain(tree, up)?);
        let shape = |s: &Self| {
            let set = (s.count, s.first.from);
            (s.x, s.ids, set, s.outputs, s.own_inputs)
        };
        (shape(&gate) == shape(&up)).then_some(Self {
            up: Some(up.first),
            clamp,
            ..gate
        })
    }

    /// Each set with its inputs and outputs.
    pub fn sets(&self) -> Vec<(Set, usize, usize)> {
        let mut sets = vec![(self.first, self.inputs, self.middle)];
        if let Some(up) = self.up {
            sets.push((up, self.inputs, self.middle));
        }
        if let Some(down) = self.down {
            sets.push((down, self.middle, self.outputs));
        }
        sets
    }
}
