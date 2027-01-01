//! Picked MXFP4 experts in a plan, with what reads them.

use tessera_device::form_bf16;
use tessera_graph::{Act, Op, Stage};
use tessera_lower::form::Load as Stored;
use tessera_lower::{T, Term, Tree, plan_target};
use tessera_sites::{Coded, Matmul};

tessera_lower::knob_table! {
    kernel "intel_picked_mxfp4" as PickedMxfp4Tune;
    // The generic picked kernel keeps every plan while off.
    on = 0, knob 0..=1;
    on = 1, chip "0xe223";
}

/// Layout of the experts, fixed in the kernel text.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Experts {
    pub(crate) n: usize,
    pub(crate) k: usize,
    pub(crate) count: usize,
    pub(crate) stride: usize,
    pub(crate) offset: usize,
    pub(crate) repeat: usize,
    pub(crate) first: usize,
    /// Picks mixed into one output row, if any.
    pub(crate) top: Option<usize>,
}

/// Number formats and epilogue of one product.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Forms {
    pub(crate) x_bf16: bool,
    pub(crate) y_bf16: bool,
    pub(crate) gate_bf16: bool,
    pub(crate) mid_bf16: bool,
    pub(crate) relu_bf16: bool,
    pub(crate) relu2: bool,
    /// Bits of the soft clamp in front of the square.
    pub(crate) clamp: Option<u32>,
}

/// One product of picked experts, mixed or squared.
#[derive(Clone, Debug)]
pub(crate) struct Site {
    pub(crate) reads: Vec<T>,
    pub(crate) rows: usize,
    pub(crate) form: &'static dyn Stored,
    pub(crate) experts: Experts,
    pub(crate) forms: Forms,
}

impl Site {
    /// The product at `at`, with its squared ReLU if any.
    pub(crate) fn up(tree: &Tree, at: T) -> Option<Self> {
        let squared = squared(tree, at);
        let relu2 = squared.is_some();
        let (mat, mid_bf16, relu_bf16, clamp) = squared.unwrap_or((at, false, false, None));
        let forms = Forms {
            x_bf16: false,
            y_bf16: form_bf16(tree.node(at).form)?,
            gate_bf16: false,
            mid_bf16,
            relu_bf16,
            relu2,
            clamp,
        };
        Self::of(tree, mat, None, forms)
    }

    /// The products of all picks and their mix at `at`.
    pub(crate) fn mix(tree: &Tree, at: T) -> Option<Self> {
        let mix = tessera_linear::match_mix(tree, at)?;
        let forms = Forms {
            x_bf16: false,
            y_bf16: mix.out_bf16,
            gate_bf16: mix.w_bf16,
            mid_bf16: form_bf16(tree.node(mix.down_at).form)?,
            relu_bf16: false,
            relu2: false,
            clamp: None,
        };
        let mut site = Self::of(tree, mix.down_at, Some(mix.k_top), forms)?;
        site.reads.push(mix.w_t);
        (site.rows == mix.rows && site.experts.n == mix.out_dim).then_some(site)
    }

    fn of(tree: &Tree, mat: T, top: Option<usize>, forms: Forms) -> Option<Self> {
        let site: Matmul = tree.site(mat)?;
        let pick = site.picked?;
        if PickedMxfp4Tune::at(&tree.knobs, plan_target(tree, site.m)).on() == 0
            || site.form.name() != "mxfp4"
            || tree.node(pick.ids).form.name() != "u32"
        {
            return None;
        }
        Some(Self {
            reads: vec![site.x, site.w, pick.ids],
            rows: site.m / top.unwrap_or(1),
            form: site.form,
            experts: Experts {
                n: site.n,
                k: site.k,
                count: pick.count,
                stride: pick.stride,
                offset: pick.offset,
                repeat: pick.repeat,
                first: pick.first.unwrap_or(0),
                top,
            },
            forms: Forms {
                x_bf16: form_bf16(tree.node(site.x).form)?,
                ..forms
            },
        })
    }
}

/// The product under a squared ReLU, its rounding and clamp.
fn squared(tree: &Tree, at: T) -> Option<(T, bool, bool, Option<u32>)> {
    let node = tree.node(at);
    let &[relu, other] = node.args.as_slice() else {
        return None;
    };
    if node.term != Term::Stage(Stage::Mul) || relu != other || !tree.joins_square(relu) {
        return None;
    }
    let relu = tree.node(relu);
    if relu.term != Term::Stage(Stage::Act(Act::Relu)) {
        return None;
    }
    let relu_bf16 = form_bf16(relu.form)?;
    let src = relu.args[0];
    let (mat, clamp) = match Coded::softcap(tree, src) {
        Some((mat, cap)) => (mat, Some(cap.to_bits())),
        None => (src, None),
    };
    let product = tree.node(mat);
    let mid_bf16 = form_bf16(product.form)?;
    let alone = !tree.root(mat) && product.term == Term::Op(Op::Matmul);
    alone.then_some((mat, mid_bf16, relu_bf16, clamp))
}
