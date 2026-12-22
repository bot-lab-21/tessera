//! Prefill down launches that also write run means.

use super::propose_relu2_prefill;
use tessera_device::io::x_accepts;
use tessera_device::{Backend, cuda_prefixed, cuda_rule};
use tessera_graph::{Op, Order};
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Draft, Kernel, KernelRef, Launch, Load, Needs, Source, Step, T, Term, Tree, UNPROVEN,
};

/// A down launch that writes means of `run` neighbours first.
#[derive(Clone, Debug)]
struct RunMeans {
    down: KernelRef,
    run: usize,
    bf16: bool,
    /// Stores the partial as `int8_g128` blocks.
    packed: bool,
}

impl Kernel for RunMeans {
    fn name(&self) -> &'static str {
        "picked_trellis_r2_pf_down_runs"
    }

    fn source(&self) -> Source {
        let Source::Fixed { text, entry } = self.down.source() else {
            unreachable!("prefill down kernels are hand-written");
        };
        let defs = [
            ("R2_PF_RUN", self.run),
            ("R2_PF_RUN_BF16", usize::from(self.bf16)),
            ("R2_PF_OUT_I8", usize::from(self.packed)),
        ];
        Source::cuda(cuda_prefixed(text[Backend::Cuda], defs), entry)
    }

    fn launches(&self, step: &Step) -> Vec<Launch> {
        // The down kernel takes the partial as its output.
        let mut wide = step.clone();
        std::mem::swap(&mut wide.write, &mut wide.also[0]);
        let mut launches = self.down.launches(&wide);
        launches[0].args.push(step.out());
        launches
    }

    fn work(&self, len: usize) -> f64 {
        self.down.work(len)
    }

    fn sizes(&self) -> Vec<usize> {
        [self.down.sizes(), vec![self.run]].concat()
    }

    fn guess(&self) -> f64 {
        UNPROVEN
    }

    fn order(&self) -> Order {
        self.down.order()
    }

    fn load(&self, len: usize) -> Option<Load> {
        let mut load = self.down.load(len)?;
        load.written += (if self.bf16 { 2 } else { 4 } * len) as f64;
        Some(load)
    }

    fn accepts(&self, input: usize, form: &dyn Stored) -> bool {
        self.down.accepts(input, form)
    }

    fn emits(&self, form: &dyn Stored) -> bool {
        x_accepts(self.bf16, form)
    }

    fn emits_at(&self, output: usize, form: &dyn Stored) -> bool {
        match output {
            0 => self.emits(form),
            _ => self.down.emits(form),
        }
    }

    fn needs(&self) -> Needs {
        self.down.needs()
    }

    fn pdl(&self) -> bool {
        self.down.pdl()
    }
}

/// Run means of a prefill partial, from its down launch.
fn propose_runs(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let Term::Op(Op::Mean(axis)) = node.term else {
        return None;
    };
    let split = node.args[0];
    let &[.., runs, run] = &tree.node(split).shape[..] else {
        return None;
    };
    let part = tree.strip_reshapes(split);
    let last = axis as usize + 1 == tree.node(split).shape.len();
    let sized = matches!(run, 4 | 8 | 16 | 32)
        && tree.node(part).shape.last() == Some(&(runs * run))
        && tree.elements(part) == tree.elements(at) * run;
    let bf16 = match node.form.name() {
        "bf16" => true,
        "f32" => false,
        _ => return None,
    };
    if !last || !sized || part == split {
        return None;
    }
    let mut drafts = propose_relu2_prefill(tree, part)?;
    let down = drafts.pop()?;
    let means = RunMeans {
        down: down.kernel,
        run,
        bf16,
        packed: false,
    };
    let mut draft = Draft::new(means.clone(), down.reads, down.len / run).also(part, down.len);
    let blocks = tree
        .node(part)
        .shape
        .last()
        .is_some_and(|n| n.is_multiple_of(128));
    if let Some((mean, mix)) = tree.mean_and_mix(part)
        && tree.knobs.own_part8()
        && blocks
        && mean == at
    {
        let packed = RunMeans {
            packed: true,
            ..means
        };
        draft = draft.when_chosen(mix, "gather_scale_mix", packed);
    }
    drafts.push(draft);
    Some(drafts)
}

cuda_rule!("picked_trellis_relu2_prefill_runs", propose_runs);
