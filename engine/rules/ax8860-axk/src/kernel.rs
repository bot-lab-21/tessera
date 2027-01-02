//! The launch that every `.axk` kernel shares.

use crate::time::{Part, Passes, load_cases, load_parts};
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Backend, GUESS, Keeping, Kernel, KernelRef, Lanes, Launch, Load, Needs, Shape, Source, Step,
};

/// The backends that cannot run these kernels.
pub const LACKS: &[Backend] = Backend::Ax8860.others();

/// Lanes that the chip reports.
pub const LANES: usize = 16;

fn ax_needs() -> Needs {
    Needs {
        lanes: Lanes::Exactly(LANES),
        group_threads: 1,
        compiler: true,
        lacks: LACKS,
        ..Needs::NONE
    }
}

/// A built kernel with its tensors in launch order.
#[derive(Clone, Debug, Kernel)]
#[launch(
    name = self.name,
    sizes = self.sizes.clone(),
    work = self.work,
    guess = GUESS * 0.2,
    shape = Shape::grid((1, 1), 1),
    needs = ax_needs(),
    accepts = accepts,
    emits = emits,
    emits_at = emits_at,
    source = Source::only(Backend::Ax8860, self.text, self.name),
    launches = launches,
    load = load,
)]
pub struct AxKernel {
    pub name: &'static str,
    pub text: &'static str,
    /// The sizes that tell timings apart.
    pub sizes: Vec<usize>,
    pub work: usize,
    pub reads: Vec<&'static dyn Stored>,
    pub writes: Vec<&'static dyn Stored>,
}

/// An [`AxKernel`] with branches that the data selects.
#[derive(Clone, Debug, Kernel)]
#[launch(
    name = self.base.name,
    sizes = self.base.sizes.clone(),
    work = self.base.work,
    guess = GUESS * 0.2,
    shape = Shape::grid((1, 1), 1),
    needs = ax_needs(),
    accepts = accepts(&self.base, input, form),
    emits = emits(&self.base, form),
    emits_at = emits_at(&self.base, output, form),
    source = Source::only(Backend::Ax8860, self.base.text, self.base.name),
    launches = case_launches,
    load = case_load,
)]
pub struct CaseKernel {
    pub base: AxKernel,
    /// A text for the time of each case.
    pub cases: Vec<&'static str>,
}

/// How a [`KeptKernel`] binds kept-state outputs at launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeptOut {
    /// All writes are regular outputs.
    None,
    /// Output 0 is regular and output 1 is kept.
    Single(Keeping),
    /// Output 1 is kept spare, output 2 updates in place.
    Pair(Keeping),
}

/// An [`AxKernel`] with kept outputs, commit twin, and tail skipping.
#[derive(Clone, Debug, Kernel)]
#[launch(
    name = self.base.name,
    sizes = self.base.sizes.clone(),
    work = self.base.work,
    guess = GUESS * 0.2,
    shape = Shape::grid((1, 1), 1),
    needs = ax_needs(),
    accepts = accepts(&self.base, input, form),
    emits = emits(&self.base, form),
    emits_at = emits_at(&self.base, output, form),
    source = Source::only(Backend::Ax8860, self.base.text, self.base.name),
    launches = kept_launches,
    commit = kept_commit,
    load = kept_load,
)]
pub struct KeptKernel {
    pub base: AxKernel,
    pub kept_out: KeptOut,
    pub skip_tail: usize,
    /// Times that each segment with `until` runs.
    pub passes: Passes,
    pub commit_text: Option<&'static str>,
}

fn accepts(k: &AxKernel, input: usize, form: &dyn Stored) -> bool {
    k.reads.get(input).is_some_and(|f| f.name() == form.name())
}

fn emits(k: &AxKernel, form: &dyn Stored) -> bool {
    emits_at(k, 0, form)
}

fn emits_at(k: &AxKernel, output: usize, form: &dyn Stored) -> bool {
    k.writes
        .get(output)
        .is_some_and(|f| f.name() == form.name())
}

fn launches(k: &AxKernel, step: &Step) -> Vec<Launch> {
    let mut args = Vec::with_capacity(k.reads.len() + k.writes.len());
    for i in 0..k.reads.len() {
        args.push(step.read(i));
    }
    for i in 0..k.writes.len() {
        args.push(step.out_at(i));
    }
    vec![Launch {
        args,
        shape: Shape::grid((1, 1), 1),
    }]
}

fn case_launches(k: &CaseKernel, step: &Step) -> Vec<Launch> {
    launches(&k.base, step)
}

fn kept_launches(k: &KeptKernel, step: &Step) -> Vec<Launch> {
    let used = k.base.reads.len().saturating_sub(k.skip_tail);
    let mut args = Vec::with_capacity(used + k.base.writes.len());
    for i in 0..used {
        args.push(step.read(i));
    }
    args.push(step.out_at(0));
    match k.kept_out {
        KeptOut::None => {
            for i in 1..k.base.writes.len() {
                args.push(step.out_at(i));
            }
        }
        KeptOut::Single(kp) => args.push(kp.keep(step)),
        KeptOut::Pair(kp) => {
            args.push(kp.keep(step));
            args.push(step.read(used - 2));
        }
    }
    vec![Launch {
        args,
        shape: Shape::grid((1, 1), 1),
    }]
}

fn kept_commit(k: &KeptKernel) -> Option<KernelRef> {
    let text = k.commit_text?;
    let rebuild = |kept_out| KeptKernel {
        base: AxKernel {
            text,
            ..k.base.clone()
        },
        kept_out,
        skip_tail: k.skip_tail,
        passes: k.passes.clone(),
        commit_text: None,
    };
    match k.kept_out {
        KeptOut::None => None,
        KeptOut::Single(kp) => kp.twin(|next| rebuild(KeptOut::Single(next))),
        KeptOut::Pair(kp) => kp.twin(|next| rebuild(KeptOut::Pair(next))),
    }
}

fn load(k: &AxKernel, _: usize) -> Option<Load> {
    Some(load_parts(&[Part::once(k.text)]))
}

fn case_load(k: &CaseKernel, _: usize) -> Option<Load> {
    let once = |&text| vec![Part::once(text)];
    Some(load_cases(&k.cases.iter().map(once).collect::<Vec<_>>()))
}

fn kept_load(k: &KeptKernel, _: usize) -> Option<Load> {
    let passes = k.passes.clone();
    Some(load_parts(&[Part {
        text: k.base.text,
        runs: vec![1],
        passes,
    }]))
}

/// Whether `form` is bf16. `None` if not a float.
pub fn is_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        "f32" => Some(false),
        "bf16" => Some(true),
        _ => None,
    }
}

/// Returns `1` for f32, `0` for bf16, `None` otherwise.
pub fn fp32_flag(form: &dyn Stored) -> Option<usize> {
    is_bf16(form).map(|short| usize::from(!short))
}

/// Picks 1 or 4 cores from `work` and knob bounds.
pub fn pick_cores(work: usize, threshold: usize, max_cores: usize) -> usize {
    if max_cores >= 4 && work >= threshold.max(4) {
        4
    } else {
        1
    }
}
