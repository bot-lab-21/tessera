//! The launch that every `.axk` kernel shares.

use tessera_lower::form::Load as Stored;
use tessera_lower::{Backend, GUESS, Kernel, Lanes, Launch, Load, Needs, Shape, Source, Step};

/// The backends that cannot run these kernels.
pub const LACKS: &[Backend] = Backend::Ax8860.others();

/// Lanes that the chip reports.
pub(crate) const LANES: usize = 16;

/// A built kernel with its tensors in launch order.
#[derive(Clone, Debug, Kernel)]
#[launch(
    name = self.name,
    sizes = self.sizes.clone(),
    work = self.work,
    guess = GUESS * 0.2,
    shape = Shape::grid((1, 1), 1),
    needs = Needs {
        lanes: Lanes::Exactly(LANES),
        group_threads: 1,
        compiler: true,
        lacks: LACKS,
        ..Needs::NONE
    },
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
    pub load: Load,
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

fn load(k: &AxKernel, _: usize) -> Option<Load> {
    Some(k.load.clone())
}

/// Whether `form` is bf16. `None` if not a float.
pub fn is_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        "f32" => Some(false),
        "bf16" => Some(true),
        _ => None,
    }
}
