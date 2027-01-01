//! Host settings and runners for tests.

use crate::slice::{SliceOut, SlicedPlan, next_slice, start_slice};
use crate::{Error, Run};
use tessera_engine_settings::Settings;
use tessera_lower::Precision;
use tessera_lower::form::F32_FORM;
use tessera_lower::kernels::AllReduce;
use tessera_lower::{Home, KeptInfo, KernelRef, Loaded, Op, Plan, Slot, Step, Val, Value};
use tessera_mem::Tensor;

/// A host runner that runs every tree in lockstep.
pub fn lockstep(plan: Plan, settings: &Settings) -> Result<Box<dyn Run>, Error> {
    let runner = crate::cpu::Runner::new(plan, settings, Precision::EXACT, false)?;
    Ok(Box::new(runner))
}

/// Settings for plans on the host.
pub fn host() -> Settings {
    Settings::default()
}

/// A zone-0 step of rule `test` on lane 0.
pub fn step(kernel: KernelRef, reads: Vec<Slot>, write: Slot) -> Step {
    Step::new(kernel, "test", reads, write)
}

/// A [`step`] at graph site `site`.
pub fn sited(kernel: KernelRef, site: &str, reads: Vec<Slot>, write: Slot) -> Step {
    let site = Some(site.into());
    Step {
        site,
        ..step(kernel, reads, write)
    }
}

/// A zone-0 op of rule `test`.
pub fn op(kernel: KernelRef, reads: Vec<Val>, write: Val) -> Op {
    Op {
        kernel,
        rule: "test",
        site: None,
        reads,
        write,
        also: Vec::new(),
        counters: 0,
        covers: Vec::new(),
        zone: 0,
    }
}

/// Weight `weight` loaded whole into `slot`.
pub fn loaded(weight: u32, slot: Slot) -> Loaded {
    Loaded {
        weight,
        slot,
        share: None,
        part: None,
        bytes: None,
    }
}

/// Weight `weight` in `len` floats at `offset` of `buffer`.
pub fn loaded_at(weight: u32, buffer: u32, offset: usize, len: usize) -> Loaded {
    let slot = Slot {
        offset,
        ..Slot::floats(buffer, len)
    };
    loaded(weight, slot)
}

/// Kept-row geometry with every flag off.
pub fn kept_info(slots: u32, context: u32, width: u32, page_rows: u32) -> KeptInfo {
    KeptInfo {
        slots,
        context,
        width,
        page_rows,
        interleaved: false,
        sparse: false,
        replicated: false,
        ring: false,
    }
}

/// An all-reduce of `len` floats over an F32 wire.
pub fn all_reduce(len: usize) -> KernelRef {
    let wire = tessera_mem::DType::F32;
    KernelRef::new(AllReduce {
        len,
        wire,
        bf16: false,
    })
}

/// A zone-0 F32 value of `len` floats.
pub fn value(len: usize, home: Home) -> Value {
    Value {
        len,
        home,
        zone: 0,
        form: F32_FORM,
        share: None,
        dims: 1,
        shape: [len as u32, 0, 0, 0],
        bytes: None,
    }
}

/// Step kernel names of `plan`, in order.
pub fn names(plan: &Plan) -> Vec<&'static str> {
    plan.steps.iter().map(|s| s.kernel.name()).collect()
}

/// Whether `r` failed on rank disagreement.
pub fn disordered<T>(r: Result<T, Error>) -> bool {
    matches!(r, Err(Error::RankOrder))
}

/// Checks sliced `plan` on `open` against one run, `other` between.
pub fn slice_parity(
    open: impl Fn(Plan) -> Box<dyn Run>,
    plan: &Plan,
    other: &Plan,
    (inp, alt): (&Tensor, &Tensor),
    slices: usize,
) -> (Box<dyn Run>, Box<SlicedPlan>, usize) {
    let mut base = open(plan.clone());
    base.feed(&[inp.view()]).unwrap();
    base.submit(plan.forward()).unwrap();
    let want = base.read(plan.outputs[0].slot).unwrap();
    let mut runner = open(plan.clone());
    runner.feed(&[inp.view()]).unwrap();
    let outs: Vec<Slot> = plan.outputs.iter().map(|o| o.slot).collect();
    let SliceOut::Pending(mut st) = start_slice(&mut *runner, Vec::new(), outs, slices).unwrap()
    else {
        panic!("expected pending slice");
    };
    let (mut done, mut inter) = (None, 0usize);
    while done.is_none() {
        runner.replan(other).unwrap();
        runner.feed(&[alt.view()]).unwrap();
        runner.submit(other.forward()).unwrap();
        inter += 1;
        runner.replan(st.plan()).unwrap();
        done = next_slice(&mut *runner, &mut st, false).unwrap();
    }
    let got = runner.read(done.unwrap()[0]).unwrap();
    assert_eq!(got.floats().unwrap(), want.floats().unwrap());
    (runner, st, inter)
}

/// Multi-layer map plan for sliced execution parity tests.
pub fn layered_plan(layers: usize, len: usize, scale: f32) -> Plan {
    use tessera_graph::Act;
    use tessera_lower::Output;
    use tessera_lower::kernels::{Map, MapStage};

    let bytes = len * 4;
    let mut plan = Plan {
        id: Plan::fresh(),
        buffers: vec![bytes, bytes * 2, bytes],
        zones: vec![0, 0, 0],
        inputs: vec![Slot::floats(0, len)],
        outputs: vec![Output {
            slot: Slot::floats(2, len),
            shape: vec![len],
        }],
        ..Plan::default()
    };
    let s_a = Slot::floats(1, len);
    let mut s_b = Slot::floats(1, len);
    s_b.offset = bytes;
    let mk = |site: &str, k: Map, reads, write| sited(KernelRef::new(k), site, reads, write);
    for l in 0..layers {
        let inp = if l == 0 { Slot::floats(0, len) } else { s_a };
        let out = if l + 1 == layers {
            Slot::floats(2, len)
        } else {
            s_a
        };
        plan.steps.push(mk(
            &format!("layer.{l}.attention@n0"),
            Map::plain(vec![MapStage::Scale(scale), MapStage::Act(Act::Silu)]),
            vec![inp],
            s_b,
        ));
        plan.steps.push(mk(
            &format!("layer.{l}.moe@n1"),
            Map::plain(vec![MapStage::Add]),
            vec![s_b, Slot::floats(0, len)],
            out,
        ));
    }
    plan
}
