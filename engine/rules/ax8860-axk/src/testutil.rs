//! Runs plans on the simulated chip against the reference.

use npu_sim::exec::{ADDRESS_UNIT, Chip, Kernel, Memory};
use npu_tinyc::{asm::write_axmodel, compile::Source as AxSource};
use std::collections::HashMap;
use std::ops::Range;
use tessera_gpukit::{backend::Backend, platform::Asked, platform::Platform};
use tessera_graph::{DimName, Graph};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, Load as Stored};
use tessera_lower::{
    Arg, Device, Extent, Limits, PEEK, Pins, Plan, Share, Slot, Source, Step, lower,
};
use tessera_testkit::{Noise, fill_port, weights};

/// The planner's view of one chip.
pub fn device(pins: Pins) -> Device {
    let mut limits = Limits::assumed();
    (limits.lanes, limits.group_threads) = (16, 1);
    let chip = Platform::new(Asked {
        backend: Backend::Ax8860.name(),
        arch: "neutron-v7".into(),
        name: "AX8860P".into(),
        driver: String::new(),
        limits,
        units: 4,
        bandwidth: 215e9,
        integrated: true,
        memory: 88 << 30,
    });
    Device::default().on(chip).pinned(pins)
}

/// The bytes of a tensor in `form`.
fn stored(t: &Tensor, form: &'static dyn Stored) -> Vec<u8> {
    match t.floats() {
        Ok(values) => form.pack_shape(&t.shape, values),
        Err(_) => t.bytes().to_vec(),
    }
}

/// The values that `form` keeps of `t`.
fn rounded(t: &Tensor, form: &'static dyn Stored) -> Tensor {
    // The planar form has the same values as its blocks.
    let form = match form.name() {
        "mxfp4p" => tessera_lower::form::named("mxfp4").unwrap(),
        _ => form,
    };
    match t.floats() {
        Ok(values) => Tensor::f32(t.shape.clone(), form.unpack_all(&form.pack(values))),
        Err(_) => t.clone(),
    }
}

/// The values of `t` that one rank has.
fn own_values(t: &Tensor, share: Share) -> Range<usize> {
    assert_eq!(share.axis, 0, "a rank has whole rows");
    let size = t.len() / share.whole;
    share.first * size..(share.first + share.count) * size
}

/// The container of a kernel text.
pub fn model(text: &str) -> Vec<u8> {
    write_axmodel(&AxSource::parse(text).unwrap().module(&[]).unwrap()).unwrap()
}

/// Chip memory, with kept rows that stay between plans.
pub struct Board {
    memory: Memory,
    kept: HashMap<u32, (u64, usize)>,
}

impl Default for Board {
    fn default() -> Self {
        Self {
            memory: Memory::new(),
            kept: HashMap::new(),
        }
    }
}

impl Board {
    fn alloc(&self, bytes: usize) -> u64 {
        let bytes = bytes.max(ADDRESS_UNIT as usize) as u64;
        self.memory.alloc(bytes, 4096, false).unwrap().0
    }

    fn prepare(&mut self, plan: &Plan, weights: &[Tensor], inputs: &[Tensor]) -> Vec<u64> {
        let mut at: Vec<u64> = plan.buffers.iter().map(|&b| self.alloc(b)).collect();
        for &(index, slot) in &plan.kept {
            let bytes = plan.buffers[slot.buffer as usize];
            let fresh = at[slot.buffer as usize];
            let held = *self.kept.entry(index).or_insert((fresh, bytes));
            assert_eq!(held.1, bytes, "the kept rows changed their size");
            at[slot.buffer as usize] = held.0;
        }
        let address = |slot: &Slot| at[slot.buffer as usize] + slot.start() as u64;
        for loaded in &plan.weights {
            let w = &weights[loaded.weight as usize];
            let own = loaded.share.map(|share| {
                let shape = [&[share.count], &w.shape[1..]].concat();
                w.pick(shape, own_values(w, share))
            });
            let bytes = stored(own.as_ref().unwrap_or(w), loaded.slot.form);
            self.memory.write(address(&loaded.slot), &bytes).unwrap();
        }
        for (slot, t) in plan.inputs.iter().zip(inputs) {
            let bytes = stored(t, slot.form);
            self.memory.write(address(slot), &bytes).unwrap();
        }
        at
    }

    fn exec(&mut self, steps: &[Step], at: &[u64]) {
        for step in steps {
            if step.kernel.name() == tessera_lower::kernels::CopyBytes::NAME {
                let (src, dst) = (step.reads[0], step.write);
                let bytes = src.bytes().min(dst.bytes());
                if bytes > 0 && src != dst {
                    let mut buf = vec![0u8; bytes];
                    let s_addr = at[src.buffer as usize] + src.start() as u64;
                    let d_addr = at[dst.buffer as usize] + dst.start() as u64;
                    self.memory.read(s_addr, &mut buf).unwrap();
                    self.memory.write(d_addr, &buf).unwrap();
                }
                continue;
            }
            let Source::Fixed { text, .. } = step.kernel.source() else {
                panic!("{} has no text", step.rule)
            };
            let model = model(text[Backend::Ax8860]);
            let kernel = Kernel::from_axmodel(&model).unwrap();
            for launch in step.launches() {
                let mut tensors = launch.args.iter().map(|arg| match arg {
                    Arg::Buffer(slot, Extent::Fixed(skip)) => {
                        at[slot.buffer as usize] + slot.at(*skip) as u64
                    }
                    other => panic!("{} has the argument {other:?}", step.rule),
                });
                let mut args = Vec::new();
                for region in kernel.inputs().iter().chain(kernel.outputs()) {
                    // The runtime gives a byte offset of 0.
                    args.push(match region.name.ends_with("_offset") {
                        true => self.alloc(region.bytes as usize),
                        false => tensors.next().expect("an argument for each tensor"),
                    });
                }
                assert_eq!(tensors.next(), None, "{} has more arguments", step.rule);
                let ran = Chip::default().run(&kernel, &args, &mut self.memory);
                ran.unwrap_or_else(|e| panic!("{}: {e}", step.rule));
            }
        }
    }

    fn read_outputs(&self, plan: &Plan, at: &[u64]) -> Vec<Vec<u8>> {
        let mut outputs = Vec::new();
        for output in &plan.outputs {
            let mut bytes = vec![0; output.slot.bytes()];
            let addr = at[output.slot.buffer as usize] + output.slot.start() as u64;
            self.memory.read(addr, &mut bytes).unwrap();
            outputs.push(bytes);
        }
        outputs
    }

    /// Runs `plan` and returns the bytes of its outputs.
    pub fn run(&mut self, plan: &Plan, weights: &[Tensor], inputs: &[Tensor]) -> Vec<Vec<u8>> {
        let at = self.prepare(plan, weights, inputs);
        self.exec(&plan.steps, &at);
        self.read_outputs(plan, &at)
    }
}

/// Runs a graph on the chip and the reference.
pub struct Parity<'a> {
    graph: &'a Graph,
    /// The graph for the chip. It can have bf16 ports.
    pub planned: &'a Graph,
    weights: Vec<Tensor>,
    pub device: Device,
    board: Board,
    store: Store,
    noise: Noise,
}

impl<'a> Parity<'a> {
    pub fn new(graph: &'a Graph, pins: Pins) -> Self {
        let mut noise = Noise(1);
        Self {
            graph,
            planned: graph,
            weights: weights(graph, &mut noise),
            device: device(pins),
            board: Board::default(),
            store: Store::default(),
            noise,
        }
    }

    /// Scales every float weight by `factor`.
    pub fn scale_weights(&mut self, factor: f32) {
        for w in &mut self.weights {
            if let Ok(vals) = w.floats() {
                let scaled = vals.iter().map(|&v| v * factor).collect();
                *w = Tensor::f32(w.shape.clone(), scaled);
            }
        }
    }

    /// Noise for each input of the entry.
    pub fn inputs(&mut self, sizes: &[(DimName, u64)]) -> Vec<Tensor> {
        let mut inputs = Vec::new();
        for port in &self.graph.entries[0].inputs {
            let t = fill_port(self.graph, port, sizes, None, &mut self.noise);
            inputs.push(t.expect("an input with known sizes"));
        }
        inputs
    }

    /// Launches steps from `rules`. Returns the relative RMS error.
    pub fn step(&mut self, sizes: &[(DimName, u64)], inputs: &[Tensor], rules: &[&str]) -> f64 {
        let plan = lower(self.planned, 0, sizes, &self.device).unwrap();
        let used: Vec<_> = plan.steps.iter().map(|s| s.rule).collect();
        assert_eq!(used, rules);
        let mut weights = self.weights.clone();
        for loaded in &plan.weights {
            let w = &mut weights[loaded.weight as usize];
            *w = rounded(w, loaded.slot.form);
            if let Some(share) = loaded.share {
                let own = own_values(w, share);
                let mut values = vec![0.0; w.len()];
                values[own.clone()].copy_from_slice(&w.floats().unwrap()[own]);
                *w = Tensor::f32(w.shape.clone(), values);
            }
        }
        let mut given = Vec::new();
        for (slot, t) in plan.inputs.iter().zip(inputs) {
            given.push(rounded(t, slot.form));
        }
        let got = self.board.run(&plan, &weights, &given);
        let want = run_kept(self.graph, &weights, &mut self.store, 0, &given).unwrap();
        rms_error(&got, &plan, &want)
    }

    /// Peeks rows, checks peek output, commits kept mask, runs next.
    pub fn peek_commit(
        &mut self,
        [peek_sizes, next_sizes]: [&[(DimName, u64)]; 2],
        [peek_in, next_in]: [&[Tensor]; 2],
        slot_port: usize,
        keep: &[bool],
        rule: &str,
    ) -> f64 {
        let mut sizes = peek_sizes.to_vec();
        sizes.push((PEEK, 1));
        let p_peek = lower(self.graph, 0, &sizes, &self.device).unwrap();
        assert!(
            p_peek.steps[p_peek.forward()]
                .iter()
                .any(|s| s.rule == rule)
        );
        assert!(!p_peek.commit().is_empty());
        let mut ws = self.weights.clone();
        for loaded in &p_peek.weights {
            let w = &mut ws[loaded.weight as usize];
            *w = rounded(w, loaded.slot.form);
        }
        let given_p: Vec<_> = p_peek
            .inputs
            .iter()
            .zip(peek_in)
            .map(|(s, t)| rounded(t, s.form))
            .collect();
        let at_p = self.board.prepare(&p_peek, &ws, &given_p);
        self.board.exec(&p_peek.steps[p_peek.forward()], &at_p);
        let got_p = self.board.read_outputs(&p_peek, &at_p);
        let mut peek_store = self.store.clone();
        let want_p = run_kept(self.graph, &ws, &mut peek_store, 0, &given_p).unwrap();
        let mut most = rms_error(&got_p, &p_peek, &want_p);
        let raw_slots = given_p[slot_port].bytes();
        let masked: Vec<u8> = keep
            .iter()
            .enumerate()
            .flat_map(|(i, &k)| {
                if k {
                    raw_slots[4 * i..4 * i + 4].to_vec()
                } else {
                    u32::MAX.to_le_bytes().to_vec()
                }
            })
            .collect();
        let sl_s = p_peek.inputs[slot_port];
        let sl_addr = at_p[sl_s.buffer as usize] + sl_s.start() as u64;
        self.board.memory.write(sl_addr, &masked).unwrap();
        self.board.exec(&p_peek.steps[p_peek.commit()], &at_p);
        let p_next = lower(self.graph, 0, next_sizes, &self.device).unwrap();
        let given_n: Vec<_> = p_next
            .inputs
            .iter()
            .zip(next_in)
            .map(|(s, t)| rounded(t, s.form))
            .collect();
        let got = self.board.run(&p_next, &ws, &given_n);
        let kept_n = keep.iter().filter(|&&k| k).count();
        let kept_in: Vec<_> = given_p
            .iter()
            .map(|t| {
                let mut shape = t.shape.clone();
                let stride = t.bytes().len() / shape[0];
                shape[0] = kept_n;
                match t.floats() {
                    Ok(v) => {
                        let elems = stride / 4;
                        let out = keep
                            .iter()
                            .enumerate()
                            .filter(|&(_, &k)| k)
                            .flat_map(|(i, _)| &v[i * elems..(i + 1) * elems])
                            .copied()
                            .collect();
                        Tensor::f32(shape, out)
                    }
                    Err(_) => {
                        let out = keep
                            .iter()
                            .enumerate()
                            .filter(|&(_, &k)| k)
                            .flat_map(|(i, _)| {
                                t.bytes()[i * stride..(i + 1) * stride]
                                    .as_chunks::<4>()
                                    .0
                                    .iter()
                                    .map(|&c| u32::from_le_bytes(c))
                            })
                            .collect();
                        Tensor::u32(shape, out)
                    }
                }
            })
            .collect();
        run_kept(self.graph, &ws, &mut self.store, 0, &kept_in).unwrap();
        let want = run_kept(self.graph, &ws, &mut self.store, 0, &given_n).unwrap();
        most = most.max(rms_error(&got, &p_next, &want));
        most
    }
}

/// Checks ragged kept-state orderings and masked peek/commit parity.
pub fn check_ragged_kept(g: &Graph, port: usize, rule: &str, pins: Pins, tol: f64, peek: bool) {
    let id = |p: &mut Parity, sl: Vec<u32>, ps: Vec<u32>| {
        let mut ins = p.inputs(&[(DimName::Seqs, 4), (DimName::Rows, sl.len() as u64)]);
        ins[port] = Tensor::u32(vec![sl.len()], sl);
        ins[port + 1] = Tensor::u32(vec![ps.len()], ps);
        ins
    };
    let make = |pins: Pins, tile2: bool| {
        let mut p = Parity::new(g, pins);
        if tile2 {
            p.device.knobs.parse(&format!("{rule}:row_tile=2")).unwrap();
        }
        p
    };
    let cases: &[(&[u32], &[u32])] = &[
        (&[0; 8], &[0, 1, 2, 3, 4, 5, 6, 7]),
        (&[0, 1, 0, 1], &[1, 1, 2, 2]),
        (&[2, 0, 1, 0], &[0, 4, 0, 4]),
        (&[0, 1, 2, 3], &[0, 1, 1, 0]),
    ];
    let mut p = make(pins.clone(), false);
    for &(sl, ps) in cases {
        let ins = id(&mut p, sl.to_vec(), ps.to_vec());
        let sz = [(DimName::Seqs, 4), (DimName::Rows, sl.len() as u64)];
        assert!(p.step(&sz, &ins, &[rule]) < tol);
    }
    // NaN in slot 3 stays there until position 0.
    let mut p = make(pins.clone(), false);
    for (bad, sl, ps) in [
        (true, [3, 0, 3, 0], [0, 0, 1, 1]),
        (false, [0, 3, 0, 3], [2, 0, 3, 1]),
    ] {
        let mut ins = id(&mut p, sl.to_vec(), ps.to_vec());
        if bad {
            let mut x = ins[0].floats().unwrap().to_vec();
            let row = x.len() / 4;
            x[..row].fill(f32::NAN);
            ins[0] = Tensor::f32(ins[0].shape.clone(), x);
        }
        let sz = [(DimName::Seqs, 4), (DimName::Rows, 4)];
        assert!(p.step(&sz, &ins, &[rule]) < tol);
    }
    if !peek {
        return;
    }
    let mut pt = make(pins, true);
    for &(sl, ps) in &[cases[0], cases[2]] {
        let ins = id(&mut pt, sl.to_vec(), ps.to_vec());
        let sz = [(DimName::Seqs, 4), (DimName::Rows, sl.len() as u64)];
        assert!(pt.step(&sz, &ins, &[rule]) < tol);
    }
    type PeekCase = (bool, [&'static [u32]; 4], &'static [bool]);
    let peek_cases: &[PeekCase] = &[
        (
            false,
            [&[0; 4], &[0, 1, 2, 3], &[0], &[3]],
            &[true, false, true, false],
        ),
        (
            true,
            [&[0; 4], &[0, 1, 2, 3], &[0], &[3]],
            &[false, true, true, false],
        ),
        (
            true,
            [&[0, 1, 0, 1], &[0, 0, 1, 1], &[0, 1], &[2, 1]],
            &[true, true, true, false],
        ),
    ];
    for &(tile2, [sl, ps, nsl, nps], mask) in peek_cases {
        let mut pk = make(Pins::default(), tile2);
        let i4 = id(&mut pk, sl.to_vec(), ps.to_vec());
        let i1 = id(&mut pk, nsl.to_vec(), nps.to_vec());
        let s0 = [(DimName::Seqs, 4), (DimName::Rows, sl.len() as u64)];
        let s1 = [(DimName::Seqs, 4), (DimName::Rows, nsl.len() as u64)];
        assert!(pk.peek_commit([&s0, &s1], [&i4, &i1], port, mask, rule) < 1e-4);
    }
}

fn rms_error(got: &[Vec<u8>], plan: &Plan, want: &[Tensor]) -> f64 {
    let mut most = 0.0f64;
    for ((bytes, out), want) in got.iter().zip(&plan.outputs).zip(want) {
        let Ok(want) = want.floats() else {
            assert_eq!(bytes, want.bytes());
            continue;
        };
        let (mut error, mut signal) = (0.0f64, 0.0f64);
        for (g, w) in out.slot.form.unpack_all(bytes).iter().zip(want) {
            // A masked value is -inf in both.
            if w.is_nan() || (w.is_infinite() && g == w) {
                continue;
            }
            error += f64::from(g - w).powi(2);
            signal += f64::from(*w).powi(2);
        }
        assert!(
            error.is_finite() && signal > 0.0,
            "the output is not usable"
        );
        most = most.max((error / signal).sqrt());
    }
    most
}

/// Each step of `g` must have an NPU rule.
pub fn assert_covered(g: &Graph, sizes: &[(DimName, u64)]) {
    let dev = device(Pins::all(BF16_FORM).activations(BF16_FORM));
    for step in lower(g, 0, sizes, &dev).unwrap().steps {
        if step.kernel.crosses() || step.launches().is_empty() {
            continue;
        }
        assert!(
            step.rule.starts_with("ax8860_") || step.rule.starts_with("npu_"),
            "{}",
            step.rule
        );
        match step.kernel.source() {
            Source::Fixed { text, .. } => {
                assert!(
                    !text[Backend::Ax8860].is_empty(),
                    "empty text: {}",
                    step.rule
                );
            }
            Source::Made(body) => {
                panic!(
                    "unexpected generated kernel {} for {}",
                    body.entry, step.rule
                );
            }
        }
    }
}

/// Pins for bf16 weights and bf16 rows between steps.
pub fn bf16_pins() -> Pins {
    let bf16 = tessera_lower::form::named("bf16").unwrap();
    Pins {
        activations: bf16,
        ..Pins::all(bf16)
    }
}
