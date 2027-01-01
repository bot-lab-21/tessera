//! Picked experts, their inputs and their exact reference.

pub mod card;
pub mod host;

use std::thread;

use tessera_graph::DimName::{Experts as Sets, Ffn, Hidden, Rows, TopK};
use tessera_graph::{Act, Bf16, DType, Dim, EntryKind, Graph, Op, PathSeg, Port, Role, TensorType};
use tessera_lower::form::{BF16_FORM, F32_FORM, named};
use tessera_lower::{Backend, Compute, Device, Pins, Plan, Platform, Source, Step, lower};
use tessera_testkit::Noise;
use tessera_trace::{Linears, Model, Weights};

use crate::lanes::{MIX, UP};
use crate::site::{Experts, Forms};

/// Picks of one token row.
pub const TOP: usize = 10;
/// Launch sizes that must agree row by row.
pub const LAUNCHES: [usize; 6] = [1, 2, 3, 4, 8, 16];
/// Keeps the generic kernel.
pub const OFF: &str = "intel_picked_mxfp4:on=0";
/// The bound the clamped epilogue is tested at.
const CAP: f32 = 16.0;

/// One side of the picked experts at one width.
#[derive(Clone, Copy, Debug)]
pub struct Product {
    pub mix: bool,
    pub n: usize,
    pub k: usize,
    pub count: usize,
    pub first: usize,
    /// Rows of every expert before those read.
    pub skip: usize,
    pub bf16: bool,
    pub clamp: bool,
}

/// Inputs of a launch.
#[derive(Clone)]
pub struct Data {
    pub x: Vec<f32>,
    pub w: Vec<u8>,
    pub ids: Vec<u32>,
    pub gates: Vec<f32>,
}

/// Up and down experts as one of four cards has.
pub fn four_cards(count: usize, bf16: bool) -> [Product; 2] {
    let up = Product {
        mix: false,
        n: 1024,
        k: 768,
        count,
        first: 0,
        skip: 0,
        bf16,
        clamp: false,
    };
    let down = Product {
        mix: true,
        n: 768,
        k: 1024,
        ..up
    };
    [up, down]
}

impl Product {
    pub(crate) fn experts(&self) -> Experts {
        Experts {
            n: self.n,
            k: self.k,
            count: self.count,
            stride: self.stride(),
            offset: self.skip,
            repeat: TOP / self.x_rows(),
            first: self.first,
            top: self.mix.then_some(TOP),
        }
    }

    pub(crate) fn forms(&self) -> Forms {
        Forms {
            x_bf16: self.bf16,
            y_bf16: self.bf16,
            gate_bf16: self.bf16 && self.mix,
            mid_bf16: self.bf16,
            relu_bf16: self.bf16 && !self.mix,
            relu2: !self.mix,
            clamp: self.clamp.then_some(CAP.to_bits()),
        }
    }

    /// Input rows of one token row.
    pub fn x_rows(&self) -> usize {
        if self.mix { TOP } else { 1 }
    }

    /// Output values of one token row.
    pub fn outs(&self) -> usize {
        self.n * TOP / self.x_rows()
    }

    /// Stored rows of one expert.
    pub(crate) fn stride(&self) -> usize {
        self.skip + self.n
    }

    /// Weight bytes of one output row.
    fn row_bytes(&self) -> usize {
        self.k / 32 * 17
    }

    /// Random inputs. `holes` adds infinite gates of absent experts.
    pub fn data(&self, rows: usize, seed: u64, holes: bool) -> Data {
        let mut noise = Noise(seed);
        let round = |v: f32| if self.bf16 { bf16(v) } else { v };
        let mut floats = |len: usize, scale: f32| -> Vec<f32> {
            (0..len).map(|_| round(noise.draw() * scale)).collect()
        };
        let x = floats(rows * self.x_rows() * self.k, 2.5);
        let mut gates = floats(rows * TOP, 0.3);
        let words = (self.count * self.stride() * self.row_bytes()).div_ceil(4);
        let mut w: Vec<u8> = (0..words)
            .flat_map(|_| noise.word().to_le_bytes())
            .collect();
        for (b, block) in w.as_chunks_mut::<17>().0.iter_mut().enumerate() {
            block[0] = if b % 97 == 0 { 0 } else { 119 + block[0] % 10 };
        }
        let ids = (0..rows * TOP).map(|at| {
            let gone = holes && at % 7 == 3;
            let id = if gone {
                gates[at] = f32::INFINITY;
                self.count
            } else {
                noise.word() as usize % self.count
            };
            (self.first + id) as u32
        });
        let ids = ids.collect();
        Data { x, w, ids, gates }
    }

    /// Every output from sums of one kind, rows in parallel.
    fn outputs<S>(
        &self,
        d: &Data,
        sum: impl Fn(&[f32], &[u8]) -> S + Sync,
        finish: impl Fn(&[Option<S>], &[f32]) -> f64 + Sync,
    ) -> Vec<f64> {
        let picks = self.x_rows();
        let cell = |pick: usize, col: usize| {
            let expert = (d.ids[pick] as usize).checked_sub(self.first)?;
            let row = self.row_bytes();
            let from = (expert * self.stride() + self.skip + col) * row;
            let x = pick * picks / TOP * self.k;
            (expert < self.count).then(|| sum(&d.x[x..x + self.k], &d.w[from..from + row]))
        };
        let rows = d.ids.len() / picks;
        let mut out = vec![0.0; rows * self.n];
        let share = rows.div_ceil(16);
        thread::scope(|s| {
            for (part, out) in out.chunks_mut(share * self.n).enumerate() {
                let (cell, finish) = (&cell, &finish);
                s.spawn(move || {
                    for (i, out) in out.iter_mut().enumerate() {
                        let from = (part * share + i / self.n) * picks;
                        let cells: Vec<_> =
                            (from..from + picks).map(|p| cell(p, i % self.n)).collect();
                        *out = finish(&cells, &d.gates[from..from + picks]);
                    }
                });
            }
        });
        out
    }

    /// The outputs the kernels must match bit for bit.
    pub fn expected(&self, d: &Data) -> Vec<f32> {
        let round = |v: f32| if self.bf16 { bf16(v) } else { v };
        let finish = |cells: &[Option<f32>], gates: &[f32]| {
            let picks = cells.iter().zip(gates);
            let done = match self.mix {
                true => picks.fold(0.0, |acc, (c, g)| {
                    c.map_or(acc, |v| g.mul_add(round(v), acc))
                }),
                false => cells[0].map_or(0.0, |v| {
                    let v = match self.clamp {
                        true => CAP * (round(v) * (1.0 / CAP)).clamp(-8.0, 8.0).tanh(),
                        false => round(v),
                    };
                    let v = round(v.max(0.0));
                    v * v
                }),
            };
            f64::from(round(done))
        };
        let out = self.outputs(d, ordered_sum, finish);
        out.into_iter().map(|v| v as f32).collect()
    }

    /// Exact mixes in f64, for the distance of f32 kernels.
    pub fn exact(&self, d: &Data) -> Vec<f64> {
        assert!(self.mix && !self.bf16, "{self:?}");
        self.outputs(d, exact_sum, |cells, gates| {
            let picks = cells.iter().zip(gates);
            picks.map(|(c, g)| f64::from(*g) * c.unwrap_or(0.0)).sum()
        })
    }

    /// A graph of `sheets` products of the same rows.
    fn graph(&self, sheets: usize) -> Graph {
        let sizes = [
            (Sets, self.count),
            (TopK, TOP),
            (Hidden, self.k),
            (Ffn, self.stride()),
        ];
        let mut dims = vec![Dim::bounded(Rows, 4096)];
        dims.extend(sizes.map(|(name, size)| Dim::fixed(name, size as u64)));
        let m = Model::new(dims);
        let shape = [Sets.into(), Hidden.into(), Ffn.into()];
        let w = Linears::declare(&m, &mut vec![PathSeg::Field("w".into())], &shape);
        let port = |role, ty| Port { role, ty };
        let x = match self.mix {
            true => TensorType::new([Rows, TopK, Hidden], DType::F32),
            false => TensorType::new([Rows, Hidden], DType::F32),
        };
        let gates = TensorType::new([Rows, TopK], DType::F32);
        let mut ports = vec![port(Role::Tokens, x)];
        if self.mix {
            ports.push(port(Role::Tokens, gates));
        }
        let ids = TensorType::new([Rows, TopK], DType::U32);
        ports.extend(vec![port(Role::Picks, ids); sheets]);
        let ins = m.entry_many(EntryKind::Forward, &ports);
        let (fed, picks) = ins.split_at(ins.len() - sheets);
        let w = match self.skip as u64 {
            0 => w,
            skip => w.rows(skip, self.n as u64),
        };
        let outs = picks.iter().map(|ids| {
            let product = fed[0].matmul_rows(&m.pick(&w, ids));
            let v = match (self.mix, self.clamp) {
                (true, _) => return product.mix(1, &fed[1]),
                (false, true) => product.scale(1.0 / CAP).act(Act::Tanh).scale(CAP),
                (false, false) => product,
            };
            let v = v.act(Act::Relu);
            v.mul(&v)
        });
        let outs: Vec<_> = outs.collect();
        let outs: Vec<_> = outs.iter().map(|out| (Role::Logits, out)).collect();
        let mut g = m.finish_many(&outs);
        if self.bf16 {
            let ports = g.entries[0].inputs.iter_mut().map(|p| &mut p.ty);
            let nodes = g.nodes.iter_mut();
            let nodes = nodes.filter(|n| matches!(n.op, Op::Input { .. }));
            for ty in ports.chain(nodes.map(|n| &mut n.ty)) {
                if ty.dtype == DType::F32 {
                    ty.dtype = DType::Bf16;
                }
            }
        }
        g
    }

    /// The plan of `rows` token rows on the chip.
    pub fn plan(&self, rows: usize, knob: Option<&str>) -> Plan {
        self.sheets(1, rows, knob)
    }

    /// The same with `sheets` launches.
    pub fn sheets(&self, sheets: usize, rows: usize, knob: Option<&str>) -> Plan {
        let chip = Platform::preset("intel", "0xe223").expect("a preset");
        self.plan_on(chip, [sheets, rows], knob)
    }

    /// The same on another platform.
    pub fn plan_on(&self, chip: Platform, sizes: [usize; 2], knob: Option<&str>) -> Plan {
        let [sheets, rows] = sizes;
        let form = if self.bf16 { BF16_FORM } else { F32_FORM };
        let pins = Pins::all(named("mxfp4").expect("a form"));
        let compute = if self.bf16 {
            Compute::Bf16
        } else {
            Compute::Exact
        };
        let mut dev = Device::default()
            .on(chip)
            .pinned(pins.activations(form).outputs(form))
            .with_compute(compute);
        if let Some(knob) = knob {
            dev.knobs.parse(knob).expect("a knob");
        }
        lower(&self.graph(sheets), 0, &[(Rows, rows as u64)], &dev).expect("a plan")
    }

    /// The step of `plan` that runs this product's kernel.
    pub fn step<'p>(&self, plan: &'p Plan) -> Option<&'p Step> {
        let entry = if self.mix { MIX } else { UP };
        plan.steps.iter().find(|s| *s.kernel.entry() == *entry)
    }

    /// The text of this product's kernel in `plan`.
    pub fn text_in(&self, plan: &Plan) -> Option<&'static str> {
        match self.step(plan)?.kernel.source() {
            Source::Fixed { text, .. } => Some(text[Backend::Intel]),
            Source::Made(_) => None,
        }
    }
}

/// One picked expert row with `repeat` inputs.
pub(crate) fn repeat_graph(repeat: u64) -> Graph {
    let dims = vec![
        Dim::bounded(Rows, 4096),
        Dim::fixed(Sets, 4),
        Dim::fixed(TopK, 1),
        Dim::fixed(Hidden, 256),
        Dim::fixed(Ffn, 32),
    ];
    let m = Model::new(dims);
    let w = Linears::declare(
        &m,
        &mut vec![PathSeg::Field("w".into())],
        &[Sets.into(), Hidden.into(), Ffn.into()],
    );
    let ports = [
        Port {
            role: Role::Tokens,
            ty: TensorType::new([Rows, TopK, Hidden], DType::F32),
        },
        Port {
            role: Role::Picks,
            ty: TensorType::new([Rows, TopK], DType::U32),
        },
    ];
    let ins = m.entry_many(EntryKind::Forward, &ports);
    let out = ins[0].matmul_rows(&m.pick(&w, &ins[1]));
    let mut g = m.finish_many(&[(Role::Logits, &out)]);
    let x = g
        .nodes
        .iter()
        .position(|n| matches!(n.op, Op::Input { entry: 0, port: 0 }))
        .expect("x input");
    g.nodes[x].ty.shape.0[1] = tessera_graph::DimExpr::Const(repeat);
    g.entries[0].inputs[0].ty.shape.0[1] = tessera_graph::DimExpr::Const(repeat);
    let mat = g
        .nodes
        .iter_mut()
        .find(|n| matches!(n.op, Op::Matmul))
        .expect("matmul");
    mat.ty.shape.0[1] = tessera_graph::DimExpr::Const(repeat);
    g
}

/// One output row's sum, added as the kernels add.
fn ordered_sum(x: &[f32], w: &[u8]) -> f32 {
    let parts = x.chunks(256).zip(w.chunks(136)).map(|(x, w)| {
        let blocks = x.chunks(32).zip(w.chunks(17));
        blocks.fold(0.0, |acc, (x, w)| {
            let mut s = [0.0f32; 4];
            for (i, &xi) in x.iter().enumerate() {
                s[i % 4] = code(w, i).mul_add(xi, s[i % 4]);
            }
            scale(w).mul_add((s[0] + s[1]) + (s[2] + s[3]), acc)
        })
    });
    parts.reduce(|a, b| a + b).expect("a sum")
}

/// The same sum in f64.
fn exact_sum(x: &[f32], w: &[u8]) -> f64 {
    let blocks = x.chunks(32).zip(w.chunks(17));
    let sum = |(x, w): (&[f32], &[u8])| {
        let each = x.iter().enumerate();
        let each = each.map(|(i, &xi)| f64::from(code(w, i)) * f64::from(xi));
        f64::from(scale(w)) * each.sum::<f64>()
    };
    blocks.map(sum).sum()
}

/// Value `i` of a block before its scale.
fn code(block: &[u8], i: usize) -> f32 {
    const VALUES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let nibble = block[1 + i / 2] >> (i % 2 * 4);
    let v = VALUES[usize::from(nibble & 7)];
    if nibble & 8 == 0 { v } else { -v }
}

/// The scale of a block.
fn scale(block: &[u8]) -> f32 {
    f32::from_bits(u32::from(block[0]) << 23)
}

/// The nearest bf16 value.
fn bf16(v: f32) -> f32 {
    f32::from(Bf16::from(v))
}

/// Fails at the first value whose bits differ.
pub fn same_bits(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let mut pairs = got.iter().zip(want);
    if let Some(i) = pairs.position(|(a, b)| a.to_bits() != b.to_bits()) {
        panic!("{what}: value {i} is {}, not {}", got[i], want[i]);
    }
}

/// Root mean square distance to the exact sums.
pub fn spread(got: &[f32], exact: &[f64]) -> f64 {
    let each = got.iter().zip(exact);
    let sum: f64 = each.map(|(g, e)| (f64::from(*g) - e).powi(2)).sum();
    (sum / got.len() as f64).sqrt()
}
