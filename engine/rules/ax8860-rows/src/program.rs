//! Elementwise stages as steps of the row kernel.

use tessera_graph::Act;
use tessera_lower::kernels::MapStage;

/// The register codes of `rows.axk`.
const REGISTERS: usize = 12;
const NARROW: usize = 12;
pub const SUM: usize = 13;
pub const OUT: usize = 14;
const CONSTANT: usize = 16;
/// The norm uses the constants after these.
const CONSTANTS: usize = 14;
const WORDS: usize = 12;
const STEPS_PER_WORD: usize = 2;
const STEP_BITS: usize = 24;

const LOG2_E: f32 = std::f32::consts::LOG2_E;

/// The operation codes of `rows.axk`.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Op {
    Mul,
    Add,
    MulAdd,
    Min,
    Max,
    MulMin,
    Div,
    Reciprocal,
    Sqrt,
    Exp2,
    Silu,
}

/// Unary stages fused onto one secondary input.
pub struct Branch {
    pub stages: Vec<MapStage>,
    pub narrow: bool,
    pub needs_widen: bool,
}

/// An operation, its target, and its operands.
#[derive(Clone, Copy, Debug)]
struct Step {
    op: Op,
    to: usize,
    args: [usize; 3],
}

/// Steps on registers. The first registers are the inputs.
#[derive(Clone, Debug)]
pub struct Program {
    steps: Vec<Step>,
    constants: Vec<u32>,
    inputs: usize,
    temps: usize,
    base_temp: usize,
    /// Step index where post-norm stages begin.
    post_start: Option<usize>,
    /// Register read by the norm when post-norm stages follow.
    summed: Option<usize>,
    /// The norm after the steps reads the exp2 table.
    exp2: bool,
    /// The register with the running value.
    pub value: usize,
}

impl Program {
    pub fn new(inputs: usize) -> Self {
        Self {
            steps: Vec::new(),
            constants: Vec::new(),
            inputs,
            temps: 1,
            base_temp: 0,
            post_start: None,
            summed: None,
            exp2: false,
            value: 0,
        }
    }

    /// Starts post-norm stages reading the norm result in temp 0.
    pub fn begin_post(&mut self) {
        self.summed = Some(self.value);
        self.post_start = Some(self.steps.len());
        self.value = self.inputs;
    }

    /// Register that the norm reads.
    pub fn summed(&self) -> usize {
        self.summed.unwrap_or(self.value)
    }

    /// Adds a temporary and the exp2 table.
    pub fn use_exp2(&mut self) {
        self.temp(1);
        self.exp2 = true;
    }

    /// Reserves temporary register 1 for a norm.
    pub fn reserve_temp(&mut self) {
        self.temp(1);
    }

    fn temp(&mut self, index: usize) -> usize {
        let slot = self.base_temp + index;
        self.temps = self.temps.max(slot + 1);
        self.inputs + slot
    }

    fn constant(&mut self, value: f32) -> usize {
        let bits = value.to_bits();
        let found = self.constants.iter().position(|&c| c == bits);
        let index = found.unwrap_or_else(|| {
            self.constants.push(bits);
            self.constants.len() - 1
        });
        CONSTANT + index
    }

    fn push<const N: usize>(&mut self, op: Op, to: usize, from: [usize; N]) {
        let mut args = [0; 3];
        args[..N].copy_from_slice(&from);
        self.steps.push(Step { op, to, args });
    }

    /// Writes the next running value.
    fn set<const N: usize>(&mut self, op: Op, from: [usize; N]) {
        let to = self.temp(0);
        self.push(op, to, from);
        self.value = to;
    }

    /// Adds `other`. A product before it becomes one step.
    fn add(&mut self, other: usize) {
        let floor = self.post_start.unwrap_or(0);
        if self.steps.len() > floor
            && let Some(last) = self.steps.last_mut()
            && last.op == Op::Mul
            && last.to == self.value
        {
            last.op = Op::MulAdd;
            last.args[2] = other;
            return;
        }
        self.set(Op::Add, [self.value, other]);
    }

    /// `to = 1 + exp(from * rate)`.
    fn one_plus_exp(&mut self, to: usize, from: usize, rate: f32) {
        let (rate, one) = (self.constant(rate * LOG2_E), self.constant(1.0));
        self.push(Op::Exp2, to, [from, rate]);
        self.push(Op::Add, to, [to, one]);
    }

    /// `v * (1 - erfc(v / sqrt(2)) / 2)`, with a polynomial for erfc.
    fn gelu(&mut self) {
        /// Half of the polynomial in `1 / (1 + 0.3275911 * z)`.
        const HALF_ERFC: [f32; 5] = [
            0.127_414_8,
            -0.142_248_37,
            0.710_706_9,
            -0.726_576,
            0.530_702_7,
        ];
        let v = self.value;
        let [low, t, tail, e] = [1, 2, 3, 4].map(|i| self.temp(i));
        let [minus, slope, one, zero, rate] =
            [-1.0, -0.231_641_9, 1.0, 0.0, -0.5 * LOG2_E].map(|k| self.constant(k));
        // `low` is -abs(v).
        self.push(Op::MulMin, low, [v, minus, v]);
        self.push(Op::MulAdd, t, [low, slope, one]);
        self.push(Op::Reciprocal, t, [t]);
        let [c1, c2, c3, c4, c5] = HALF_ERFC.map(|k| self.constant(k));
        self.push(Op::MulAdd, tail, [t, c5, c4]);
        for c in [c3, c2, c1] {
            self.push(Op::MulAdd, tail, [tail, t, c]);
        }
        self.push(Op::Mul, tail, [tail, t]);
        self.push(Op::Mul, e, [v, v]);
        self.push(Op::Exp2, e, [e, rate]);
        self.push(Op::Mul, tail, [tail, e]);
        self.push(Op::Max, e, [v, zero]);
        self.set(Op::MulAdd, [low, tail, e]);
    }

    fn act(&mut self, act: Act, is_narrow: bool) -> Option<()> {
        let v = self.value;
        match act {
            Act::Silu if is_narrow => {
                self.push(Op::Silu, NARROW, [v]);
                self.value = NARROW;
            }
            Act::Silu => {
                let t = self.temp(1);
                self.one_plus_exp(t, v, -1.0);
                self.set(Op::Div, [v, t]);
            }
            Act::Sigmoid => {
                let t = self.temp(1);
                self.one_plus_exp(t, v, -1.0);
                self.set(Op::Reciprocal, [t]);
            }
            Act::Relu => {
                let zero = self.constant(0.0);
                self.set(Op::Max, [v, zero]);
            }
            Act::Exp => {
                let rate = self.constant(LOG2_E);
                self.set(Op::Exp2, [v, rate]);
            }
            Act::Tanh => {
                // 1 - 2 / (1 + exp(2 * v))
                let t = self.temp(1);
                self.one_plus_exp(t, v, 2.0);
                self.push(Op::Reciprocal, t, [t]);
                let (minus, one) = (self.constant(-2.0), self.constant(1.0));
                self.set(Op::MulAdd, [t, minus, one]);
            }
            Act::Rsqrt => {
                self.set(Op::Sqrt, [v]);
                self.set(Op::Reciprocal, [self.value]);
            }
            Act::Gelu => self.gelu(),
            Act::GeluTanh => {
                // v * sigmoid(2 * sqrt(2 / pi) * (v + 0.044715 * v^3))
                let t = self.temp(1);
                let (cube, one) = (self.constant(0.044_715), self.constant(1.0));
                self.push(Op::Mul, t, [v, v]);
                self.push(Op::MulAdd, t, [t, cube, one]);
                self.push(Op::Mul, t, [t, v]);
                self.one_plus_exp(t, t, -1.595_769_2);
                self.set(Op::Div, [v, t]);
            }
            Act::Softplus => {
                // max(v, 0) + ln1p(exp(-|v|)) via rational log approximation.
                let [low, u, z, poly] = [1, 2, 3, 4].map(|i| self.temp(i));
                let [minus, rate, zero] = [-1.0, LOG2_E, 0.0].map(|k| self.constant(k));
                let [c1, c3, c5, c7, c9] =
                    [2.0, 2.0 / 3.0, 2.0 / 5.0, 2.0 / 7.0, 2.0 / 9.0].map(|k| self.constant(k));
                self.push(Op::MulMin, low, [v, minus, v]);
                self.push(Op::Exp2, u, [low, rate]);
                self.push(Op::Add, poly, [u, c1]);
                self.push(Op::Div, z, [u, poly]);
                self.push(Op::Mul, u, [z, z]);
                self.push(Op::MulAdd, poly, [u, c9, c7]);
                for c in [c5, c3, c1] {
                    self.push(Op::MulAdd, poly, [poly, u, c]);
                }
                self.push(Op::Max, low, [v, zero]);
                self.set(Op::MulAdd, [z, poly, low]);
            }
            Act::SignedSqrt => {
                // sign(v) * sqrt(max(|v|, 1e-6)), exact 0 -> 0.
                let [ax, d, sgn] = [1, 2, 3].map(|i| self.temp(i));
                let [minus, tiny, floor] =
                    [-1.0, f32::MIN_POSITIVE, 1e-6].map(|k| self.constant(k));
                self.push(Op::MulMin, ax, [v, minus, v]);
                self.push(Op::Mul, ax, [ax, minus]);
                self.push(Op::Max, d, [ax, tiny]);
                self.push(Op::Div, sgn, [v, d]);
                self.push(Op::Max, d, [ax, floor]);
                self.push(Op::Sqrt, d, [d]);
                self.set(Op::Mul, [sgn, d]);
            }
        }
        Some(())
    }

    /// Adds `stages`, pulling binary operands from `first_operand`.
    pub fn stages_from(
        &mut self,
        stages: &[MapStage],
        is_narrow: bool,
        first_operand: usize,
    ) -> Option<()> {
        self.stages_with(stages, is_narrow, first_operand, &[])
    }

    /// Evaluates an optional unary branch on `operand`, returning its register.
    fn eval_branch(&mut self, operand: usize, branch: Option<&Branch>) -> Option<usize> {
        let Some(b) = branch else {
            return Some(operand);
        };
        let saved = self.value;
        let saved_base = self.base_temp;
        let main_narrow = self.is_narrow();
        self.base_temp = saved_base + 1;
        self.value = operand;
        let narrow = if b.needs_widen {
            self.widen();
            false
        } else {
            b.narrow && !main_narrow
        };
        self.stages_from(&b.stages, narrow, self.inputs)?;
        let out = self.value;
        self.base_temp = saved_base;
        self.value = saved;
        Some(out)
    }

    /// Adds `stages`, applying optional unary `branches` to secondary operands.
    pub fn stages_with(
        &mut self,
        stages: &[MapStage],
        is_narrow: bool,
        first_operand: usize,
        branches: &[Option<Branch>],
    ) -> Option<()> {
        let mut operands = first_operand..self.inputs;
        for (i, stage) in stages.iter().enumerate() {
            let v = self.value;
            match *stage {
                MapStage::Add => {
                    let op = operands.next()?;
                    let b = branches.get(op - first_operand).and_then(Option::as_ref);
                    let rhs = self.eval_branch(op, b)?;
                    self.add(rhs);
                }
                MapStage::Shift(by) => {
                    let by = self.constant(by);
                    self.add(by);
                }
                MapStage::Mul => {
                    let op = operands.next()?;
                    let b = branches.get(op - first_operand).and_then(Option::as_ref);
                    let rhs = self.eval_branch(op, b)?;
                    self.set(Op::Mul, [v, rhs]);
                }
                MapStage::Scale(by) => {
                    let by = self.constant(by);
                    self.set(Op::Mul, [v, by]);
                }
                MapStage::Square => self.set(Op::Mul, [v, v]),
                MapStage::Min(high) => {
                    let high = self.constant(high);
                    self.set(Op::Min, [v, high]);
                }
                MapStage::Max(low) => {
                    let low = self.constant(low);
                    self.set(Op::Max, [v, low]);
                }
                MapStage::MulClamp(most) => {
                    let op = operands.next()?;
                    let b = branches.get(op - first_operand).and_then(Option::as_ref);
                    let rhs = self.eval_branch(op, b)?;
                    let t = self.temp(1);
                    let (high, low) = (self.constant(most), self.constant(-most));
                    self.push(Op::Min, t, [rhs, high]);
                    self.push(Op::Max, t, [t, low]);
                    self.set(Op::Mul, [v, t]);
                }
                MapStage::Act(act) => self.act(act, i == 0 && is_narrow)?,
                MapStage::Sin | MapStage::Cos => return None,
            }
        }
        Some(())
    }

    /// Writes `value * gain + value` to the output.
    pub fn plus_one(&mut self, gain: usize) {
        let v = self.value;
        self.push(Op::MulAdd, OUT, [v, gain, v]);
        self.value = OUT;
    }

    /// Runs unary `stages` on `gate` and multiplies into `value`.
    pub fn mul_gate(&mut self, gate: usize, stages: &[MapStage], is_narrow: bool) -> Option<()> {
        let norm = self.value;
        self.base_temp = 1;
        self.value = gate;
        self.stages_from(stages, is_narrow, self.inputs)?;
        let gated = self.value;
        self.base_temp = 0;
        self.push(Op::Mul, OUT, [norm, gated]);
        self.value = OUT;
        Some(())
    }

    /// Copies the running value to `to`.
    pub fn copy(&mut self, to: usize) {
        let one = self.constant(1.0);
        self.push(Op::Mul, to, [self.value, one]);
    }

    /// Puts the running value in an FP32 register.
    pub fn widen(&mut self) {
        let one = self.constant(1.0);
        self.set(Op::Mul, [self.value, one]);
    }

    /// Writes the last value to the output.
    pub fn finish(&mut self, is_narrow: bool) {
        let floor = self.post_start.unwrap_or(0);
        if self.steps.len() > floor
            && let Some(last) = self.steps.last_mut()
            && (last.op != Op::Silu || is_narrow)
        {
            last.to = OUT;
            return;
        }
        self.copy(OUT);
    }

    /// Whether the running value is bf16 from the table.
    pub fn is_narrow(&self) -> bool {
        self.value == NARROW
    }

    pub fn has_constants(&self) -> bool {
        !self.constants.is_empty()
    }

    pub fn len(&self) -> usize {
        self.steps.len()
    }

    /// The kernel parameters, if the kernel can hold the steps.
    pub fn params(&self) -> Option<Vec<(&'static str, usize)>> {
        const WORD_NAMES: [&str; WORDS] = [
            "p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7", "p8", "p9", "p10", "p11",
        ];
        const CONSTANT_NAMES: [&str; CONSTANTS] = [
            "k0", "k1", "k2", "k3", "k4", "k5", "k6", "k7", "k8", "k9", "k10", "k11", "k12", "k13",
        ];
        let fits = self.steps.len() <= WORDS * STEPS_PER_WORD
            && self.constants.len() <= CONSTANTS
            && self.inputs + self.temps <= REGISTERS;
        if !fits {
            return None;
        }
        let pre = self.post_start.unwrap_or(self.steps.len());
        let post = self.steps.len() - pre;
        let has = |op| usize::from(self.steps.iter().any(|s| s.op == op));
        let mut params = vec![
            ("inputs", self.inputs),
            ("temps", self.temps),
            ("steps", pre),
            ("post_steps", post),
            (
                "tables",
                usize::from(self.exp2).max(has(Op::Exp2)) + 2 * has(Op::Silu),
            ),
        ];
        for (pair, name) in self.steps.chunks(STEPS_PER_WORD).zip(WORD_NAMES) {
            let mut word = 0;
            for step in pair.iter().rev() {
                let [a, b, c] = step.args;
                let code = step.op as usize | step.to << 4 | a << 9 | b << 14 | c << 19;
                word = word << STEP_BITS | code;
            }
            params.push((name, word));
        }
        for (&bits, name) in self.constants.iter().zip(CONSTANT_NAMES) {
            params.push((name, bits as usize));
        }
        Some(params)
    }
}
