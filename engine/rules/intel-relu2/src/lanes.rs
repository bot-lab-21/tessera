//! Picked MXFP4 kernels with one lane per output row.

//! A row's bits never depend on the launch size.

use tessera_device::io::x_accepts;
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Backend, Draft, Kernel, Lanes, Launch, Load, Needs, Ops, Read, Shape, Source, Step, T, Tree,
    define_prefix, load_key, prefixed,
};

use crate::site::{Experts, Forms, Site};
use crate::{Leaked, leak_cached};

const TEXT: &str = include_str!("lanes.kernel");

fn bf16_text(relu_bf16: bool) -> &'static str {
    static CACHE: Leaked<bool, str> = Leaked::new();
    leak_cached(&CACHE, relu_bf16, || {
        let old = concat!(
            "    uint b = as_uint(v);\n",
            "    return (ushort)((b + 0x7fffu + ((b >> 16u) & 1u)) >> 16u);"
        );
        let new = concat!(
            "    uint b = as_uint(v);\n",
            "    if ((b & 0x7fffffffu) > 0x7f800000u) {\n",
            "        return (ushort)((b >> 16u) | 0x0040u);\n",
            "    }\n",
            "    return (ushort)((b + 0x7fffu + ((b >> 16u) & 1u)) >> 16u);"
        );
        let text = TEXT.replacen(old, new, 1);
        assert_ne!(text, TEXT, "missing BF16 converter");
        if !relu_bf16 {
            return text;
        }
        let old = concat!("    v = fmax(v, 0.0f);\n", "    v *= v;");
        let new = concat!(
            "    v = fmax(v, 0.0f);\n",
            "#ifdef RELU_BF16\n",
            "    v = from_bf16(to_bf16(v));\n",
            "#endif\n",
            "    v *= v;"
        );
        let rounded = text.replacen(old, new, 1);
        assert_ne!(rounded, text, "missing relu2 epilogue");
        rounded
    })
}

const LACKS: &[Backend] = Backend::Intel.others();
/// Beats the generic kernels where the model ties.
const GUESS: f64 = 1.0e-12;

/// Output rows of one thread.
const LANES: usize = 16;
/// Inputs one thread reads.
const PART: usize = 256;
/// Largest work-group of the chip.
const MAX_GROUP: usize = 1024;
/// Row limit of a surface for block reads.
const MAX_SURFACE: usize = 1 << 24;

/// Entry of products with their epilogue.
pub(crate) const UP: &str = "intel_mxfp4_up";
/// Entry of products with their mix.
pub(crate) const MIX: &str = "intel_mxfp4_mix";

impl Experts {
    fn parts(&self) -> usize {
        self.k / PART
    }

    fn picks(&self) -> usize {
        self.top.unwrap_or(1)
    }

    pub(crate) fn threads(&self) -> usize {
        LANES * self.parts() * self.picks()
    }

    /// Groups of a launch over `rows` output rows.
    pub(crate) fn grid(&self, rows: usize) -> (usize, usize) {
        (rows, self.n / LANES)
    }

    pub(crate) fn entry(&self) -> &'static str {
        if self.top.is_some() { MIX } else { UP }
    }

    /// Whether block reads and one group take an expert.
    pub(crate) fn fits(&self) -> bool {
        // Slots start at 256 bytes, eight weight rows at 64.
        let starts = self.stride.is_multiple_of(8) && self.offset.is_multiple_of(8);
        starts
            && self.repeat != 0
            && self.k.is_multiple_of(PART)
            && self.n.is_multiple_of(2 * LANES)
            && self.n <= MAX_SURFACE
            && self.picks() <= LANES
            && self.threads() <= MAX_GROUP
    }

    /// The text of one shape, launch numbers included.
    pub(crate) fn text(&self, forms: &Forms) -> &'static str {
        let clamp = forms.clamp.map(|bits| bits as usize);
        let on = |set: bool| set.then_some(1);
        let defs = [
            ("N", Some(self.n)),
            ("PARTS", Some(self.parts())),
            ("COUNT", Some(self.count)),
            ("STRIDE", Some(self.stride)),
            ("OFFSET", Some(self.offset)),
            ("REPEAT", Some(self.repeat)),
            ("FIRST", Some(self.first)),
            ("TOP", self.top),
            ("X_BF16", on(forms.x_bf16)),
            ("Y_BF16", on(forms.y_bf16)),
            ("GATE_BF16", on(forms.gate_bf16)),
            ("MID_BF16", on(forms.mid_bf16)),
            ("RELU_BF16", on(forms.relu_bf16)),
            ("RELU2", on(forms.relu2)),
            ("CLAMP_BITS", clamp),
        ];
        let set = defs.map(|(name, value)| value.map(|v| (name, format!("{v}u"))));
        let set = set.iter().flatten().map(|(name, v)| (*name, v.as_str()));
        let base = if forms.y_bf16 || forms.mid_bf16 || forms.relu_bf16 {
            bf16_text(forms.relu_bf16)
        } else {
            TEXT
        };
        prefixed(&define_prefix(set).expect("valid defines"), base)
    }
}

/// Picked MXFP4 products, one output row a lane.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.experts.entry(),
    sizes = [self.rows, self.experts.picks(), self.experts.n, self.experts.k],
    work = self.rows * self.experts.picks() * self.experts.n * self.experts.k,
    guess = GUESS,
    accepts = accepts,
    emits = x_accepts(self.forms.y_bf16, form),
    needs = needs(self),
    order = Order::PerConfig,
    source = Source::only(Backend::Intel, self.experts.text(&self.forms), self.experts.entry()),
    launches = launches,
    shape = Shape::grid(self.experts.grid(self.rows), self.experts.threads()),
    load = load,
    load_key = load_key((self.rows, self.experts, self.forms)),
)]
struct IntelPickedMxfp4 {
    rows: usize,
    experts: Experts,
    forms: Forms,
    form: &'static dyn Stored,
}

fn accepts(k: &IntelPickedMxfp4, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => x_accepts(k.forms.x_bf16, form),
        1 => form.name() == k.form.name(),
        2 => form.name() == "u32",
        3 => k.experts.top.is_some() && x_accepts(k.forms.gate_bf16, form),
        _ => false,
    }
}

fn needs(k: &IntelPickedMxfp4) -> Needs {
    let threads = k.experts.threads();
    Needs {
        lanes: Lanes::Any,
        group_bytes: 4 * threads,
        group_threads: threads,
        compiler: true,
        lacks: LACKS,
        ..Needs::default()
    }
}

fn launches(k: &IntelPickedMxfp4, step: &Step) -> Vec<Launch> {
    vec![Launch::plain(step, &[], k.shape().expect("a grid"))]
}

fn load(k: &IntelPickedMxfp4, _: usize) -> Option<Load> {
    let e = &k.experts;
    let picked = k.rows * e.picks();
    let bytes = |bf16: bool, len: usize| (if bf16 { 2 * len } else { 4 * len }) as f64;
    let mut reads = vec![
        bytes(k.forms.x_bf16, picked / e.repeat * e.k),
        k.form.bytes(picked * e.n * e.k) as f64,
        (4 * picked) as f64,
    ];
    if e.top.is_some() {
        reads.push(bytes(k.forms.gate_bf16, picked));
    }
    Some(Load {
        threads: picked * e.n * e.parts(),
        group: e.threads(),
        trips: 2.0,
        trip: Ops {
            float: 140.0,
            int: 390.0,
            loads: 3.0,
            width: 32.0,
            fresh: 1.0,
            ..Ops::default()
        },
        reads,
        written: bytes(k.forms.y_bf16, k.rows * e.n),
        flight: 136.0,
        group_bytes: (4 * e.threads()) as f64,
    })
}

fn draft(site: Site) -> Option<Vec<Draft>> {
    let Site {
        reads,
        rows,
        form,
        experts,
        forms,
    } = site;
    let kernel = IntelPickedMxfp4 {
        rows,
        experts,
        forms,
        form,
    };
    let reads: Vec<Read> = reads.into_iter().map(Read::Node).collect();
    let draft = || Draft::new(kernel, reads, rows * experts.n);
    experts.fits().then(|| vec![draft()])
}

fn propose_up(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    draft(Site::up(tree, at)?)
}

fn propose_mix(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    draft(Site::mix(tree, at)?)
}

tessera_device::device_rule!(LACKS, "intel_mxfp4_up", propose_up);
tessera_device::device_rule!(LACKS, "intel_mxfp4_mix", propose_mix);
