//! Kernel files, compiled once for each set of parameters.

use crate::{kernel::LANES, time};
use npu_tinyc::compile::{Source, flatten};
use std::collections::BTreeMap;
use std::sync::Mutex;
use tessera_lower::Tree;

type Params = Vec<(&'static str, usize)>;

/// A constant that Rust calculates for a kernel.
#[derive(Clone, Debug)]
pub enum Const {
    /// One fp32 element.
    Value(f32),
    /// Words that are exact in fp32.
    Words(Vec<i32>),
}

/// Constants. The file gets them with `include "constants"`.
type Consts = [(&'static str, Const)];

/// One `.axk` file and the kernels built from it.
pub struct Axk {
    text: &'static str,
    /// Names and text of the files that it includes.
    files: &'static [(&'static str, &'static str)],
    built: Mutex<BTreeMap<(Params, String), Option<&'static str>>>,
}

/// The declarations of `consts`.
fn declare(consts: &Consts) -> String {
    let mut text = String::new();
    for (name, value) in consts {
        let value = match value {
            Const::Value(value) => format!("teng.fp32({value})"),
            Const::Words(words) => {
                let words: Vec<String> = words.iter().map(i32::to_string).collect();
                format!("sdma.words({})", words.join(", "))
            }
        };
        text += &format!("const {name} = {value}\n");
    }
    text
}

impl Axk {
    pub const fn new(text: &'static str) -> Self {
        Self::including(text, &[])
    }

    /// A file that includes other `files`.
    pub const fn including(
        text: &'static str,
        files: &'static [(&'static str, &'static str)],
    ) -> Self {
        Self {
            text,
            files,
            built: Mutex::new(BTreeMap::new()),
        }
    }

    /// The kernel for `params` and `consts`, if it can compile.
    fn build_with(
        &self,
        params: &[(&'static str, usize)],
        consts: &Consts,
    ) -> Option<&'static str> {
        let consts = declare(consts);
        let key = (params.to_vec(), consts);
        let mut built = self.built.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(text) = built.get(&key) {
            return *text;
        }
        let read = |name: &str| {
            if name == "constants" {
                return Ok(key.1.clone());
            }
            let file = self.files.iter().find(|(file, _)| *file == name);
            file.map(|(_, text)| (*text).to_string())
                .ok_or_else(|| format!("{name} is not a file of the kernel"))
        };
        let mut defines = Vec::with_capacity(params.len());
        for (name, value) in params {
            defines.push(format!("{name}={value}"));
        }
        let defines: Vec<&str> = defines.iter().map(String::as_str).collect();
        let text = flatten(self.text, &read, &defines).expect("the kernel file parses");
        let source = Source::parse(&text).expect("the kernel file parses");
        // Too large for OCM is an error here.
        let text = source.module(&[]).ok().map(|module| {
            let text: &'static str = Box::leak(text.into_boxed_str());
            time::keep(text, module);
            text
        });
        built.insert(key, text);
        text
    }

    /// Halves `knob` until it fits. Other devices compile nothing.
    pub fn largest(
        &self,
        tree: &Tree,
        params: &[(&'static str, usize)],
        knob: &'static str,
        most: usize,
    ) -> Option<(&'static str, usize)> {
        self.largest_with(tree, params, &[], knob, most)
    }

    /// The kernel for exactly `params` and `consts`, if it fits.
    pub fn exact_with(
        &self,
        tree: &Tree,
        params: &[(&'static str, usize)],
        consts: &Consts,
    ) -> Option<&'static str> {
        let finite = |c: &Const| !matches!(c, Const::Value(v) if !v.is_finite());
        let can = tree.lanes == LANES && consts.iter().all(|(_, c)| finite(c));
        can.then(|| self.build_with(params, consts)).flatten()
    }

    /// As `largest`, with `consts`.
    pub fn largest_with(
        &self,
        tree: &Tree,
        params: &[(&'static str, usize)],
        consts: &Consts,
        knob: &'static str,
        most: usize,
    ) -> Option<(&'static str, usize)> {
        let mut params = params.to_vec();
        params.push((knob, most));
        let mut value = most;
        while value > 0 {
            params.last_mut()?.1 = value;
            if let Some(text) = self.exact_with(tree, &params, consts) {
                return Some((text, value));
            }
            value /= 2;
        }
        None
    }

    /// Doubles `knob` from `least` while below `params`.
    pub fn least_with(
        &self,
        tree: &Tree,
        params: &[(&'static str, usize)],
        consts: &Consts,
        (knob, least): (&'static str, usize),
    ) -> Option<&'static str> {
        let mut params = params.to_vec();
        let at = params.iter().position(|(name, _)| *name == knob)?;
        let (mut value, most) = (least, params[at].1);
        while value < most {
            params[at].1 = value;
            if let Some(text) = self.exact_with(tree, &params, consts) {
                return Some(text);
            }
            value *= 2;
        }
        None
    }
}
