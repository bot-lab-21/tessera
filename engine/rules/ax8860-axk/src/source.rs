//! Kernel files, compiled once for each set of parameters.

use crate::kernel::LANES;
use ax_tinyc::{asm::print, compile::Source};
use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};
use tessera_lower::Tree;

type Params = Vec<(&'static str, usize)>;

/// One `.axk` file and the kernels built from it.
pub struct Axk {
    text: &'static str,
    source: OnceLock<Source>,
    built: Mutex<BTreeMap<Params, Option<&'static str>>>,
}

impl Axk {
    pub const fn new(text: &'static str) -> Self {
        Self {
            text,
            source: OnceLock::new(),
            built: Mutex::new(BTreeMap::new()),
        }
    }

    /// The assembly for `params`, if it can compile.
    pub fn build(&self, params: &[(&'static str, usize)]) -> Option<&'static str> {
        let mut built = self.built.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(text) = built.get(params) {
            return *text;
        }
        let source = self
            .source
            .get_or_init(|| Source::parse(self.text).expect("the kernel file parses"));
        let mut defines = Vec::with_capacity(params.len());
        for (name, value) in params {
            defines.push(format!("{name}={value}"));
        }
        let defines: Vec<&str> = defines.iter().map(String::as_str).collect();
        // Too large for OCM is an error here.
        let text = source.module(&defines).ok().map(|module| {
            let asm = print(&module).expect("a compiled module prints");
            &*Box::leak(asm.into_boxed_str())
        });
        built.insert(params.to_vec(), text);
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
        if tree.lanes != LANES {
            return None;
        }
        let mut params = params.to_vec();
        params.push((knob, most));
        let mut value = most;
        while value > 0 {
            params.last_mut()?.1 = value;
            if let Some(text) = self.build(&params) {
                return Some((text, value));
            }
            value /= 2;
        }
        None
    }
}
