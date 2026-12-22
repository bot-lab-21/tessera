//! A value with only run means and mix readers.

use crate::tree::{T, Term, Tree};
use tessera_graph::{Op, Stage, View};

impl<'a> Tree<'a> {
    /// The run means and mix as sole readers of `part`.
    pub fn mean_and_mix(&self, part: T) -> Option<(T, T)> {
        let &[a, b] = self.users(part) else {
            return None;
        };
        if self.output(part) || a == b {
            return None;
        }
        let found = |split: T, mul: T| Some((self.run_mean(split)?, self.lone_mix(part, mul)?));
        found(a, b).or_else(|| found(b, a))
    }

    /// The last-axis mean over unshared reshapes of a value.
    fn run_mean(&self, mut t: T) -> Option<T> {
        while matches!(self.node(t).term, Term::Op(Op::View(View::Reshape(_)))) {
            let &[next] = self.users(t) else {
                return None;
            };
            if self.root(t) || self.output(t) {
                return None;
            }
            t = next;
        }
        let Term::Op(Op::Mean(axis)) = self.node(t).term else {
            return None;
        };
        let rank = self.node(self.node(t).args[0]).shape.len();
        (axis as usize + 1 == rank).then_some(t)
    }

    /// The mix fed by `mul`, a scaling of `part`.
    fn lone_mix(&self, part: T, mul: T) -> Option<T> {
        let scales = self.node(mul).term == Term::Stage(Stage::Mul);
        let &[mix] = self.users(mul) else {
            return None;
        };
        let mixes = matches!(self.node(mix).term, Term::Op(Op::Mix(_)));
        let wired =
            self.node(mul).args.first() == Some(&part) && self.node(mix).args.first() == Some(&mul);
        (scales && mixes && wired && !self.root(mul)).then_some(mix)
    }
}
