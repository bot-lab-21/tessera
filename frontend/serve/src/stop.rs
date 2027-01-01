//! Lets the GPU queues close between two engine steps.

use std::sync::{Condvar, Mutex, MutexGuard};

/// The steps of every engine loop here.
pub(crate) fn steps() -> &'static Steps {
    static STEPS: Steps = Steps::new();
    &STEPS
}

/// Counts running steps until the process stops.
pub(crate) struct Steps {
    state: Mutex<State>,
    done: Condvar,
}

struct State {
    running: usize,
    halted: bool,
}

/// One running step. Dropping it ends the step.
pub(crate) struct Step<'a>(&'a Steps);

impl Steps {
    pub const fn new() -> Self {
        Self {
            state: Mutex::new(State {
                running: 0,
                halted: false,
            }),
            done: Condvar::new(),
        }
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Whether no step is running.
    #[cfg(test)]
    pub(crate) fn is_idle(&self) -> bool {
        self.state().running == 0
    }

    /// Whether new steps have been refused.
    pub(crate) fn is_halted(&self) -> bool {
        self.state().halted
    }

    /// Begins a step. Returns none once halted.
    pub(crate) fn begin(&self) -> Option<Step<'_>> {
        let mut state = self.state();
        if state.halted {
            return None;
        }
        state.running += 1;
        Some(Step(self))
    }

    /// Refuses new steps and waits for active steps.
    pub(crate) fn halt_and_wait(&self) {
        let mut state = self.state();
        state.halted = true;
        while state.running != 0 {
            state = self.done.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }
}

impl Drop for Step<'_> {
    fn drop(&mut self) {
        let mut state = self.0.state();
        state.running -= 1;
        if state.running == 0 {
            self.0.done.notify_all();
        }
    }
}
