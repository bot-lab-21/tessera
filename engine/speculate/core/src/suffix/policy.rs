//! Solo DFlash suffix wrapper and MTP policy codec.

use super::{SuffixCfg, SuffixState};
use crate::spec_len::{DFlashState, DFlashTiming, SkipEvent, SpecLen, SpecStats};
use tessera_engine_comm::{Reader, Writer};
use tessera_engine_hooks::{Error, Hooks, TapsBuf};
use tessera_run::Run;

/// Solo DFlash state paired with suffix automaton bypass and stitching.
pub struct DFlashSuffix {
    pub state: DFlashState,
    pub history: Vec<u32>,
    pub suffix: SuffixState,
}

impl DFlashSuffix {
    /// Initializes DFlash tap/timing state and suffix index from prompt.
    pub fn new(
        ctx_pos: usize,
        skip: usize,
        taps: TapsBuf,
        policy: MtpPolicy,
        prompt: &[u32],
        anchor: u32,
        max_stage_rows: usize,
    ) -> Self {
        let mut history = Vec::with_capacity(prompt.len() + 1);
        history.extend_from_slice(prompt);
        history.push(anchor);
        let suffix = SuffixState::new(policy.suffix, &history);
        Self {
            state: DFlashState::new(ctx_pos, skip, taps, policy.spec, max_stage_rows),
            history,
            suffix,
        }
    }

    /// Mode A: proposes zero-GPU suffix drafts and stages target taps.
    pub fn try_bypass(
        &mut self,
        stage: &mut dyn Run,
        target: &dyn Run,
        width: usize,
        fits: bool,
        rem: usize,
        slim: usize,
    ) -> Result<Option<Vec<u32>>, Error> {
        if rem <= 1 || slim == 0 {
            return Ok(None);
        }
        let Some(drafts) = self
            .suffix
            .peek_bypass(&self.history, &[], &self.state.spec, slim)
        else {
            return Ok(None);
        };
        if fits {
            self.state.taps.materialize(stage, target, width)?;
        } else {
            self.state.taps.clear(stage);
        }
        self.suffix.set_direct(drafts.len());
        self.state.last_lp = None;
        self.state.skip.step(SkipEvent::Hold);
        Ok(Some(drafts))
    }

    /// Mode B: truncates DFlash drafts adaptively, then tail-stitches suffix.
    pub fn finish_draft(
        &mut self,
        drafts: Vec<u32>,
        lp: Option<Vec<f32>>,
        avail: usize,
        slim: usize,
    ) -> Option<Vec<u32>> {
        let mut out = self.state.pick_draft(drafts, lp, avail)?;
        if !out.is_empty() {
            self.suffix.stitch(
                (&self.history, &[]),
                &mut out,
                (&self.state.spec, self.state.last_lp.as_deref(), slim),
            );
        }
        Some(out)
    }

    /// Observes verify results without polluting DFlash acceptance with suffix.
    #[allow(clippy::too_many_arguments)]
    pub fn advance(
        &mut self,
        target: &mut dyn Hooks,
        stage: &mut dyn Run,
        timing: &DFlashTiming,
        (width, next_avail, fits): (usize, usize, bool),
        (spec_n, spec_acc, commit, verify_ms): (usize, usize, usize, f64),
        posterior: &[u32],
        block_taps: Result<TapsBuf, usize>,
        stats: &mut SpecStats,
    ) -> Result<(), Error> {
        self.history.extend_from_slice(&posterior[..commit]);
        let (df_k, df_acc) = if spec_n > 0 {
            self.suffix.observe(spec_n, spec_acc)
        } else {
            self.suffix.reset_round();
            (0, 0)
        };
        self.state.advance(
            target,
            stage,
            timing,
            width,
            (df_k, df_acc, 1 + spec_n),
            commit,
            verify_ms,
            next_avail,
            fits,
            block_taps,
            stats,
        )
    }
}

/// Default confidence percent threshold for wide draft block selection.
pub const DEFAULT_WIDE_CONF: usize = 50;

/// Solo MTP draft-length and suffix policy for rank broadcast.
#[derive(Clone, Debug, PartialEq)]
pub struct MtpPolicy {
    pub spec: SpecLen,
    pub suffix: SuffixCfg,
    pub draft_off: bool,
    pub residual: bool,
    pub wide_conf: usize,
}

impl MtpPolicy {
    /// Builds the default policy for `spec`.
    pub fn new(spec: SpecLen) -> Self {
        Self {
            spec,
            suffix: SuffixCfg::default(),
            draft_off: false,
            residual: true,
            wide_conf: DEFAULT_WIDE_CONF,
        }
    }

    /// Applies runtime speculation knobs from `boot`, keeping timing.
    pub fn apply_knobs(&mut self, boot: &SpecLen, knob: &impl Fn(&str, &str) -> Option<usize>) {
        let mut spec = boot.tuned(knob);
        spec.sync_timing(self.spec.timing());
        self.spec = spec;
        self.suffix = SuffixCfg::from_knob(knob);
        self.draft_off = knob("spec", "draft_mode").unwrap_or(0) == 1;
        self.residual = knob("spec", "exact_sampled").unwrap_or(0) == 0;
        self.wide_conf = knob("spec", "wide_conf")
            .unwrap_or(DEFAULT_WIDE_CONF)
            .min(100);
    }

    /// Returns a fresh per-request policy clone.
    pub fn fresh(&self) -> Self {
        Self {
            spec: self.spec.fresh(),
            ..self.clone()
        }
    }

    /// Encodes `spec`, `suffix`, and optional flags for follower ranks.
    pub fn encode(&self, w: &mut Writer) {
        self.spec.encode(w);
        self.suffix.encode(w);
        let wc = self.wide_conf.min(100);
        let wide = if wc != DEFAULT_WIDE_CONF {
            4u32 | ((wc as u32) << 8)
        } else {
            0
        };
        let flags = u32::from(self.draft_off) | (u32::from(self.residual) << 1) | wide;
        if flags != 0 {
            w.u32(flags);
        }
    }

    /// Decodes `spec`, optional `suffix`, and flags from rank 0.
    pub fn decode(r: &mut Reader) -> Option<Self> {
        let spec = SpecLen::decode(r)?;
        let suffix = SuffixCfg::decode(r).unwrap_or(SuffixCfg::OFF);
        let flags = r.u32().unwrap_or(0);
        let wide_conf = if flags & 4 != 0 {
            let v = ((flags >> 8) & 0xff) as usize;
            if v > 100 {
                return None;
            }
            v
        } else {
            DEFAULT_WIDE_CONF
        };
        Some(Self {
            spec,
            suffix,
            draft_off: flags & 1 != 0,
            residual: flags & 2 != 0,
            wide_conf,
        })
    }
}
