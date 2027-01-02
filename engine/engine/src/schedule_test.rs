use crate::ranks_test::fwd_run;
use crate::testing::{float_weights, knob_recipe, open_toy, toy_knobs};
use crate::{Engine, Recipe, Settings};
use tessera_lower::Plan;
use tessera_models::decoder::{Config, stepper};
use tessera_models::shared::Swiglu;
use tessera_run::run::Base;
use tessera_run::{CacheTrim, Error as RunError, Run};
use tessera_trace::Norm;

#[test]
fn runtime_knob_scopes() {
    let f = [
        "batch:rows=48",
        "batch:rows=16,rows=1..2",
        "batch:rows=8,chip=sm_121",
    ];
    let mut eng = toy_knobs(2, &f);
    // The host chip misses `sm_121`. Rows count decoding answers.
    let got = [
        eng.chunk(None),
        eng.chunk_at(None, 2),
        eng.chunk_at(None, 3),
        eng.chunk(Some(32)),
    ];
    assert_eq!(got, [48, 16, 48, 32]);
    eng.device.platform.arch = "sm_121".into();
    assert_eq!(
        (eng.chunk(None), eng.knob("batch", "prefill_rows", 1)),
        (8, None)
    );
}

#[test]
fn fine_rows_one_rank() {
    for chip in ["sm_120", "sm_121"] {
        let mut eng = toy_knobs(2, &[]);
        eng.device.platform.arch = chip.into();
        let b = eng.row_bucket_ctx();
        assert!(eng.fine_prompt_rows(), "{chip}");
        assert_eq!([257, 769, 2049].map(|n| b.fill(n, 1)), [384, 896, 2560]);
        eng.device = eng.device.clone().ranked(vec![0; 2]);
        assert_eq!((b.fill(769, 769), eng.fine_prompt_rows()), (1024, false));
    }
}

#[test]
fn pad_cut_one_rank() {
    let mut eng = toy_knobs(2, &[]);
    eng.device.platform.arch = "applegpu_g17d".into();
    assert_eq!(eng.knob("batch", "pad_cut", 0), Some(1));
    assert_eq!(eng.knob_reader()("batch", "pad_cut"), Some(1));
    for ranks in [2, 3, 5, 6, 7] {
        let mut e = toy_knobs(2, &[]);
        e.device.platform.arch = "applegpu_g17d".into();
        e.device = e.device.clone().ranked(vec![0; ranks]);
        assert_eq!(e.knob("batch", "pad_cut", 0), Some(0), "ranks={ranks}");
        assert_eq!(
            e.knob_reader()("batch", "pad_cut"),
            Some(0),
            "ranks={ranks}"
        );
    }
}

#[test]
fn chunk_aligns_rank_bucket() {
    let mut eng = open_toy(2, 4096, true, &Recipe::default());
    eng.device = eng.device.clone().ranked(vec![1; 4]);
    assert_eq!(eng.chunk(None), 2048);
    eng.device = eng.device.clone().ranked(vec![1; 5]);
    assert_eq!(eng.chunk(None), 2080);
    assert_eq!(eng.chunk(Some(2048)), 2048);
    let mut overridden = open_toy(2, 4096, true, &knob_recipe(&["batch:rows=2048"]));
    overridden.device = overridden.device.clone().ranked(vec![1; 5]);
    assert_eq!(overridden.chunk(None), 2048);
}

#[test]
fn warm_multi_prefill_floor() {
    let eng = open_toy(16, 512, false, &Recipe::default());
    assert_eq!(eng.multi_prefill_dims(24, 24), vec![]);
    assert_eq!(eng.multi_prefill_dims(32, 32), vec![(32, 2, 4)]);
    assert_eq!(eng.multi_prefill_dims(64, 64), vec![(64, 2, 4), (64, 4, 4)]);
    assert_eq!(
        eng.multi_prefill_dims(224, 224),
        vec![(224, 2, 4), (224, 4, 4), (224, 8, 8)]
    );
    assert_eq!(
        eng.multi_prefill_dims(256, 256),
        vec![(256, 2, 4), (256, 4, 4), (256, 8, 8), (256, 16, 16)]
    );
    assert_eq!(eng.multi_prefill_dims(64, 4096), [(64, 2, 4), (64, 4, 4)]);
    assert_eq!(toy_knobs(2, &["spec:suffix_min=0"]).warm_per_slot(), 1);
}

struct BudgetSpy(Box<dyn Run>);

impl Run for BudgetSpy {
    fwd_run! {
        ref base() -> &Base; ref device() -> String;
        ref platform() -> tessera_gpukit::Platform; ref precision() -> tessera_lower::Precision;
        mut base_mut() -> &mut Base; mut replan(p: &Plan) -> Result<(), RunError>;
        mut submit(s: std::ops::Range<usize>) -> Result<(), RunError>;
        mut repeat(s: usize, n: usize) -> Result<f64, RunError>;
    }
    fn validate_plan(&self, _: &Plan) -> Result<(), RunError> {
        Err(RunError::OverBudget {
            planned: 1,
            budget: 0,
        })
    }
    fn check_memory_pressure(&mut self, _: usize, _: usize) -> Result<CacheTrim, RunError> {
        Ok(CacheTrim::Full)
    }
}

#[test]
fn prompt_budget_delegates() {
    let g = stepper::<Norm, Swiglu>(&Config::toy(4, 64));
    let w = float_weights(&g, 19);
    let s = Settings {
        memory: tessera_engine_settings::Memory::Bytes(1 << 30),
        ..Settings::default()
    };
    let run = |p| Ok(Box::new(BudgetSpy(tessera_run::open(p, &s)?)) as Box<dyn Run>);
    let mut e = Engine::placed_with(g, 64, &Recipe::default(), &s, None, None, run).unwrap();
    e.load(&w).unwrap();
    let err = e.check_prompt_budget(4, 4, true).unwrap_err();
    assert!(matches!(
        err,
        crate::Error::Run(RunError::OverBudget {
            planned: 1,
            budget: 0
        })
    ));
    for n in 1..=4 {
        e.warm_minimal(n, false).unwrap();
    }
    assert_eq!((e.trim_pressure().is_ok(), e.plans.len()), (true, 2));
    assert_eq!((e.trim_pressure().is_ok(), e.plans.len()), (true, 0));
}
