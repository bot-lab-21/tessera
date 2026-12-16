//! Verifies `Rank<T>` GPU sampling/verify forwarding and `grid.check()` safety.

use std::cell::RefCell;
use std::ops::Range;
use std::rc::Rc;
use std::sync::Arc;
use tessera_codegen::Precision;
use tessera_engine_comm::Transport;
use tessera_gpukit::Platform;
use tessera_graph::NodeId;
use tessera_lower::form::{BF16_FORM, F32_FORM, Load};
use tessera_lower::kernels::{AllReduce, Map};
use tessera_lower::{Home, KernelRef, Op, Plan, Selected, Slot, Val, Value, assign, schedule};
use tessera_mem::DType;
use tessera_run::{Base, Drawn, Error as RunError, Rank, RankRun, Run, SampleRow, Sum, VerifyRow};

#[derive(Default)]
struct GridLog {
    pauses: usize,
    checks: usize,
    fail_check: bool,
}

struct MockSum {
    capturable: bool,
    log: Rc<RefCell<GridLog>>,
}

impl Sum for MockSum {
    fn sum(&mut self, _: u64, _: u64, _: usize, _: DType) -> Result<(), RunError> {
        Ok(())
    }
    fn capturable(&self) -> bool {
        self.capturable
    }
    fn pause(&mut self) -> Result<(), RunError> {
        self.log.borrow_mut().pauses += 1;
        Ok(())
    }
    fn check(&mut self) -> Result<(), RunError> {
        let mut log = self.log.borrow_mut();
        log.checks += 1;
        if log.fail_check {
            Err(RunError::RankOrder)
        } else {
            Ok(())
        }
    }
}

struct MockRankRun {
    base: Base,
    into_calls: Rc<RefCell<usize>>,
}

impl MockRankRun {
    fn new(plan: Plan, into_calls: Rc<RefCell<usize>>) -> Self {
        let mut base = Base::default();
        base.plan = Arc::new(plan);
        Self { base, into_calls }
    }
}

impl Run for MockRankRun {
    fn base(&self) -> &Base {
        &self.base
    }
    fn base_mut(&mut self) -> &mut Base {
        &mut self.base
    }
    fn replan(&mut self, p: &Plan) -> Result<(), RunError> {
        self.base.plan = Arc::new(p.clone());
        Ok(())
    }
    fn submit(&mut self, _: Range<usize>) -> Result<(), RunError> {
        Ok(())
    }
    fn queue(&mut self, _: Range<usize>) -> Result<(), RunError> {
        Ok(())
    }
    fn repeat(&mut self, _: usize, _: usize) -> Result<f64, RunError> {
        Ok(0.0)
    }
    fn address(&self, s: Slot) -> Option<u64> {
        Some(0x1000 + s.offset as u64)
    }
    fn supports_overlap(&self) -> bool {
        true
    }
    fn can_sample_rows(&self) -> bool {
        true
    }
    fn sample_rows(
        &mut self,
        _: Slot,
        _: usize,
        r: &[SampleRow],
    ) -> Result<Option<Vec<u32>>, RunError> {
        Ok(Some(vec![42; r.len()]))
    }
    fn sample_rows_into(
        &mut self,
        _: Slot,
        _: usize,
        _: &[SampleRow],
        _: u64,
        _: (usize, usize),
    ) -> Result<bool, RunError> {
        *self.into_calls.borrow_mut() += 1;
        Ok(true)
    }
    fn verify_rows(
        &mut self,
        _: Slot,
        _: usize,
        r: &[VerifyRow],
    ) -> Result<Option<Vec<Drawn>>, RunError> {
        Ok(Some(vec![Drawn::new(9, 1000, 250); r.len()]))
    }
    fn device(&self) -> String {
        "mock".into()
    }
    fn platform(&self) -> Platform {
        Platform::host(Default::default())
    }
    fn precision(&self) -> Precision {
        Precision::EXACT
    }
}

impl RankRun for MockRankRun {
    fn can_graph(&self, _: Range<usize>) -> bool {
        true
    }
    fn refresh_with(&mut self, _: Option<&mut (dyn Sum + 'static)>) -> Result<(), RunError> {
        Ok(())
    }
    fn replan_with(
        &mut self,
        p: &Plan,
        _: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<(), RunError> {
        self.base.plan = Arc::new(p.clone());
        Ok(())
    }
    fn replan_shared_with(
        &mut self,
        p: Arc<Plan>,
        _: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<(), RunError> {
        self.base.plan = p;
        Ok(())
    }
    fn run_with(
        &mut self,
        _: Range<usize>,
        _: bool,
        _: bool,
        _: &mut (dyn Sum + 'static),
    ) -> Result<Option<usize>, RunError> {
        Ok(None)
    }
    fn finish_device(&self) -> Result<(), RunError> {
        Ok(())
    }
    fn retain(&mut self) {}
}

struct DummyTransport;
impl Transport for DummyTransport {
    fn rank(&self) -> u32 {
        0
    }
    fn ranks(&self) -> u32 {
        2
    }
    fn exchange(&mut self, mine: &[u8]) -> Result<Vec<Vec<u8>>, tessera_engine_comm::Error> {
        Ok(vec![mine.to_vec(), mine.to_vec()])
    }
}

fn cross_plan(form: &'static dyn Load) -> Plan {
    let val = |home| Value {
        len: 4,
        home,
        zone: 0,
        form,
        share: None,
        dims: 1,
        shape: [4, 0, 0, 0],
        bytes: None,
    };
    let ar = AllReduce {
        len: 4,
        wire: DType::F32,
        bf16: form.name() == "bf16",
    };
    let op = |kernel, rule, read, write, cover| Op {
        kernel,
        rule,
        site: None,
        reads: vec![read],
        write,
        also: Vec::new(),
        counters: 0,
        covers: vec![NodeId(cover)],
        zone: 0,
    };
    let s = Selected {
        values: vec![val(Home::Input(0)), val(Home::Temp), val(Home::Temp)],
        inputs: vec![Val(0)],
        outputs: vec![(Val(1), vec![4]), (Val(2), vec![4])],
        ops: vec![
            op(KernelRef::new(ar), "all_reduce", Val(0), Val(1), 0),
            op(
                KernelRef::new(Map::plain(Vec::new())),
                "map",
                Val(1),
                Val(2),
                1,
            ),
        ],
        rank: 0,
        ranks: 2,
        ..Selected::default()
    };
    assign(&s, &schedule(&s))
}

#[test]
fn rank_forwards_sampling() {
    let sr = SampleRow::new(0.6, 0.95, 0.05, 0.25, 20);
    let vr = VerifyRow::new(sr, 3, 0);
    for capturable in [true, false] {
        let plan = cross_plan(F32_FORM);
        let slot = plan.outputs[1].slot;
        let log = Rc::new(RefCell::new(GridLog::default()));
        let into = Rc::new(RefCell::new(0));
        let mut rank = Rank::with_runner(
            Box::new(MockRankRun::new(plan, into.clone())),
            DummyTransport,
        )
        .unwrap()
        .with_grid(Some(Box::new(MockSum {
            capturable,
            log: log.clone(),
        })))
        .unwrap();
        assert!(rank.can_sample_rows());
        assert_eq!(rank.sample_rows(slot, 4, &[sr]).unwrap(), Some(vec![42]));
        assert!(
            rank.sample_rows_into(slot, 4, &[sr], 0x2000, (0, 1))
                .unwrap()
        );
        assert_eq!(*into.borrow(), 1);
        assert_eq!(
            rank.verify_rows(slot, 4, &[vr]).unwrap(),
            Some(vec![Drawn::new(9, 1000, 250)])
        );
        assert_eq!(log.borrow().pauses, if capturable { 0 } else { 3 });
        if capturable {
            // Queued crossing steps must trigger `grid.check()` on synchronous sample.
            rank.queue(0..2).unwrap();
            assert_eq!(rank.sample_rows(slot, 4, &[sr]).unwrap(), Some(vec![42]));
            assert_eq!(log.borrow().checks, 1);
            rank.queue(0..2).unwrap();
            log.borrow_mut().fail_check = true;
            assert!(matches!(
                rank.verify_rows(slot, 4, &[vr]),
                Err(RunError::RankOrder)
            ));
            assert_eq!((log.borrow().checks, log.borrow().pauses), (2, 0));
        }
    }
}

#[test]
fn taps_elem_bytes() {
    for (form, want) in [(F32_FORM, 4usize), (BF16_FORM, 2usize)] {
        let plan = cross_plan(form);
        let tap = plan.outputs[0].slot;
        let mut runner = MockRankRun::new(plan, Rc::new(RefCell::new(0)));
        let mut got = None;
        tessera_run::slice::run_with_taps::<RunError>(&mut runner, Some(tap), |a, b| {
            got = Some((a, b));
            Ok(())
        })
        .unwrap();
        assert_eq!(got, Some((0x1000 + tap.offset as u64, want)));
    }
}
