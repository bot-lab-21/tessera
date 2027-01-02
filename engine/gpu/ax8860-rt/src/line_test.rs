use crate::driver::{Driver, simulate};
use crate::graph::LaunchOf;
use crate::line::{At, Kept, Line, Stops, Trail, join};
use crate::program_test::with_itself;
use std::cell::{Cell, RefCell};
use std::sync::Arc;
use std::time::Duration;

/// A kernel that is at each stop at once.
#[derive(Default)]
struct Fake(Cell<usize>, RefCell<String>);

impl Fake {
    fn log(&self, name: &str) -> Result<(), String> {
        self.1.borrow_mut().push_str(name);
        Ok(())
    }
}

impl Stops for &Fake {
    fn stops(&self) -> usize {
        2
    }
    fn run(&self) -> Result<(), String> {
        self.0.set(0);
        self.log("run ")
    }
    fn is_at(&self, stop: usize) -> Result<bool, String> {
        Ok(self.0.get() == stop)
    }
    fn release(&self, stop: usize) -> Result<(), String> {
        self.0.set(stop + 1);
        self.log("release ")
    }
    fn end(&self) -> Result<(), String> {
        self.log("end ")
    }
    fn limit(&self) -> Duration {
        Duration::ZERO
    }
}

#[test]
fn line_states() {
    let fake = Fake::default();
    let mut line = Line::new(&fake);
    assert!(line.next().is_err());
    line.start().unwrap();
    assert!(line.at() == At::Runs(0) && line.start().is_err());
    line.wait().unwrap();
    assert_eq!(line.at(), At::Waits(0));
    line.next().unwrap();
    line.next().unwrap();
    assert!(line.at() == At::Free && line.reached() == 3);
    line.start().unwrap();
    assert!(line.cancel().is_ok() && line.reached() == 1);
    line.start().unwrap();
    drop(line);
    assert_eq!(*fake.1.borrow(), "run release release run end run end ");
    let mut line = Line::new(&fake);
    line.start().unwrap();
    fake.0.set(9);
    assert!(line.wait().is_err() && line.at() == At::Lost(0));
    fake.0.set(0);
    assert!(line.cancel().is_err() && line.start().is_err());
}

#[test]
fn trail_finds_repeats() {
    let mut trail = Trail::default();
    let found: Vec<_> = "xabcabcab".chars().map(|g| trail.add(g)).collect();
    assert!(found[..7].iter().all(Option::is_none));
    assert_eq!(found[7..], [Some(vec!['a', 'b', 'c']), None]);
}

#[test]
fn joined_graphs_wait() {
    simulate();
    let driver = Driver::open(0).unwrap();
    let [a, b] = [(); 2].map(|()| driver.alloc_cmm(512, false).unwrap());
    let [add, mul] = ["add", "mul"].map(|op| driver.compile(&with_itself(op)).unwrap());
    let to_b: LaunchOf = (add.clone(), vec![a], vec![b]);
    let [to_a, back] = [mul, add].map(|k| (k, vec![b], vec![a]));
    let graphs = [
        vec![to_b.clone()],
        vec![to_a, to_b.clone(), back],
        vec![to_b],
    ];
    let mut line = Line::new(join(&driver, &graphs.map(|g| Arc::new(Kept::new(g)))).unwrap());
    let fill = |v: f32| v.to_le_bytes()[2..].repeat(256);
    let check = |ptr, want| {
        let mut out = [0u8; 512];
        driver.read_now(ptr, &mut out).unwrap();
        assert_eq!(out[..], fill(want)[..]);
    };
    for _ in 0..2 {
        driver.upload(a, &fill(1.5)).unwrap();
        line.start().unwrap();
        line.wait().unwrap();
        check(b, 3.0);
        driver.write_now(b, &fill(2.0)).unwrap();
        line.next().unwrap();
        line.wait().unwrap();
        check(a, 16.0);
        driver.write_now(a, &fill(0.5)).unwrap();
        line.next().unwrap();
        driver.drain(false).unwrap();
        check(b, 1.0);
    }
    line.start().unwrap();
    line.wait().unwrap();
    driver.write_now(b, &fill(2.0)).unwrap();
    line.cancel().unwrap();
    line.start().unwrap();
    line.wait().unwrap();
    check(b, 1.0);
}
