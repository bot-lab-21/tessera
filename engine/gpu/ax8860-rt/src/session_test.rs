use crate::session::{Block, Entry, Host, Session, Stay, Task};
use npu_client::protocol::Range;
use npu_sim::exec::{ADDRESS_UNIT, Chip, Dram, Kernel, Memory};
use npu_tinyc::{asm::write_axmodel, compile::Source};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{JoinHandle, sleep, spawn};
use std::time::Duration;

const DOUBLE: &str = "kernel double\ncores 4\ninput x bf16[4, 64]\noutput y bf16[4, 64]\n\
    flag used[2]\nwhen used[1] {\nsegment {\na = load x[core, :]\n\
    b = teng.add(a, a)\ny[core, :] = store b\n}\n}\n";
const BLOCK: &str = "kernel block\ncores 4\nresident {\n\
    run first = \"double.axk\" ()\nrun second = \"double.axk\" ()\n}\n";
const BYTES: usize = 4 * 64 * 2;

#[derive(Clone)]
struct Sim {
    memory: Arc<Memory>,
    kernel: Arc<Kernel>,
    hang: Option<Arc<AtomicBool>>,
    pause: Arc<AtomicBool>,
    launches: Arc<AtomicUsize>,
    err: Arc<Mutex<Option<String>>>,
}

struct Running(JoinHandle<()>);

impl Task for Running {
    fn is_done(&self) -> bool {
        self.0.is_finished()
    }
    fn wait(&mut self, limit: Duration) -> Result<(), String> {
        for _ in 0..limit.as_millis() {
            if self.is_done() {
                return Ok(());
            }
            sleep(Duration::from_millis(1));
        }
        Err("the kernel did not end".into())
    }
}

/// Memory that the kernel and the host share.
struct Shared(Arc<Memory>, Arc<AtomicBool>);

impl Dram for Shared {
    fn check(&mut self, address: u64, bytes: u64) -> Result<(), String> {
        self.0.check(address, bytes)
    }
    fn read(&mut self, ranges: Vec<Range>) -> Result<Vec<u8>, String> {
        while self.1.load(Ordering::Acquire) {
            sleep(Duration::from_millis(1));
        }
        self.0.read_all(&ranges)
    }
    fn write(&mut self, ranges: Vec<Range>, data: Vec<u8>) -> Result<(), String> {
        self.0.write_all(&ranges, &data)
    }
}

impl Host for Sim {
    fn alloc(&self, words: usize) -> Result<(u64, u64), String> {
        let block = self.memory.alloc(4 * words as u64, ADDRESS_UNIT, false)?;
        Ok((block.0, block.1 as u64))
    }
    fn free(&self, block: Block) {
        self.memory.free(block.device).unwrap();
    }
    fn launch(&self, inputs: &[Block], outputs: &[Block]) -> Result<Box<dyn Task>, String> {
        self.launches.fetch_add(1, Ordering::Relaxed);
        if let Some(done) = &self.hang {
            let (done, cmd, done_blk) = (Arc::clone(done), outputs[0], outputs[2]);
            let (cmd_host, done_host, w) = (cmd.host, done_blk.host, cmd.words);
            let run = move || {
                while !done.load(Ordering::Acquire) {
                    sleep(Duration::from_millis(1));
                }
                for c in 0..4 {
                    unsafe { (done_host as *mut u32).add(c * w + 2).write_volatile(1) };
                }
                while unsafe { (cmd_host as *const u32).add(1).read_volatile() } != 0 {
                    sleep(Duration::from_millis(1));
                }
            };
            return Ok(Box::new(Running(spawn(run))));
        }
        // Each tensor has a byte offset, which is 0.
        let offsets = vec![inputs[0]; inputs.len() + outputs.len()];
        let blocks = [inputs, &offsets, outputs].concat();
        let arguments: Vec<_> = blocks.iter().map(|b| b.device).collect();
        let (kernel, mut memory, err) = (
            self.kernel.clone(),
            Shared(self.memory.clone(), Arc::clone(&self.pause)),
            Arc::clone(&self.err),
        );
        let run = move || {
            if let Err(e) = Chip::default().run(&kernel, &arguments, &mut memory) {
                *err.lock().unwrap() = Some(e);
            }
        };
        Ok(Box::new(Running(spawn(run))))
    }
}

fn entry(name: &str, x: u64, y: u64) -> Entry<'_> {
    Entry {
        name,
        tensors: vec![x, y],
        flags: vec![("used", 1)],
    }
}

#[test]
fn chains_run() {
    let source = Source::with_files(BLOCK, &|_| Ok(DOUBLE.into())).unwrap();
    let defines = ["command_chain=1"];
    let model = write_axmodel(&source.module(&defines).unwrap()).unwrap();
    let sim = Arc::new(Sim {
        memory: Arc::new(Memory::new()),
        kernel: Arc::new(Kernel::from_axmodel(&model).unwrap()),
        hang: None,
        pause: Arc::default(),
        launches: Arc::default(),
        err: Arc::default(),
    });
    let ms = Duration::from_millis;
    let mk_stay = |most, idle, run| Stay {
        most: ms(most),
        idle: ms(idle),
        run: ms(run),
        ..Stay::default()
    };
    let stay = mk_stay(20_000, 50, 30_000);
    let commands = source.commands(&defines).unwrap();
    assert!(Session::new(sim.clone(), commands.clone(), 4, mk_stay(59_999, 50, 1_000)).is_err());
    let session = |s| Session::new(sim.clone(), commands.clone(), 4, s).unwrap();
    let (late, session) = (session(mk_stay(20_000, 400, 1_000)), session(stay));
    let zero_run = mk_stay(20_000, 50, 0);
    let [a, b, c, d] = [(); 4].map(|()| sim.memory.alloc(BYTES as u64, 32, false).unwrap().0);
    let two = vec![entry("first", a, b), entry("second", b, c)];
    let chain = session.chain(&[two, vec![entry("first", c, d)]]).unwrap();
    let bytes = |v: f32| v.to_le_bytes()[2..].repeat(BYTES / 2);
    let run = |value: f32| {
        sim.memory.write(a, &bytes(value)).unwrap();
        session.run(&chain).unwrap();
        let mut out = vec![0; BYTES];
        sim.memory.read(d, &mut out).unwrap();
        assert_eq!(out, bytes(8.0 * value));
    };
    run(1.5);
    session.stop().unwrap();
    run(-3.0);
    while !session.is_idle() {
        sleep(stay.idle);
    }
    run(0.25);

    // This address is not in the memory.
    let fault = session.chain(&[vec![entry("first", 32, d)]]).unwrap();
    assert!(session.run(&fault).is_err());
    *sim.err.lock().unwrap() = None;
    run(2.0);
    // Timed-out chain exits via rest[START]=1 and resets rest on restart.
    let chain = late.chain(&[vec![entry("first", a, d)]]).unwrap();
    sim.pause.store(true, Ordering::Release);
    assert!(late.run(&chain).is_err());
    sim.pause.store(false, Ordering::Release);
    let exited = (0..200).any(|_| {
        if !late.is_stuck() {
            return true;
        }
        sleep(ms(2));
        false
    });
    assert!(exited && late.is_idle() && sim.err.lock().unwrap().is_none());
    let before = sim.launches.load(Ordering::Relaxed);
    late.run(&chain).unwrap();
    sleep(ms(10));
    late.run(&chain).unwrap();
    assert_eq!(sim.launches.load(Ordering::Relaxed), before + 1);
    late.stop().unwrap();
    let same = || entry("first", a, b);
    assert!(session.chain(&[vec![same(), same()]]).is_err());

    // Refuses hung tasks until complete, then sends stop.
    let done = Arc::new(AtomicBool::new(false));
    let mut hs = (*sim).clone();
    hs.hang = Some(Arc::clone(&done));
    let hung = Arc::new(Session::new(Arc::new(hs), commands, 4, zero_run).unwrap());
    let hc = hung.chain(&[vec![entry("first", a, d)]]).unwrap();
    // Programs evicts a stuck session from cache on timeout.
    let mut progs = crate::program::Programs::default();
    progs.insert(Vec::new(), &hung);
    assert!(progs.find(&[], zero_run).is_some());
    crate::driver::simulate();
    let drv = crate::driver::Driver::open(0).unwrap();
    let hp = crate::program::Program {
        kind: crate::program::ProgramKind::Resident {
            session: Arc::clone(&hung),
            chain: hc,
        },
        driver: drv,
    };
    assert!(progs.run(&hp).is_err() && hung.is_stuck());
    assert!(progs.run(&hp).unwrap_err().contains("did not stop"));
    done.store(true, Ordering::Release);
    assert!(hung.reset().is_ok() && !hung.is_stuck() && hung.is_idle());
    assert!(progs.find(&[], zero_run).is_none());
    drop(hp);
    let ok = Stay::from_ms(5000, 50, 2000, 0).unwrap();
    assert_eq!(
        (ok.most, ok.idle, ok.run, ok.spin),
        (ms(5000), ms(50), ms(2000), ms(0))
    );
    assert!(Stay::from_ms(59_000, 50, 2000, 0).is_err());
}
