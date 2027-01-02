//! Mock GPU device for the device runner tests.

use crate::testing::host;
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Mutex, MutexGuard};
use tessera_engine_comm::{Error as CommError, Transport};
use tessera_engine_settings::{Backend, Memory, Settings};
use tessera_gpukit::device::{
    Caches, CaptureOpts, Device, Graphs, Hints, KernelStats, Lanes, OVERLAP_LANE, cached_context,
};
use tessera_gpukit::launch::{Bound, KernelArgs, Launch};
use tessera_gpukit::{Error as GpuError, Limits, Platform};
use tessera_lower::{KernelRef, Launching, Plan, Resident, Slot, Step};
use tessera_mem::DType;
use tessera_run::grid::{Grid, Item, KeptDesc, Layout};
pub use tessera_run::testing::{kept_info, loaded};
use tessera_run::{Error as RunError, Run, Sum, marks};

#[derive(Clone, Copy)]
struct HandOp(u64, u64, u64, usize, bool);
#[derive(Clone, Copy)]
struct StampOp(u64, u64, usize, u32);
type GraphOps = (Vec<u64>, Vec<HandOp>, Vec<StampOp>, Vec<(u64, u64, usize)>);
#[derive(Default)]
pub struct MockState {
    pub events: Vec<String>,
    pub fail_capture: bool,
    pub capture_msg: Option<String>,
    pub fail_finish: usize,
    pub peer_fault_before_finish: usize,
    pub drain_failures: u64,
    pub grid_running: bool,
    pub attr_calls: Vec<(u32, u32)>,
    pub compiled: Vec<(String, Vec<String>, bool)>,
    pub launched: Vec<(u32, u32, u32, u32)>,
    recording: Option<GraphOps>,
    pub defer_replays: bool,
    pending_replays: Vec<(u8, GraphOps)>,
    pub last_replayed: Vec<u64>,
    pub last_chunks: Option<(usize, usize)>,
    pub mem: HashMap<u64, Vec<u8>>,
    pub pinned: HashSet<u64>,
    pub max_pin: usize,
    pub globals: HashMap<u64, u64>,
    pub next_ptr: u64,
    pub modules: HashSet<u64>,
    pub next_mod: u64,
    pub allocs: usize,
    pub frees: usize,
    pub downloads: usize,
    pub uploads: usize,
    pub queued_uploads: usize,
    pub drop_q: bool,
    pub fail_upload: usize,
    pub fail_queue: usize,
    pub d2d_copies: usize,
    pub unified: bool,
    pub mapped: bool,
    pub integrated: bool,
    pub memory: u64,
    pub compiles: usize,
    pub captures: usize,
    pub replays: usize,
    pub rebind_graphs: bool,
    pub fail_rebind: bool,
    pub rebinds: usize,
    pub hand_job: u64,
    pub stamp_clock: u64,
    pub fixed_stats: Option<(u32, u32, u32)>,
    pub use_stamps: bool,
    pub gated: bool,
    pub clock_us: f64,
    pub stamps: Vec<f64>,
    pub marked_launches: usize,
    /// Queue mode: lanes, tickets and in-flight reads, without graphs.
    pub lanes: bool,
    pub lane: u8,
    pub fail_launch: usize,
    pub fail_alloc: bool,
    pub local_queue: bool,
    pub queued: u64,
    pub finished: u64,
    pub work_finished: u64,
    pub finishes: usize,
    pub work_finishes: usize,
    pub in_flight: Vec<(u64, usize, u8)>,
    pub observed: Vec<Vec<u8>>,
    pub l2: Vec<(u64, usize, usize)>,
    pub launch_l2: Vec<(u64, usize, usize, bool)>,
    pub next_l2: (u64, usize, usize, bool),
    pub pins: usize,
    pub unpins: usize,
    pub peak_pins: usize,
}
#[derive(Clone)]
pub struct TinyDevice(pub Arc<Mutex<MockState>>);
pub struct TinyModule(Arc<Mutex<MockState>>, u64, Option<u64>);
impl Drop for TinyModule {
    fn drop(&mut self) {
        let mut s = self.0.lock().unwrap();
        assert!(!s.grid_running, "dropped module while grid ran");
        assert!(s.modules.remove(&self.1), "double module drop {}", self.1);
        if let Some(sym) = self.2 {
            s.globals.remove(&sym);
        }
        s.events.push(format!("drop_module:{}", self.1));
    }
}
#[derive(Clone)]
pub struct TinyKernel(Arc<TinyModule>);
pub struct TinyGraph(Arc<Mutex<MockState>>, GraphOps);
impl Drop for TinyGraph {
    fn drop(&mut self) {
        let mut s = self.0.lock().unwrap();
        assert!(!s.grid_running, "dropped graph while grid ran");
        let first = self.1.0.first().copied().unwrap_or(0);
        s.events.push(format!("drop_graph:{first:#x}"));
    }
}
fn span_at(mem: &HashMap<u64, Vec<u8>>, ptr: u64, len: usize) -> (u64, usize) {
    for (&base, buf) in mem {
        if ptr >= base && (ptr - base) as usize + len <= buf.len() {
            return (base, (ptr - base) as usize);
        }
    }
    panic!("outside live buffer at {ptr:#x} len {len}");
}
fn span_ref(mem: &HashMap<u64, Vec<u8>>, ptr: u64, len: usize) -> &[u8] {
    let (b, o) = span_at(mem, ptr, len);
    &mem[&b][o..o + len]
}
fn span_mut(mem: &mut HashMap<u64, Vec<u8>>, ptr: u64, len: usize) -> &mut [u8] {
    let (b, o) = span_at(mem, ptr, len);
    &mut mem.get_mut(&b).unwrap()[o..o + len]
}
fn run_hand(mem: &mut HashMap<u64, Vec<u8>>, HandOp(job, from, to, len, gather): HandOp) {
    let seq = u64::from_le_bytes(span_ref(mem, job, 8).try_into().unwrap()) + 1;
    span_mut(mem, job, 8).copy_from_slice(&seq.to_le_bytes());
    if len == 0 {
        return;
    }
    let src = span_ref(mem, from, len * 4).to_vec();
    let out = if gather {
        [src.as_slice(), &src].concat()
    } else {
        let f = |&c| (f32::from_le_bytes(c) * 2.0).to_le_bytes();
        src.as_chunks::<4>().0.iter().flat_map(f).collect()
    };
    span_mut(mem, to, out.len()).copy_from_slice(&out);
}
fn run_stamp(m: &mut HashMap<u64, Vec<u8>>, clk: &mut u64, StampOp(st, ac, s, md): StampOp) {
    *clk += 1_000;
    let now = *clk;
    let rd = |m: &HashMap<u64, Vec<u8>>, p, i| {
        u64::from_ne_bytes(span_ref(m, p + (i * 8) as u64, 8).try_into().unwrap())
    };
    let wr = |m: &mut HashMap<u64, Vec<u8>>, p, i, v: u64| {
        span_mut(m, p + (i * 8) as u64, 8).copy_from_slice(&v.to_ne_bytes());
    };
    let add = |m: &mut HashMap<u64, Vec<u8>>, i, f| {
        wr(m, ac, i, rd(m, ac, i) + now.wrapping_sub(rd(m, st, f)));
    };
    match md {
        0 => {
            wr(m, st, 0, now);
            wr(m, st, s, now);
        }
        1 => {
            add(m, s, 0);
            wr(m, st, 0, now);
        }
        2 | 4 => add(m, s, s),
        3 => wr(m, st, s, now),
        5 => {
            add(m, s, 0);
            add(m, s + 1, s + 1);
        }
        _ => {}
    }
}
impl MockState {
    fn track(&mut self, ptr: u64, len: usize) {
        if self.lanes {
            let lane = self.lane;
            self.in_flight.push((ptr, len, lane));
        }
    }
    fn write_marks(&mut self, sym: u64) {
        self.marked_launches += 1;
        let Some(&ledger) = self.globals.get(&sym).filter(|&&p| p != 0) else {
            return;
        };
        span_mut(&mut self.mem, ledger, 4).copy_from_slice(&3u32.to_ne_bytes());
        let bytes: Vec<u8> = [10u64, 1000, 20, 4000, 35, 9000]
            .into_iter()
            .flat_map(u64::to_ne_bytes)
            .collect();
        span_mut(&mut self.mem, ledger + marks::COUNTS as u64, bytes.len()).copy_from_slice(&bytes);
    }
    fn replay_ops(&mut self, (ptrs, hands, stamps, uploads): &GraphOps) {
        for &p in ptrs {
            let live = self
                .mem
                .iter()
                .any(|(&b, m)| (b..b + m.len() as u64).contains(&p));
            assert!(live, "replayed stale pointer {p:#x}");
        }
        hands.iter().for_each(|&op| run_hand(&mut self.mem, op));
        stamps
            .iter()
            .for_each(|&op| run_stamp(&mut self.mem, &mut self.stamp_clock, op));
        for &(dst, src, len) in uploads {
            let bytes = span_ref(&self.mem, src, len).to_vec();
            span_mut(&mut self.mem, dst, len).copy_from_slice(&bytes);
            self.observed.push(bytes);
        }
        self.replays += 1;
        self.last_replayed = ptrs.clone();
    }
}
impl TinyDevice {
    pub fn state(&self) -> MutexGuard<'_, MockState> {
        self.0.lock().unwrap()
    }
    pub fn reset(&self) {
        let mut s = self.state();
        *s = MockState {
            mem: std::mem::take(&mut s.mem),
            pinned: std::mem::take(&mut s.pinned),
            globals: std::mem::take(&mut s.globals),
            modules: std::mem::take(&mut s.modules),
            next_ptr: s.next_ptr,
            next_mod: s.next_mod,
            ..MockState::default()
        };
    }
    pub fn counts(&self) -> (usize, usize, usize, usize, usize) {
        let s = self.state();
        (s.allocs, s.frees, s.compiles, s.captures, s.replays)
    }
    /// Graph captures and replays.
    pub fn cap_replays(&self) -> (usize, usize) {
        let s = self.state();
        (s.captures, s.replays)
    }
    fn sync_lanes(&self, full: bool) -> Result<Option<f64>, GpuError> {
        let mut s = self.state();
        assert!(!s.gated, "finish while gated");
        if s.fail_finish > 0 {
            s.fail_finish -= 1;
            s.drain_failures += 1;
            let tag = if full { "finish_err" } else { "work_err" };
            s.events.push(tag.into());
            return Err(GpuError::Cuda("finish failed".into()));
        }
        if s.peer_fault_before_finish > 0 {
            s.peer_fault_before_finish -= 1;
            s.drain_failures += 1;
        }
        let keep = |l: u8| !full && l >= OVERLAP_LANE;
        for (lane, ops) in std::mem::take(&mut s.pending_replays) {
            if keep(lane) {
                s.pending_replays.push((lane, ops));
            } else {
                s.replay_ops(&ops);
            }
        }
        let (cnt, tag) = if full {
            (&mut s.finishes, "finish_ok")
        } else {
            (&mut s.work_finishes, "work_ok")
        };
        *cnt += 1;
        s.events.push(tag.into());
        for (ptr, len, lane) in std::mem::take(&mut s.in_flight) {
            if keep(lane) {
                s.in_flight.push((ptr, len, lane));
            } else {
                let obs = span_ref(&s.mem, ptr, len).to_vec();
                s.observed.push(obs);
            }
        }
        s.work_finished = s.queued;
        if full {
            s.finished = s.queued;
        }
        Ok(None)
    }
}
impl Launch for TinyDevice {
    type Kernel = TinyKernel;
    fn launch(
        &self,
        kernel: &TinyKernel,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared: u32,
        args: &mut KernelArgs,
    ) -> Result<(), GpuError> {
        let mut s = self.state();
        assert!(s.modules.contains(&kernel.0.1), "launched unloaded module");
        s.launched.push((grid.0, grid.1, block.0, shared));
        let l2 = std::mem::take(&mut s.next_l2);
        if l2 != (0, 0, 0, false) {
            s.launch_l2.push(l2);
        }
        if s.lanes {
            let l = s.lane;
            s.events.push(format!("launch:{l}"));
        }
        if s.launched.len() == s.fail_launch {
            return Err(GpuError::Cuda("injected launch failure".into()));
        }
        let (mut ptrs, mut vals) = (Vec::new(), Vec::new());
        for b in args.bound() {
            match b {
                Bound::Pointer(p) => {
                    ptrs.push(p);
                    if s.pinned.contains(&p) && s.mem[&p].len() >= 4 {
                        s.track(p, 4);
                    }
                }
                Bound::Bytes(bs) if bs.len() == 4 => {
                    vals.push(u32::from_le_bytes(bs.try_into().unwrap()))
                }
                Bound::Bytes(_) => {}
            }
        }
        let hand = (s.hand_job != 0 && ptrs.first() == Some(&s.hand_job) && ptrs.len() == 3)
            .then(|| HandOp(ptrs[0], ptrs[1], ptrs[2], vals[0] as usize, vals[1] != 0));
        let stamp = (ptrs.len() == 2 && vals.len() == 2 && ptrs[0] != s.hand_job)
            .then(|| StampOp(ptrs[0], ptrs[1], vals[0] as usize, vals[1]));
        if let Some((rp, rh, rs, _)) = &mut s.recording {
            rp.extend_from_slice(&ptrs);
            rh.extend(hand);
            rs.extend(stamp);
        } else if let Some(op) = hand {
            run_hand(&mut s.mem, op);
        } else if let Some(op) = stamp {
            let st = &mut *s;
            run_stamp(&mut st.mem, &mut st.stamp_clock, op);
        } else if let Some(sym) = kernel.0.2 {
            s.clock_us += 25.0;
            s.write_marks(sym);
        } else {
            s.clock_us += 10.0;
        }
        Ok(())
    }
}
macro_rules! tiny_dev {
    (
        assoc { $($afn:ident($($aa:ident: $aat:ty),*) -> $aret:ty { $($ae:tt)* };)* }
        get($gthis:ident, $gs:ident) { $($fn:ident($($a:ident: $at:ty),*) -> $ret:ty { $($e:tt)* };)* }
        set($sthis:ident, $ss:ident) { $($mfn:ident($($ma:ident: $mat:ty),*) -> $mret:ty { $($me:tt)* };)* }
    ) => {
        $(fn $afn($($aa: $aat),*) -> $aret { $($ae)* })*
        $(fn $fn(&$gthis, $($a: $at),*) -> $ret { let $gs = $gthis.state(); $($e)* })*
        $(fn $mfn(&$sthis, $($ma: $mat),*) -> $mret { let mut $ss = $sthis.state(); $($me)* })*
    };
}
impl Lanes for TinyDevice {
    tiny_dev! {
        assoc {}
        get(self, s) { active() -> u8 { s.lane }; }
        set(self, s) {
            select(l: u8) -> () { s.lane = l; s.events.push(format!("lane:{l}")); };
            record(l: u8, sl: usize) -> Result<(), GpuError> { s.events.push(format!("record:{l}:{sl}")); Ok(()) };
            wait(l: u8, sl: usize) -> Result<(), GpuError> { s.events.push(format!("wait:{l}:{sl}")); Ok(()) };
        }
    }
}
impl Graphs for TinyDevice {
    type Graph = TinyGraph;
    fn rebind(&self, g: &mut TinyGraph, r: &[(u64, u64, u64, usize)]) -> Result<bool, GpuError> {
        let mut s = self.state();
        if !s.rebind_graphs || s.fail_rebind {
            return Ok(false);
        }
        for p in &mut g.1.0 {
            if let Some(&(lo, _, d, _)) = r.iter().find(|&&(l, h, _, _)| *p >= l && *p < h) {
                *p = d + (*p - lo);
            }
        }
        s.rebinds += 1;
        Ok(true)
    }
    fn capture(
        &self,
        _: CaptureOpts<'_>,
        f: &mut dyn FnMut() -> Result<(), GpuError>,
    ) -> Result<TinyGraph, GpuError> {
        {
            let mut s = self.state();
            assert!(!s.grid_running, "capture while grid ran");
            if std::mem::take(&mut s.fail_capture) {
                s.events.push("capture_err".into());
                let msg = s.capture_msg.clone().unwrap_or("out of memory".into());
                return Err(GpuError::Cuda(msg));
            }
            s.recording = Some(Default::default());
        }
        let res = f();
        let mut s = self.state();
        let ops = s.recording.take().unwrap_or_default();
        res?;
        s.captures += 1;
        Ok(TinyGraph(self.0.clone(), ops))
    }
    tiny_dev! {
        assoc {}
        get(self, s) {
            recording() -> bool { s.recording.is_some() };
            can_rebind(_g: &TinyGraph, _s: &[(u64, u64)]) -> bool { s.rebind_graphs };
        }
        set(self, s) {
            replay(graph: &TinyGraph) -> Result<(), GpuError> { if s.defer_replays { let l = s.lane; s.pending_replays.push((l, graph.1.clone())); } else { s.replay_ops(&graph.1); } Ok(()) };
            replay_chunks(g: &TinyGraph, ch: (usize, usize)) -> Result<(), GpuError> { s.last_chunks = Some(ch); drop(s); self.replay(g) };
        }
    }
}
impl Hints for TinyDevice {
    tiny_dev! {
        assoc {}
        get(self, s) { overlap(_on: bool) -> () { drop(s); }; }
        set(self, s) {
            launch_l2(l2: (u64, usize, usize, bool)) -> () { s.next_l2 = l2; };
            persist_l2(l2: (u64, usize, usize), f: &mut dyn FnMut()) -> Result<(), GpuError> { s.l2.push(l2); drop(s); f(); Ok(()) };
        }
    }
}
impl Device for TinyDevice {
    type Kernel = TinyKernel;
    type Graph = TinyGraph;
    const BACKEND: Backend = Backend::Cuda;
    fn compile_with(&self, src: &str, entry: &str, flags: &[&str]) -> Result<TinyKernel, GpuError> {
        let mut s = self.state();
        assert!(!s.grid_running, "compile while grid ran");
        s.compiles += 1;
        s.next_mod += 1;
        let id = s.next_mod;
        s.modules.insert(id);
        let marked = src.starts_with(marks::ON) && entry != "tessera_stamp";
        let owned = flags.iter().map(|f| (*f).to_string()).collect();
        s.compiled.push((entry.to_string(), owned, marked));
        let sym = marked.then(|| {
            let at = 0xF000_0000 + id * 8;
            s.globals.insert(at, 0);
            at
        });
        Ok(TinyKernel(Arc::new(TinyModule(self.0.clone(), id, sym))))
    }
    fn upload(&self, ptr: u64, bytes: &[u8]) -> Result<(), GpuError> {
        let mut s = self.state();
        assert!(!s.gated, "upload while gated");
        s.uploads += 1;
        s.events.push(format!("upload:{ptr:#x}:{}", bytes.len()));
        if s.uploads == s.fail_upload {
            return Err(GpuError::Cuda("injected upload failure".into()));
        }
        if let Some(slot) = s.globals.get_mut(&ptr) {
            *slot = u64::from_ne_bytes(bytes.try_into().unwrap());
            return Ok(());
        }
        span_mut(&mut s.mem, ptr, bytes.len()).copy_from_slice(bytes);
        Ok(())
    }
    tiny_dev! {
        assoc {
            caches() -> &'static Caches<Self> { static CACHE: Caches<TinyDevice> = Caches::new(); &CACHE };
            error(msg: String) -> GpuError { GpuError::Cuda(msg) };
            open() -> Result<Self, GpuError> { Ok(Self(Arc::new(Mutex::new(MockState { next_ptr: 0x10_0000, ..Default::default() })))) };
        }
        get(self, s) {
            compile(src: &str, entry: &str) -> Result<TinyKernel, GpuError> { drop(s); self.compile_with(src, entry, &[]) };
            global(k: &TinyKernel, n: &str) -> Result<Option<u64>, GpuError> { drop(s); Ok((n == "tessera_marks").then_some(k.0.2).flatten()) };
            unified() -> bool { s.unified };
            graphs() -> Option<&dyn Graphs<Graph = TinyGraph>> { (!s.lanes).then_some(self) };
            hints() -> Option<&dyn Hints> { drop(s); Some(self) };
            lanes() -> Option<&dyn Lanes> { s.lanes.then_some(self) };
            finished_ticket() -> u64 { s.finished };
            finished_work_ticket() -> u64 { s.work_finished };
            drain_failures() -> u64 { s.drain_failures };
            thread_local_queue() -> bool { s.local_queue };
            register(host: *mut u8, _size: usize) -> Result<u64, GpuError> { drop(s); Ok(host as u64) };
            finish() -> Result<Option<f64>, GpuError> { drop(s); self.sync_lanes(true) };
            finish_work() -> Result<Option<f64>, GpuError> { drop(s); self.sync_lanes(false) };
            platform() -> Platform { let (i, m) = (s.integrated, s.memory); drop(s); let mut p = Platform::assumed(Limits::assumed()); p.integrated = i; p.memory = m; p };
            name() -> String { drop(s); "tiny".into() };
            stats(_k: &TinyKernel) -> Option<KernelStats> { let (regs, shared_bytes) = s.fixed_stats.map_or((32, 1024), |(r, sh, _)| (r, sh)); Some(KernelStats { regs, shared_bytes, local_bytes: 0, max_threads: 512 }) };
        }
        set(self, s) {
            resident(_k: &TinyKernel, threads: u32, shared: u32) -> Result<u32, GpuError> { s.attr_calls.push((threads, shared)); let d = (98_304 / 1024u32.saturating_add(shared).max(1)).clamp(1, 6); Ok(s.fixed_stats.map_or(d, |(_, _, cta)| cta)) };
            free(ptr: u64) -> () { assert!(!s.grid_running, "free while grid ran"); assert!(s.mem.remove(&ptr).is_some(), "double free {ptr:#x}"); s.frees += 1; s.events.push(format!("free:{ptr:#x}")); };
            unpin(ptr: u64) -> () { assert!(!s.grid_running, "unpin while grid ran"); if s.pinned.remove(&ptr) { s.mem.remove(&ptr); s.unpins += 1; } };
            mapped(ptr: u64, size: usize) -> Option<std::ptr::NonNull<u8>> { let b = s.mapped.then(|| s.mem.get_mut(&ptr)).flatten()?; std::ptr::NonNull::new((size <= b.len()).then_some(b.as_mut_ptr())?) };
            zero(ptr: u64, len: usize) -> Result<(), GpuError> { assert!(!s.gated, "zero while gated"); assert!(!s.grid_running, "zero while grid ran"); if s.use_stamps { s.clock_us += 2.0; } span_mut(&mut s.mem, ptr, len).fill(0); Ok(()) };
            download(ptr: u64, bytes: &mut [u8]) -> Result<(), GpuError> { assert!(!s.gated, "download while gated"); s.downloads += 1; if s.use_stamps { s.clock_us += 50.0; } bytes.copy_from_slice(span_ref(&s.mem, ptr, bytes.len())); Ok(()) };
            copy_d2d(dst: u64, src: u64, size: usize) -> Result<(), GpuError> { if size == 0 || dst == src { return Ok(()); } s.d2d_copies += 1; s.track(dst, size); let data = span_ref(&s.mem, src, size).to_vec(); span_mut(&mut s.mem, dst, size).copy_from_slice(&data); Ok(()) };
            pin(size: usize) -> Result<(u64, u64), GpuError> { assert!(!s.grid_running, "pin while grid ran"); if s.max_pin > 0 && size > s.max_pin { return Err(GpuError::Cuda("pinned limit".into())); } let mut buf = vec![0u8; size.max(1)]; let ptr = buf.as_mut_ptr() as u64; s.mem.insert(ptr, buf); s.pinned.insert(ptr); s.pins += 1; s.peak_pins = s.peak_pins.max(s.pinned.len()); Ok((ptr, ptr)) };
            alloc(size: usize) -> Result<u64, GpuError> { assert!(!s.grid_running, "alloc while grid ran"); if std::mem::take(&mut s.fail_alloc) { return Err(GpuError::Cuda("out of memory".into())); } let ptr = s.next_ptr; s.next_ptr += (size.max(4096) as u64).next_multiple_of(4096) + 4096; s.mem.insert(ptr, vec![0u8; size.max(1)]); s.allocs += 1; s.events.push(format!("alloc:{ptr:#x}")); Ok(ptr) };
            stamp() -> Result<bool, GpuError> { if s.use_stamps { let t = s.clock_us * 1e-6; s.stamps.push(t); } Ok(s.use_stamps) };
            stamps() -> Result<Vec<f64>, GpuError> { assert!(!s.gated, "stamps while gated"); Ok(std::mem::take(&mut s.stamps).windows(2).map(|w| w[1] - w[0]).collect()) };
            gate() -> Result<bool, GpuError> { s.gated |= s.use_stamps; Ok(s.use_stamps) };
            release() -> () { s.gated = false; };
            note_queued() -> u64 { if s.lanes { s.queued += 1; s.queued } else { u64::MAX } };
        }
    }
    fn queue_upload(&self, ptr: u64, pinned: &[u8]) -> Result<(), GpuError> {
        let mut s = self.state();
        assert!(!s.gated, "queue_upload while gated");
        s.queued_uploads += 1;
        s.events
            .push(format!("queue_upload:{ptr:#x}:{}", pinned.len()));
        if s.queued_uploads == s.fail_queue {
            return Err(GpuError::Cuda("injected queue failure".into()));
        }
        if let Some((_, _, _, uploads)) = &mut s.recording {
            uploads.push((ptr, pinned.as_ptr() as u64, pinned.len()));
            return Ok(());
        }
        s.track(pinned.as_ptr() as u64, pinned.len());
        if !s.drop_q {
            span_mut(&mut s.mem, ptr, pinned.len()).copy_from_slice(pinned);
        }
        Ok(())
    }
}
#[derive(Default)]
pub struct SumLog {
    pub starts: usize,
    pub stops: usize,
    pub checks: usize,
    pub timed: bool,
}
pub struct MockSum {
    ctx: &'static TinyDevice,
    hand_kernel: TinyKernel,
    job: u64,
    capturable: bool,
    allow_gather: bool,
    running: bool,
    timed: bool,
    log: Arc<Mutex<SumLog>>,
    pub fail_pause: Arc<Mutex<VecDeque<bool>>>,
    pub check_finishes: bool,
    pub fail_check_finish: Arc<Mutex<bool>>,
}
impl MockSum {
    pub fn new(ctx: &'static TinyDevice, cap: bool, gath: bool) -> (Self, Arc<Mutex<SumLog>>, u64) {
        let (hand_kernel, job) = (ctx.compile("", "hand").unwrap(), ctx.alloc(64).unwrap());
        ctx.state().hand_job = job;
        let log: Arc<Mutex<SumLog>> = Arc::default();
        let sum = Self {
            ctx,
            hand_kernel,
            job,
            capturable: cap,
            allow_gather: gath,
            running: false,
            timed: false,
            log: Arc::clone(&log),
            fail_pause: Arc::default(),
            check_finishes: false,
            fail_check_finish: Arc::default(),
        };
        (sum, log, job)
    }
    fn start(&mut self) {
        if !std::mem::replace(&mut self.running, true) {
            self.ctx.state().grid_running = true;
            self.log.lock().unwrap().starts += 1;
        }
    }
    fn stop(&mut self) {
        if std::mem::take(&mut self.running) {
            let _ = self.hand(self.job, self.job, 0, false);
            self.ctx.state().grid_running = false;
            self.log.lock().unwrap().stops += 1;
        }
    }
    fn hand(&self, from: u64, to: u64, len: usize, gather: bool) -> Result<(), RunError> {
        let mut a = KernelArgs::new();
        a.device_ptr(self.job).device_ptr(from).device_ptr(to);
        a.u32(len as u32).u32(u32::from(gather));
        self.ctx
            .launch(&self.hand_kernel, (1, 1, 1), (1, 1, 1), 0, &mut a)?;
        Ok(())
    }
}
impl Drop for MockSum {
    fn drop(&mut self) {
        self.stop();
    }
}
impl Sum for MockSum {
    fn sum(&mut self, from: u64, to: u64, len: usize, _: DType) -> Result<(), RunError> {
        if len == 0 || !self.ctx.capturing() {
            self.start();
        }
        if len > 0 {
            self.hand(from, to, len, false)?;
        }
        Ok(())
    }
    fn gather(&mut self, a: u64, b: u64, n: usize, _: usize, _: usize) -> Result<bool, RunError> {
        if !self.allow_gather {
            return Ok(false);
        }
        if !self.ctx.capturing() {
            self.start();
        }
        self.hand(a, b, n, true).map(|()| true)
    }
    fn capturable(&self) -> bool {
        self.capturable
    }
    fn pause(&mut self) -> Result<(), RunError> {
        if self.fail_pause.lock().unwrap().pop_front() == Some(true) {
            self.ctx.state().events.push("pause_err".into());
            return Err(RunError::Grid("pause failed".into()));
        }
        self.stop();
        self.ctx.state().events.push("pause_ok".into());
        Ok(())
    }
    fn check(&mut self) -> Result<(), RunError> {
        self.log.lock().unwrap().checks += 1;
        if self.check_finishes {
            if std::mem::take(&mut *self.fail_check_finish.lock().unwrap()) {
                self.ctx.state().fail_finish = 1;
            }
            self.ctx.finish()?;
        }
        Ok(())
    }
    fn timing(&mut self, on: bool) {
        (self.timed, self.log.lock().unwrap().timed) = (on, on);
    }
    fn spent(&mut self) -> Result<Option<[f64; 2]>, RunError> {
        Ok(self.timed.then_some([0.001, 0.002]))
    }
}
pub struct CountTransport(pub Arc<Mutex<usize>>);
impl Transport for CountTransport {
    fn rank(&self) -> u32 {
        0
    }
    fn ranks(&self) -> u32 {
        2
    }
    fn exchange(&mut self, mine: &[u8]) -> Result<Vec<Vec<u8>>, CommError> {
        *self.0.lock().unwrap() += 1;
        Ok(vec![mine.to_vec(), mine.to_vec()])
    }
}
pub fn step_of(lane: u8, kernel: KernelRef, reads: Vec<Slot>, write: Slot) -> Step {
    let mut s = Step::new(kernel, "test", reads, write);
    s.lane = lane;
    s
}
pub fn settings(kernels: Option<PathBuf>) -> Settings {
    let mut s = host();
    (s.memory, s.kernels) = (Memory::Off, kernels);
    s
}
/// Weight streaming under a `memory` byte budget.
pub(crate) fn stream_settings(memory: u64, staging: bool) -> Settings {
    let mut s = Settings::default();
    (s.memory, s.weight_streaming, s.weight_staging) = (Memory::Bytes(memory), true, staging);
    s
}
pub fn held(r: &dyn Run, slot: Slot, at: usize) -> Vec<u8> {
    let mut out = vec![0u8; 256];
    r.held().download(slot, at, &mut out).unwrap();
    out
}
pub fn graphed(graphs: bool) -> Launching {
    Launching { graphs, pdl: false }
}
pub fn make_plan(buffers: Vec<usize>, steps: Vec<Step>) -> Plan {
    let mut p = Plan::default();
    (p.id, p.zones, p.buffers, p.steps) = (Plan::fresh(), vec![0; buffers.len()], buffers, steps);
    p
}
/// A resident kernel without scratch or lanes.
pub fn resident(threads: u32, shared: u32) -> Resident {
    Resident {
        threads,
        shared,
        scratch: 0,
        lanes: vec![],
    }
}
type Ranked = (tessera_run_rank::Rank<CountTransport>, Arc<Mutex<usize>>);
/// A rank over `dev` with grid `g`, and its exchanges.
pub(crate) fn rank_over(dev: crate::device::Runner<TinyDevice>, g: Option<Box<dyn Sum>>) -> Ranked {
    let ex = Arc::new(Mutex::new(0));
    let rk = tessera_run_rank::Rank::with_runner(Box::new(dev), CountTransport(ex.clone()));
    (rk.unwrap().with_grid(g).unwrap(), ex)
}
pub fn rank_on(p: Plan, k: Option<PathBuf>, g: Option<Box<dyn Sum>>) -> Ranked {
    let (mut rk, ex) = rank_over(crate::device::Runner::new(p, &settings(k)).unwrap(), g);
    rk.launching(graphed(true));
    (rk, ex)
}
pub fn open_runner_with(plan: Plan, graphs: bool, k: Option<PathBuf>) -> Box<dyn Run> {
    let mut r = crate::testing::device::<TinyDevice>(plan, &settings(k)).unwrap();
    r.launching(graphed(graphs));
    r
}
pub fn open_runner(plan: Plan, graphs: bool) -> Box<dyn Run> {
    open_runner_with(plan, graphs, None)
}
static LOCK: Mutex<()> = Mutex::new(());
pub fn lock_ctx() -> (MutexGuard<'static, ()>, &'static TinyDevice) {
    let g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = cached_context::<TinyDevice>().unwrap();
    ctx.reset();
    (g, ctx)
}
type ReplacedLog = Arc<Mutex<Vec<(String, Option<String>)>>>;
/// A grid that counts opens and launches, and logs replaces.
#[derive(Default)]
pub(crate) struct NoopGrid {
    pub(crate) opens: Arc<AtomicUsize>,
    pub(crate) fail_at: Arc<AtomicUsize>,
    pub(crate) launches: Arc<Mutex<usize>>,
    pub(crate) replaced: ReplacedLog,
    pub(crate) finish: Option<&'static TinyDevice>,
}
/// A grid that finishes `ctx` on each launch.
pub(crate) fn finishing(ctx: &'static TinyDevice) -> Box<NoopGrid> {
    Box::new(NoopGrid {
        finish: Some(ctx),
        ..NoopGrid::default()
    })
}
impl Grid for NoopGrid {
    fn open(&mut self, _: &KernelRef, _: Layout) -> Result<(), RunError> {
        let n = self.opens.fetch_add(1, SeqCst) + 1;
        if self.fail_at.load(SeqCst) == n {
            return Err(RunError::Gpu(GpuError::Gpu("injected open fail")));
        }
        Ok(())
    }
    fn launch(
        &mut self,
        _: &KernelRef,
        _: &[Item],
        _: &[KeptDesc],
        _: &[u32],
    ) -> Result<(), RunError> {
        *self.launches.lock().unwrap() += 1;
        self.finish
            .map_or(Ok(()), |d| d.finish().map(|_| ()).map_err(RunError::from))
    }
    fn replace(&mut self, entry: &str, source: Option<String>) {
        self.replaced.lock().unwrap().push((entry.into(), source));
    }
}
