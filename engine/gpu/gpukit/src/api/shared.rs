//! Shared `Api` method bodies for CUDA and ROCm backends.

/// The `Api` methods both backends share. Use inside `impl Api`.
macro_rules! shared_api {
    (
        context: $ctx:ty,
        error: $error:path,
        check: $check:path,
        synchronize: ($sync:ident, $sync_label:literal),
        begin_capture: ($begin:ident, $begin_label:literal, $mode:expr),
        end_capture: ($end:ident, $end_label:literal),
        replay: ($replay:ident, $replay_label:literal),
        unload: ($module:ident, $exec:ident, $graph:ident, $stream:ident),
        events: ($event:ident, $record:ident, $wait_ev:ident, $elapsed:ident, $unevent:ident),
        global: $global:ident,
        load: ($load:ident, $load_label:literal),
        function: ($func:ident, $func_label:literal),
        alloc: ($alloc:ident, $alloc_label:literal),
        free: $free:ident,
        free_memory: ($info:ident, $info_label:literal),
        host_alloc: (
            $host:ident, $host_label:literal, $flags:expr,
            $map:ident, $map_label:literal
        ),
        host_free: $host_free:ident,
        register: ($reg:ident, $reg_label:literal, $reg_flags:expr, $unreg:ident),
        ipc: (
            $ipc_get:ident, $ipc_get_label:literal,
            $ipc_open:ident, $ipc_open_label:literal, $ipc_flags:expr,
            $ipc_close:ident
        ),
        occupancy: ($occ:ident, $occ_label:literal),
        func_attr: ($func_attr:ident, $func_attr_label:literal),
        zero: ($zero:ident, $zero_label:literal),
        streams: (
            $st:ident, $st_label:literal,
            $st_prio:ident, $st_prio_label:literal,
            $prio_range:ident, $st_flags:expr
        ) $(,)?
    ) => {
        fn error(msg: String) -> $crate::Error {
            $error(msg)
        }

        fn describe(ctx: &$ctx) -> $crate::Platform {
            ctx.platform()
        }

        fn open() -> Result<$ctx, $crate::Error> {
            <$ctx>::new($crate::api::ContextConfig {
                device_ordinal: $crate::device::ordinal(),
            })
        }

        fn caches() -> &'static $crate::device::Caches<$ctx> {
            static CACHES: $crate::device::Caches<$ctx> = $crate::device::Caches::new();
            &CACHES
        }

        fn capturing() -> &'static ::std::thread::LocalKey<::std::cell::Cell<$crate::api::Handle>> {
            ::std::thread_local! {
                static CAPTURING: ::std::cell::Cell<$crate::api::Handle> =
                    const { ::std::cell::Cell::new(::std::ptr::null_mut()) };
            }
            &CAPTURING
        }

        fn active_lane() -> &'static ::std::thread::LocalKey<::std::cell::Cell<u8>> {
            ::std::thread_local! {
                static LANE: ::std::cell::Cell<u8> = const { ::std::cell::Cell::new(0) };
            }
            &LANE
        }

        fn check(&self, code: ::std::ffi::c_int, what: &str) -> Result<(), $crate::Error> {
            $check(self, code, what)
        }

        fn wait(&self, stream: $crate::api::Handle) -> Result<(), $crate::Error> {
            self.check(unsafe { (self.$sync)(stream) }, $sync_label)
        }

        fn stream(&self) -> Result<$crate::api::Handle, $crate::Error> {
            self.out($st_label, |s| unsafe { (self.$st)(s, $st_flags) })
        }

        fn stream_high(&self) -> Result<$crate::api::Handle, $crate::Error> {
            let (mut least, mut greatest) = (0, 0);
            if unsafe { (self.$prio_range)(&mut least, &mut greatest) } != 0 {
                return self.stream();
            }
            self.out($st_prio_label, |s| unsafe {
                (self.$st_prio)(s, $st_flags, greatest)
            })
        }

        fn begin_capture(&self, stream: $crate::api::Handle) -> Result<(), $crate::Error> {
            self.check(unsafe { (self.$begin)(stream, $mode) }, $begin_label)
        }

        fn end_capture(
            &self,
            s: $crate::api::Handle,
            g: &mut $crate::api::Handle,
        ) -> Result<(), $crate::Error> {
            self.check(unsafe { (self.$end)(s, g) }, $end_label)
        }

        fn replay(
            &self,
            e: $crate::api::Handle,
            s: $crate::api::Handle,
        ) -> Result<(), $crate::Error> {
            self.check(unsafe { (self.$replay)(e, s) }, $replay_label)
        }

        fn destroy(&self, kind: $crate::api::Kind, handle: $crate::api::Handle) {
            let free = match kind {
                $crate::api::Kind::Module => self.$module,
                $crate::api::Kind::Exec => self.$exec,
                $crate::api::Kind::Graph => self.$graph,
                $crate::api::Kind::Stream => self.$stream,
                $crate::api::Kind::Event => self.$unevent,
            };
            unsafe { free(handle) };
        }

        fn load(&self, image: &[u8]) -> Result<$crate::api::Handle, $crate::Error> {
            self.out($load_label, |m| unsafe {
                (self.$load)(m, image.as_ptr().cast())
            })
        }

        fn function(
            &self,
            m: $crate::api::Handle,
            n: &::std::ffi::CStr,
        ) -> Result<$crate::api::Handle, $crate::Error> {
            self.out($func_label, |f| unsafe { (self.$func)(f, m, n.as_ptr()) })
        }

        fn alloc(&self, size: usize) -> Result<u64, $crate::Error> {
            let mut ptr = 0;
            self.check(unsafe { (self.$alloc)(&mut ptr, size) }, $alloc_label)?;
            Ok(ptr)
        }

        fn free(&self, ptr: u64) {
            unsafe { (self.$free)(ptr) };
        }

        fn free_memory(&self) -> Result<u64, $crate::Error> {
            let (mut free, mut total) = (0, 0);
            self.check(unsafe { (self.$info)(&mut free, &mut total) }, $info_label)?;
            Ok(free as u64)
        }

        fn host_alloc(&self, size: usize) -> Result<(u64, u64), $crate::Error> {
            let (mut host, mut dev) = (::std::ptr::null_mut(), 0);
            self.check(
                unsafe { (self.$host)(&mut host, size, $flags) },
                $host_label,
            )?;
            self.check(unsafe { (self.$map)(&mut dev, host, 0) }, $map_label)
                .inspect_err(|_| self.host_free(host as u64))?;
            Ok((host as u64, dev))
        }

        fn host_free(&self, host: u64) {
            unsafe { (self.$host_free)(host as *mut ::std::ffi::c_void) };
        }

        fn zero(&self, ptr: u64, size: usize) -> Result<(), $crate::Error> {
            self.check(unsafe { (self.$zero)(ptr, 0, size) }, $zero_label)
        }

        fn register(
            &self,
            host: *mut ::std::ffi::c_void,
            size: usize,
        ) -> Result<u64, $crate::Error> {
            let mut dev = 0;
            self.check(unsafe { (self.$reg)(host, size, $reg_flags) }, $reg_label)?;
            self.check(unsafe { (self.$map)(&mut dev, host, 0) }, $map_label)
                .inspect_err(|_| self.unregister(host))?;
            Ok(dev)
        }

        fn unregister(&self, host: *mut ::std::ffi::c_void) {
            unsafe { (self.$unreg)(host) };
        }

        fn ipc_export(&self, ptr: u64) -> Result<$crate::device::IpcHandle, $crate::Error> {
            let mut handle = $crate::device::IpcHandle([0; 64]);
            self.check(unsafe { (self.$ipc_get)(&mut handle, ptr) }, $ipc_get_label)?;
            Ok(handle)
        }

        fn ipc_open(&self, handle: $crate::device::IpcHandle) -> Result<u64, $crate::Error> {
            let mut ptr = 0;
            self.check(
                unsafe { (self.$ipc_open)(&mut ptr, handle, $ipc_flags) },
                $ipc_open_label,
            )?;
            Ok(ptr)
        }

        fn ipc_close(&self, ptr: u64) {
            unsafe { (self.$ipc_close)(ptr) };
        }

        fn occupancy(&self, k: $crate::api::Handle, t: u32, sh: u32) -> Result<u32, $crate::Error> {
            let blocks = self.int($occ_label, |n| unsafe {
                (self.$occ)(n, k, t as ::std::ffi::c_int, sh as usize)
            })?;
            Ok(blocks.max(0) as u32)
        }

        fn stats(&self, kernel: $crate::api::Handle) -> Option<$crate::device::KernelStats> {
            let attr = |which: ::std::ffi::c_int| {
                self.int($func_attr_label, |v| unsafe {
                    (self.$func_attr)(v, which, kernel)
                })
                .ok()
                .map(|v| v.max(0) as u32)
            };
            // CUDA and HIP share function attribute codes.
            Some($crate::device::KernelStats {
                regs: attr(4)?,
                shared_bytes: attr(1)?,
                local_bytes: attr(3)?,
                max_threads: attr(0)?,
            })
        }

        fn event(&self) -> Result<$crate::api::Handle, $crate::Error> {
            let event = self.out(stringify!($event), |e| unsafe { (self.$event)(e, 0) })?;
            self.check(
                unsafe { (self.$record)(event, ::std::ptr::null_mut()) },
                stringify!($record),
            )?;
            Ok(event)
        }

        fn sync_event(&self) -> Result<$crate::api::Handle, $crate::Error> {
            self.out(stringify!($event), |e| unsafe { (self.$event)(e, 2) })
        }

        fn record_event(
            &self,
            e: $crate::api::Handle,
            s: $crate::api::Handle,
        ) -> Result<(), $crate::Error> {
            self.check(unsafe { (self.$record)(e, s) }, stringify!($record))
        }

        fn wait_event(
            &self,
            s: $crate::api::Handle,
            e: $crate::api::Handle,
        ) -> Result<(), $crate::Error> {
            self.check(unsafe { (self.$wait_ev)(s, e, 0) }, stringify!($wait_ev))
        }

        fn global(&self, module: $crate::api::Handle, name: &::std::ffi::CStr) -> Option<u64> {
            let (mut at, mut size) = (0, 0);
            let rc = unsafe { (self.$global)(&mut at, &mut size, module, name.as_ptr()) };
            self.check(rc, stringify!($global)).ok().map(|_| at)
        }

        fn elapsed(
            &self,
            from: $crate::api::Handle,
            to: $crate::api::Handle,
        ) -> Result<f32, $crate::Error> {
            let mut ms = 0.0;
            self.check(
                unsafe { (self.$elapsed)(&mut ms, from, to) },
                stringify!($elapsed),
            )?;
            Ok(ms)
        }
    };
}
pub(crate) use shared_api;

use super::{Api, Context, Handle, Kernel, Kind, lock_mut};
use crate::Error;
use crate::backend::Backend;
use crate::device::{Caches, Device, Ipc, IpcHandle, KernelStats, Lanes, OVERLAP_LANE};
use crate::platform::Platform;
use std::cell::Cell;

macro_rules! forward_device {
    (
        assoc { $($afn:ident($($aa:ident: $aat:ty),*) -> $aret:ty { $($ae:tt)* };)* }
        $this:ident { $($sfn:ident($($sa:ident: $sat:ty),*) -> $sret:ty { $($se:tt)* };)* }
    ) => {
        $(fn $afn($($aa: $aat),*) -> $aret { $($ae)* })*
        $(fn $sfn(&$this, $($sa: $sat),*) -> $sret { $($se)* })*
    };
}

impl<A: Api> Ipc for Context<A> {
    fn export(&self, ptr: u64) -> Result<IpcHandle, Error> {
        self.locked(|a| a.ipc_export(ptr))
    }

    fn import(&self, handle: IpcHandle) -> Result<u64, Error> {
        self.locked(|a| a.ipc_open(handle))
    }

    fn unmap(&self, ptr: u64) {
        self.with_current(|a| a.ipc_close(ptr));
    }
}

impl<A: Api> Lanes for Context<A> {
    fn select(&self, lane: u8) {
        A::active_lane().with(|c| c.set(lane));
    }

    fn active(&self) -> u8 {
        A::active_lane().with(Cell::get)
    }

    fn record(&self, lane: u8, slot: usize) -> Result<(), Error> {
        self.locked(|a| a.record_event(self.event_of(a, slot)?, self.stream_of(a, lane)?))
    }

    fn wait(&self, lane: u8, slot: usize) -> Result<(), Error> {
        self.locked(|a| a.wait_event(self.stream_of(a, lane)?, self.event_of(a, slot)?))
    }
}

impl<A: Api> Device for Context<A> {
    type Kernel = Kernel<A>;
    type Graph = Graph<A>;

    const BACKEND: Backend = A::BACKEND;

    forward_device! {
        assoc {
            open() -> Result<Self, Error> { A::open() };
            error(msg: String) -> Error { A::error(msg) };
            caches() -> &'static Caches<Self> { A::caches() };
        }
        self {
            name() -> String { self.0.name.clone() };
            platform() -> Platform { A::describe(self) };
            finish() -> Result<Option<f64>, Error> { self.synchronize()?; Ok(None) };
            finish_work() -> Result<Option<f64>, Error> { self.synchronize_work()?; Ok(None) };
            finished_ticket() -> u64 { self.0.finished.load(std::sync::atomic::Ordering::Acquire) };
            finished_work_ticket() -> u64 { self.0.work_finished.load(std::sync::atomic::Ordering::Acquire) };
            drain_failures() -> u64 { Context::drain_failures(self) };
            stamp() -> Result<bool, Error> { Context::stamp(self).map(|_| true) };
            stamps() -> Result<Vec<f64>, Error> { Context::stamps(self) };
            gate() -> Result<bool, Error> { Context::gate(self).map(|_| true) };
            global(kernel: &Kernel<A>, name: &str) -> Result<Option<u64>, Error> { Context::global(self, kernel, name) };
            ticks() -> f64 { A::ticks(self) };
            release() -> () { if let Some(g) = self.0.gate.lock().unwrap_or_else(|e| e.into_inner()).as_ref() { g.open(); } };
            programmatic(on: bool) -> () { A::programmatic(on); };
            launch_l2(l2: (u64, usize, usize, bool)) -> () { A::launch_l2(l2); };
            pin(size: usize) -> Result<(u64, u64), Error> { Context::pin(self, size) };
            pin_fallback(size: usize) -> Result<(u64, u64), Error> { Context::pin_fallback(self, size) };
            unpin(host: u64) -> () { Context::unpin(self, host); };
            numa_node() -> Option<u32> { self.0.numa_node };
            bind_numa() -> () { if let Some(n) = self.0.numa_node { crate::numa::bind_cpu(n); } };
            register(host: *mut u8, size: usize) -> Result<u64, Error> { self.locked(|a| a.register(host.cast(), size)) };
            unregister(host: *mut u8) -> () { self.with_current(|a| a.unregister(host.cast())) };
            ipc() -> Option<&dyn Ipc> { Some(self) };
            resident(kernel: &Kernel<A>, threads: u32, shared: u32) -> Result<u32, Error> { Context::resident(self, kernel, threads, shared) };
            stats(kernel: &Kernel<A>) -> Option<KernelStats> { self.locked(|a| Ok(a.stats(kernel.raw))).ok().flatten() };
            graphs() -> bool { true };
            lanes() -> Option<&dyn Lanes> { Some(self) };
            queue_upload(ptr: u64, bytes: &[u8]) -> Result<(), Error> { self.locked(|a| { a.on_write(&self.0.own, ptr, bytes.len()); a.upload_async(ptr, bytes, self.stream_of(a, self.active_lane())?) }) };
            queue_zero(ptr: u64, size: usize) -> Result<(), Error> { if size == 0 { return Ok(()); } self.locked(|a| { a.on_write(&self.0.own, ptr, size); a.zero_async(ptr, size, self.stream_of(a, self.active_lane())?) }) };
            queue_download(ptr: u64, bytes: &mut [u8]) -> Result<(), Error> { self.locked(|a| a.download_async(ptr, bytes, self.stream_of(a, self.active_lane())?)) };
            capturing() -> bool { !A::capturing().with(Cell::get).is_null() };
            can_rebind_graph(graph: &Graph<A>, spans: &[(u64, u64)]) -> bool { Context::can_rebind_graph(self, graph, spans) };
            rebind_graph(graph: &mut Graph<A>, remaps: &[super::Remap]) -> Result<bool, Error> { Context::rebind_graph(self, graph, remaps) };
            replay(graph: &Graph<A>) -> Result<(), Error> { Context::replay(self, graph) };
            attic_bytes(ptr: u64) -> u64 { self.0.api.attic_bytes(&self.0.own, ptr) };
            download(ptr: u64, bytes: &mut [u8]) -> Result<(), Error> { self.locked(|a| a.download(ptr, bytes)) };
            compile(source: &str, entry: &str) -> Result<Kernel<A>, Error> { self.compile_kernel(source, entry) };
            image_cached(source: &str, entry: &str) -> bool { A::cached(self, entry, source) };
            compile_with(source: &str, entry: &str, flags: &[&str]) -> Result<Kernel<A>, Error> { self.compile_kernel_with(source, entry, flags) };
            unified() -> bool { let p = A::describe(self); p.integrated && p.row.is_some_and(|r| r.pinned) };
            alloc(size: usize) -> Result<u64, Error> { self.locked(|a| { let p = a.alloc(size)?; a.on_alloc(&self.0.own, p, size); Ok(p) }) };
            alloc_kept(size: usize) -> Result<u64, Error> { self.locked(|a| { let p = a.alloc_kept(&self.0.own, self.0.device, size)?; a.on_alloc(&self.0.own, p, size); Ok(p) }) };
            free_memory() -> Option<u64> { (!A::describe(self).integrated).then(|| self.locked(|a| a.free_memory()).ok()).flatten() };
            free(ptr: u64) -> () { self.with_current(|a| a.free_ptr(&self.0.own, self.0.device, ptr)) };
            upload(ptr: u64, bytes: &[u8]) -> Result<(), Error> { self.locked(|a| { a.on_write(&self.0.own, ptr, bytes.len()); a.upload(ptr, bytes) }) };
            zero(ptr: u64, size: usize) -> Result<(), Error> { self.locked(|a| { a.on_write(&self.0.own, ptr, size); a.zero(ptr, size) }) };
        }
    }

    fn note_queued(&self) -> u64 {
        use std::sync::atomic::Ordering;
        self.0
            .queued
            .try_update(Ordering::AcqRel, Ordering::Acquire, |v| {
                Some(v.saturating_add(1))
            })
            .map_or(u64::MAX, |v| v.saturating_add(1))
    }

    fn with_l2_persist<T, E: From<Error>>(
        &self,
        l2: (u64, usize, usize),
        f: impl FnOnce() -> Result<T, E>,
    ) -> Result<T, E> {
        if self.active_lane() != 0 {
            return f();
        }
        let _l2 = self.lock_l2();
        self.set_l2_persist(l2).map_err(E::from)?;
        f()
    }

    fn capture<E: From<Error>>(
        &self,
        record: impl FnOnce() -> Result<(), E>,
    ) -> Result<Graph<A>, E> {
        self.capture_l2_tracked((0, 0, 0), &[], record)
    }

    fn capture_l2<E: From<Error>>(
        &self,
        l2: (u64, usize, usize),
        record: impl FnOnce() -> Result<(), E>,
    ) -> Result<Graph<A>, E> {
        self.capture_l2_tracked(l2, &[], record)
    }

    fn capture_l2_tracked<E: From<Error>>(
        &self,
        l2: (u64, usize, usize),
        track: &[(u64, u64)],
        record: impl FnOnce() -> Result<(), E>,
    ) -> Result<Graph<A>, E> {
        let (_l2, _hold, api) = (self.lock_l2(), self.hold(), self.0.api);
        self.set_current()?;
        let z = (0, 0, 0);
        let eff_l2 = if l2.0 == 0 || l2.1 == 0 || l2.2 == 0 {
            z
        } else {
            l2
        };
        let (cached, prev_l2) = std::mem::take(&mut *lock_mut(&self.0.capture_stream));
        let (stream, apply_l2) = match (cached as Handle, prev_l2 == eff_l2) {
            (s, true) if !s.is_null() => (s, false),
            (s, false) if !s.is_null() && eff_l2 != z => (s, true),
            (s, _) => {
                (!s.is_null()).then(|| api.destroy(Kind::Stream, s));
                (api.stream()?, eff_l2 != z)
            }
        };
        let mut guard = CaptureGuard::new(api, stream);
        if apply_l2 {
            api.apply_capture_l2_persist(&self.0.own, guard.stream, eff_l2)?;
        }
        api.begin_capture(guard.stream)?;
        guard.active = true;
        A::capturing().with(|c| c.set(guard.stream));
        if !track.is_empty() {
            api.begin_track(track, eff_l2.0);
            guard.tracked = true;
        }
        let recorded = self.on_lane(0, record);
        guard.active = false;
        A::capturing().with(|c| c.set(std::ptr::null_mut()));
        let ended = api.end_capture(guard.stream, &mut guard.graph);
        if recorded.is_ok() && ended.is_ok() {
            let s = std::mem::replace(&mut guard.stream, std::ptr::null_mut());
            *lock_mut(&self.0.capture_stream) = (s as usize, eff_l2);
        }
        self.drain_if_retired(api);
        recorded.and(ended.map_err(E::from))?;
        let exec = api.instantiate(guard.graph)?;
        let meta = guard.finish_track();
        Ok(Graph::with_meta(api, exec, meta))
    }

    fn upload_batch(&self, spans: &[(u64, &[u8])]) -> Result<(), Error> {
        if spans.is_empty() {
            return Ok(());
        }
        self.locked(|a| {
            for &(ptr, bytes) in spans {
                a.on_write(&self.0.own, ptr, bytes.len());
                a.upload_async(ptr, bytes, std::ptr::null_mut())?;
            }
            a.synchronize().inspect_err(|_| self.note_drain_failure())
        })
    }

    fn download_batch(&self, spans: &mut [(u64, &mut [u8])]) -> Result<(), Error> {
        if spans.is_empty() {
            return Ok(());
        }
        self.locked(|a| {
            for (ptr, bytes) in spans {
                a.download_async(*ptr, bytes, std::ptr::null_mut())?;
            }
            a.synchronize().inspect_err(|_| self.note_drain_failure())
        })
    }

    fn copy_d2d(&self, dst: u64, src: u64, size: usize) -> Result<(), Error> {
        if size == 0 || dst == src {
            return Ok(());
        }
        let len = size as u64;
        if src < dst + len && dst < src + len {
            let mut tmp = vec![0u8; size];
            self.download(src, &mut tmp)?;
            return self.upload(dst, &tmp);
        }
        self.locked(|a| {
            a.on_write(&self.0.own, dst, size);
            let stream = self.stream_of(a, A::active_lane().with(Cell::get))?;
            a.copy_d2d(dst, src, size, stream)
        })
    }
}

static L2_SUBMIT: std::sync::Mutex<()> = std::sync::Mutex::new(());

thread_local! {
    static L2_DEPTH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub(super) struct L2Guard {
    _lock: Option<std::sync::MutexGuard<'static, ()>>,
}

impl Drop for L2Guard {
    fn drop(&mut self) {
        L2_DEPTH.with(|d| d.set(d.get() - 1));
    }
}

impl<A: Api> Context<A> {
    super::forward_context! {
        pub(crate) fn note_drain_failure(&self) -> () { self.0.drain_failures.fetch_add(1, std::sync::atomic::Ordering::AcqRel); };
        pub fn drain_failures(&self) -> u64 { self.0.drain_failures.load(std::sync::atomic::Ordering::Acquire) };
        pub fn synchronize_work(&self) -> Result<(), Error> { self.sync_streams(false) };
        pub fn synchronize(&self) -> Result<(), Error> { self.sync_streams(true) };
        pub fn can_rebind_graph(&self, g: &Graph<A>, spans: &[(u64, u64)]) -> bool { g.meta.as_deref().is_some_and(|m| self.0.api.can_rebind(m, spans)) };
        pub fn replay(&self, graph: &Graph<A>) -> Result<(), Error> { self.set_current()?; self.0.api.before_replay(&self.0.own)?; let s = self.stream_of(self.0.api, A::active_lane().with(Cell::get))?; self.0.api.replay(graph.exec, s) };
    }

    fn work_lane_handles(&self) -> Vec<usize> {
        let lanes = self.0.lanes.lock().unwrap_or_else(|e| e.into_inner());
        lanes[..lanes.len().min((OVERLAP_LANE - 1) as usize)].to_vec()
    }

    fn sync_streams(&self, full: bool) -> Result<(), Error> {
        use std::sync::atomic::Ordering;
        let target = self.0.queued.load(Ordering::Acquire).min(u64::MAX - 1);
        self.locked(|a| {
            let res = (|| {
                a.synchronize()?;
                let extra = if full {
                    self.lane_handles()
                } else {
                    self.work_lane_handles()
                };
                for &s in &extra {
                    a.wait(s as super::Handle)?;
                }
                if full
                    && A::capturing().with(Cell::get).is_null()
                    && a.has_retired_pins(&self.0.own)
                {
                    a.drain_pins(&self.0.own, &extra);
                }
                Ok(())
            })();
            if res.is_err() {
                self.note_drain_failure();
            }
            res
        })?;
        if full {
            self.0.finished.fetch_max(target, Ordering::Release);
        }
        self.0.work_finished.fetch_max(target, Ordering::Release);
        Ok(())
    }

    /// Updates `graph` kernel nodes in place for relocated `remaps`.
    pub fn rebind_graph(&self, g: &mut Graph<A>, remaps: &[super::Remap]) -> Result<bool, Error> {
        let ok = self.locked(|a| {
            Ok(g.meta
                .as_deref_mut()
                .is_some_and(|m| a.rebind_exec(g.exec, m, remaps)))
        })?;
        if !ok {
            g.meta = None;
        }
        Ok(ok)
    }

    pub(super) fn lock_l2(&self) -> Option<L2Guard> {
        if !self.0.api.l2_persist_supported(&self.0.own) {
            return None;
        }
        let depth = L2_DEPTH.with(std::cell::Cell::get);
        let _lock = (depth == 0).then(|| L2_SUBMIT.lock().unwrap_or_else(|e| e.into_inner()));
        L2_DEPTH.with(|d| d.set(depth + 1));
        Some(L2Guard { _lock })
    }

    /// Sets a persisting L2 cache window on this context.
    pub fn set_l2_persist(&self, l2: (u64, usize, usize)) -> Result<(), Error> {
        let _l2 = self.lock_l2();
        if self.0.api.l2_persist_unchanged(&self.0.own, l2) {
            return Ok(());
        }
        self.locked(|a| a.set_l2_persist(&self.0.own, l2))
    }
}

/// Launches recorded once, replayed on the default stream.
pub struct Graph<A: Api> {
    api: &'static A,
    pub(super) exec: super::Handle,
    pub(super) meta: Option<super::GraphMeta>,
}

impl<A: Api> Graph<A> {
    pub(super) fn with_meta(
        api: &'static A,
        exec: super::Handle,
        meta: Option<super::GraphMeta>,
    ) -> Self {
        Self { api, exec, meta }
    }
}

unsafe impl<A: Api> Send for Graph<A> {}
unsafe impl<A: Api> Sync for Graph<A> {}

impl<A: Api> Drop for Graph<A> {
    fn drop(&mut self) {
        if !self.exec.is_null() {
            self.api.destroy(super::Kind::Exec, self.exec);
        }
        self.meta = None;
    }
}

struct CaptureGuard<A: Api> {
    api: &'static A,
    stream: super::Handle,
    graph: super::Handle,
    active: bool,
    tracked: bool,
}

impl<A: Api> CaptureGuard<A> {
    fn new(api: &'static A, stream: super::Handle) -> Self {
        Self {
            api,
            stream,
            graph: std::ptr::null_mut(),
            active: false,
            tracked: false,
        }
    }

    fn finish_track(&mut self) -> Option<super::GraphMeta> {
        let meta = self
            .tracked
            .then(|| {
                self.tracked = false;
                self.api.end_track(self.graph)
            })
            .flatten();
        if meta.is_some() {
            self.graph = std::ptr::null_mut();
        }
        meta
    }
}

impl<A: Api> Drop for CaptureGuard<A> {
    fn drop(&mut self) {
        if self.tracked {
            let _ = self.api.end_track(std::ptr::null_mut());
        }
        if self.active {
            A::capturing().with(|c| c.set(std::ptr::null_mut()));
            let _ = self.api.end_capture(self.stream, &mut self.graph);
        }
        if !self.graph.is_null() {
            self.api.destroy(super::Kind::Graph, self.graph);
        }
        if !self.stream.is_null() {
            self.api.destroy(super::Kind::Stream, self.stream);
        }
    }
}

/// A stream of its own, destroyed on drop.
pub(super) struct Stream<A: Api> {
    api: &'static A,
    pub(super) raw: super::Handle,
}

impl<A: Api> Stream<A> {
    pub(super) fn new(api: &'static A, raw: super::Handle) -> Self {
        Self { api, raw }
    }
}

unsafe impl<A: Api> Send for Stream<A> {}

impl<A: Api> Drop for Stream<A> {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            self.api.destroy(super::Kind::Stream, self.raw);
        }
    }
}

/// A launch on its own stream, with its context.
pub(super) struct Apart<A: Api> {
    ctx: Context<A>,
    stream: Stream<A>,
    untracked_id: Option<u64>,
    waited: std::sync::atomic::AtomicBool,
}

impl<A: Api> Apart<A> {
    pub(super) fn new(ctx: Context<A>, stream: Stream<A>, untracked_id: Option<u64>) -> Self {
        Self {
            ctx,
            stream,
            untracked_id,
            waited: std::sync::atomic::AtomicBool::new(false),
        }
    }
}

impl<A: Api> Drop for Apart<A> {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering;
        if let Some(id) = self.untracked_id
            && !self.waited.load(Ordering::Acquire)
        {
            let raw = std::mem::replace(&mut self.stream.raw, std::ptr::null_mut());
            self.ctx.0.api.on_apart_drop(&self.ctx.0.own, id, raw);
        }
    }
}

impl<A: Api> crate::launch::Apart for Apart<A> {
    fn wait(&self) -> Result<(), Error> {
        use std::sync::atomic::Ordering;
        self.ctx.locked(|a| {
            a.wait(self.stream.raw)
                .inspect_err(|_| self.ctx.note_drain_failure())?;
            self.waited.store(true, Ordering::Release);
            if let Some(id) = self.untracked_id {
                a.on_apart_done(&self.ctx.0.own, id);
            }
            self.ctx.drain_if_retired(a);
            Ok(())
        })
    }
}

/// Bytes a second from clock in kHz and bus bits.
pub(crate) fn bandwidth(clock_khz: i32, bus_bits: i32) -> f64 {
    // Memory moves on both clock edges.
    2.0 * clock_khz as f64 * 1e3 * bus_bits as f64 / 8.0
}

/// A device's memory. Integrated devices may use all host memory.
pub(crate) fn device_memory(total: u64, integrated: bool) -> u64 {
    match integrated {
        true => total.max(crate::platform::host_memory()),
        false => total,
    }
}
