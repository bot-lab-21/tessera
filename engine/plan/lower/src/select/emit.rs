//! Writes the chosen covers as ops over values.

use crate::Error;
use crate::Unsupported;
use crate::form::{self, Load};
use crate::kept;
use crate::kernels::{Map, Move, Narrow, Scatter, SwaBounds, SwaCopy, Widen};
use crate::rule::Draft;
use crate::select::cover::{EDGE, graph_site};
use crate::select::{Home, Op, Selected, Val, Value};
use crate::tree::{SwaRing, T, Tree};
use crate::{KeptInfo, pack_shape};
use crate::{Kernel, KernelRef};
use std::collections::HashMap;
use tessera_graph::NodeId;
use tessera_steps::QSA_SCREEN_TAG;

/// Extra output `(len, form, packed_shape, target)` for `Emit::op`.
pub(crate) type OutputSpec = (usize, &'static dyn Load, (u8, [u32; 4]), Option<Val>);

/// Pending commit from working ring to persistent kept storage.
pub(crate) struct SwaCommit {
    app: T,
    swa: SwaRing,
    work: Val,
    persist: Val,
    bounds: Val,
    slots: usize,
    row_bytes: usize,
    form: &'static dyn Load,
    zone: u32,
}

/// The ops written, and the values they use.
#[derive(Default)]
pub(crate) struct Emit<'a> {
    pub(crate) out: Selected,
    pub(crate) labels: Option<&'a [String]>,
    /// Native results that later equal launches may reuse.
    shared: HashMap<(String, Vec<Val>), Val>,
    /// Each value's copy in another zone, once made.
    moved: HashMap<(Val, u32), Val>,
    /// Each narrow value as floats, once made.
    widened: HashMap<Val, Val>,
    /// Each f32 value narrowed to a form, once made.
    narrowed: HashMap<(Val, &'static str), Val>,
    /// Each kept index's rows, once made.
    kept: HashMap<u32, Val>,
    /// Per-launch SWA slot bounds, once per `(slots, positions, zone, slot_count)`.
    swa_bounds: HashMap<(Val, Val, u32, usize), Val>,
}

impl<'a> Emit<'a> {
    pub(crate) fn with_labels(labels: Option<&'a [String]>) -> Self {
        Self {
            labels,
            ..Self::default()
        }
    }
    pub(crate) fn value(
        &mut self,
        len: usize,
        home: Home,
        zone: u32,
        form: &'static dyn Load,
        (dims, shape): (u8, [u32; 4]),
    ) -> Val {
        self.out.values.push(Value {
            len,
            home,
            zone,
            form,
            share: None,
            dims,
            shape,
            bytes: None,
        });
        Val(self.out.values.len() as u32 - 1)
    }

    /// The value in `zone`, moved there if it lies elsewhere.
    pub(crate) fn bring(&mut self, v: Val, zone: u32) -> Val {
        if self.out.values[v.0 as usize].zone == zone {
            return v;
        }
        if let Some(copy) = self.moved.get(&(v, zone)) {
            return *copy;
        }
        let form = self.out.values[v.0 as usize].form;
        let write = self.unary(v, zone, form, KernelRef::new(Move), "move");
        self.moved.insert((v, zone), write);
        write
    }

    /// One op from `v` into a new temp in `zone`.
    fn unary(
        &mut self,
        v: Val,
        zone: u32,
        form: &'static dyn Load,
        kernel: KernelRef,
        rule: &'static str,
    ) -> Val {
        let val = self.out.values[v.0 as usize];
        let write = self.value(val.len, Home::Temp, zone, form, (val.dims, val.shape));
        let op = plain(kernel, rule, None, vec![v], write, zone);
        self.out.ops.push(op);
        write
    }

    /// The value as floats, unless `k` reads it as stored.
    fn widen(&mut self, v: Val, input: usize, k: &dyn Kernel) -> Val {
        let form = self.out.values[v.0 as usize].form;
        if !form.narrow() || k.accepts(input, form) {
            return v;
        }
        self.widen_val(v)
    }

    /// `v` widened to f32, cached once per value.
    fn widen_val(&mut self, v: Val) -> Val {
        let Value {
            len, zone, form, ..
        } = self.out.values[v.0 as usize];
        if !form.narrow() {
            return v;
        }
        if let Some(wide) = self.widened.get(&v) {
            return *wide;
        }
        let kernel = KernelRef::new(Widen { len, form });
        let write = self.unary(v, zone, form::F32_FORM, kernel, "widen");
        self.widened.insert(v, write);
        write
    }

    /// `v` narrowed from f32 into `form`, cached once.
    fn narrow(&mut self, v: Val, form: &'static dyn Load) -> Val {
        let Value {
            len, home, zone, ..
        } = self.out.values[v.0 as usize];
        let cache = !matches!(home, Home::Kept { .. });
        if cache && let Some(narrow) = self.narrowed.get(&(v, form.name())) {
            return *narrow;
        }
        let write = self.unary(
            v,
            zone,
            form,
            KernelRef::new(Narrow { len, form }),
            "narrow",
        );
        if cache {
            self.narrowed.insert((v, form.name()), write);
        }
        write
    }

    /// `v` converted to `want` if its form differs.
    pub(crate) fn as_form(&mut self, v: Val, want: &'static dyn Load) -> Val {
        let val = self.out.values[v.0 as usize];
        let have = val.form;
        if have.name() == want.name() {
            return v;
        }
        if have.narrow()
            && want.narrow()
            && form::plain(have).name() == have.name()
            && form::writable(want).name() == want.name()
        {
            let cache = !matches!(val.home, Home::Kept { .. });
            if cache && let Some(&cast) = self.narrowed.get(&(v, want.name())) {
                return cast;
            }
            let kernel = KernelRef::new(Map::copy_for(val.len, have, want));
            let write = self.unary(v, val.zone, want, kernel, "cast");
            if cache {
                self.narrowed.insert((v, want.name()), write);
            }
            return write;
        }
        let wide = self.widen_val(v);
        match want.narrow() {
            true => self.narrow(wide, want),
            false => wide,
        }
    }

    /// Adds an op writing new, kept, or shared outputs.
    #[allow(clippy::too_many_arguments, reason = "op emission takes value shape")]
    pub(crate) fn op(
        &mut self,
        d: Draft,
        rule: &'static str,
        site: Option<&str>,
        reads: Vec<Val>,
        covers: &[NodeId],
        zone: u32,
        form: &'static dyn Load,
        shape: (u8, [u32; 4]),
        also_specs: &[OutputSpec],
        target: Option<Val>,
    ) -> (Val, Vec<Val>) {
        let mut taken = Vec::with_capacity(reads.len());
        for (i, v) in reads.into_iter().enumerate() {
            let v = self.bring(v, zone);
            taken.push(self.widen(v, i, &*d.kernel));
        }
        let reads = taken;
        self.out.counters = self.out.counters.max(d.counters);
        let scratch = (d.scratch > 0)
            .then(|| self.value(d.scratch, Home::Temp, zone, form::F32_FORM, (0, [0; 4])));
        let (write, native, key) = if let Some(write) = target {
            (write, true, None)
        } else {
            // Printing kernels is slow, so shared ones alone are keyed.
            let key = (d.kernel.shared()
                && !d.kernel.overwrites()
                && also_specs.is_empty()
                && d.scratch == 0
                && d.counters == 0)
                .then(|| (format!("{:?}", d.kernel), reads.clone()));
            if let Some(&same) = key.as_ref().and_then(|k| self.shared.get(k)) {
                let same = self.bring(same, zone);
                return (self.as_form(same, form), Vec::new());
            }
            let same_in = !d.kernel.overwrites()
                || reads
                    .first()
                    .is_some_and(|r| self.out.values[r.0 as usize].form.name() == form.name());
            let native = (!form.narrow() || d.kernel.emits_at(0, form)) && same_in;
            let out_form = if native { form } else { form::F32_FORM };
            let write = self.value(d.len, Home::Temp, zone, out_form, shape);
            (write, native, key)
        };
        let mut also = Vec::with_capacity(also_specs.len() + usize::from(scratch.is_some()));
        let mut also_native = Vec::with_capacity(also_specs.len());
        for (k, &(len, extra_form, extra_shape, extra_target)) in also_specs.iter().enumerate() {
            let ok = extra_target.is_some()
                || !extra_form.narrow()
                || d.kernel.emits_at(k + 1, extra_form);
            let stored = if ok { extra_form } else { form::F32_FORM };
            let val = extra_target
                .unwrap_or_else(|| self.value(len, Home::Temp, zone, stored, extra_shape));
            also.push(val);
            also_native.push((ok, extra_form));
        }
        let mut op_also = also.clone();
        if let Some(s) = scratch {
            op_also.push(s);
        }
        self.out.ops.push(Op {
            kernel: d.kernel,
            rule,
            site: site.map(str::to_string),
            reads,
            write,
            also: op_also,
            counters: d.counters,
            covers: covers.to_vec(),
            zone,
        });
        let result = match native {
            true => write,
            false => self.narrow(write, form),
        };
        let extras = also
            .into_iter()
            .zip(also_native)
            .map(|(v, (ok, want))| match ok {
                true => v,
                false => self.narrow(v, want),
            })
            .collect();
        if let Some(key) = key {
            self.shared.insert(key, write);
        }
        (result, extras)
    }

    /// The kept rows or state of `index`, made once.
    pub(crate) fn kept(&mut self, tree: &Tree, index: u32) -> Result<Val, Error> {
        if let Some(val) = self.kept.get(&index) {
            return Ok(*val);
        }
        let screen_base = (index & QSA_SCREEN_TAG != 0).then_some(index & !QSA_SCREEN_TAG);
        let lookup = screen_base.unwrap_or(index);
        let (len, room, info, form, packed, max_pg) = match tree.persist_kept_layout(lookup) {
            Some((t, layout, context)) => {
                let node = tree.node(t);
                let (all, kept_form) = if let Some(bk) = screen_base {
                    let mut sh = tree.fixed_kept(bk).ok_or(Unsupported::KeptRows)?;
                    sh.truncate(2);
                    sh.push(25);
                    (sh, form::U8_FORM)
                } else if tree.kept_state(t) {
                    let sh = tree.fixed_kept(lookup).ok_or(Unsupported::KeptRows)?;
                    (sh, tree.kept_row_form(lookup))
                } else {
                    (node.shape.clone(), node.form)
                };
                let width: usize = all[2..].iter().product();
                let sparse = tree.is_sparse_kept(lookup);
                let split = tree.index_rows.filter(|_| tree.has_sparse_kept());
                let split_idx = !sparse && split.is_some();
                let cap = match (split, sparse) {
                    (Some((kv_cap, _)), true) => Some(kv_cap),
                    (Some((_, idx_cap)), false) => Some(idx_cap),
                    (None, _) => tree.kept_rows,
                };
                let min_rows = if split.is_some() && sparse {
                    layout.page().unwrap_or(1) * 4
                } else {
                    context
                };
                let alloc = split.is_none().then_some(tree.kept_alloc_rows).flatten();
                let (rows, pool_pages, max_pg) = match layout.page() {
                    Some(page) => {
                        let max_pages = match cap {
                            Some(cap) => cap.max(min_rows).div_ceil(page),
                            None => layout.rows(all[0], context) / page,
                        };
                        let pages =
                            alloc.map_or(max_pages, |a| a.max(page).div_ceil(page).min(max_pages));
                        let dyn_max = usize::from(alloc.is_some() && context > 1) * max_pages;
                        (pages * page, pages, dyn_max)
                    }
                    None => (layout.rows(all[0], context), 0, 0),
                };
                let room = rows * width;
                let entries = kept::entries(layout, all[0], context);
                if split_idx {
                    self.out.index_table = self.out.index_table.max(entries);
                    self.out.index_pool_pages = self.out.index_pool_pages.max(pool_pages);
                } else {
                    self.out.table = self.out.table.max(entries);
                    self.out.pool_pages = self.out.pool_pages.max(pool_pages);
                }
                let len: usize = all.iter().product();
                let interleaved = layout.name() == "interleaved";
                let page_rows = match (layout.page(), interleaved) {
                    (Some(page), _) => page as u32,
                    (None, true) => 1,
                    (None, false) => context as u32,
                };
                let info = KeptInfo {
                    slots: all[0] as u32,
                    context: context as u32,
                    width: width as u32,
                    page_rows,
                    interleaved,
                    sparse,
                    replicated: tree.kept_replicated(lookup),
                    ring: layout.name() == "ring",
                };
                (len, room, info, kept_form, pack_shape(&all, len), max_pg)
            }
            None => {
                let all = tree.fixed_kept(index).ok_or(Unsupported::KeptRows)?;
                let len: usize = all.iter().product();
                let slots = all.first().copied().unwrap_or(1);
                let width = len / slots.max(1);
                let info = KeptInfo {
                    slots: slots as u32,
                    context: 1,
                    width: width as u32,
                    page_rows: 1,
                    interleaved: false,
                    sparse: false,
                    replicated: tree.kept_replicated(index),
                    ring: false,
                };
                (len, len, info, form::F32_FORM, pack_shape(&all, len), 0)
            }
        };
        let home = Home::Kept {
            index,
            room,
            info,
            pool_max_pages: max_pg,
        };
        let val = self.value(len, home, EDGE, form, packed);
        self.kept.insert(index, val);
        Ok(val)
    }

    /// Computes `[min_pos, max_pos]` per slot once per launch inputs.
    fn swa_bounds(
        &mut self,
        slots: Val,
        positions: Val,
        rows: usize,
        slot_count: usize,
        zone: u32,
    ) -> Val {
        if let Some(&v) = self.swa_bounds.get(&(slots, positions, zone, slot_count)) {
            return v;
        }
        let len = slot_count * 2;
        let write = self.value(
            len,
            Home::Temp,
            zone,
            form::U32_FORM,
            pack_shape(&[slot_count, 2], len),
        );
        let kernel = KernelRef::new(SwaBounds {
            rows,
            slots: slot_count,
        });
        let reads = vec![slots, positions];
        let op = plain(kernel, "swa_bounds", None, reads, write, zone);
        self.out.ops.push(op);
        self.swa_bounds
            .insert((slots, positions, zone, slot_count), write);
        write
    }

    /// Allocates a working ring and stages prior SWA rows.
    pub(crate) fn swa_begin(
        &mut self,
        tree: &Tree,
        app: T,
        index: u32,
        swa: SwaRing,
        by: [Val; 2],
        zone: u32,
    ) -> Result<SwaCommit, Error> {
        let persist = self.kept(tree, index)?;
        let node = tree.node(app);
        let slots = node.shape[0];
        let width: usize = node.shape[2..].iter().product();
        let form = node.form;
        let row_bytes = form.bytes(width);
        if row_bytes == 0 || form.offset(width) != row_bytes {
            return Err(Unsupported::RingRowAlign {
                form: form.name(),
                width,
            }
            .into());
        }
        let rows = tree.elements(node.args[1]);
        let slots_v = self.bring(by[0], zone);
        let pos_v = self.bring(by[1], zone);
        let bounds = self.swa_bounds(slots_v, pos_v, rows, slots, zone);
        let work_len = slots * swa.work * width;
        let work = self.value(
            work_len,
            Home::Temp,
            zone,
            form,
            pack_shape(&[slots, swa.work, width], work_len),
        );
        if swa.back > 0 {
            let load = SwaCopy {
                save: false,
                slots,
                span: swa.back,
                src_ring: swa.persist,
                dst_ring: swa.work,
                row_bytes,
                form,
            };
            let site = Some(graph_site(tree, self.labels, app));
            let rule = tessera_steps::SWA_LOAD_RULE;
            let reads = vec![persist, bounds];
            let op = plain(KernelRef::new(load), rule, site, reads, work, zone);
            self.out.ops.push(op);
        }
        Ok(SwaCommit {
            app,
            swa,
            work,
            persist,
            bounds,
            slots,
            row_bytes,
            form,
            zone,
        })
    }

    /// Commits newest SWA rows back to persistent kept storage.
    pub(crate) fn swa_finish(&mut self, tree: &Tree, c: SwaCommit) {
        let save = SwaCopy {
            save: true,
            slots: c.slots,
            span: c.swa.persist,
            src_ring: c.swa.work,
            dst_ring: c.swa.persist,
            row_bytes: c.row_bytes,
            form: c.form,
        };
        let site = Some(graph_site(tree, self.labels, c.app));
        let (rule, reads) = (tessera_steps::SWA_SAVE_RULE, vec![c.work, c.bounds]);
        let op = plain(KernelRef::new(save), rule, site, reads, c.persist, c.zone);
        self.out.ops.push(op);
    }

    /// Resolves the write target for `Op::Append(index)`, staging if needed.
    pub(crate) fn append_target(
        &mut self,
        tree: &Tree,
        app: T,
        index: u32,
        zone: u32,
        vals: &[Option<Val>],
        commits: &mut Vec<SwaCommit>,
    ) -> Result<Val, Error> {
        let Some(swa) = tree.swa_ring(index).filter(|r| r.staged()) else {
            return self.kept(tree, index);
        };
        let n = tree.node(app);
        let slots = vals[n.args[1].0 as usize].expect("append slots come first");
        let positions = vals[n.args[2].0 as usize].expect("append positions come first");
        let commit = self.swa_begin(tree, app, index, swa, [slots, positions], zone)?;
        let work = commit.work;
        commits.push(commit);
        Ok(work)
    }

    /// Writes new rows into kept rows by slot and position.
    pub(crate) fn append(
        &mut self,
        tree: &Tree,
        t: T,
        index: u32,
        args: [Val; 3],
    ) -> Result<Val, Error> {
        let [rows, slots, positions] = args.map(|v| self.bring(v, EDGE));
        let (write, commit) = match tree.swa_ring(index).filter(|r| r.staged()) {
            Some(swa) => {
                let c = self.swa_begin(tree, t, index, swa, [slots, positions], EDGE)?;
                (c.work, Some(c))
            }
            None => (self.kept(tree, index)?, None),
        };
        let kernel = Scatter::at(tree, t, index).ok_or(Unsupported::KeptRows)?;
        let rows = self.widen(rows, 0, &kernel);
        let site = Some(graph_site(tree, self.labels, t));
        let reads = vec![rows, slots, positions];
        self.out.ops.push(Op {
            covers: vec![tree.node(t).from],
            ..plain(KernelRef::new(kernel), "append", site, reads, write, EDGE)
        });
        if let Some(c) = commit {
            self.swa_finish(tree, c);
        }
        Ok(write)
    }
}

/// An op with no extra outputs, counters or covered nodes.
fn plain(
    kernel: KernelRef,
    rule: &'static str,
    site: Option<String>,
    reads: Vec<Val>,
    write: Val,
    zone: u32,
) -> Op {
    Op {
        kernel,
        rule,
        site,
        reads,
        write,
        also: Vec::new(),
        counters: 0,
        covers: Vec::new(),
        zone,
    }
}
