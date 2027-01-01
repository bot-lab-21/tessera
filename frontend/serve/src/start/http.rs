use super::*;
use crate::ranks::Links;
use std::net::TcpListener;
use tessera_engine::{Engine, Graph, Settings};
use tessera_frontend_comm::mentat::ClusterSession;

/// Stops the active mentat session when `run` exits.
struct SessionGuard(Option<Arc<ClusterSession>>);

impl Drop for SessionGuard {
    fn drop(&mut self) {
        if let Some(session) = &self.0 {
            session.stop();
        }
    }
}

/// Loads the models, then answers requests until SIGTERM or SIGINT.
pub fn run(mut options: Options) -> Result<(), String> {
    let mut probe = Options {
        host: options.host.clone(),
        port: options.port,
        port_file: options.port_file.take(),
        max_connections: options.effective_max_connections(),
        max_connections_explicit: options.max_connections_explicit,
        slots: options.slots,
        max_body: options.max_body,
        cors_origin: options.cors_origin.clone(),
        api_key: options.api_key.take(),
        ranks: std::mem::take(&mut options.ranks),
        progress: options.progress.clone(),
        ..Options::default()
    };
    probe.also = options
        .also
        .iter_mut()
        .map(|o| Options {
            ranks: std::mem::take(&mut o.ranks),
            ..Options::default()
        })
        .collect();
    let deferred = options.steers() || options.also.iter().any(Options::steers);
    run_preparing_inner(probe, deferred, move |ranks, also_ranks, _| {
        options.ranks = ranks;
        for (o, r) in options.also.iter_mut().zip(also_ranks) {
            o.ranks = r;
        }
        Ok(options)
    })
}

/// Reports fetch progress unless profiles require validation.
pub fn run_preparing<F>(probe: Options, prepare: F) -> Result<(), String>
where
    F: FnOnce(crate::ranks::Ranks, Option<Arc<Open>>) -> Result<Options, String> + Send + 'static,
{
    let deferred = probe.defer_bind || probe.steers() || probe.also.iter().any(Options::steers);
    run_preparing_inner(probe, deferred, move |ranks, _, open| prepare(ranks, open))
}

fn run_preparing_inner<F>(mut probe: Options, deferred: bool, prepare: F) -> Result<(), String>
where
    F: FnOnce(
            crate::ranks::Ranks,
            Vec<crate::ranks::Ranks>,
            Option<Arc<Open>>,
        ) -> Result<Options, String>
        + Send
        + 'static,
{
    let mentat_env = tessera_frontend_settings::mentat();
    probe.ranks.apply_mentat(&mentat_env)?;
    for more in &mut probe.also {
        more.ranks.validate_mentat()?;
    }
    let alone = probe.ranks.alone() && probe.also.iter().all(|o| o.ranks.alone());
    if !probe.also.is_empty() && !alone {
        return Err("--also cannot combine with ranks".into());
    }
    let probe_follows = probe.ranks.follows();
    let probe_ranks = std::mem::take(&mut probe.ranks);
    let probe_also_ranks: Vec<crate::ranks::Ranks> = probe
        .also
        .iter_mut()
        .map(|o| std::mem::take(&mut o.ranks))
        .collect();
    if probe_follows {
        let mut options = prepare(probe_ranks, probe_also_ranks, None)?;
        options.ranks.apply_mentat(&mentat_env)?;
        let settings = tessera_frontend_settings::read();
        let served = options.served();
        let session = SessionGuard(options.ranks.start_mentat(
            &served,
            &settings,
            &options.progress,
        )?);
        let turns = Turns::new(options.seating());
        let followed = load(options, Slot::default(), &turns);
        drop(session);
        return followed.and(tessera_engine::close_gpu(&settings));
    }

    let (host, port) = (probe.host.clone(), probe.port);
    let port_file = probe.port_file.take();
    let limits = http_limits(&probe);
    let key = probe.api_key.take();
    let progress = probe.progress.clone();
    let max_connections = probe.effective_max_connections();
    let drain = limits.drain.clone();

    tessera_http::Drain::catch_stop();
    let open = Arc::new(Open::default());
    let ready_models: Arc<OnceLock<Models>> = Arc::new(OnceLock::new());
    let prep_fault: Arc<OnceLock<String>> = Arc::new(OnceLock::new());

    let listen = || -> Result<_, String> {
        let listener = TcpListener::bind((host.as_str(), port)).map_err(|e| e.to_string())?;
        let bound = listener.local_addr().map_err(|e| e.to_string())?;
        tessera_tasks::api::watch::bound(bound, max_connections);
        if let Some(path) = &port_file {
            write_port(path, bound.port()).map_err(|e| format!("{}: {e}", path.display()))?;
        }
        note!(progress, "listening on {bound}");
        let serving = {
            let open = open.clone();
            let ready_models = ready_models.clone();
            let prep_fault = prep_fault.clone();
            std::thread::Builder::new()
                .name("serve-http".into())
                .spawn(move || {
                    tessera_http::run(listener, limits, move |request| {
                        if let Some(expected) = key.as_deref()
                            && let Some(denied) = check_auth(expected, request)
                        {
                            return denied;
                        }
                        match ready_models.get() {
                            Some(models) => models.route(Some(&open), request),
                            None => tessera_routes::loading_route(
                                Some(&open),
                                prep_fault.get().map(String::as_str),
                                request,
                            ),
                        }
                    })
                })
                .map_err(|e| format!("spawn serve-http: {e}"))?
        };
        Ok((bound, serving))
    };
    let mut bind = Some(listen);
    let early = if deferred {
        None
    } else {
        Some(bind.take().unwrap()()?)
    };

    let (prep_tx, prep_rx) = channel();
    {
        let open = open.clone();
        std::thread::Builder::new()
            .name("serve-prepare".into())
            .stack_size(8 << 20)
            .spawn(move || {
                let outcome = match catch_unwind(AssertUnwindSafe(move || {
                    prepare(probe_ranks, probe_also_ranks, Some(open))
                })) {
                    Ok(res) => res,
                    Err(p) => Err(format!(
                        "worker serve-prepare panicked: {}",
                        panic_message(p.as_ref())
                    )),
                };
                let _ = prep_tx.send(outcome);
            })
            .map_err(|e| format!("spawn serve-prepare: {e}"))?;
    }

    let mut options = loop {
        if tessera_http::Drain::stopped() {
            drain.close();
            return Ok(());
        }
        match prep_rx.recv_timeout(Duration::from_millis(20)) {
            Ok(Ok(opts)) => break opts,
            Ok(Err(e)) => {
                let _ = prep_fault.set(e.clone());
                drain.close();
                return Err(e);
            }
            Err(RecvTimeoutError::Timeout) => {
                if early.as_ref().is_some_and(|(_, s)| s.is_finished()) {
                    return Err("serve-http exited during preparation".into());
                }
            }
            Err(RecvTimeoutError::Disconnected) => {
                drain.close();
                return Err("serve-prepare exited without a result".into());
            }
        }
    };

    options.ranks.apply_mentat(&mentat_env)?;
    for more in &mut options.also {
        more.ranks.validate_mentat()?;
    }
    let alone = options.ranks.alone() && options.also.iter().all(|o| o.ranks.alone());
    if !options.also.is_empty() && !alone {
        drain.close();
        return Err("--also cannot combine with ranks".into());
    }
    options.progress = options.progress.also(open.clone());
    for more in &mut options.also {
        more.progress = more.progress.also(open.clone());
    }
    let settings = tessera_frontend_settings::read();
    let served = options.served();
    let session = match options
        .ranks
        .start_mentat(&served, &settings, &options.progress)
    {
        Ok(s) => SessionGuard(s),
        Err(e) => {
            let _ = prep_fault.set(e.clone());
            drain.close();
            return Err(e);
        }
    };
    if options.ranks.follows() {
        let turns = Turns::new(options.seating());
        let followed = load(options, Slot::default(), &turns);
        drain.close();
        drop(session);
        if let Some((_, serving)) = early {
            let _ = serving.join();
        }
        return followed.and(tessera_engine::close_gpu(&settings));
    }
    let (models, failed) = match spawn_all(options, SamplingSource::Auto) {
        Ok(pair) => pair,
        Err(e) => {
            let _ = prep_fault.set(e.clone());
            drain.close();
            return Err(e);
        }
    };
    let slots: Vec<Slot> = models.named.iter().map(|(_, s)| s.clone()).collect();
    let _ = ready_models.set(models);

    let (bound, serving) = match early {
        Some(pair) => pair,
        None => {
            while slots.iter().any(|s| s.get().is_none()) {
                match failed.recv_timeout(Duration::from_millis(20)) {
                    Ok(e) => return Err(e),
                    Err(RecvTimeoutError::Disconnected) => {
                        return Err("model worker stopped".into());
                    }
                    Err(_) if tessera_http::Drain::stopped() => return Ok(()),
                    Err(_) => {}
                }
            }
            bind.unwrap()()?
        }
    };
    if let Some(res) = drain.wait_stop(
        Duration::from_millis(20),
        &failed,
        || {
            if let Some(s) = &session.0
                && slots.iter().all(|slot| slot.get().is_some())
            {
                s.announce_serving(bound.port());
            }
            !serving.is_finished()
        },
        || slots.iter().all(|s| s.get().is_some()),
        || {
            crate::stop::steps().halt_and_wait();
            if let Some(s) = &session.0 {
                s.stop();
            }
            tessera_engine::close_gpu(&settings)
        },
    ) {
        return res;
    }
    drop(session);
    serving
        .join()
        .map_err(|p| format!("worker serve-http panicked: {}", panic_message(p.as_ref())))
}

impl Options {
    pub(crate) fn steers(&self) -> bool {
        self.given.contains_key("--steering-profile")
            || self.given.contains_key("--steering-force")
            || self.given.contains_key("--steering-mode")
    }

    fn steering_plan(&self, g: &Graph) -> Result<&tessera_engine::SteeringPlan, String> {
        if let Some(plan) = self.steering.get() {
            return Ok(plan);
        }
        let flag = |key| {
            self.given
                .get(key)
                .and_then(|v| v.last())
                .map(String::as_str)
        };
        let paths = flag("--steering-profile")
            .filter(|s| !s.is_empty())
            .ok_or("--steering-profile requires nonempty paths")?;
        let force = flag("--steering-force")
            .map(str::parse::<f64>)
            .transpose()
            .map_err(|_| "invalid --steering-force scale")?;
        let mode = flag("--steering-mode")
            .map(tessera_engine::kv::steering::Mode::parse)
            .transpose()?;
        let (h, l) = tessera_engine::steer::dimensions(g).map_err(|e| e.to_string())?;
        let config = std::fs::File::open(self.model.join("config.json"))
            .ok()
            .and_then(|f| serde_json::from_reader::<_, serde_json::Value>(f).ok());
        let revision = config
            .as_ref()
            .and_then(|v| v.get("_commit_hash").or_else(|| v.get("revision")))
            .and_then(|v| v.as_str())
            .or_else(|| {
                (self.model.parent()?.file_name()? == "snapshots")
                    .then(|| self.model.file_name()?.to_str())
                    .flatten()
            });
        let plan =
            tessera_engine::SteeringPlan::load_with_mode(paths, force, mode, h, l, revision)?;
        self.steering
            .set(plan)
            .map_err(|_| "concurrent profile load")?;
        Ok(self.steering.get().expect("installed plan"))
    }

    pub(crate) fn open_target(
        &self,
        mut links: Option<Links>,
        mut graph: Graph,
        at: (&Recipe, &Settings),
        bounded: Option<tessera_engine::BoundedKvConfig>,
    ) -> Result<Engine, String> {
        let open = |links, g, r| {
            self.ranks
                .open_bounded(links, g, self.max_model_len, (r, at.1), bounded)
        };
        if !self.steers() {
            return open(links, graph, at.0);
        }
        let plan = self.steering_plan(&graph)?;
        if let Some(([_, control], _, _)) = &mut links {
            let receipt = serde_json::to_vec(&plan.health()).map_err(|e| e.to_string())?;
            let all = control.exchange(&receipt).map_err(|e| e.to_string())?;
            if all.iter().any(|r| r != &receipt) {
                return Err("steering profile mismatch across ranks".into());
            }
        }
        let first = graph.weights.len() as u32;
        let tables = tessera_engine::steer::rewrite(&mut graph, plan).map_err(|e| e.to_string())?;
        let mut recipe = at.0.clone();
        recipe.pins = recipe
            .pins
            .pin("steering.*", tessera_engine::form::F32_FORM);
        let mut engine = open(links, graph, &recipe)?;
        engine
            .load_steering(first, tables)
            .map_err(|e| e.to_string())?;
        Ok(engine)
    }
}
