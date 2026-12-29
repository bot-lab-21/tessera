//! One served model over several ranks.

use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::net::{SocketAddr, TcpListener};
use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;
use tessera_engine::DType;
use tessera_engine::comm::{
    CONTROL_CAPACITY, CONTROL_MAX_INLINE, ControlTransport, Error as CommError, Fabric, RoundLimit,
    Transport, Verbs,
};
use tessera_engine::progress::{Progress, Unit};
use tessera_engine::sums::Sum;
use tessera_engine::{Engine, Graph, Grid, Knobs, MoeShard, Place, Recipe, Settings};
use tessera_frontend_comm::mentat::{ClusterSession, MentatConfig, ResolvedCluster, ShapeMode};
use tessera_frontend_comm::{
    LinkInfo, Sums, arx_sums, choose_sums, exchange_caps, grid, join_with_round, meet, p2p, ports,
    resident, resolve_link, sockets, sockets_within, sum_wire_flag, sums_flag,
};
use tessera_frontend_settings::MentatEnv;

/// The flags for `Ranks::flag`.
pub const FLAGS: &str = "[--rank <n> --peers <ip:port>,... [--parts <a>,<b>,...] \
[--verbs <dev>[:<gid>],... [--verbs-pair <a>-<b>,...=<dev>,...] | --ring <prev>,.../<next>,...] \
[--sums auto|host|grid|arx|p2p|whole] \
[--sum-wire f32|bf16|f16|fp8] [--tclass <0-255>] [--moe ep|ep+<n>|tp|tp<n>] \
[--mentat <addr> [--group <name>] [--ranks <n>] [--head <ip|host>] \
[--mentat-shape mesh|ring] [--peer-port <port>] [--join-timeout <secs>]]]";

/// Sums and control transports, any grid, and resolved link speed.
pub(crate) type Links = ([Box<dyn Transport>; 2], Grids, LinkInfo);

/// How long a reload waits for peers that still load.
const REJOIN: Duration = Duration::from_secs(3600);

/// Open pre-load peer transport kept alive across local sizing.
pub struct PeerLink(Box<dyn Transport>);

impl PeerLink {
    /// Exchanges requested config and optional KV clamp across peers.
    pub fn exchange_kv(
        mut self,
        mine: Option<(&RankConfig, Option<usize>)>,
    ) -> Result<Option<usize>, String> {
        let msg = KvSync {
            ok: mine.map(|(c, k)| (c.clone(), k)),
        };
        let encoded = serde_json::to_vec(&msg).map_err(|e| format!("encoding preflight: {e}"))?;
        let raw = self
            .0
            .exchange(&encoded)
            .map_err(|e| format!("preflight exchange: {e}"))?;
        let mut msgs = Vec::with_capacity(raw.len());
        for (r, bytes) in raw.iter().enumerate() {
            let m: KvSync = serde_json::from_slice(bytes)
                .map_err(|e| format!("rank {r} sent invalid preflight: {e}"))?;
            msgs.push(m);
        }
        if let Some((r, _)) = msgs.iter().enumerate().find(|(_, m)| m.ok.is_none()) {
            return Err(format!("rank {r} failed preflight"));
        }
        let cfgs: Vec<_> = msgs
            .iter()
            .filter_map(|m| m.ok.as_ref().map(|(c, _)| c.clone()))
            .collect();
        diff_configs(&cfgs)?;
        let Some((config, _)) = mine else {
            return Err("preflight failed".into());
        };
        let any_clamped = msgs
            .iter()
            .any(|m| m.ok.as_ref().is_some_and(|(_, k)| k.is_some()));
        if !config.clamp_kv || !any_clamped {
            return Ok(None);
        }
        let folded = msgs
            .iter()
            .filter_map(|m| m.ok.as_ref().and_then(|(c, k)| (*k).or(c.kv_cache_tokens)))
            .min();
        if let Some(min_kv) = folded
            && min_kv < config.max_model_len
        {
            return Err(format!(
                "clamped kv_cache_tokens ({min_kv}) is below max_model_len ({})",
                config.max_model_len
            ));
        }
        Ok(folded)
    }
}

/// Installed memory each rank reports before v2 recipe resolution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryBounds {
    pub device_memory_bytes: u64,
    pub host_memory_bytes: u64,
}

impl MemoryBounds {
    fn encode(self) -> [u8; 16] {
        let mut buf = [0u8; 16];
        buf[0..8].copy_from_slice(&self.device_memory_bytes.to_le_bytes());
        buf[8..16].copy_from_slice(&self.host_memory_bytes.to_le_bytes());
        buf
    }

    fn decode(bytes: &[u8]) -> Option<Self> {
        let raw: [u8; 16] = bytes.try_into().ok()?;
        let word = |at: usize| u64::from_le_bytes(raw[at..at + 8].try_into().expect("8 bytes"));
        Some(Self {
            device_memory_bytes: word(0),
            host_memory_bytes: word(8),
        })
    }

    fn min(self, other: Self) -> Self {
        Self {
            device_memory_bytes: self.device_memory_bytes.min(other.device_memory_bytes),
            host_memory_bytes: self.host_memory_bytes.min(other.host_memory_bytes),
        }
    }
}

/// A grid for the sums, or for resident steps.
pub(crate) enum Grids {
    None,
    Sums(Box<dyn Sum>),
    Steps(Box<dyn Grid>),
}

/// This rank among its peers. No peers: one engine alone.
#[derive(Default)]
pub struct Ranks {
    rank: u32,
    /// Each rank's address, in rank order.
    peers: Vec<SocketAddr>,
    /// Each rank's share of split weights. Empty: even shares.
    parts: Vec<u32>,
    /// RDMA ports for the sums, after the ranks meet.
    fabric: Option<Fabric>,
    /// Rank pairs that share a cable.
    pairs: Vec<[u32; 2]>,
    /// The cable's port specs, in lane order.
    direct: String,
    /// The traffic class RDMA queue pairs send with.
    tclass: u8,
    /// How sums run across ranks.
    sums: Sums,
    /// The dtype unpinned sums' parts cross as. `None`: the transport's.
    sum_wire: Option<DType>,
    /// The recipe's resident grid runs each step, sums inside.
    pub(crate) whole: bool,
    /// How routed experts split across ranks.
    moe: MoeShard,
    /// A bound listener for this rank. `None`: bind at join.
    listener: Option<TcpListener>,
    /// Whether `--rank` was passed explicitly on the CLI.
    rank_set: bool,
    /// Optional mentat peering and announcement configuration.
    mentat: MentatConfig,
    /// Live mentat cluster session while running.
    session: Option<Arc<ClusterSession>>,
}

impl Ranks {
    /// Takes `flag value`. `None` if either is bad.
    pub(crate) fn flag(&mut self, flag: &str, value: &str) -> Option<()> {
        match flag {
            "--rank" => {
                self.rank = value.parse().ok()?;
                self.rank_set = true;
            }
            "--peers" => {
                let peers = value.split(',').map(|a| a.parse().ok());
                self.peers = peers.collect::<Option<_>>()?;
            }
            "--parts" => {
                let parts = value.split(',').map(|p| p.parse().ok());
                self.parts = parts.collect::<Option<_>>()?;
            }
            "--sums" if value == "whole" => self.whole = true,
            "--sums" => self.sums = sums_flag(value)?,
            "--sum-wire" => self.sum_wire = Some(sum_wire_flag(value)?),
            "--moe" => {
                self.moe = match value {
                    "ep" => MoeShard::Ep,
                    "tp" => MoeShard::Tp,
                    v if v.starts_with("ep+") => {
                        MoeShard::EpBal(v[3..].parse().ok().filter(|&n| n > 0)?)
                    }
                    v if v.starts_with("tp") && v.contains('+') => {
                        let (tp, ex) = v[2..].split_once('+')?;
                        let tp = tp.parse().ok().filter(|&n| n > 0)?;
                        let ex = ex.parse().ok().filter(|&n| n > 0)?;
                        MoeShard::GridBal(tp, ex)
                    }
                    v => MoeShard::Grid(v.strip_prefix("tp")?.parse().ok().filter(|&n| n > 0)?),
                };
            }
            "--verbs" => self.fabric = Some(Fabric::Mesh(ports(value).ok()?)),
            "--verbs-pair" => {
                let (pairs, direct) = value.split_once('=')?;
                let pair = |p: &str| {
                    let (a, b) = p.split_once('-')?;
                    Some([a.parse::<u32>().ok()?, b.parse().ok()?])
                };
                let pairs: Vec<[u32; 2]> = pairs.split(',').map(pair).collect::<Option<_>>()?;
                let mut all = pairs.concat();
                all.sort_unstable();
                let unique = all.windows(2).all(|w| w[0] != w[1]);
                (unique && !direct.is_empty()).then_some(())?;
                (self.pairs, self.direct) = (pairs, direct.into());
            }
            "--tclass" => self.tclass = value.parse().ok()?,
            "--ring" => {
                let (prev, next) = value.split_once('/')?;
                let (prev, next) = (ports(prev).ok()?, ports(next).ok()?);
                self.fabric = Some(Fabric::Ring { prev, next });
            }
            "--mentat" => self.mentat.addr = Some((!value.is_empty()).then(|| value.into())?),
            "--group" => self.mentat.group = Some((!value.is_empty()).then(|| value.into())?),
            "--ranks" => self.mentat.ranks = Some(value.parse::<u32>().ok().filter(|&n| n > 0)?),
            "--head" => self.mentat.head = Some((!value.is_empty()).then(|| value.into())?),
            "--mentat-shape" => self.mentat.shape = Some(ShapeMode::parse(value)?),
            "--peer-port" => {
                self.mentat.peer_port = Some(value.parse::<u16>().ok().filter(|&p| p > 0)?);
            }
            "--join-timeout" => self.mentat.join_timeout = Some(value.parse().ok()?),
            _ => return None,
        }
        Some(())
    }

    /// Joins on `listener` instead of binding this rank's address.
    pub fn listen(&mut self, listener: TcpListener) {
        self.listener = Some(listener);
    }

    /// Applies `TESSERA_MENTAT*` defaults and checks flag combinations.
    pub(crate) fn apply_mentat(&mut self, env: &MentatEnv) -> Result<(), String> {
        if self.session.is_some() {
            return Ok(());
        }
        let m = &mut self.mentat;
        m.addr = m.addr.take().or_else(|| env.addr.clone());
        m.group = m.group.take().or_else(|| env.group.clone());
        m.head = m.head.take().or_else(|| env.head.clone());
        (m.ranks, m.peer_port) = (m.ranks.or(env.ranks), m.peer_port.or(env.port));
        m.join_timeout = m.join_timeout.or(env.timeout);
        if m.shape.is_none()
            && let Some(raw) = env.shape.as_deref()
        {
            m.shape = Some(
                ShapeMode::parse(raw)
                    .ok_or_else(|| format!("TESSERA_MENTAT_SHAPE={raw}: want mesh or ring"))?,
            );
        }
        self.validate_mentat()
    }

    /// Checks mentat flag combinations without applying env defaults.
    pub(crate) fn validate_mentat(&self) -> Result<(), String> {
        if self.mentat.enabled() && !self.pairs.is_empty() {
            return Err("cannot combine --mentat with --verbs-pair".into());
        }
        self.mentat.validate(!self.peers.is_empty(), self.rank_set)
    }

    /// Starts mentat registration and election before rank branching.
    pub(crate) fn start_mentat(
        &mut self,
        model: &str,
        settings: &Settings,
        progress: &Progress,
    ) -> Result<Option<Arc<ClusterSession>>, String> {
        if let Some(session) = &self.session {
            return Ok(Some(session.clone()));
        }
        if !self.mentat.enabled() || tessera_engine::sizer::counting() {
            return Ok(None);
        }
        let joining = (self.mentat.effective_ranks() > 1)
            .then(|| progress.step("join ranks", Unit::Items, None));
        let (session, resolved) = ClusterSession::start(
            &self.mentat,
            model,
            &self.parts,
            self.fabric.is_some(),
            settings,
            &|msg| progress.note(msg),
        )?;
        if let Some(joining) = joining {
            joining.finish();
        }
        if let Some(ResolvedCluster {
            rank,
            peers,
            fabric,
        }) = resolved
        {
            self.rank = rank;
            self.peers = peers;
            if self.fabric.is_none() {
                self.fabric = fabric;
            }
        }
        self.session = Some(session.clone());
        Ok(Some(session))
    }

    /// Marks the active mentat compute agent as serving.
    pub(crate) fn mark_serving(&self) {
        if let Some(session) = &self.session {
            session.mark_serving();
        }
    }

    /// Applies `TESSERA_MENTAT*` defaults from the environment.
    pub fn apply_mentat_env(&mut self) -> Result<(), String> {
        self.apply_mentat(&tessera_frontend_settings::mentat())
    }

    /// Starts mentat rank election when enabled and not yet joined.
    pub fn ensure_mentat(
        &mut self,
        model: &str,
        settings: &Settings,
        progress: &Progress,
    ) -> Result<(), String> {
        if self.mentat.enabled() && self.session.is_none() {
            self.start_mentat(model, settings, progress)?;
        }
        Ok(())
    }

    /// Connects pre-load peer sockets, keeping them open.
    pub fn meet_peers(&mut self, progress: &Progress) -> Result<Option<PeerLink>, String> {
        if self.alone() || tessera_engine::sizer::counting() {
            return Ok(None);
        }
        if self.rank as usize >= self.peers.len() {
            return Err(format!("--rank {} needs --peers with it", self.rank));
        }
        let step = progress.step("sync peers", Unit::Items, None);
        let met = self.met(None)?;
        step.finish();
        Ok(Some(PeerLink(met)))
    }

    /// Exchanges memory bounds across peers, returning the element-wise minimum.
    pub fn sync_memory(
        &mut self,
        model: &str,
        settings: &Settings,
        progress: &Progress,
        mine: MemoryBounds,
    ) -> Result<MemoryBounds, String> {
        if self.alone() || tessera_engine::sizer::counting() {
            return Ok(mine);
        }
        self.ensure_mentat(model, settings, progress)?;
        if self.rank as usize >= self.peers.len() {
            return Err(format!("--rank {} needs --peers with it", self.rank));
        }
        let step = progress.step("sync memory", Unit::Items, None);
        let mut met = self.met(None)?;
        let raw = met
            .exchange(&mine.encode())
            .map_err(|e| format!("sync memory exchange: {e}"))?;
        let mut agreed = mine;
        for (r, bytes) in raw.iter().enumerate() {
            let other = MemoryBounds::decode(bytes)
                .ok_or_else(|| format!("rank {r} sent invalid memory bounds"))?;
            agreed = agreed.min(other);
        }
        step.finish();
        Ok(agreed)
    }

    /// Moves listener and mentat session out while keeping sizing layout.
    pub fn detach_prepared(&mut self) -> Ranks {
        Ranks {
            rank: self.rank,
            rank_set: self.rank_set,
            peers: self.peers.clone(),
            fabric: self.fabric.clone(),
            listener: self.listener.take(),
            mentat: self.mentat.clone(),
            session: self.session.take(),
            ..Ranks::default()
        }
    }

    /// Copies rank layout from `prepared` for dry-run sizing.
    pub fn copy_topology(&mut self, prepared: &Ranks) {
        if !prepared.alone() {
            self.rank = prepared.rank;
            self.rank_set = prepared.rank_set;
            self.peers = prepared.peers.clone();
            self.mentat = prepared.mentat.clone();
        }
    }

    /// Carries over the peer listener and mentat session from prepare.
    pub fn adopt_prepared(&mut self, prepared: Ranks) {
        if prepared.listener.is_some() {
            self.listener = prepared.listener;
        }
        if let Some(session) = prepared.session {
            self.rank = prepared.rank;
            self.peers = prepared.peers;
            if self.fabric.is_none() {
                self.fabric = prepared.fabric;
            }
            self.session = Some(session);
        }
    }

    /// Fabric topology name (`"ring"` or `"mesh"`), if known.
    pub fn fabric_kind(&self) -> Option<&'static str> {
        match self.fabric {
            Some(Fabric::Ring { .. }) => Some("ring"),
            Some(Fabric::Mesh(_) | Fabric::Pair { .. }) => Some("mesh"),
            None => None,
        }
    }

    /// The fabric, with any cable to this rank's partner.
    pub(crate) fn cabled(&self) -> Result<Option<Fabric>, String> {
        let partner = self.pairs.iter().find_map(|&[a, b]| match self.rank {
            r if r == a => Some(b),
            r if r == b => Some(a),
            _ => None,
        });
        match (&self.fabric, partner) {
            (fabric, None) => Ok(fabric.clone()),
            (Some(Fabric::Mesh(mesh)), Some(partner)) => {
                let direct = ports(&self.direct).map_err(|e| e.to_string())?;
                let mesh = mesh.clone();
                Ok(Some(Fabric::Pair {
                    mesh,
                    direct,
                    partner,
                }))
            }
            (_, Some(_)) => Err("--verbs-pair needs --verbs".into()),
        }
    }

    /// One engine, with no peers.
    pub fn alone(&self) -> bool {
        if self.peers.is_empty() && !self.rank_set {
            return !self.mentat.enabled() || self.mentat.effective_ranks() <= 1;
        }
        self.peers.is_empty() && self.rank == 0
    }

    /// Total ranks in this run.
    pub fn count(&self) -> usize {
        if !self.peers.is_empty() {
            return self.peers.len();
        }
        if self.mentat.enabled() {
            return self.mentat.effective_ranks().max(1) as usize;
        }
        1
    }

    /// This rank runs rank 0's launches and serves nothing.
    pub(crate) fn follows(&self) -> bool {
        self.rank != 0 && !tessera_engine::sizer::counting()
    }

    /// This rank's zero-based index.
    pub fn rank(&self) -> u32 {
        self.rank
    }

    /// How routed experts split across ranks.
    pub fn moe(&self) -> MoeShard {
        self.moe
    }

    /// The dtype unpinned sums' parts cross as, from `--sum-wire`.
    pub fn sum_wire(&self) -> Option<DType> {
        self.sum_wire
    }

    /// The verbs round limit, raised by `--join-timeout`.
    pub(crate) fn round_limit(&self) -> RoundLimit {
        self.mentat
            .join_timeout
            .map(RoundLimit::from_secs)
            .unwrap_or_default()
    }

    /// Each rank's share of split weights, from `--parts`.
    pub fn parts(&self) -> &[u32] {
        &self.parts
    }

    /// Joins the peers, if any, before a long load.
    pub(crate) fn join(
        &self,
        settings: &Settings,
        knobs: &Knobs,
        progress: &Progress,
    ) -> Result<Option<Links>, String> {
        self.joined(settings, knobs, progress, None)
    }

    /// Joins again under `recipe`'s shape, waiting for slower peers.
    pub(crate) fn rejoin(
        &self,
        settings: &Settings,
        recipe: &Recipe,
    ) -> Result<Option<Links>, String> {
        let progress = &Progress::default();
        self.joined(settings, &recipe.shape, progress, Some(REJOIN))
    }

    /// Joins peers with optional patience.
    fn joined(
        &self,
        settings: &Settings,
        knobs: &Knobs,
        progress: &Progress,
        wait: Option<Duration>,
    ) -> Result<Option<Links>, String> {
        if self.alone() {
            return Ok(None);
        }
        if tessera_engine::sizer::counting() {
            let ranks = self.count() as u32;
            let dry = || {
                Box::new(DryRank {
                    rank: self.rank,
                    ranks,
                }) as Box<dyn Transport>
            };
            return Ok(Some(([dry(), dry()], Grids::None, LinkInfo::default())));
        }
        if self.rank as usize >= self.peers.len() {
            return Err(format!("--rank {} needs --peers with it", self.rank));
        }
        let joining = progress.step("join ranks", Unit::Items, None);
        let links = self.join_peers(settings, knobs, wait, &joining.progress())?;
        joining.finish();
        Ok(Some(links))
    }

    /// This rank's sockets to each peer, within `wait` if given.
    fn met(&self, wait: Option<Duration>) -> Result<Box<dyn Transport>, String> {
        let listener = match (&self.listener, wait) {
            (None, None) => {
                let met = meet(self.rank, &self.peers, None).map_err(|e| e.to_string())?;
                return Ok(Box::new(met));
            }
            (Some(l), _) => l.try_clone(),
            (None, Some(_)) => TcpListener::bind(self.peers[self.rank as usize]),
        };
        let addr = self.peers[self.rank as usize];
        let listener =
            listener.map_err(|e| format!("rank {} failed binding {addr}: {e}", self.rank))?;
        let met = match wait {
            Some(wait) => sockets_within(self.rank, listener, &self.peers, wait, None),
            None => sockets(self.rank, listener, &self.peers),
        };
        Ok(Box::new(met.map_err(|e| e.to_string())?))
    }

    fn join_peers(
        &self,
        settings: &Settings,
        knobs: &Knobs,
        wait: Option<Duration>,
        progress: &Progress,
    ) -> Result<Links, String> {
        let _release = self.session.as_deref().map(ClaimRelease);
        if self.session.is_none()
            && (self.whole || matches!(self.sums, Sums::Grid | Sums::Arx))
            && self.fabric.is_none()
        {
            return Err("--sums grid, arx or whole needs --verbs or --ring".into());
        }
        let mut met = self.met(wait)?;
        let round = self.round_limit();
        let fabric = match &self.session {
            Some(session) => session.agree_fabric(&mut *met, self.fabric.as_ref())?,
            None => self.cabled()?,
        };
        let fabric = fabric.map(|f| f.classed(self.tclass));
        let fabric = fabric.as_ref();
        if (self.whole || matches!(self.sums, Sums::Grid | Sums::Arx)) && fabric.is_none() {
            return Err("--sums grid, arx or whole needs --verbs or --ring".into());
        }
        let loopback = self.peers.iter().all(|a| a.ip().is_loopback());
        let caps =
            exchange_caps(&mut *met, settings, fabric, loopback).map_err(|e| e.to_string())?;
        if self.whole {
            let fabric = fabric.expect("fabric checked");
            let steps = resident(&mut *met, fabric, settings)
                .map(Grids::Steps)
                .map_err(|e| e.to_string())?;
            let link = resolve_link(&mut *met, Sums::Grid, &caps, Some(fabric))
                .map_err(|e| e.to_string())?;
            let both = connect_links(met, Some(fabric), &steps, round)?;
            return Ok((both, steps, link));
        }
        let auto = self.sums == Sums::Auto;
        let mut chosen = choose_sums(self.sums, &caps);
        let grids = match (chosen, fabric) {
            (Sums::P2p, _) => match p2p(&mut *met, settings, knobs) {
                Ok(s) => Grids::Sums(s),
                Err(e) if auto => {
                    if self.rank == 0 {
                        eprintln!("rank 0: p2p unavailable ({e}), falling back to host");
                    }
                    chosen = Sums::Host;
                    Grids::None
                }
                Err(e) => return Err(e.to_string()),
            },
            (Sums::Grid, Some(fabric)) => grid(&mut *met, fabric, settings, knobs)
                .map(Grids::Sums)
                .map_err(|e| e.to_string())?,
            (Sums::Arx, Some(fabric)) => arx_sums(&mut *met, fabric, settings, knobs, progress)
                .map(Grids::Sums)
                .map_err(|e| e.to_string())?,
            (Sums::Grid | Sums::Arx, None) => {
                return Err("--sums grid, arx or whole needs --verbs or --ring".into());
            }
            (Sums::Host | Sums::Auto, _) => Grids::None,
        };
        let link = resolve_link(&mut *met, chosen, &caps, fabric).map_err(|e| e.to_string())?;
        if self.rank == 0 {
            self.log_comms(auto, chosen, &grids, link);
        }
        let both = connect_links(met, fabric, &grids, round)?;
        Ok((both, grids, link))
    }

    fn log_comms(&self, auto: bool, chosen: Sums, grids: &Grids, link: LinkInfo) {
        let wire = self
            .sum_wire
            .or_else(|| match grids {
                Grids::Sums(s) => Some(s.wire()),
                _ => None,
            })
            .map_or("auto", DType::name);
        let (how, link) = (if auto { "auto -> " } else { "" }, link.describe());
        eprintln!(
            "rank 0: sums {how}{} (wire {wire}, link {link})",
            chosen.name()
        );
    }

    /// The engine, over `links` if the rank joined peers.
    #[cfg(test)]
    pub(crate) fn open(
        &self,
        links: Option<Links>,
        graph: Graph,
        context: usize,
        at: (&Recipe, &Settings),
    ) -> Result<Engine, String> {
        self.open_bounded(links, graph, context, at, None)
    }

    /// As `open`, bounding each rank's own KV heads.
    pub(crate) fn open_bounded(
        &self,
        links: Option<Links>,
        graph: Graph,
        context: usize,
        (recipe, settings): (&Recipe, &Settings),
        bounded: Option<tessera_engine::BoundedKvConfig>,
    ) -> Result<Engine, String> {
        let opened = match links {
            None => match bounded {
                Some(cfg) => Engine::open_bounded(graph, context, recipe, settings, cfg),
                None => Engine::open(graph, context, recipe, settings),
            },
            Some(([sums, control], grids, link)) => {
                let gpu = settings.gpu().is_some();
                let place = Place::mesh(self.count(), self.parts.clone(), gpu).with_link(
                    link.latency,
                    link.rate,
                    link.tag,
                );
                if let MoeShard::Grid(tp) = self.moe
                    && tp > 1
                    && tp as usize != place.parts.ranks()
                    && place.parts.group(tp, 0).is_none()
                {
                    let n = place.parts.ranks();
                    return Err(format!(
                        "--moe tp{tp} requires even parts divisible by {tp} across {n} ranks"
                    ));
                }
                if let MoeShard::GridBal(tp, x) = self.moe {
                    let n = place.parts.ranks();
                    let ok = if tp <= 1 {
                        n >= 2 && place.parts.is_even()
                    } else if tp as usize == n {
                        true
                    } else {
                        place.parts.group(tp, 0).is_some_and(|(ep, _, _)| ep >= 2)
                    };
                    if !ok {
                        return Err(format!(
                            "--moe tp{tp}+{x} requires even parts with >= 2 EP groups across {n} ranks"
                        ));
                    }
                }
                if let MoeShard::EpBal(x) = self.moe
                    && (place.parts.ranks() < 2 || place.parts.0.windows(2).any(|w| w[0] != w[1]))
                {
                    return Err(format!(
                        "--moe ep+{x} requires even parts across >= 2 ranks"
                    ));
                }
                let (sums_grid, steps) = match grids {
                    Grids::None => (None, None),
                    Grids::Sums(s) => (Some(s), None),
                    Grids::Steps(g) => (None, Some(g)),
                };
                let place = (place.with_grid(sums_grid))
                    .with_moe(self.moe)
                    .with_wire(self.sum_wire);
                let at = (recipe, settings);
                let opened = match bounded {
                    Some(cfg) => {
                        Engine::open_ranked_bounded(graph, context, at, place, sums, control, cfg)
                    }
                    None => Engine::open_ranked(graph, context, at, place, sums, control),
                };
                opened.and_then(|mut e| {
                    steps.map(|g| e.persist(g)).transpose()?;
                    Ok(e)
                })
            }
        };
        opened.map_err(|e| e.to_string())
    }
}

/// One transport shared between `[sums, control]` holders taking turns.
pub(crate) struct SharedControl(pub(crate) Rc<RefCell<Box<dyn Transport>>>);

impl Transport for SharedControl {
    fn rank(&self) -> u32 {
        self.0.borrow().rank()
    }

    fn ranks(&self) -> u32 {
        self.0.borrow().ranks()
    }

    fn max_exchange(&self) -> Option<usize> {
        self.0.borrow().max_exchange()
    }

    fn exchange(&mut self, mine: &[u8]) -> Result<Vec<Vec<u8>>, CommError> {
        self.0.borrow_mut().exchange(mine)
    }
}

/// How `[sums, control]` transports attach to `fabric` alongside `grids`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ControlMode {
    /// No RDMA fabric: share TCP sockets across sums and control.
    HostOnly,
    /// Host collectives over full-capacity RDMA verbs.
    FullFabric,
    /// GPU collectives active: keep a lightweight RDMA control fabric alive.
    ControlFabric,
}

pub(crate) fn control_mode(has_grid: bool, has_fabric: bool) -> ControlMode {
    match (has_fabric, has_grid) {
        (false, _) => ControlMode::HostOnly,
        (true, false) => ControlMode::FullFabric,
        (true, true) => ControlMode::ControlFabric,
    }
}

/// Connects `[sums, control]`, keeping RDMA control under GPU grids.
fn connect_links(
    mut met: Box<dyn Transport>,
    fabric: Option<&Fabric>,
    grids: &Grids,
    round: RoundLimit,
) -> Result<[Box<dyn Transport>; 2], String> {
    match control_mode(!matches!(grids, Grids::None), fabric.is_some()) {
        ControlMode::HostOnly => join_with_round(met, None, round).map_err(|e| e.to_string()),
        ControlMode::FullFabric => join_with_round(met, fabric, round).map_err(|e| e.to_string()),
        ControlMode::ControlFabric => {
            let fabric = fabric.expect("fabric checked");
            let (rank, ranks) = (met.rank(), met.ranks());
            let mut verbs = Verbs::connect(rank, ranks, fabric, CONTROL_CAPACITY, &mut *met)
                .map_err(|e| e.to_string())?;
            verbs.set_round_limit(round);
            if rank == 0 {
                eprintln!(
                    "rank 0: control over {} RDMA lanes ({CONTROL_MAX_INLINE}B inline)",
                    fabric.lanes()
                );
            }
            let ctl =
                ControlTransport::new(verbs, met, CONTROL_MAX_INLINE).map_err(|e| e.to_string())?;
            let shared: Rc<RefCell<Box<dyn Transport>>> = Rc::new(RefCell::new(Box::new(ctl)));
            Ok([
                Box::new(SharedControl(shared.clone())),
                Box::new(SharedControl(shared)),
            ])
        }
    }
}

/// Releases a held mentat claim when peer join returns.
struct ClaimRelease<'a>(&'a ClusterSession);

impl Drop for ClaimRelease<'_> {
    fn drop(&mut self) {
        self.0.release_claim();
    }
}

/// Per-rank serving configuration checked across peers before compilation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RankConfig {
    pub slots: usize,
    pub max_model_len: usize,
    pub kv_cache_tokens: Option<usize>,
    pub kv_dtype: Option<String>,
    #[serde(default)]
    pub clamp_kv: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub steering: bool,
}

impl RankConfig {
    /// Reads the rank-checked fields from `o`.
    pub fn from_options(o: &crate::start::Options) -> Self {
        Self {
            slots: o.slots,
            max_model_len: o.max_model_len,
            kv_cache_tokens: o.kv_cache_tokens,
            kv_dtype: o.kv_dtype.clone(),
            clamp_kv: o.clamp_kv,
            steering: o.steers(),
        }
    }
}

/// Requested config and optional local clamp exchanged before load.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct KvSync {
    ok: Option<(RankConfig, Option<usize>)>,
}

/// Checks that every rank's `RankConfig` fields match.
fn diff_configs(configs: &[RankConfig]) -> Result<(), String> {
    if configs.is_empty() {
        return Ok(());
    }
    if configs.iter().any(|c| c.steering != configs[0].steering) {
        return Err("rank configuration mismatch: steering".into());
    }
    let rows = [
        (
            "slots",
            configs
                .iter()
                .map(|c| c.slots.to_string())
                .collect::<Vec<_>>(),
        ),
        (
            "max_model_len",
            configs
                .iter()
                .map(|c| c.max_model_len.to_string())
                .collect(),
        ),
        (
            "kv_cache_tokens",
            configs
                .iter()
                .map(|c| {
                    c.kv_cache_tokens
                        .map_or_else(|| "auto".into(), |n| n.to_string())
                })
                .collect(),
        ),
        (
            "kv_dtype",
            configs
                .iter()
                .map(|c| c.kv_dtype.as_deref().unwrap_or("default").into())
                .collect(),
        ),
        (
            "clamp_kv",
            configs.iter().map(|c| c.clamp_kv.to_string()).collect(),
        ),
    ];
    let mut diffs = Vec::new();
    for (name, vals) in rows {
        if vals.iter().any(|v| v != &vals[0]) {
            let listed: Vec<_> = vals
                .iter()
                .enumerate()
                .map(|(r, v)| format!("rank {r}={v}"))
                .collect();
            diffs.push(format!("{name} ({})", listed.join(", ")));
        }
    }
    if !diffs.is_empty() {
        return Err(format!(
            "rank configuration mismatch before compile: {}",
            diffs.join("; ")
        ));
    }
    Ok(())
}

/// Verifies ranks agree on KV and slot settings before compiling.
pub(crate) fn check_config(
    links: &mut Option<Links>,
    o: &crate::start::Options,
) -> Result<(), String> {
    let Some(([_, control], _, _)) = links.as_mut() else {
        return Ok(());
    };
    let mine = RankConfig::from_options(o);
    let encoded = serde_json::to_vec(&mine).map_err(|e| format!("encoding rank config: {e}"))?;
    let raw = control
        .exchange(&encoded)
        .map_err(|e| format!("rank config sync failed: {e}"))?;
    let mut configs = Vec::with_capacity(raw.len());
    for (r, bytes) in raw.iter().enumerate() {
        let cfg: RankConfig = serde_json::from_slice(bytes)
            .map_err(|e| format!("rank {r} sent invalid rank config: {e}"))?;
        configs.push(cfg);
    }
    diff_configs(&configs)
}

/// Offline transport used when sizing a ranked layout.
struct DryRank {
    rank: u32,
    ranks: u32,
}

impl Transport for DryRank {
    fn rank(&self) -> u32 {
        self.rank
    }

    fn ranks(&self) -> u32 {
        self.ranks
    }

    fn exchange(&mut self, mine: &[u8]) -> Result<Vec<Vec<u8>>, CommError> {
        Ok(vec![mine.to_vec(); self.ranks as usize])
    }
}
