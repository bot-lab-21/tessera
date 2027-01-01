//! Immutable steering profiles and exact request identities.

mod glp;
mod profile;
use profile::Schedule;

use crate::SteerNamespace;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::path::Path;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    #[default]
    Project,
    Add,
    Rotate,
}

impl Mode {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw {
            "project" => Ok(Self::Project),
            "add" => Ok(Self::Add),
            "rotate" => Ok(Self::Rotate),
            _ => Err(format!("invalid steering mode: {raw}")),
        }
    }

    pub fn code(self) -> f32 {
        match self {
            Self::Project => 0.0,
            Self::Add => 1.0,
            Self::Rotate => 2.0,
        }
    }

    fn range(self) -> std::ops::RangeInclusive<f64> {
        match self {
            Self::Project => 0.0..=4.0,
            Self::Add | Self::Rotate => -4.0..=4.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Scope {
    Shared = 1,
    Full = 2,
}

#[derive(Debug)]
pub struct Profile {
    pub name: String,
    pub scope: Scope,
    pub mode: Mode,
    pub hidden_size: usize,
    pub layer_count: usize,
    pub layers: Vec<u32>,
    pub alphas: Vec<f32>,
    pub directions: Vec<f32>,
    pub manifest_sha256: [u8; 32],
    schedule: [u8; 32],
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SteerSelection {
    pub slot: u32,
    pub scale_bits: u32,
    pub namespace: SteerNamespace,
}

#[derive(Debug, Clone, Default)]
pub struct SteeringPlan {
    profiles: Option<Arc<[Profile]>>,
    forced: Option<SteerSelection>,
}

#[derive(Clone, Copy)]
struct Model<'a> {
    hidden: usize,
    layers: usize,
    revision: Option<&'a str>,
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let mut out = String::with_capacity(2 * bytes.len());
    for b in bytes {
        write!(out, "{b:02x}").expect("write to string");
    }
    out
}

impl SteeringPlan {
    pub fn load(
        paths: &str,
        force: Option<f64>,
        hidden: usize,
        layers: usize,
        revision: Option<&str>,
    ) -> Result<Self, String> {
        Self::load_with_mode(paths, force, None, hidden, layers, revision)
    }

    pub fn load_with_mode(
        paths: &str,
        force: Option<f64>,
        mode: Option<Mode>,
        hidden: usize,
        layers: usize,
        revision: Option<&str>,
    ) -> Result<Self, String> {
        if paths.is_empty() && force.is_none() && mode.is_none() {
            return Ok(Self::default());
        }
        if paths.is_empty() {
            return Err("--steering-profile is required".into());
        }
        if force.is_some() && paths.contains(',') {
            return Err("--steering-force requires exactly one profile".into());
        }
        let model = Model {
            hidden,
            layers,
            revision,
        };
        let mut profiles = Vec::new();
        let mut names = HashSet::new();
        for path in paths.split(',').map(str::trim) {
            if path.is_empty() {
                return Err("empty steering profile path".into());
            }
            let mut profile = profile::load_profile(Path::new(path), model)
                .map_err(|e| format!("steering profile {path}: {e}"))?;
            if let Some(m) = mode
                && m != profile.mode
            {
                profile.mode = m;
                let mut h = Sha256::new();
                h.update(profile.schedule);
                h.update([m as u8]);
                profile.schedule = h.finalize().into();
            }
            if !names.insert(profile.name.clone()) {
                return Err(format!("duplicate steering profile {}", profile.name));
            }
            u32::try_from(profiles.len()).map_err(|_| "steering slot overflow")?;
            profiles.push(profile);
        }
        let forced = if let Some(scale) = force {
            let range = profiles[0].mode.range();
            if !range.contains(&scale) || scale as f32 == 0.0 {
                return Err(format!(
                    "--steering-force requires a nonzero FP32 scale in {range:?}"
                ));
            }
            Some(profiles[0].select(0, scale as f32))
        } else {
            None
        };
        Ok(Self {
            profiles: Some(profiles.into()),
            forced,
        })
    }

    pub fn enabled(&self) -> bool {
        self.profiles.is_some()
    }

    pub fn profiles(&self) -> &[Profile] {
        self.profiles.as_deref().unwrap_or_default()
    }

    pub fn resolve(
        &self,
        name: Option<&str>,
        scale: Option<f64>,
    ) -> Result<SteerSelection, (String, &'static str)> {
        const PROFILE: &str = "steering_profile";
        const SCALE: &str = "steering_scale";
        let requested = if let Some(name) = name {
            let (slot, profile) = self
                .profiles()
                .iter()
                .enumerate()
                .find(|(_, p)| p.name == name)
                .ok_or_else(|| (format!("unknown {PROFILE}: {name}"), PROFILE))?;
            let scale = scale.unwrap_or(1.0);
            let range = profile.mode.range();
            if !range.contains(&scale) {
                return Err((format!("{SCALE} must be finite in {range:?}"), SCALE));
            }
            profile.select(slot as u32, scale as f32)
        } else if let Some(scale) = scale {
            if scale != 0.0 {
                return Err((format!("nonzero {SCALE} requires {PROFILE}"), SCALE));
            }
            SteerSelection::default()
        } else {
            return Ok(self.forced.unwrap_or_default());
        };
        if self.forced.is_some_and(|forced| forced != requested) {
            let field = if scale.is_some() { SCALE } else { PROFILE };
            return Err(("request conflicts with --steering-force".into(), field));
        }
        Ok(requested)
    }

    pub fn health(&self) -> Value {
        let profiles: Vec<_> = self
            .profiles()
            .iter()
            .map(|p| {
                json!({
                    "name": p.name,
                    "manifest_sha256": hex(&p.manifest_sha256),
                    "scope": p.scope,
                    "mode": p.mode,
                    "layers_count": p.layers.len(),
                    "hidden_size": p.hidden_size,
                    "layer_count": p.layer_count,
                })
            })
            .collect();
        json!({
            "enabled": self.enabled(),
            "forced": self.forced.is_some(),
            "forced_scale": self.forced.map(|s| f32::from_bits(s.scale_bits)),
            "profiles": profiles,
        })
    }
}

impl Profile {
    fn select(&self, slot: u32, scale: f32) -> SteerSelection {
        if scale == 0.0 {
            return SteerSelection::default();
        }
        let mut bytes = [0; 70];
        bytes[0] = 1;
        bytes[1..33].copy_from_slice(&self.manifest_sha256);
        bytes[33] = self.scope as u8;
        bytes[34..66].copy_from_slice(&self.schedule);
        bytes[66..].copy_from_slice(&scale.to_le_bytes());
        SteerSelection {
            slot,
            scale_bits: scale.to_bits(),
            namespace: SteerNamespace(bytes),
        }
    }
}

const MANIFEST: usize = 1 << 20;
const PAYLOAD: usize = 64 << 20;
// Each manifest byte can require six JSON bytes.
const HEADER: usize = 6 * MANIFEST + MANIFEST;

// Struct deserialization otherwise accepts positional arrays.
