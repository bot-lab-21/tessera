use std::fs::File;
use std::io::Read;
use std::path::Path;

use serde::de::{IntoDeserializer, MapAccess, Visitor, value::MapAccessDeserializer};
use serde::{Deserialize, Deserializer, Serialize};
use sha2::{Digest, Sha256};

use super::{HEADER, MANIFEST, Mode, Model, PAYLOAD, Profile, Scope, glp, hex};

fn object<'de, D: Deserializer<'de>, T: Deserialize<'de>>(d: D) -> Result<T, D::Error> {
    struct Fields<T>(std::marker::PhantomData<T>);

    impl<'de, T: Deserialize<'de>> Visitor<'de> for Fields<T> {
        type Value = T;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("an object")
        }

        fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<T, A::Error> {
            T::deserialize(MapAccessDeserializer::new(map))
        }
    }

    d.deserialize_map(Fields(std::marker::PhantomData))
}

fn keyword<'de, D: Deserializer<'de>, T: Deserialize<'de>>(d: D) -> Result<T, D::Error> {
    T::deserialize(String::deserialize(d)?.into_deserializer())
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Identity {
    pub(super) name: String,
    revision: String,
    tokenizer_revision: String,
    weight_set: String,
    chat_template_sha256: String,
    hidden_size: u32,
    layer_count: u32,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Directions {
    file: String,
    dtype: String,
    byte_count: usize,
    sha256: String,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Datasets {
    train: String,
    validation: String,
    #[serde(rename = "final")]
    final_set: String,
}

fn optional_hash<'de, D: Deserializer<'de>>(d: D) -> Result<Option<String>, D::Error> {
    String::deserialize(d).map(Some)
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Provenance {
    extraction_tool: String,
    extraction_commit: String,
    #[serde(deserialize_with = "object")]
    dataset_manifests: Datasets,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "optional_hash"
    )]
    fit_sha256: Option<String>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "optional_hash"
    )]
    capture_manifest_sha256: Option<String>,
    family: Option<String>,
    direction_layer: Option<u32>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    schema_version: u32,
    profile_name: String,
    #[serde(deserialize_with = "object")]
    model: Identity,
    #[serde(deserialize_with = "keyword")]
    pub(super) scope: Scope,
    #[serde(default, deserialize_with = "keyword")]
    pub(super) mode: Mode,
    pub(super) layers: Vec<u32>,
    pub(super) alphas: Vec<f64>,
    #[serde(deserialize_with = "object")]
    directions: Directions,
    #[serde(deserialize_with = "object")]
    provenance: Provenance,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Tensor {
    dtype: String,
    shape: [usize; 2],
    #[serde(rename = "data_offsets")]
    span: [usize; 2],
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Metadata {
    format: String,
    #[serde(alias = "gr8_manifest", rename = "tessera_manifest")]
    manifest: String,
    manifest_sha256: String,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Header {
    #[serde(rename = "__metadata__", deserialize_with = "object")]
    metadata: Metadata,
    #[serde(deserialize_with = "object")]
    directions: Tensor,
}

fn bounded(path: &Path, limit: usize) -> Result<Vec<u8>, String> {
    let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let meta = file.metadata().map_err(|e| e.to_string())?;
    if !meta.is_file() || meta.len() > limit as u64 {
        return Err(format!("expected a regular file of at most {limit} bytes"));
    }
    let mut data = Vec::with_capacity(meta.len() as usize);
    file.take(meta.len() + 1)
        .read_to_end(&mut data)
        .map_err(|e| e.to_string())?;
    if data.len() as u64 != meta.len() {
        return Err("file length changed while reading".into());
    }
    Ok(data)
}

pub(super) fn load_profile(path: &Path, model: Model<'_>) -> Result<Profile, String> {
    if path.is_dir() {
        let raw = bounded(&path.join("manifest.json"), MANIFEST)?;
        let payload = bounded(&path.join("directions.f32"), PAYLOAD)?;
        return manifest(&raw, &payload, model, None);
    }
    let data = bounded(path, HEADER + PAYLOAD + 8)?;
    load_profile_bytes(&data, model)
}

pub(super) fn load_profile_bytes(data: &[u8], model: Model<'_>) -> Result<Profile, String> {
    if data.len() > HEADER + PAYLOAD + 8 {
        return Err("steering profile exceeds size limit".into());
    }
    if data.starts_with(b"GGUF") {
        return glp::load(data, model);
    }
    let (len, rest) = data
        .split_first_chunk::<8>()
        .ok_or("truncated safetensors")?;
    let size = u64::from_le_bytes(*len);
    if size > HEADER as u64 || rest.first() != Some(&b'{') {
        return Err("invalid safetensors header".into());
    }
    let (raw, payload) = rest
        .split_at_checked(size as usize)
        .ok_or("short safetensors header")?;
    let header: Header = serde_json::from_slice(raw).map_err(|e| format!("safetensors: {e}"))?;
    let meta = header.metadata;
    if !matches!(
        meta.format.as_str(),
        "gr8-steering-profile-v1" | "tessera-steering-profile-v1"
    ) {
        return Err("unsupported steering format".into());
    }
    let bytes = meta.manifest.as_bytes();
    if hex(&Sha256::digest(bytes)) != meta.manifest_sha256 {
        return Err("manifest_sha256 mismatch".into());
    }
    manifest(bytes, payload, model, Some(header.directions))
}

fn manifest(
    raw: &[u8],
    payload: &[u8],
    model: Model<'_>,
    tensor: Option<Tensor>,
) -> Result<Profile, String> {
    if raw.len() > MANIFEST {
        return Err("steering manifest exceeds 1 MiB".into());
    }
    let mut reader = serde_json::Deserializer::from_slice(raw);
    let m: Manifest = object(&mut reader).map_err(|e| format!("manifest: {e}"))?;
    reader.end().map_err(|e| format!("manifest: {e}"))?;
    let id = m.model;
    let p = m.provenance;
    let sets = p.dataset_manifests;
    if m.schema_version != 1 {
        return Err("unsupported steering schema_version".into());
    }
    if id.hidden_size as usize != model.hidden
        || id.layer_count as usize != model.layers
        || model.revision.is_some_and(|r| r != id.revision)
    {
        return Err("model hidden_size, layer_count or revision mismatch".into());
    }
    let hashes = [
        &id.weight_set,
        &id.chat_template_sha256,
        &sets.train,
        &sets.validation,
        &sets.final_set,
    ];
    if hashes
        .into_iter()
        .chain(p.fit_sha256.as_ref())
        .chain(p.capture_manifest_sha256.as_ref())
        .any(|h| {
            h.len() != 64
                || !h
                    .bytes()
                    .all(|b| b.is_ascii_digit() || matches!(b, b'a'..=b'f'))
        })
        || [
            &id.name,
            &id.revision,
            &id.tokenizer_revision,
            &p.extraction_tool,
            &p.extraction_commit,
        ]
        .iter()
        .any(|s| s.is_empty())
        || !matches!(
            p.family.as_deref(),
            None | Some("per-layer" | "global-band")
        )
        || p.direction_layer.is_some_and(|l| l >= id.layer_count)
    {
        return Err("invalid steering model or provenance".into());
    }
    let d = m.directions;
    if d.file != "directions.f32"
        || d.dtype != "float32-le"
        || d.byte_count != payload.len()
        || tensor.is_some_and(|t| {
            t.dtype != "F32"
                || t.shape != [m.layers.len(), model.hidden]
                || t.span != [0, payload.len()]
        })
    {
        return Err("invalid steering directions shape, span or dtype".into());
    }
    Schedule {
        name: m.profile_name,
        scope: m.scope,
        mode: m.mode,
        layers: m.layers,
        alphas: m.alphas,
    }
    .validate(model, raw, payload, &d.sha256)
}

pub(super) struct Schedule {
    pub(super) name: String,
    pub(super) scope: Scope,
    pub(super) mode: Mode,
    pub(super) layers: Vec<u32>,
    pub(super) alphas: Vec<f64>,
}

impl Schedule {
    pub(super) fn validate(
        self,
        model: Model<'_>,
        raw: &[u8],
        payload: &[u8],
        digest: &str,
    ) -> Result<Profile, String> {
        if self.name.len() > 128
            || !self.name.starts_with(|c: char| c.is_ascii_alphanumeric())
            || !self
                .name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
        {
            return Err("invalid steering profile_name".into());
        }
        if model.hidden == 0
            || self.layers.is_empty()
            || self.layers.len() != self.alphas.len()
            || self.layers.windows(2).any(|w| w[1] <= w[0])
            || self.layers.iter().any(|&l| l as usize >= model.layers)
            || self.alphas.iter().any(|a| !self.mode.range().contains(a))
        {
            return Err("invalid steering layers or alphas".into());
        }
        if payload.len() > PAYLOAD
            || self
                .layers
                .len()
                .checked_mul(model.hidden)
                .and_then(|n| n.checked_mul(4))
                != Some(payload.len())
        {
            return Err("steering directions byte_count mismatch".into());
        }
        if hex(&Sha256::digest(payload)) != digest {
            return Err("steering directions sha256 mismatch".into());
        }
        let directions: Vec<_> = payload
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        for row in directions.chunks_exact(model.hidden) {
            let norm = row
                .iter()
                .map(|&x| f64::from(x).powi(2))
                .sum::<f64>()
                .sqrt();
            if !(0.999..=1.001).contains(&norm) {
                return Err("non-finite or non-unit steering direction".into());
            }
        }
        let mut schedule = Sha256::new();
        schedule.update([self.scope as u8]);
        let mut alphas = Vec::with_capacity(self.alphas.len());
        for (layer, alpha) in self.layers.iter().zip(self.alphas) {
            schedule.update(layer.to_le_bytes());
            schedule.update((alpha as f32).to_le_bytes());
            alphas.push(alpha as f32);
        }
        Ok(Profile {
            name: self.name,
            scope: self.scope,
            mode: self.mode,
            hidden_size: model.hidden,
            layer_count: model.layers,
            layers: self.layers,
            alphas,
            directions,
            manifest_sha256: Sha256::digest(raw).into(),
            schedule: schedule.finalize().into(),
        })
    }
}

impl Profile {
    /// Decodes and validates a steering profile from bytes.
    pub fn from_bytes(
        data: &[u8],
        hidden: usize,
        layers: usize,
        revision: Option<&str>,
    ) -> Result<Self, String> {
        load_profile_bytes(
            data,
            Model {
                hidden,
                layers,
                revision,
            },
        )
    }

    /// Encodes this profile as a safetensors blob.
    pub fn encode_safetensors(
        &self,
        model_name: &str,
        weight_set: Option<&str>,
        chat_template_sha256: Option<&str>,
    ) -> Result<Vec<u8>, String> {
        if self.layers.is_empty() || self.hidden_size == 0 {
            return Err("cannot encode empty steering profile".into());
        }
        let mut payload = Vec::with_capacity(self.directions.len() * 4);
        for &v in &self.directions {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let payload_sha = hex(&Sha256::digest(&payload));
        let zero = "0".repeat(64);
        let ds_sha = hex(&Sha256::digest(self.name.as_bytes()));
        let m = Manifest {
            schema_version: 1,
            profile_name: self.name.clone(),
            model: Identity {
                name: if model_name.is_empty() {
                    "local".into()
                } else {
                    model_name.into()
                },
                revision: "local".into(),
                tokenizer_revision: "local".into(),
                weight_set: weight_set.unwrap_or(&zero).into(),
                chat_template_sha256: chat_template_sha256.unwrap_or(&zero).into(),
                hidden_size: self.hidden_size as u32,
                layer_count: self.layer_count as u32,
            },
            scope: self.scope,
            mode: self.mode,
            layers: self.layers.clone(),
            alphas: self.alphas.iter().map(|&a| f64::from(a)).collect(),
            directions: Directions {
                file: "directions.f32".into(),
                dtype: "float32-le".into(),
                byte_count: payload.len(),
                sha256: payload_sha,
            },
            provenance: Provenance {
                extraction_tool: "tesserax".into(),
                extraction_commit: "local".into(),
                dataset_manifests: Datasets {
                    train: ds_sha.clone(),
                    validation: ds_sha.clone(),
                    final_set: ds_sha,
                },
                fit_sha256: None,
                capture_manifest_sha256: None,
                family: Some("per-layer".into()),
                direction_layer: None,
            },
        };
        let mut manifest_text =
            serde_json::to_string_pretty(&m).map_err(|e| format!("manifest: {e}"))?;
        manifest_text.push('\n');
        let manifest_sha = hex(&Sha256::digest(manifest_text.as_bytes()));
        let header = Header {
            metadata: Metadata {
                format: "tessera-steering-profile-v1".into(),
                manifest: manifest_text,
                manifest_sha256: manifest_sha,
            },
            directions: Tensor {
                dtype: "F32".into(),
                shape: [self.layers.len(), self.hidden_size],
                span: [0, payload.len()],
            },
        };
        let mut hdr = serde_json::to_vec(&header).map_err(|e| format!("header: {e}"))?;
        while !hdr.len().is_multiple_of(8) {
            hdr.push(b' ');
        }
        let mut out = Vec::with_capacity(8 + hdr.len() + payload.len());
        out.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        out.extend_from_slice(&hdr);
        out.extend_from_slice(&payload);
        Ok(out)
    }

    /// Builds a validated in-memory profile from unit directions.
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        name: String,
        scope: Scope,
        mode: Mode,
        hidden: usize,
        layer_count: usize,
        layers: Vec<u32>,
        alphas: Vec<f64>,
        directions: &[f32],
    ) -> Result<Self, String> {
        let mut payload = Vec::with_capacity(directions.len() * 4);
        for &v in directions {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let digest = hex(&Sha256::digest(&payload));
        Schedule {
            name,
            scope,
            mode,
            layers,
            alphas,
        }
        .validate(
            Model {
                hidden,
                layers: layer_count,
                revision: None,
            },
            &payload,
            &payload,
            &digest,
        )
    }
}
