//! Model defaults for unset sampling knobs.

use tessera_engine::Sampling;

/// The model's own values for unset request knobs.
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct SamplingDefaults {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub think_temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_k: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_p: Option<f32>,
}

impl SamplingDefaults {
    /// Whether no sampling defaults are set.
    pub fn is_empty(&self) -> bool {
        self.temperature.is_none()
            && self.think_temperature.is_none()
            && self.top_p.is_none()
            && self.top_k.is_none()
            && self.min_p.is_none()
    }

    /// Resolves request sampling knobs against model defaults.
    pub fn resolve(
        &self,
        temperature: Option<f32>,
        think_temperature: Option<f32>,
        top_p: Option<f32>,
        top_k: Option<i64>,
        min_p: Option<f32>,
        seed: Option<i64>,
    ) -> Result<Sampling, (&'static str, &'static str)> {
        let think_temperature = think_temperature.or_else(|| {
            temperature
                .is_none()
                .then_some(self.think_temperature)
                .flatten()
        });
        let temperature = temperature.or(self.temperature).unwrap_or(0.0);
        if !temperature.is_finite() || temperature < 0.0 {
            return Err(("temperature must be non-negative", "temperature"));
        }
        if let Some(t) = think_temperature
            && (!t.is_finite() || t < 0.0)
        {
            return Err((
                "think_temperature must be non-negative",
                "think_temperature",
            ));
        }
        let top_p = top_p.or(self.top_p).unwrap_or(1.0);
        if !top_p.is_finite() || top_p <= 0.0 || top_p > 1.0 {
            return Err(("top_p must be in (0, 1]", "top_p"));
        }
        let top_k = match top_k.or(self.top_k) {
            None | Some(-1) | Some(0) => 0,
            Some(k) if k > 0 => k as usize,
            Some(_) => return Err(("top_k must be -1 or non-negative", "top_k")),
        };
        let min_p = min_p.or(self.min_p).unwrap_or(0.0);
        if !min_p.is_finite() || !(0.0..=1.0).contains(&min_p) {
            return Err(("min_p must be in [0, 1]", "min_p"));
        }
        Ok(Sampling {
            temperature,
            think_temperature,
            top_p,
            top_k,
            min_p,
            seed: seed.map(|s| s as u64),
        })
    }
}
