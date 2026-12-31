//! `image`: pictures from a prompt, as PNG files.

use super::{Run, Sink, Task, Usage};
use crate::Error;
use crate::api::{EditRef, EditRequest, Image as Picture, Model, fresh};
use std::path::PathBuf;

/// Make PNG pictures from a prompt.
#[derive(Task)]
#[task(kind = "image", example = "draw two pictures of a red bicycle")]
pub struct Image {
    /// The subject of the pictures.
    #[arg(positional, min = 1, example = "a red bicycle")]
    pub prompt: String,
    /// How many pictures to make.
    #[arg(value = "<k>", min = 1, example = 2)]
    pub n: Option<usize>,
    /// The seed that repeats a set of pictures.
    #[arg(value = "<s>", cli_only)]
    pub seed: Option<u32>,
    /// Pixels a side, and the largest size the load plans.
    #[arg(flag = "--image-size", value = "<px>", load, cli_only)]
    pub size: Option<usize>,
    /// Flags the image pipelines own, passed to the load.
    #[arg(extra)]
    pub pipeline: Vec<String>,
    /// Reference image `path` or `path:strength` in `[0, 1]`.
    #[arg(flag = "--ref", value = "<path[:strength]>", cli_only)]
    pub refs: Vec<String>,
    /// Noise fraction in `[0, 1]` for img2img priming.
    #[arg(flag = "--noise-strength", value = "<f>", cli_only)]
    pub noise_strength: Option<f64>,
    /// Sigma schedule truncation start in `[0, 1]`.
    #[arg(flag = "--schedule-trunc", value = "<f>", cli_only)]
    pub schedule_trunc: Option<f64>,
    /// The PNG path. More pictures add a number to it.
    #[arg(flag = "-o", value = "<path>", cli_only)]
    pub out: Option<PathBuf>,
}

fn parse_ref(spec: &str) -> Result<EditRef, Error> {
    let (path, strength) = match spec.rsplit_once(':') {
        Some((p, s)) if !p.is_empty() => match s.parse::<f32>() {
            Ok(v) if (0.0..=1.0).contains(&v) => (p, v),
            _ => (spec, 1.0),
        },
        _ => (spec, 1.0),
    };
    let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let image = Picture::from_bytes(&bytes).map_err(|e| format!("{path}: {e}"))?;
    Ok(EditRef {
        image,
        strength,
        origin: [0, 0],
        crop: None,
        stride: [1, 1],
    })
}

/// Where picture `i` of `n` goes.
pub fn path(out: &Option<PathBuf>, seed: u32, i: usize, n: usize) -> PathBuf {
    let Some(out) = out else {
        let suffix = if n > 1 {
            format!("-{}", i + 1)
        } else {
            String::new()
        };
        return format!("image-{seed}{suffix}.png").into();
    };
    if n == 1 {
        return out.clone();
    }
    let stem = out.file_stem().unwrap_or_default().to_string_lossy();
    out.with_file_name(format!("{stem}-{}.png", i + 1))
}

impl Run<&Model> for Image {
    fn run(self, model: &Model, sink: &mut dyn Sink) -> Result<(), Error> {
        let (prompt, n) = (self.prompt.trim(), self.n.unwrap_or(1));
        if prompt.is_empty() || n == 0 {
            return Err(Usage("image needs a prompt and an --n above 0".into()).into());
        }
        let image = model.image.as_ref();
        let image = image.ok_or("the model cannot make pictures")?;
        let sizes = image.sizes();
        let size = sizes.square(self.size.unwrap_or(sizes.default))?;
        let seed = self.seed.unwrap_or_else(fresh);
        let pictures = if self.refs.is_empty() {
            image.generate(prompt, n, seed, [size, size])?
        } else {
            let noise_strength = self.noise_strength.unwrap_or(1.0) as f32;
            if !(0.0..=1.0).contains(&noise_strength) {
                return Err(Usage("--noise-strength must be in [0, 1]".into()).into());
            }
            let schedule_truncation = self.schedule_trunc.map(|t| t as f32);
            if let Some(t) = schedule_truncation
                && !(0.0..=1.0).contains(&t)
            {
                return Err(Usage("--schedule-trunc must be in [0, 1]".into()).into());
            }
            let mut refs = Vec::with_capacity(self.refs.len());
            for spec in &self.refs {
                refs.push(parse_ref(spec)?);
            }
            image.edit(EditRequest {
                prompt: prompt.to_string(),
                refs,
                n,
                seed,
                size: [size, size],
                noise_strength,
                schedule_truncation,
            })?
        };
        for (i, picture) in pictures.iter().enumerate() {
            let to = path(&self.out, seed, i, n);
            let wrote = std::fs::write(&to, picture.png()?);
            wrote.map_err(|e| format!("{}: {e}", to.display()))?;
            sink.file(&to);
        }
        Ok(())
    }
}
