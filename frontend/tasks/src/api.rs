//! Calls an HTTP front end makes on a loaded model.

use crate::Error;
use crate::scopes::{Sequence, Thinking};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use tessera_chat::{Message, MessagePart, RenderOptions, ResponseParser};
pub use tessera_engine::Read;
pub use tessera_engine::codec::audio::AudioCodec;
use tessera_engine::{Penalties, Sampling, VisualPrompt};

/// The served model's name and context size.
#[derive(Clone, Debug)]
pub struct Info {
    pub name: String,
    pub context: usize,
}

/// Text to ids and back, for generation.
pub trait Tokens: Send + Sync {
    fn encode(&self, text: &str) -> Result<Vec<u32>, Error>;
    fn decode(&self, ids: &[u32]) -> String;

    /// Decodes token ids without stripping special tokens.
    fn decode_raw(&self, ids: &[u32]) -> String {
        self.decode(ids)
    }

    /// Ids of a prompt the chat template rendered.
    fn encode_chat(&self, prompt: &str) -> Result<Vec<u32>, Error> {
        self.encode(prompt)
    }

    /// Ids of `text` as message data, like an answer.
    fn encode_data(&self, text: &str) -> Result<Vec<u32>, Error> {
        self.encode(text)
    }

    /// Ids of a raw prompt, plus the file's special tokens.
    fn encode_prompt(&self, text: &str) -> Result<Vec<u32>, Error> {
        self.encode(text)
    }
}

/// Messages to one prompt, in the model's chat layout.
pub trait Chat: Send + Sync {
    /// Whether a chat template is loaded.
    fn has_template(&self) -> bool {
        true
    }

    fn render_options(
        &self,
        messages: &[Message],
        options: &RenderOptions<'_>,
    ) -> Result<String, Error>;

    fn render_multimodal(
        &self,
        messages: &[Message],
        options: &RenderOptions<'_>,
    ) -> Result<(String, Vec<usize>), Error> {
        let prompt = self.render_options(messages, options)?;
        Ok((prompt, image_slots(messages)))
    }

    fn response(&self) -> Option<&ResponseParser> {
        None
    }

    /// `text` marked as message data for the prompt.
    fn data(&self, text: &str) -> Result<String, Error> {
        Ok(text.into())
    }

    /// Whether rendering marks message data.
    fn marks_data(&self) -> bool {
        false
    }
}

/// One slot per image part, in order.
pub(crate) fn image_slots(messages: &[Message]) -> Vec<usize> {
    let parts = messages.iter().filter_map(|m| m.parts.as_deref()).flatten();
    let count = parts
        .filter(|p| matches!(p, MessagePart::ImageUrl {}))
        .count();
    (0..count).collect()
}

/// One tool definition passed to generation.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolSpec {
    pub name: String,
    pub parameters: Option<serde_json::Value>,
    pub strict: bool,
}

/// Settings for one answer, beyond the prompt.
#[derive(Clone, Debug, PartialEq)]
pub struct Params {
    pub steering: tessera_engine::SteerSelection,
    pub max_tokens: usize,
    pub min_tokens: usize,
    /// Strings that end the answer, excluded from its text.
    pub stop: Vec<String>,
    /// The answer's required shape. `None` allows any text.
    pub format: Option<Format>,
    /// Keep special tokens in decoded output for response parsing.
    pub raw: bool,
    /// Sampling parameters. Default is greedy.
    pub sampling: Sampling,
    /// Logit penalties for seen tokens. Default is none.
    pub penalties: Penalties,
    /// Changes inside a think block. Default is none.
    pub thinking: Thinking,
    /// Penalties for copies of earlier runs. Default is none.
    pub sequence: Sequence,
    /// Loop guard. Off with logprobs, forced tools, or formats.
    pub loop_guard: tessera_loopguard::Ask,
    /// Whether the prompt leaves a think block open.
    pub starts_thinking: bool,
    /// Whether the prompt leaves a framed content block open.
    pub starts_content: bool,
    /// Top alternative logprobs per generated token. `None` disables logprobs.
    pub logprobs: Option<usize>,
    /// Top alternative logprobs per prompt token. `None` disables prompt logprobs.
    pub prompt_logprobs: Option<usize>,
    /// Tool-calling requirement for this answer.
    pub tool_choice: ToolChoice,
    /// Tool specifications available for this answer.
    pub tools: Vec<ToolSpec>,
    /// Whether multiple tool calls are allowed in one turn.
    pub parallel_tool_calls: bool,
    /// Most tokens inside think blocks, if limited.
    pub thinking_budget: Option<u32>,
    /// Shared flag set when the caller cancels this answer.
    pub cancel: Option<tessera_engine::Cancel>,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            steering: Default::default(),
            max_tokens: 0,
            min_tokens: 0,
            stop: Vec::new(),
            format: None,
            raw: false,
            sampling: Sampling::default(),
            penalties: Penalties::default(),
            thinking: Thinking::default(),
            sequence: Sequence::default(),
            loop_guard: tessera_loopguard::Ask::default(),
            starts_thinking: false,
            starts_content: false,
            logprobs: None,
            prompt_logprobs: None,
            tool_choice: ToolChoice::default(),
            tools: Vec::new(),
            parallel_tool_calls: true,
            thinking_budget: None,
            cancel: None,
        }
    }
}

/// Tool-calling policy for one chat answer.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum ToolChoice {
    #[default]
    Auto,
    Required,
    Function(String),
}

/// A required shape for an answer.
#[derive(Clone, Debug, PartialEq)]
pub enum Format {
    /// Any JSON object.
    Object,
    /// JSON that matches this schema.
    Schema(serde_json::Value),
}

/// A request the model cannot answer: why, and the field.
#[derive(Debug)]
pub struct Refused(pub String, pub &'static str);

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Refused {}

/// A server-side memory budget or allocation failure during inference.
#[derive(Debug)]
pub struct OverBudget(pub String);

impl std::fmt::Display for OverBudget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for OverBudget {}

/// Why an answer ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Finish {
    Stop,
    Length,
}

/// One alternative token log-probability entry.
#[derive(Clone, Debug, PartialEq)]
pub struct TopLogprob {
    pub id: u32,
    pub token: String,
    pub bytes: Vec<u8>,
    pub logprob: f32,
}

/// Log-probabilities for one generated token.
#[derive(Clone, Debug, PartialEq)]
pub struct StepLogprob {
    pub id: u32,
    pub token: String,
    pub bytes: Vec<u8>,
    pub logprob: f32,
    pub top_logprobs: Vec<TopLogprob>,
}

/// One step of an answer.
#[derive(Clone, Debug, PartialEq)]
pub enum Step {
    /// Log-probability entry for the next token step.
    Logprob(StepLogprob),
    /// Prompt token log-probabilities in order from position 1.
    PromptLogprobs(Vec<StepLogprob>),
    /// Speculative decoding totals for this answer.
    Spec(tessera_engine::SpecStats),
    /// A token, and the text it lets out, maybe none.
    Token { id: u32, text: String },
    /// Buffered text released from an earlier generated token.
    Text {
        token: usize,
        /// Vocabulary id of the token that released this text.
        id: u32,
        text: String,
    },
    /// The stop string that cut the answer, sent before `Done`.
    Stopped(String),
    /// The last text, the reason, and the token count.
    Done {
        text: String,
        finish: Finish,
        tokens: usize,
        /// Prompt tokens that kept rows covered.
        cached: usize,
    },
    /// This request failed without stopping the server.
    Error { message: String, retryable: bool },
}

/// One encoded image ready to place into rendered prompts.
#[derive(Clone, Debug)]
pub struct EncodedImage {
    pub embeddings: Vec<f32>,
    pub hidden: usize,
    pub len: u32,
    pub grid_h: u32,
    pub grid_w: u32,
    pub row_stride: u32,
    pub image_token: u32,
    pub prepend: bool,
}

/// Takes each step. Returns false when it wants no more.
pub type Sink = Box<dyn FnMut(Step) -> bool + Send>;

/// Answers a prompt, a step at a time, into `sink`.
pub trait Generator: Send + Sync {
    fn generate(&self, prompt: Vec<u32>, params: Params, sink: Sink) -> Result<(), Error>;

    /// Encodes one image within `room` tokens for reuse.
    fn encode_image(&self, _image: &[u8], _room: usize) -> Result<EncodedImage, Error> {
        Err("this model has no vision tower".into())
    }

    /// Encodes images within `room` tokens and expands placeholders.
    fn prepare_visual(
        &self,
        _prompt: Vec<u32>,
        _images: &[Vec<u8>],
        _room: usize,
    ) -> Result<(Vec<u32>, VisualPrompt), Error> {
        Err("this model has no vision tower".into())
    }

    /// Generates with optional pre-encoded visual embeddings.
    fn generate_visual(
        &self,
        prompt: Vec<u32>,
        visual: Option<VisualPrompt>,
        params: Params,
        sink: Sink,
    ) -> Result<(), Error> {
        if visual.is_some() {
            return Err("this model has no vision tower".into());
        }
        self.generate(prompt, params, sink)
    }

    fn supports_guides(&self) -> bool {
        true
    }

    /// Whether guided structured output formats are enabled.
    fn supports_guided_formats(&self) -> bool {
        self.supports_guides()
    }

    /// Opens a live sequence. `None`: the generator has none.
    fn open_live(&self) -> Result<Option<Box<dyn LiveSequence>>, Error> {
        Ok(None)
    }

    /// Hold text steps while speech catches up.
    fn speech_priority(&self) -> Option<Box<dyn Send>> {
        None
    }

    /// Speech lead for a live conversation, in milliseconds.
    fn speech_lead_ms(&self) -> u64 {
        300
    }

    /// Encodes 16 kHz mono PCM and expands placeholder tokens.
    fn prepare_audio(
        &self,
        _prompt: Vec<u32>,
        _pcm_16k: &[f32],
    ) -> Result<(Vec<u32>, VisualPrompt), Error> {
        Err("this model has no audio encoder".into())
    }

    /// Encodes like `prepare_audio`, stopping once `cancel` is set.
    fn prepare_audio_until(
        &self,
        prompt: Vec<u32>,
        pcm_16k: &[f32],
        _cancel: Option<&tessera_engine::Cancel>,
    ) -> Result<(Vec<u32>, VisualPrompt), Error> {
        self.prepare_audio(prompt, pcm_16k)
    }

    /// Vision tower identifier advertised on `/v1/models`, when attached.
    fn vision_model(&self) -> Option<&'static str> {
        None
    }

    /// The audio codec, when an audio encoder is attached.
    fn audio_codec(&self) -> Option<&'static dyn AudioCodec> {
        None
    }

    /// Audio encoder identifier advertised on `/v1/models`, when attached.
    fn audio_model(&self) -> Option<&'static str> {
        self.audio_codec().map(|c| c.profile().model)
    }
}

/// Owns a pinned slot until drop.
pub trait LiveSequence: Send {
    /// Makes the rows `tokens`. Returns the rows kept.
    fn set(&mut self, tokens: Vec<u32>) -> Result<usize, Error>;

    /// Makes the rows `(tokens, visual)`. Returns rows kept.
    fn set_visual(
        &mut self,
        tokens: Vec<u32>,
        visual: Option<Arc<VisualPrompt>>,
    ) -> Result<usize, Error> {
        if visual.is_some() {
            return Err("this live sequence has no vision support".into());
        }
        self.set(tokens)
    }

    /// The chance of each of `ids` as the next token.
    fn peek(&mut self, ids: Vec<u32>) -> Result<Vec<f32>, Error>;

    /// Replaces the saved rows for `rewind`.
    fn mark(&mut self) -> Result<(), Error>;

    /// Returns to the mark, first ending any answer.
    fn rewind(&mut self) -> Result<(), Error>;

    /// Answers from the rows. A sink must not call back.
    fn generate(&mut self, params: Params, sink: Sink) -> Result<(), Error>;

    /// Ends a running answer at once. The rows stay.
    fn cancel(&mut self) -> Result<(), Error>;
}

/// Logits after chosen prompt rows, with no decoding.
pub trait Score: Send + Sync {
    /// Each read's logits over its ids. Blocks.
    fn score(&self, prompt: Vec<u32>, reads: Vec<Read>) -> Result<Vec<Vec<f32>>, Error>;
}

/// The kind of answer a field wants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FieldKind {
    Noul,
    Choice,
    Score,
}

/// One question of a record.
#[derive(Clone, Debug, PartialEq)]
pub struct Field {
    pub id: String,
    pub kind: FieldKind,
    pub instructions: Option<serde_json::Value>,
    /// Option descriptions: by name, or by level for a score.
    pub criteria: Option<serde_json::Value>,
}

/// A state and the fields to decide about it, together.
#[derive(Clone, Debug, PartialEq)]
pub struct Record {
    pub state: serde_json::Value,
    pub fields: Vec<Field>,
}

/// One field's options and their logits.
#[derive(Clone, Debug, PartialEq)]
pub struct Scored {
    pub names: Vec<String>,
    pub logits: Vec<f32>,
}

/// Every field's scores, and the tokens the prompt took.
#[derive(Clone, Debug, PartialEq)]
pub struct Decided {
    pub fields: Vec<Scored>,
    pub tokens: usize,
}

/// A record's fields decided jointly. Calls can block.
pub trait Decide: Send + Sync {
    fn decide(&self, record: &Record) -> Result<Decided, Error>;
}

/// Vectors for texts, and the tokens they took.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Embedded {
    pub vectors: Vec<Vec<f32>>,
    pub tokens: usize,
}

/// One multimodal piece inside an embedding message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EmbedPart {
    Text(String),
    Image(Vec<u8>),
}

/// One message inside a multimodal embedding request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EmbedMessage {
    pub role: String,
    pub parts: Vec<EmbedPart>,
}

/// One item to embed: text, ids, or messages.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EmbedInput {
    Text(String),
    Tokens(Vec<u32>),
    Messages {
        messages: Vec<EmbedMessage>,
        add_generation_prompt: bool,
    },
}

/// Options for one embedding request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EmbedOptions {
    pub dimensions: Option<usize>,
    pub normalize: bool,
}

impl Default for EmbedOptions {
    fn default() -> Self {
        Self {
            dimensions: None,
            normalize: true,
        }
    }
}

/// Applies optional MRL truncation and FP32 L2 normalization.
pub fn finish_vec(
    mut v: Vec<f32>,
    dimensions: Option<usize>,
    normalize: bool,
) -> Result<Vec<f32>, Error> {
    if let Some(d) = dimensions {
        if d == 0 || d > v.len() {
            return Err(Refused(
                format!("dimensions {d} out of range 1..={}", v.len()),
                "dimensions",
            )
            .into());
        }
        v.truncate(d);
    }
    if normalize {
        let mut sum = 0.0f32;
        for &x in &v {
            sum += x * x;
        }
        let norm = sum.sqrt().max(1e-12);
        for x in &mut v {
            *x /= norm;
        }
    }
    Ok(v)
}

/// Static metadata for an embedding model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EmbedInfo {
    pub dimensions: usize,
    pub max_tokens: usize,
    pub vision: bool,
}

/// Texts or multimodal items to vectors. Calls can block.
pub trait Embed: Send + Sync {
    /// Static metadata advertised on `/v1/models`, when known.
    fn info(&self) -> Option<EmbedInfo> {
        None
    }

    fn embed(&self, texts: &[String]) -> Result<Embedded, Error>;

    fn embed_inputs(
        &self,
        inputs: &[EmbedInput],
        options: EmbedOptions,
    ) -> Result<Embedded, Error> {
        let mut texts = Vec::with_capacity(inputs.len());
        for item in inputs {
            match item {
                EmbedInput::Text(s) => texts.push(s.clone()),
                EmbedInput::Tokens(_) => {
                    return Err(
                        Refused("this embedder does not accept token ids".into(), "input").into(),
                    );
                }
                EmbedInput::Messages { .. } => {
                    return Err(Refused(
                        "this embedder does not accept multimodal messages".into(),
                        "messages",
                    )
                    .into());
                }
            }
        }
        let mut got = self.embed(&texts)?;
        if options.dimensions.is_some() {
            let mut vectors = Vec::with_capacity(got.vectors.len());
            for v in got.vectors {
                vectors.push(finish_vec(v, options.dimensions, options.normalize)?);
            }
            got.vectors = vectors;
        }
        Ok(got)
    }
}

/// One picture as row-major RGBA bytes.
#[derive(Clone, Debug, PartialEq)]
pub struct Image {
    pub width: usize,
    pub height: usize,
    pub rgba: Vec<u8>,
}

impl Image {
    /// Decodes PNG, JPEG, WebP, or GIF bytes into RGBA.
    pub fn from_bytes(bytes: &[u8]) -> Result<Image, Error> {
        let (width, height, rgba) = tessera_engine::codec::decode_rgba(bytes)?;
        Ok(Image {
            width,
            height,
            rgba,
        })
    }

    /// The picture as an 8-bit RGBA PNG.
    pub fn png(&self) -> Result<Vec<u8>, Error> {
        tessera_engine::codec::encode_png(self.width, self.height, &self.rgba)
    }

    /// Bilinearly resizes RGBA pixels to `width` by `height`.
    pub fn resize(&self, width: usize, height: usize) -> Image {
        let rgba = tessera_engine::codec::resize_rgba(
            &self.rgba,
            [self.width, self.height],
            [width, height],
        );
        Image {
            width,
            height,
            rgba,
        }
    }

    /// Each pixel as a `k` by `k` block.
    pub fn scaled(&self, k: usize) -> Result<Image, Error> {
        let too_big = || format!("{k}x enlarged picture does not fit host memory");
        let width = self.width.checked_mul(k).ok_or_else(too_big)?;
        let len = (self.rgba.len().checked_mul(k)).and_then(|n| n.checked_mul(k));
        let mut rgba = Vec::new();
        rgba.try_reserve_exact(len.ok_or_else(too_big)?)
            .map_err(|_| too_big())?;
        for y in 0..self.height * k {
            for x in 0..width {
                let at = ((y / k) * self.width + x / k) * 4;
                rgba.extend_from_slice(&self.rgba[at..at + 4]);
            }
        }
        Ok(Image {
            width,
            height: self.height * k,
            rgba,
        })
    }
}

/// The image sizes a painter makes, in pixels.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct Sizes {
    /// Width and height are multiples of this.
    pub step: usize,
    /// Largest square side. Rectangles stay within `largest^2` pixels.
    pub largest: usize,
    pub default: usize,
    /// Whether non-square sizes are accepted.
    pub rectangular: bool,
}

impl Sizes {
    /// `side` if a painter with these sizes makes it.
    pub fn square(&self, side: usize) -> Result<usize, String> {
        self.check(side, side).map(|[w, _]| w)
    }

    /// `[width, height]` if a painter with these sizes makes it.
    pub fn check(&self, w: usize, h: usize) -> Result<[usize; 2], String> {
        let (step, big, rect) = (self.step, self.largest, self.rectangular);
        let max = big.saturating_mul(1 + usize::from(rect));
        let aligned = w > 0 && h > 0 && w.is_multiple_of(step) && h.is_multiple_of(step);
        let area = (w as u128) * (h as u128) <= (big as u128).pow(2);
        if aligned && w <= max && h <= max && (rect || w == h) && area {
            return Ok([w, h]);
        }
        Err(if rect {
            format!("`size` must be multiples of {step}, max {max}/side, {big}x{big} px")
        } else {
            format!("`size` must be square, a multiple of {step} up to {big}")
        })
    }
}

/// A seed from the clock, when the request gives none.
pub fn fresh() -> u32 {
    let since = SystemTime::now().duration_since(UNIX_EPOCH);
    since.map_or(0, |d| d.subsec_nanos())
}

/// One reference image with optional spatial placement and strength.
#[derive(Clone, Debug)]
pub struct EditRef {
    pub image: Image,
    pub strength: f32,
    pub origin: [u32; 2],
    pub crop: Option<[usize; 4]>,
    pub stride: [u32; 2],
}

/// Parameters for image-to-image and multi-reference editing.
#[derive(Clone, Debug)]
pub struct EditRequest {
    pub prompt: String,
    pub refs: Vec<EditRef>,
    pub n: usize,
    pub seed: u32,
    pub size: [usize; 2],
    /// Noise fraction in `[0, 1]`. `1.0` uses pure noise.
    pub noise_strength: f32,
    /// Optional sigma schedule truncation start in `[0, 1]`.
    pub schedule_truncation: Option<f32>,
}

/// Prompts to pictures. Calls can block.
pub trait GenerateImage: Send + Sync {
    fn sizes(&self) -> Sizes;
    /// `n` pictures of `[width, height]` pixels, from `seed`.
    fn generate(
        &self,
        prompt: &str,
        n: usize,
        seed: u32,
        size: [usize; 2],
    ) -> Result<Vec<Image>, Error>;
    /// `n` edited pictures from reference images.
    fn edit(&self, _req: EditRequest) -> Result<Vec<Image>, Error> {
        Err("this image model does not support editing".into())
    }
}

/// A clip request.
#[derive(Clone)]
pub struct VideoRequest {
    pub prompt: String,
    pub seed: u32,
    /// Seconds to make, else the model's own length.
    pub seconds: Option<f64>,
    /// Width and height of the picture's shape.
    pub aspect: Option<[f64; 2]>,
    /// Denoising steps, else the model's own.
    pub steps: Option<usize>,
}

/// A clip: frames at `fps`, samples at `rate`.
pub struct Video {
    pub frames: Vec<Image>,
    pub fps: u32,
    pub audio: Vec<Vec<f32>>,
    pub rate: u32,
}

/// Prompts to clips with sound. Calls can block.
pub trait GenerateVideo: Send + Sync {
    fn generate(&self, request: &VideoRequest) -> Result<Video, Error>;
}

mod audio;
pub use audio::{
    AsrStream, DiarFrameChunk, DiarStream, Diarization, Diarize, DiarizeRequest, SpeakerSegment,
    Speech, SpeechChunk, SpeechClauses, SpeechInfo, SpeechParams, SpeechSink, SpeechStep,
    StreamAsr, StreamAsrConfig, StreamAsrInfo, TextSpeechReq, TranscriptDelta, VadDetector,
    WordTimestamp,
};
mod steps;
pub(crate) use steps::{channel, collect};
mod detect;
pub use detect::{
    BoundingBox, Detect, DetectInfo, DetectRequest, DetectResult, DetectTiming, Detection,
};

/// Reads and changes a running model's recipe, as JSON.
pub trait Tune: Send + Sync {
    /// The choices a recipe can make here.
    fn schema(&self) -> serde_json::Value;
    /// The running recipe and the last reload's state.
    fn recipe(&self) -> serde_json::Value;
    /// The lowering of `ask`, without a change to the model.
    fn explain(&self, ask: &[u8]) -> Result<serde_json::Value, String>;
    /// Reloads the model under the recipe in `ask`.
    fn apply(&self, ask: &[u8]) -> Result<serde_json::Value, String>;
    /// Runs the answers `ask` sets through `generator`, profiling each kernel.
    fn measure(
        &self,
        ask: &[u8],
        tokens: &dyn Tokens,
        generator: &dyn Generator,
    ) -> Result<serde_json::Value, String>;
}

mod sampling;
pub use sampling::SamplingDefaults;

/// Disk-backed episodic recall hook.
pub trait Recall: Send + Sync {
    fn augment_messages(&self, messages: &mut [tessera_chat::Message]);
    fn augment_prompt<'a>(&self, prompt: &'a str) -> std::borrow::Cow<'a, str>;
}

/// A loaded model: each trait it serves.
pub struct Model {
    pub steering: tessera_engine::SteeringPlan,
    pub info: Info,
    /// Unix timestamp in seconds when the model loaded.
    pub created: u64,
    pub tokens: Arc<dyn Tokens>,
    pub chat: Option<Arc<dyn Chat>>,
    /// The served `--default-reasoning-effort`.
    pub default_effort: Option<String>,
    /// The served `--default-thinking-budget`.
    pub default_thinking_budget: Option<u32>,
    /// Model defaults for omitted request fields.
    pub default_sampling: SamplingDefaults,
    /// Serve default for logprob token labels.
    pub return_tokens_as_token_ids: bool,
    /// Concurrent sequence slots, when known.
    pub slots: Option<usize>,
    /// KV cache capacity in tokens, when known.
    pub kv_cache_tokens: Option<usize>,
    pub generator: Option<Arc<dyn Generator>>,
    pub embed: Option<Arc<dyn Embed>>,
    pub image: Option<Arc<dyn GenerateImage>>,
    pub video: Option<Arc<dyn GenerateVideo>>,
    pub score: Option<Arc<dyn Score>>,
    pub decide: Option<Arc<dyn Decide>>,
    pub diarize: Option<Arc<dyn Diarize>>,
    pub speech: Option<Arc<dyn Speech>>,
    pub stream_asr: Option<Arc<dyn StreamAsr>>,
    pub detect: Option<Arc<dyn Detect>>,
    /// Unknown request fields refuse the request. Else they warn.
    pub strict: bool,
    /// Counts requests that ask for a profile, when enabled.
    pub asks: Option<tessera_engine::Asks>,
    /// Recipe changes at run time, under `--tune`.
    pub tune: Option<Arc<dyn Tune>>,
    /// Disk-backed episodic recall, under `--recall-store`.
    pub recall: Option<Arc<dyn Recall>>,
    /// Recipe shape knobs for host-side work like audio decode.
    pub knobs: tessera_engine::Knobs,
}

impl Model {
    /// Starts a model with no task handlers.
    pub fn new(info: Info, tokens: Arc<dyn Tokens>) -> Self {
        let created = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        Self {
            info,
            created,
            tokens,
            chat: None,
            default_effort: None,
            default_thinking_budget: None,
            steering: Default::default(),
            default_sampling: SamplingDefaults::default(),
            return_tokens_as_token_ids: false,
            slots: None,
            kv_cache_tokens: None,
            generator: None,
            embed: None,
            image: None,
            video: None,
            score: None,
            decide: None,
            diarize: None,
            speech: None,
            stream_asr: None,
            detect: None,
            strict: false,
            asks: None,
            tune: None,
            recall: None,
            knobs: tessera_engine::Knobs::default(),
        }
    }

    /// Whether this model serves live voice conversations.
    pub fn is_live(&self) -> bool {
        self.generator.is_some() && self.stream_asr.is_some()
    }

    /// LLM companion model id for a live model.
    pub fn llm_companion(&self) -> Option<String> {
        if !self.is_live() {
            return None;
        }
        match self.info.name.strip_suffix("-live") {
            Some(base) if !base.is_empty() => Some(base.to_string()),
            _ => Some(format!("{}-llm", self.info.name)),
        }
    }

    /// STT companion model id for a live model.
    pub fn stt_companion(&self) -> Option<&'static str> {
        if !self.is_live() {
            return None;
        }
        let id = match self.stream_asr.as_deref()?.info().model {
            "nemotron_asr_stream" => "nemotron-3.5-asr-0.6b",
            other => other,
        };
        (!id.is_empty() && id != self.info.name).then_some(id)
    }

    /// TTS companion model id for a live model.
    pub fn tts_companion(&self) -> Option<&'static str> {
        if !self.is_live() {
            return None;
        }
        let id = self.speech.as_deref()?.info().model;
        (!id.is_empty() && id != self.info.name).then_some(id)
    }

    /// Whether `id` names this model or its LLM companion.
    pub fn accepts_llm(&self, id: &str) -> bool {
        id == self.info.name || self.llm_companion().as_deref() == Some(id)
    }

    /// Whether `id` names this model or its STT companion.
    pub fn accepts_stt(&self, id: &str) -> bool {
        id == self.info.name || self.stt_companion() == Some(id)
    }

    /// Whether `id` names this model or its TTS companion.
    pub fn accepts_tts(&self, id: &str) -> bool {
        id == self.info.name || self.tts_companion() == Some(id)
    }

    /// Whether `id` names this model or any companion.
    pub fn has_model(&self, id: &str) -> bool {
        self.accepts_llm(id) || self.stt_companion() == Some(id) || self.tts_companion() == Some(id)
    }
}

pub mod watch;
