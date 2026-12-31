//! Cross-modality typed PNG recipe schema (`tessari` JSON chunk and `parameters` text block).

use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::Result;

/// Current `ImageRecipe` schema version.
pub const RECIPE_SCHEMA_VERSION: u32 = 1;

/// Model checkpoint identity recorded in each recipe.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelIdentity {
    /// File path or model identifier string recorded in the recipe.
    pub path_or_id: String,
    /// Hex-encoded SHA-256 digest of the transformer checkpoint file.
    pub sha256: String,
    /// Quantization label extracted from checkpoint metadata or filename.
    pub quant_label: String,
    /// Model family identifier string (for example `qwen-image-2.1`).
    pub family: String,
}

/// One applied LoRA identity with strength and content hash.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LoraIdentity {
    /// Adapter weight file path used for this render.
    pub path: PathBuf,
    /// Adapter strength multiplier applied during this render.
    pub strength: f32,
    /// Hex-encoded SHA-256 digest of the adapter file.
    pub sha256: String,
}

/// Software engine identity (`synthetic_media = true` marks generated media provenance).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineIdentity {
    /// Name of the engine library crate producing the image.
    pub crate_name: String,
    /// Version string of the engine library crate.
    pub version: String,
    /// Compute device backend label (such as `metal`).
    pub device_backend: String,
    /// True only for deterministic placeholder/synthetic outputs, false for real model inference.
    pub synthetic_media: bool,
}

impl EngineIdentity {
    /// Build engine identity for the given device backend label (e.g. `"metal"`).
    pub fn new(device_backend: impl Into<String>) -> Self {
        Self {
            crate_name: "tessari-chat-engine".to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
            device_backend: device_backend.into(),
            synthetic_media: true,
        }
    }
}

/// Full reproduction recipe embedded into PNG `tEXt` (`tessari`) and sidecar JSON.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ImageRecipe {
    /// Recipe JSON schema version integer.
    pub schema_version: u32,
    #[serde(default)]
    /// Unique image identifier within the series.
    pub id: String,
    /// Job identifier that produced this image.
    pub job_id: String,
    /// Zero-based position of this image within its batch.
    pub index_in_batch: u32,
    /// Shared batch seed of the batch.
    pub batch_seed: u64,
    /// Concrete per-frame seed used to sample initial noise.
    pub seed: u64,
    /// Saved image width in pixels.
    pub width: u32,
    /// Saved image height in pixels.
    pub height: u32,
    /// Denoising step count executed.
    pub steps: u32,
    /// Guidance scale executed.
    pub cfg: f64,
    /// Negative prompt string used for guidance (empty when guidance off).
    pub negative_prompt: String,
    /// Full positive prompt text encoded for this image.
    pub full_prompt: String,
    /// Style descriptor recorded at generation time.
    pub style: String,
    /// Mode slug string (`create`, `series`, `edit`, `photoshoot`, etc.).
    pub mode: String,
    /// Human-readable series mode label.
    pub series_mode: String,
    /// Anchor mode label string.
    pub anchor_mode: String,
    #[serde(default)]
    /// Job identifier of frame-0 anchor source when chained, else `None`.
    pub anchor_source_job_id: Option<String>,
    #[serde(default)]
    /// Image identifier of anchor source when chained, else `None`.
    pub anchor_source_id: Option<String>,
    /// Transformer checkpoint identity and digest.
    pub model: ModelIdentity,
    /// List of LoRA adapter identities applied to this image.
    pub loras: Vec<LoraIdentity>,
    #[serde(default)]
    /// Acceleration mode label (`off` or `profile`).
    pub acceleration_mode: String,
    #[serde(default)]
    /// Optional acceleration profile identifier.
    pub accelerator_profile_id: Option<String>,
    /// Engine crate version and compute backend identity.
    pub engine: EngineIdentity,
    /// Unix timestamp in milliseconds when recipe was assembled.
    pub created_at_ms: i64,
    /// Measured render wall time in milliseconds.
    pub duration_ms: u64,
    /// Offload policy label used during rendering.
    pub offload_policy: String,
    /// Origin label describing how effective step count was chosen.
    pub acceleration_steps_source: String,
}

impl ImageRecipe {
    /// Standard `parameters` text block (`Steps`, `Sampler`, `CFG scale`, `Seed`, `Size`, `Model`).
    pub fn a1111_parameters(&self) -> String {
        let mut lora_parts: Vec<String> = Vec::with_capacity(self.loras.len());
        for l in &self.loras {
            let stem = l
                .path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("lora");
            lora_parts.push(format!("{stem}: {}", l.strength));
        }
        let lora_suffix = if lora_parts.is_empty() {
            String::new()
        } else {
            format!(", LoRA weights: {}", lora_parts.join("; "))
        };
        format!(
            "{}\nNegative prompt: {}\nSteps: {}, Sampler: Euler, CFG scale: {}, Seed: {}, Size: {}x{}, Model: {}, Model hash: {}, Batch seed: {}, Index: {}{}",
            self.full_prompt,
            self.negative_prompt,
            self.steps,
            self.cfg,
            self.seed,
            self.width,
            self.height,
            self.model.family,
            self.model.sha256,
            self.batch_seed,
            self.index_in_batch,
            lora_suffix,
        )
    }
}

/// Stream-hash a file with SHA-256 in fixed 64 KiB chunks (never loads whole file into RAM).
pub fn sha256_file_hex(path: &Path) -> Result<String> {
    let file = std::fs::File::open(path)?;
    let mut reader = BufReader::with_capacity(65_536, file);
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 65_536];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    let mut out = String::with_capacity(64);
    for b in digest {
        out.push_str(&format!("{b:02x}"));
    }
    Ok(out)
}

/// Current wall-clock time in milliseconds since UNIX epoch (`0` if clock precedes epoch).
pub fn now_unix_ms() -> i64 {
    match std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
        Ok(d) => i64::try_from(d.as_millis()).unwrap_or(i64::MAX),
        Err(_) => 0,
    }
}
