//! End-to-end Qwen-Image-2.1 photo engine (`load`, `render_series`) and `PhotoRunner` integration.

use std::collections::BTreeMap;
use std::path::PathBuf;

use candle_core::Device;

use crate::cancel::CancelToken;
use crate::error::{Error, Result};
use crate::families::image::qwen_image_2_1::Qwen21DiT;
use crate::families::image::qwen_vae::Qwen21Vae;
use crate::media_io::{sha256_file_hex, ModelIdentity};
use crate::progress::{ProgressSink, ProgressSnapshot};
use crate::weights::{GgufSource, LoraModel};

use super::lifecycle::{render_frame_lifecycle, FrameRunCtx};
use super::orchestrator::{run_photo_series, PhotoRunner};
use super::paths::Qwen21ModelPaths;
use super::request::{PhotoFrameSpec, PhotoPlan, RenderedImage, SeriesOutcome};
use super::QWEN21_FAMILY_ID;

/// Engine configuration for `Qwen21PhotoEngine::load`.
#[derive(Clone, Debug)]
pub struct Qwen21EngineConfig {
    /// Explicit device override (`None` selects Metal device 0).
    pub device: Option<Device>,
    /// Query chunk size for masked SDPA (`0` = whole span; default `256` bounds transient scores memory).
    pub q_chunk: usize,
    /// Target pixel area for condition-image resizing (`512 * 512` area default bounds reference latent tokens and prefix KV memory; overrides scale tokens linearly with area).
    pub target_area: u64,
    /// Offload policy label stored in recipes.
    pub offload_policy: String,
}

impl Default for Qwen21EngineConfig {
    fn default() -> Self {
        Self {
            device: None,
            q_chunk: 256,
            target_area: 262_144,
            offload_policy: "streaming-te-resident-dit-vae".to_string(),
        }
    }
}

/// Loaded Qwen-Image-2.1 photo engine holding optional resident DiT/VAE caches.
pub struct Qwen21PhotoEngine {
    pub(crate) paths: Qwen21ModelPaths,
    pub(crate) cfg: Qwen21EngineConfig,
    pub(crate) device: Device,
    pub(crate) model_meta: ModelIdentity,
    pub(crate) lora_shas: BTreeMap<PathBuf, String>,
    pub(crate) vae: Option<Qwen21Vae>,
    pub(crate) dit: Option<Qwen21DiT>,
    pub(crate) dit_key: String,
    pub(crate) lora_cache: Option<(String, LoraModel)>,
}

impl Qwen21PhotoEngine {
    /// Validate component paths and compute model identity once (heavy weights load lazily).
    pub fn load(paths: &Qwen21ModelPaths, config: Qwen21EngineConfig) -> Result<Self> {
        for p in [
            &paths.dit_gguf,
            &paths.te_safetensors,
            &paths.vae_safetensors,
            &paths.tokenizer_json,
        ] {
            if !p.is_file() {
                return Err(Error::WeightsNotFound {
                    name: p.display().to_string(),
                });
            }
        }
        let device = match config.device.clone() {
            Some(d) => d,
            None => crate::metal_device(0)?,
        };
        let quant_label = {
            let src = GgufSource::open(&paths.dit_gguf)?;
            src.directory()
                .tensors
                .get("transformer_blocks.0.attn.to_q.weight")
                .map(|t| format!("{:?}", t.dtype))
                .unwrap_or_else(|| "unknown".to_string())
        };
        let sha = sha256_file_hex(&paths.dit_gguf)?;
        let model_meta = ModelIdentity {
            path_or_id: paths.dit_gguf.to_string_lossy().to_string(),
            sha256: sha,
            quant_label,
            family: QWEN21_FAMILY_ID.to_string(),
        };
        Ok(Self {
            paths: paths.clone(),
            cfg: config,
            device,
            model_meta,
            lora_shas: BTreeMap::new(),
            vae: None,
            dit: None,
            dit_key: String::new(),
            lora_cache: None,
        })
    }

    /// Paths bound to this engine.
    pub fn paths(&self) -> &Qwen21ModelPaths {
        &self.paths
    }

    /// Engine configuration reference.
    pub fn engine_config(&self) -> &Qwen21EngineConfig {
        &self.cfg
    }

    /// Estimated resident weight footprint from loaded component file sizes.
    pub fn resident_bytes(&self) -> u64 {
        let mut total = 0u64;
        if self.vae.is_some() {
            total = total.saturating_add(
                std::fs::metadata(&self.paths.vae_safetensors)
                    .map(|m| m.len())
                    .unwrap_or(0),
            );
        }
        if self.dit.is_some() {
            total = total.saturating_add(
                std::fs::metadata(&self.paths.dit_gguf)
                    .map(|m| m.len())
                    .unwrap_or(0),
            );
        }
        total
    }

    pub(crate) fn render_with_cancel(
        &mut self,
        req: PhotoFrameSpec,
        cancel: &CancelToken,
    ) -> Result<RenderedImage> {
        for l in &req.sampling.loras {
            if !self.lora_shas.contains_key(&l.path) {
                let s = sha256_file_hex(&l.path)?;
                self.lora_shas.insert(l.path.clone(), s);
            }
        }
        let device = self.device.clone();
        let model = self.model_meta.clone();
        let lora_shas = self.lora_shas.clone();
        let offload = self.cfg.offload_policy.clone();
        let target_area = self.cfg.target_area;
        let ctx = FrameRunCtx {
            target_area,
            device: &device,
            cancel,
            model: &model,
            lora_shas: &lora_shas,
            offload_policy: &offload,
        };
        render_frame_lifecycle(self, &req, &ctx)
    }

    /// Render a full photo plan series honoring cancellation and streaming progress.
    pub fn render_series(
        &mut self,
        plan: PhotoPlan,
        cancel: &CancelToken,
        progress: &mut dyn ProgressSink,
    ) -> Result<SeriesOutcome> {
        struct Bound<'a>(&'a mut Qwen21PhotoEngine, &'a CancelToken);
        impl PhotoRunner for Bound<'_> {
            fn render(&mut self, req: PhotoFrameSpec) -> Result<RenderedImage> {
                self.0.render_with_cancel(req, self.1)
            }
        }
        let mut b = Bound(self, cancel);
        let mut cb = |snap: ProgressSnapshot| progress.report(snap);
        run_photo_series(&mut b, plan, cancel, &mut cb)
    }
}

impl PhotoRunner for Qwen21PhotoEngine {
    fn render(&mut self, req: PhotoFrameSpec) -> Result<RenderedImage> {
        let cancel = CancelToken::new();
        self.render_with_cancel(req, &cancel)
    }
}

/// Alias matching handoff naming for the Qwen-Image-2.1 photo pipeline.
pub type Qwen21PhotoPipeline = Qwen21PhotoEngine;
