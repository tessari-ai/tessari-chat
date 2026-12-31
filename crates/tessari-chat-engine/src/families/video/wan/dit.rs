//! Wan DiT model assembly, strict 1095-key loading, patchify/head/unpatchify and velocity forward.

use candle_core::{DType, Device, Tensor};

use crate::error::{Error, Result};
use crate::ops::attention::SdpaChunkConfig;
use crate::ops::{conv3d, Conv3dParams};
use crate::weights::gguf::GgufSource;
use crate::weights::lora::LoraModel;
use crate::weights::tracker::StrictLoadTracker;

use super::blocks::{
    block_forward, layer_norm_free, modulate_shift_scale, BlockContext, BlockWeights,
};
use super::config::WanDitConfig;
use super::keymap::{expected_gguf_logical_shapes, validate_wan_dit_keymap};
use super::rope::{rope_cos_sin, sinusoidal_embedding_1d};

pub(crate) use super::loader::{load_block_strict, load_top_weights, TopWeights};

pub(crate) struct StreamSource {
    pub(crate) dit_path: std::path::PathBuf,
    pub(crate) lora: Option<LoraModel>,
}

/// Typed `WanDit` definition used by the video inference pipeline.
pub struct WanDit {
    /// Value of `config` (config) for this type.
    pub config: WanDitConfig,
    pub(crate) blocks: Vec<BlockWeights>,
    pub(crate) top: TopWeights,
    pub(crate) device: Device,
    /// Value of `lora_strength` (lora strength) for this type.
    pub lora_strength: f32,
    pub(crate) sdpa_cfg: SdpaChunkConfig,
    stream: Option<StreamSource>,
}

pub(crate) use super::patchify::unpatchify_tokens;

impl WanDit {
    pub(crate) fn from_parts(
        config: WanDitConfig,
        device: Device,
        blocks: Vec<BlockWeights>,
        top: TopWeights,
        lora_strength: f32,
    ) -> Result<Self> {
        config.head_dim()?;
        if config.patch_size[1] != config.patch_size[2] {
            return Err(Error::validation("patch_size H/W must be square"));
        }
        let sdpa_cfg = SdpaChunkConfig::new(1024, 256 * 1024 * 1024, None)?;
        Ok(Self {
            config,
            blocks,
            top,
            device,
            lora_strength,
            sdpa_cfg,
            stream: None,
        })
    }

    /// Runs `load` (load) with typed inputs and `Result` error propagation.
    pub fn load(
        source: &GgufSource,
        config: WanDitConfig,
        device: Device,
        lora: Option<&LoraModel>,
        lora_strength: f32,
    ) -> Result<Self> {
        let (expected, src_set) = validate_wan_dit_keymap(&source.keys(), &config)?;
        let shapes = expected_gguf_logical_shapes(&config);
        for k in &expected {
            let info = source.directory().tensor_info(k)?;
            if shapes.get(k).map(Vec::as_slice) != Some(info.shape.as_slice()) {
                return Err(Error::WeightsInvalid {
                    detail: format!("Wan DiT GGUF shape mismatch at {k}: {:?}", info.shape),
                });
            }
        }
        let top_expected: std::collections::BTreeSet<String> = expected
            .into_iter()
            .filter(|k| !k.starts_with("blocks."))
            .collect();
        let top_src: std::collections::BTreeSet<String> = src_set
            .into_iter()
            .filter(|k| !k.starts_with("blocks."))
            .collect();
        let mut tracker = StrictLoadTracker::new(top_expected, top_src);
        let top = load_top_weights(source, &config, &device, lora, lora_strength, &mut tracker)?;
        tracker.finish(&[])?;
        let mut dit = Self::from_parts(config, device, Vec::new(), top, lora_strength)?;
        dit.stream = Some(StreamSource {
            dit_path: source.path().to_path_buf(),
            lora: lora.cloned(),
        });
        Ok(dit)
    }

    /// Runs `patch_embed` (patch embed) with typed inputs and `Result` error propagation.
    pub fn patch_embed(&self, x_lat: &Tensor) -> Result<(Tensor, (usize, usize, usize))> {
        let d = x_lat.dims();
        if d.len() != 5 || d[1] != self.config.in_dim {
            return Err(Error::validation(format!(
                "patch_embed expects [B, {}, T, H, W], got {:?}",
                self.config.in_dim, d
            )));
        }
        let xf = x_lat.to_device(&self.device)?.to_dtype(DType::F32)?;
        let params = Conv3dParams::new(
            self.config.patch_size[0],
            self.config.patch_size[1],
            0,
            0,
            0,
        );
        let w = self
            .top
            .patch_w
            .to_device(&self.device)?
            .to_dtype(DType::F32)?;
        let b_bias = self
            .top
            .patch_b
            .to_device(&self.device)?
            .to_dtype(DType::F32)?;
        let xc = conv3d(&xf, &w, Some(&b_bias), &params)?;
        let grid = (xc.dims()[2], xc.dims()[3], xc.dims()[4]);
        let l = grid
            .0
            .checked_mul(grid.1)
            .and_then(|v| v.checked_mul(grid.2))
            .ok_or_else(|| Error::validation("patch grid L overflow"))?;
        let tokens = xc
            .reshape((d[0], self.config.dim, l))?
            .transpose(1, 2)?
            .contiguous()?;
        Ok((tokens, grid))
    }

    /// Runs `text_embedding` (text embedding) with typed inputs and `Result` error propagation.
    pub fn text_embedding(&self, ctx_raw: &Tensor) -> Result<Tensor> {
        let x = ctx_raw.to_device(&self.device)?.to_dtype(DType::F32)?;
        if x.rank() != 3 || x.dims()[2] != self.config.text_dim {
            return Err(Error::validation(format!(
                "text_embedding expects [B, L, {}], got {:?}",
                self.config.text_dim,
                x.dims()
            )));
        }
        let h1 = self.top.te0.forward(&x)?;
        let g = h1.gelu()?;
        self.top.te2.forward(&g)
    }

    /// Runs `time_embedding` (time embedding) with typed inputs and `Result` error propagation.
    pub fn time_embedding(&self, t: &Tensor) -> Result<Tensor> {
        let t_dev = t.to_device(&self.device)?;
        let pos = sinusoidal_embedding_1d(self.config.freq_dim, &t_dev.flatten_all()?)?;
        let pos_f = pos.to_device(&self.device)?.to_dtype(DType::F32)?;
        let h1 = self.top.ti0.forward(&pos_f)?;
        let s = h1.silu()?;
        let e2 = self.top.ti2.forward(&s)?;
        let b = pos_f.dims()[0];
        Ok(e2.reshape((b, 1, self.config.dim))?)
    }

    /// Runs `time_projection` (time projection) with typed inputs and `Result` error propagation.
    pub fn time_projection(&self, e: &Tensor) -> Result<Tensor> {
        let ef = e.to_device(&self.device)?.to_dtype(DType::F32)?;
        let d = ef.dims();
        let (b, l) = if d.len() == 3 {
            (d[0], d[1])
        } else {
            (d[0], 1usize)
        };
        let s = ef.silu()?;
        let p = self.top.tp1.forward(&s)?;
        Ok(p.reshape((b, l, 6, self.config.dim))?)
    }

    /// Runs `block_forward_at` (block forward at) with typed inputs and `Result` error propagation.
    pub fn block_forward_at(
        &self,
        idx: usize,
        x: &Tensor,
        e0: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        context: &Tensor,
    ) -> Result<Tensor> {
        let bctx = BlockContext {
            e0,
            cos,
            sin,
            context,
            strength: self.lora_strength,
            sdpa_cfg: &self.sdpa_cfg,
        };
        if let Some(s) = &self.stream {
            if idx >= self.config.num_layers {
                return Err(Error::validation(format!(
                    "block index {idx} out of range {} streamed layers",
                    self.config.num_layers
                )));
            }
            let bw = load_block_strict(
                idx,
                &s.dit_path,
                &self.config,
                &self.device,
                s.lora.as_ref(),
                self.lora_strength,
            )?;
            return block_forward(&bw, x, &bctx, &self.config);
        }
        let w = self.blocks.get(idx).ok_or_else(|| {
            Error::validation(format!(
                "block index {idx} out of range {} blocks",
                self.blocks.len()
            ))
        })?;
        block_forward(w, x, &bctx, &self.config)
    }

    /// Runs `head` (head) with typed inputs and `Result` error propagation.
    pub fn head(&self, x: &Tensor, e: &Tensor) -> Result<Tensor> {
        let xin = x.to_device(&self.device)?.to_dtype(DType::F32)?;
        let b = xin.dims()[0];
        let e_in =
            e.to_device(&self.device)?
                .to_dtype(DType::F32)?
                .reshape((b, 1, self.config.dim))?;
        let m = self
            .top
            .head_modulation
            .to_device(&self.device)?
            .to_dtype(DType::F32)?
            .broadcast_add(&e_in)?;
        let shift = m.narrow(1, 0, 1)?;
        let scale = m.narrow(1, 1, 1)?;
        let xn = layer_norm_free(&xin, self.config.eps)?;
        let hm = modulate_shift_scale(&xn, &shift, &scale)?;
        self.top.head_linear.forward(&hm)
    }

    /// Runs `unpatchify` (unpatchify) with typed inputs and `Result` error propagation.
    pub fn unpatchify(&self, x_tokens: &Tensor, grid: (usize, usize, usize)) -> Result<Tensor> {
        unpatchify_tokens(x_tokens, grid, self.config.patch_size, self.config.out_dim)
    }

    /// Runs `forward_velocity` (forward velocity) with typed inputs and `Result` error propagation.
    pub fn forward_velocity(
        &self,
        x_lat: &Tensor,
        timestep: f64,
        context_emb: &Tensor,
    ) -> Result<Tensor> {
        if !timestep.is_finite() || timestep < 0.0 {
            return Err(Error::validation(
                "DiT timestep must be finite and non-negative",
            ));
        }
        let (mut cur, grid) = self.patch_embed(x_lat)?;
        let b = cur.dims()[0];
        let t_f = num_traits::ToPrimitive::to_f32(&timestep)
            .ok_or_else(|| Error::validation("timestep f32 conversion failed"))?;
        let t_ts = Tensor::from_vec(vec![t_f; b], b, &Device::Cpu)?.to_device(&self.device)?;
        let e = self.time_embedding(&t_ts)?;
        let e0 = self.time_projection(&e)?;
        let (cos, sin) = rope_cos_sin(
            grid,
            self.config.head_dim()?,
            self.config.theta,
            &self.device,
        )?;
        let n_blocks = if self.stream.is_some() {
            self.config.num_layers
        } else {
            self.blocks.len()
        };
        for i in 0..n_blocks {
            cur = self.block_forward_at(i, &cur, &e0, &cos, &sin, context_emb)?;
        }
        let h_tok = self.head(&cur, &e)?;
        let out = self.unpatchify(&h_tok, grid)?;
        if out.dims() != x_lat.dims() {
            return Err(Error::validation(format!(
                "DiT unpatchified dims {:?} mismatch latent input {:?}",
                out.dims(),
                x_lat.dims()
            )));
        }
        Ok(out)
    }
}
