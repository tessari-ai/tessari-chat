//! Top-level Qwen-Image-2.1 DiT model, strict loading and `forward` with prefix KV cache.

#[cfg(test)]
use std::collections::BTreeMap;

use candle_core::{Device, Tensor};

use crate::error::{Error, Result};
use crate::weights::{GgufSource, LoraModel};

use super::attention::AttnContext;
use super::block::{layer_norm_no_affine, modulate_scale, zero_center_rms_norm, BlockMods};
use super::config::DiTConfig;
use super::joint::assemble_joint;
use super::kv_cache::{prefix_segments, KvCacheMode, PrefixKvCache};
use super::rope::{build_token_metadata, expand_vlm_slots, position_indices, rope_cos_sin};
use super::time::sinusoidal_time_embedding;
use super::weights::{load_parts, CheckpointWeights, DiTParts};

/// Typed input bundle for one Qwen-Image-2.1 DiT forward pass (batch size 1).
pub struct DiTForwardInput<'a> {
    /// Flattened condition image latents (in `img_shapes` order, excluding target) followed by target latents:
    /// 2D `[total_latent_tokens, in_channels]` (`in_channels` for `patch_size == 1`).
    pub latents: &'a Tensor,
    /// Text/condition context embeddings after TE `drop_idx`, 2D `[context_seq, context_in_dim]`.
    pub context: &'a Tensor,
    /// Normalized timestep in `[0, 1]` (`scheduler_t / 1000`).
    pub timestep: f32,
    /// VLM `<|image_pad|>` boolean mask over `context` sequence (before target slots; target appended inside).
    pub img_mask: &'a [bool],
    /// Image grid shapes `(1, H_lat, W_lat)` in latent tokens: condition grids first, target last (`H_lat, W_lat` even).
    pub img_shapes: &'a [[u32; 3]],
    /// Optional prefix KV cache container (owned per denoising run; drop or clear after frame).
    pub kv_cache: Option<&'a mut PrefixKvCache>,
    /// Cache mode (`None` requires `kv_cache == None`; `Extract`/`Cached` require a cache of matching layer count).
    pub kv_cache_mode: KvCacheMode,
    /// Query chunk size for masked SDPA (`0` = whole query span).
    pub q_chunk: usize,
}

/// Loaded Qwen-Image-2.1 DiT with resident `LinearLayer` base weights (`QMatMul` on device for GGUF quant) and LoRA.
pub struct Qwen21DiT {
    cfg: DiTConfig,
    parts: DiTParts,
}

impl Qwen21DiT {
    /// Load strict DiT weights from a GGUF source (`expected == all source keys`, 0 missing/unused).
    pub fn load_from_gguf(
        source: &GgufSource,
        lora: Option<&LoraModel>,
        device: &Device,
    ) -> Result<Self> {
        let cfg = DiTConfig::from_gguf_directory(source.directory())?;
        let parts = load_parts(CheckpointWeights::Gguf(source), &cfg, lora, device)?;
        Ok(Self { cfg, parts })
    }

    /// Load strict DiT weights from an in-memory tensor map (unit tests / deterministic tiny configs).
    #[cfg(test)]
    pub(crate) fn load_from_tensor_map(
        cfg: DiTConfig,
        weights: &BTreeMap<String, Tensor>,
        lora: Option<&LoraModel>,
        device: &Device,
    ) -> Result<Self> {
        let parts = load_parts(CheckpointWeights::Map(weights), &cfg, lora, device)?;
        Ok(Self { cfg, parts })
    }

    /// Architecture configuration of this loaded DiT.
    pub fn config(&self) -> &DiTConfig {
        &self.cfg
    }

    /// Exact expected weight key count (`9 + 9 * num_layers`) under current config.
    pub fn expected_key_count(&self) -> usize {
        self.cfg.expected_weight_keys().len()
    }

    /// Directory-based strict config derivation.
    pub fn config_from_gguf_directory(dir: &crate::weights::GgufDirectory) -> Result<DiTConfig> {
        DiTConfig::from_gguf_directory(dir)
    }

    fn text_proj(&self, context: &Tensor) -> Result<Tensor> {
        let n = zero_center_rms_norm(context, &self.parts.text_norm_w, self.cfg.eps)?;
        let h = self.parts.txt_in_l1.forward(&n)?.gelu()?;
        self.parts.txt_in_l2.forward(&h)
    }

    /// Run DiT forward and return target velocity slice of shape `[1, target_tokens, out_channels]` F32 on device.
    pub fn forward(&self, input: &mut DiTForwardInput<'_>) -> Result<Tensor> {
        let cfg = &self.cfg;
        let mode = input.kv_cache_mode;

        // Validate input shapes and geometry.
        if input.latents.rank() != 2 || input.context.rank() != 2 {
            return Err(Error::validation(
                "DiT latents and context must be 2D tensors",
            ));
        }
        if input.latents.dims()[1] != cfg.in_channels
            || input.context.dims()[1] != cfg.context_in_dim
        {
            return Err(Error::validation("DiT input channel dimension mismatch"));
        }
        let ctx_seq = input.context.dims()[0];
        if input.img_mask.len() != ctx_seq || input.img_shapes.is_empty() {
            return Err(Error::validation(
                "img_mask length must equal context seq and img_shapes non-empty",
            ));
        }
        let mut cond_tokens = 0usize;
        for (i, g) in input.img_shapes.iter().enumerate() {
            if g[0] != 1
                || g[1] == 0
                || g[2] == 0
                || !g[1].is_multiple_of(2)
                || !g[2].is_multiple_of(2)
            {
                return Err(Error::validation(
                    "each img_shape must be (1, H, W) with positive even H, W",
                ));
            }
            if i + 1 < input.img_shapes.len() {
                let h = usize::try_from(g[1]).map_err(|_| Error::validation("cond h usize"))?;
                let w = usize::try_from(g[2]).map_err(|_| Error::validation("cond w usize"))?;
                cond_tokens = cond_tokens
                    .checked_add(
                        h.checked_mul(w)
                            .ok_or_else(|| Error::validation("cond h*w"))?,
                    )
                    .ok_or_else(|| Error::validation("cond tokens sum overflow"))?;
            }
        }
        let target_h = usize::try_from(input.img_shapes[input.img_shapes.len() - 1][1])
            .map_err(|_| Error::validation("target h usize"))?;
        let target_w = usize::try_from(input.img_shapes[input.img_shapes.len() - 1][2])
            .map_err(|_| Error::validation("target w usize"))?;
        let target_tokens = target_h
            .checked_mul(target_w)
            .ok_or_else(|| Error::validation("target_tokens overflow"))?;
        let want_lat_rows = cond_tokens
            .checked_add(target_tokens)
            .ok_or_else(|| Error::validation("latent rows sum overflow"))?;
        if input.latents.dims()[0] != want_lat_rows {
            return Err(Error::validation(format!(
                "latents rows {} != cond+target token count {want_lat_rows}",
                input.latents.dims()[0]
            )));
        }
        let vlm_slots = input.img_mask.iter().filter(|&&m| m).count();
        let want_slots = cond_tokens / 4;
        if vlm_slots != want_slots {
            return Err(Error::validation(format!(
                "img_mask true count {vlm_slots} != expected cond VLM slots {want_slots}"
            )));
        }

        // Validate cache/mode contract.
        match mode {
            KvCacheMode::None => {
                if input.kv_cache.is_some() {
                    return Err(Error::validation(
                        "kv_cache supplied with KvCacheMode::None",
                    ));
                }
            }
            KvCacheMode::Extract | KvCacheMode::Cached => {
                if !cfg.causal_condition {
                    return Err(Error::validation(
                        "prefix KV cache requires causal_condition=true",
                    ));
                }
                let c = input.kv_cache.as_ref().ok_or_else(|| {
                    Error::validation("Extract/Cached mode requires kv_cache container")
                })?;
                if c.len() != cfg.num_layers {
                    return Err(Error::validation("kv_cache layer count != DiT num_layers"));
                }
            }
        }

        let (joint_mask, repeats) = expand_vlm_slots(input.img_mask, target_tokens)?;
        let (ids_full, tmask_full) = build_token_metadata(&joint_mask, input.img_shapes)?;
        let prefix_len = tmask_full.iter().filter(|&&m| !m).count();
        if prefix_len + target_tokens != joint_mask.len() {
            return Err(Error::validation("prefix_len + target_tokens != seq_joint"));
        }
        let device = input.latents.device();

        // Joint activations and positions for current query span.
        let mut joint_cur = if mode == KvCacheMode::Cached {
            let start = input.latents.dims()[0] - target_tokens;
            let target_lat = input.latents.narrow(0usize, start, target_tokens)?;
            self.parts.img_in.forward(&target_lat)?
        } else {
            let txt_p = self.text_proj(input.context)?;
            let img_p = self.parts.img_in.forward(input.latents)?;
            assemble_joint(&txt_p, &img_p, &joint_mask, &repeats)?
        };

        let (ids_cur, tmask_cur_vec): (Vec<i64>, Vec<bool>) = if mode == KvCacheMode::Cached {
            (
                ids_full[prefix_len..].to_vec(),
                tmask_full[prefix_len..].to_vec(),
            )
        } else {
            (ids_full, tmask_full)
        };
        let pos_full = position_indices(&joint_mask, input.img_shapes)?;
        let positions: Vec<(i64, i64, i64)> = if mode == KvCacheMode::Cached {
            pos_full[prefix_len..].to_vec()
        } else {
            pos_full
        };
        let (cos, sin) = rope_cos_sin(&positions, cfg.axes_dims_rope, cfg.rope_theta, device)?;

        // Timestep embedding and shared modulation (`[rows, 4*dim]`).
        let t_rows = if cfg.causal_condition { 2 } else { 1 };
        let raw_t = f64::from(input.timestep) * 1000.0;
        let sin_in = sinusoidal_time_embedding(raw_t, t_rows, device)?;
        let temb = self
            .parts
            .time_l2
            .forward(&self.parts.time_l1.forward(&sin_in)?.silu()?)?;
        let modulation = self.parts.mod_linear.forward(&temb.silu()?)?;
        let dim2 = cfg.dim * 2;
        let mod1 = modulation.narrow(1usize, 0, dim2)?;
        let mod2 = modulation.narrow(1usize, dim2, dim2)?;

        let seg_vec = if mode == KvCacheMode::Cached {
            None
        } else {
            Some(prefix_segments(&ids_cur, prefix_len)?)
        };
        let tmask_ref: Option<&[bool]> = if cfg.causal_condition {
            Some(tmask_cur_vec.as_slice())
        } else {
            None
        };
        let attn_ctx = AttnContext {
            cos: &cos,
            sin: &sin,
            image_ids: &ids_cur,
            segments: seg_vec.as_deref(),
            key_valid: None,
            prefix_len,
            q_chunk: input.q_chunk,
        };
        let mods = BlockMods {
            mod1: &mod1,
            mod2: &mod2,
            target_token_mask: tmask_ref,
        };

        for (i, block) in self.parts.blocks.iter().enumerate() {
            let lcache = match input.kv_cache.as_deref_mut() {
                Some(c) => Some(&mut c.layers[i]),
                None => None,
            };
            joint_cur = block.forward(&joint_cur, &mods, &attn_ctx, lcache, mode)?;
            joint_cur = joint_cur.contiguous()?;
            device.synchronize()?;
        }

        // Apply output norm and projection over the current joint sequence, then slice target rows.
        let out_n = layer_norm_no_affine(&joint_cur, cfg.eps)?;
        let scale = self.parts.norm_out_lin.forward(&temb.silu()?)?;
        let scaled = modulate_scale(&out_n, &scale, tmask_ref)?;
        let out_full = self.parts.proj_out.forward(&scaled)?;
        if out_full.dims()[1] != cfg.out_channels {
            return Err(Error::WeightsInvalid {
                detail: "proj_out output channel count mismatch with config".to_string(),
            });
        }
        let start_row = if mode == KvCacheMode::Cached {
            0
        } else {
            prefix_len
        };
        let target_out = out_full
            .narrow(0usize, start_row, target_tokens)?
            .contiguous()?
            .reshape((1usize, target_tokens, cfg.out_channels))?
            .contiguous()?;
        Ok(target_out)
    }
}
