//! Stable Audio RF DiT config, top conditioning weights and full DiT forward pass.

use candle_core::{DType, Tensor};

use crate::error::{Error, Result};
use crate::nn::math::linear;

use super::blocks::{dit_block_forward, BlockAux, SfxDitLayerWeights};
use super::config::StableAudioConfig;
use super::ditmath::mlp_two_silu;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct SfxDitConfig {
    pub io_channels: usize,
    pub embed_dim: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub depth: usize,
    pub context_dim: usize,
    pub global_dim: usize,
    pub time_features: usize,
    pub num_memory_tokens: usize,
    pub local_dim: usize,
    pub norm_eps: f64,
    pub qk_norm_eps: f64,
    pub rotary_dims: usize,
    pub rope_theta: f64,
    pub intermediate_size: usize,
}

pub fn default_rotary_dims(head_dim: usize) -> usize {
    (head_dim / 2).max(32)
}

impl SfxDitConfig {
    pub fn from_sa_config(c: &StableAudioConfig) -> Self {
        Self {
            io_channels: c.io_channels,
            embed_dim: c.embed_dim,
            num_heads: c.num_heads,
            num_kv_heads: c.num_heads,
            head_dim: c.head_dim,
            depth: c.depth,
            context_dim: c.cond_token_dim,
            global_dim: c.global_cond_dim,
            time_features: 256,
            num_memory_tokens: c.num_memory_tokens,
            local_dim: c.local_add_cond_dim,
            norm_eps: 1e-5,
            qk_norm_eps: 1e-6,
            rotary_dims: default_rotary_dims(c.head_dim),
            rope_theta: 10000.0,
            intermediate_size: c.embed_dim.saturating_mul(4),
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.io_channels == 0
            || self.embed_dim == 0
            || self.num_heads == 0
            || self.num_kv_heads == 0
            || self.head_dim == 0
            || self.depth == 0
            || self.context_dim == 0
            || self.global_dim == 0
            || self.time_features == 0
            || self.intermediate_size == 0
            || !self.norm_eps.is_finite()
            || self.norm_eps <= 0.0
            || !self.qk_norm_eps.is_finite()
            || self.qk_norm_eps <= 0.0
            || !self.rope_theta.is_finite()
            || self.rope_theta <= 0.0
        {
            return Err(Error::validation(
                "SfxDitConfig non-positive or non-finite field",
            ));
        }
        let expected_h = self
            .num_heads
            .checked_mul(self.head_dim)
            .ok_or_else(|| Error::validation("num_heads*head_dim overflow"))?;
        if self.embed_dim != expected_h
            || !self.num_heads.is_multiple_of(self.num_kv_heads)
            || !self.head_dim.is_multiple_of(2)
            || self.rotary_dims > self.head_dim
            || !self.rotary_dims.is_multiple_of(2)
        {
            return Err(Error::validation(
                "SfxDitConfig attention dimension mismatch",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct SfxDitTopWeights {
    pub preprocess_w: Tensor,
    pub project_in_w: Tensor,
    pub project_out_w: Tensor,
    pub postprocess_w: Tensor,
    pub memory_tokens: Tensor,
    pub time_w1: Tensor,
    pub time_b1: Tensor,
    pub time_w2: Tensor,
    pub time_b2: Tensor,
    pub context_w1: Tensor,
    pub context_w2: Tensor,
    pub global_w1: Tensor,
    pub global_w2: Tensor,
    pub global_mod_w1: Tensor,
    pub global_mod_b1: Tensor,
    pub global_mod_w2: Tensor,
    pub global_mod_b2: Tensor,
}

#[derive(Clone, Copy, Debug)]
pub struct DitConditioningTensors<'a> {
    pub latent_btc: &'a Tensor,
    pub context_raw: &'a Tensor,
    pub global_vec: &'a Tensor,
    pub local_cond: &'a Tensor,
    pub time_feat: &'a Tensor,
    pub value_mask_latent: Option<&'a Tensor>,
}

fn repeat_batch(t: &Tensor, b: usize) -> Result<Tensor> {
    if t.dims().first().copied() == Some(b) {
        return Ok(t.clone());
    }
    if t.dims().first().copied() != Some(1) || b == 0 {
        return Err(Error::validation(
            "cannot broadcast leading dim to target batch",
        ));
    }
    let owned: Vec<Tensor> = (0..b).map(|_| t.clone()).collect();
    let refs: Vec<&Tensor> = owned.iter().collect();
    Ok(Tensor::cat(&refs, 0)?)
}

pub fn build_condition(top: &SfxDitTopWeights, time: &Tensor, global: &Tensor) -> Result<Tensor> {
    let time_c = mlp_two_silu(
        time,
        &top.time_w1,
        Some(&top.time_b1),
        &top.time_w2,
        Some(&top.time_b2),
    )?;
    let global_c = mlp_two_silu(global, &top.global_w1, None, &top.global_w2, None)?;
    let b = time_c.dims().first().copied().unwrap_or(1);
    let global_r = repeat_batch(&global_c, b)?;
    let sum = time_c.to_dtype(DType::F32)?.broadcast_add(&global_r)?;
    Ok(sum.unsqueeze(1)?)
}

pub fn global_modulation_planes(top: &SfxDitTopWeights, condition: &Tensor) -> Result<Tensor> {
    if condition.rank() < 2 {
        return Err(Error::validation(
            "global_modulation condition rank must be >= 2",
        ));
    }
    let h = top.global_mod_w1.dims().first().copied().unwrap_or(0);
    if h == 0 || condition.dims().last().copied() != Some(h) {
        return Err(Error::validation(
            "global_modulation condition last dim mismatch",
        ));
    }
    let out = mlp_two_silu(
        condition,
        &top.global_mod_w1,
        Some(&top.global_mod_b1),
        &top.global_mod_w2,
        Some(&top.global_mod_b2),
    )?;
    let b = out.dims()[0];
    Ok(out.reshape((b, 6, h))?)
}

pub fn dit_forward(
    top: &SfxDitTopWeights,
    layers: &[SfxDitLayerWeights],
    cfg: &SfxDitConfig,
    inputs: DitConditioningTensors<'_>,
) -> Result<Tensor> {
    cfg.validate()?;
    if layers.len() != cfg.depth {
        return Err(Error::validation(
            "DiT layer count mismatch with config depth",
        ));
    }
    let lat = inputs.latent_btc;
    if lat.rank() != 3 || lat.dims()[2] != cfg.io_channels || lat.dims()[1] == 0 {
        return Err(Error::validation("dit_forward latent shape mismatch"));
    }
    let b = lat.dims()[0];
    let t_lat = lat.dims()[1];
    let h = cfg.embed_dim;
    let io = cfg.io_channels;
    if inputs.context_raw.rank() != 3
        || inputs.context_raw.dims()[0] != b
        || inputs.context_raw.dims()[2] != cfg.context_dim
        || inputs.global_vec.rank() != 2
        || inputs.global_vec.dims()[0] != b
        || inputs.global_vec.dims()[1] != cfg.global_dim
        || inputs.time_feat.rank() != 2
        || inputs.time_feat.dims()[0] != b
        || inputs.time_feat.dims()[1] != cfg.time_features
        || inputs.local_cond.rank() != 3
        || inputs.local_cond.dims()[0] != b
        || inputs.local_cond.dims()[1] != t_lat
        || inputs.local_cond.dims()[2] != cfg.local_dim
    {
        return Err(Error::validation(
            "dit_forward conditioning tensor shape mismatch",
        ));
    }

    let lat_f = lat.to_dtype(DType::F32)?;
    let pre = lat_f.broadcast_add(&linear(&lat_f, &top.preprocess_w, None)?)?;
    let mut x = linear(&pre, &top.project_in_w, None)?;
    if cfg.num_memory_tokens > 0 {
        let mem_count = cfg
            .num_memory_tokens
            .checked_mul(h)
            .ok_or_else(|| Error::validation("memory tokens count overflow"))?;
        if top.memory_tokens.elem_count() != mem_count {
            return Err(Error::validation(
                "memory_tokens weight element count mismatch",
            ));
        }
        let mem = top
            .memory_tokens
            .to_dtype(DType::F32)?
            .reshape((1, cfg.num_memory_tokens, h))?;
        let mem_b = repeat_batch(&mem, b)?;
        x = Tensor::cat(&[&mem_b, &x], 1)?;
    }

    let cond = build_condition(top, inputs.time_feat, inputs.global_vec)?;
    let shared = global_modulation_planes(top, &cond)?;
    let context_proj = mlp_two_silu(
        inputs.context_raw,
        &top.context_w1,
        None,
        &top.context_w2,
        None,
    )?;

    let vm_full: Option<Tensor> = match inputs.value_mask_latent {
        Some(vm) => {
            let expect = b
                .checked_mul(t_lat)
                .ok_or_else(|| Error::validation("value mask size overflow"))?;
            if vm.elem_count() != expect {
                return Err(Error::validation(
                    "latent value_mask element count mismatch",
                ));
            }
            let ones = Tensor::ones((b, 1, cfg.num_memory_tokens), DType::F32, lat.device())?;
            let lm = vm
                .to_dtype(DType::F32)?
                .to_device(lat.device())?
                .reshape((b, 1, t_lat))?;
            let cat = Tensor::cat(&[&ones, &lm], 2)?;
            Some(cat.unsqueeze(3)?)
        }
        None => None,
    };

    for lw in layers {
        let modulation = lw
            .mod_table
            .to_dtype(DType::F32)?
            .reshape((1, 6, h))?
            .broadcast_add(&shared)?;
        x = dit_block_forward(
            &x,
            lw,
            BlockAux {
                context_proj: &context_proj,
                local_cond: inputs.local_cond,
                modulation: &modulation,
            },
            vm_full.as_ref(),
            cfg,
        )?;
    }

    let mut y = x.narrow(1, cfg.num_memory_tokens, t_lat)?;
    y = linear(&y, &top.project_out_w, None)?;
    let post = linear(&y, &top.postprocess_w, None)?;
    let _ = io;
    Ok(y.broadcast_add(&post)?)
}
