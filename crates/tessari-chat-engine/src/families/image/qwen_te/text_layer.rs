//! One Qwen3-VL INT8 convrot text decoder layer (7 `RotatedInt8Linear` + 4 norm weights, dropped per layer).

use candle_core::{DType, Device, Tensor};
use num_traits::ToPrimitive;

use crate::error::{Error, Result};
use crate::ops::{apply_rope, RopeLayout};
use crate::weights::convrot::RotatedInt8Linear;
use crate::weights::safetensors::SafetensorsSource;

use super::attention::causal_sdpa;
use super::config::TeTextConfig;
use super::norm::rms_norm_last_dim;
use super::rows::add_at_positions;

/// Resident weights of a single text layer; moved into `run_layer` and dropped at end of its forward.
pub(crate) struct TextLayer {
    pub(crate) layer_index: usize,
    pub(crate) input_ln: Tensor,
    pub(crate) post_attn_ln: Tensor,
    pub(crate) q_norm: Tensor,
    pub(crate) k_norm: Tensor,
    pub(crate) q_proj: RotatedInt8Linear,
    pub(crate) k_proj: RotatedInt8Linear,
    pub(crate) v_proj: RotatedInt8Linear,
    pub(crate) o_proj: RotatedInt8Linear,
    pub(crate) gate_proj: RotatedInt8Linear,
    pub(crate) up_proj: RotatedInt8Linear,
    pub(crate) down_proj: RotatedInt8Linear,
}

impl TextLayer {
    /// Load one layer's 7 `RotatedInt8Linear` modules and 4 F32 norm weights (all dropped with struct).
    pub(crate) fn from_safetensors(
        source: &SafetensorsSource,
        layer_index: usize,
        cfg: &TeTextConfig,
        device: &Device,
    ) -> Result<Self> {
        let base = format!("model.layers.{layer_index}");
        let nt = |rel: &str| source.tensor_as(&format!("{base}.{rel}"), DType::F32, device);
        let lin = |rel: &str| {
            RotatedInt8Linear::from_safetensors(source, &format!("{base}.{rel}"), DType::F32)
        };
        let q_proj = lin("self_attn.q_proj")?;
        let k_proj = lin("self_attn.k_proj")?;
        let v_proj = lin("self_attn.v_proj")?;
        let o_proj = lin("self_attn.o_proj")?;
        let gate_proj = lin("mlp.gate_proj")?;
        let up_proj = lin("mlp.up_proj")?;
        let down_proj = lin("mlp.down_proj")?;

        let q_dim = cfg
            .num_attention_heads
            .checked_mul(cfg.head_dim)
            .ok_or_else(|| Error::validation("q_dim overflow"))?;
        let kv_dim = cfg
            .num_key_value_heads
            .checked_mul(cfg.head_dim)
            .ok_or_else(|| Error::validation("kv_dim overflow"))?;
        if q_proj.out_features() != q_dim
            || k_proj.out_features() != kv_dim
            || v_proj.out_features() != kv_dim
            || o_proj.out_features() != cfg.hidden_size
            || gate_proj.out_features() != cfg.intermediate_size
            || down_proj.out_features() != cfg.hidden_size
        {
            return Err(Error::WeightsInvalid {
                detail: format!("layer {layer_index} linear output dims mismatch config"),
            });
        }

        Ok(Self {
            layer_index,
            input_ln: nt("input_layernorm.weight")?,
            post_attn_ln: nt("post_attention_layernorm.weight")?,
            q_norm: nt("self_attn.q_norm.weight")?,
            k_norm: nt("self_attn.k_norm.weight")?,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            gate_proj,
            up_proj,
            down_proj,
        })
    }

    /// Forward on `[1, seq, hidden]` F32 hidden states; never applies `model.norm` (handled by caller).
    pub(crate) fn forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        deepstack_features: &[Tensor],
        img_positions: &[usize],
        cfg: &TeTextConfig,
    ) -> Result<Tensor> {
        if x.rank() != 3 || x.dims()[0] != 1 || x.dims()[2] != cfg.hidden_size {
            return Err(Error::validation(
                "TextLayer::forward expects [1, seq, hidden] input",
            ));
        }
        let seq = x.dims()[1];
        let hd = cfg.head_dim;
        let nh_q = cfg.num_attention_heads;
        let nh_kv = cfg.num_key_value_heads;
        if nh_kv == 0 || !nh_q.is_multiple_of(nh_kv) {
            return Err(Error::validation(
                "num_attention_heads must be divisible by num_key_value_heads",
            ));
        }

        let h1 = rms_norm_last_dim(x, &self.input_ln, cfg.rms_norm_eps)?;
        let q = self
            .q_proj
            .forward(&h1)?
            .contiguous()?
            .reshape((1usize, seq, nh_q, hd))?;
        let k = self
            .k_proj
            .forward(&h1)?
            .contiguous()?
            .reshape((1usize, seq, nh_kv, hd))?;
        let v = self
            .v_proj
            .forward(&h1)?
            .contiguous()?
            .reshape((1usize, seq, nh_kv, hd))?
            .transpose(1usize, 2usize)?
            .contiguous()?;

        let qn = rms_norm_last_dim(&q, &self.q_norm, cfg.rms_norm_eps)?;
        let kn = rms_norm_last_dim(&k, &self.k_norm, cfg.rms_norm_eps)?;
        let q_rot = apply_rope(&qn, cos, sin, RopeLayout::HalfSplit)?
            .transpose(1usize, 2usize)?
            .contiguous()?;
        let k_rot = apply_rope(&kn, cos, sin, RopeLayout::HalfSplit)?
            .transpose(1usize, 2usize)?
            .contiguous()?;

        let n_rep = nh_q / nh_kv;
        let (k_exp, v_exp) = if n_rep == 1 {
            (k_rot, v)
        } else {
            let mut head_idx: Vec<u32> = Vec::with_capacity(nh_q);
            for h in 0..nh_q {
                let src_h = h / n_rep;
                head_idx.push(u32::try_from(src_h).map_err(|_| Error::validation("head u32"))?);
            }
            let idx_t =
                Tensor::from_vec(head_idx, nh_q, &Device::Cpu)?.to_device(q_rot.device())?;
            (
                k_rot.index_select(&idx_t, 1usize)?.contiguous()?,
                v.index_select(&idx_t, 1usize)?.contiguous()?,
            )
        };

        let hd_f = hd.to_f64().ok_or_else(|| Error::validation("hd to f64"))?;
        let scale = hd_f.powf(-0.5);
        let attn4 = causal_sdpa(&q_rot, &k_exp, &v_exp, scale, 512)?;
        let q_dim = nh_q
            .checked_mul(hd)
            .ok_or_else(|| Error::validation("q_dim overflow"))?;
        let attn = attn4
            .transpose(1usize, 2usize)?
            .contiguous()?
            .reshape((1usize, seq, q_dim))?;
        let attn_out = self.o_proj.forward(&attn)?;
        let x1 = x.broadcast_add(&attn_out)?;

        let h2 = rms_norm_last_dim(&x1, &self.post_attn_ln, cfg.rms_norm_eps)?;
        let g = self.gate_proj.forward(&h2)?;
        let u = self.up_proj.forward(&h2)?;
        let mlp_in = g.silu()?.broadcast_mul(&u)?;
        let mlp_out = self.down_proj.forward(&mlp_in)?;
        let x2 = x1.broadcast_add(&mlp_out)?;

        if self.layer_index < deepstack_features.len() && !img_positions.is_empty() {
            let ds = deepstack_features
                .get(self.layer_index)
                .ok_or_else(|| Error::validation("deepstack index out of range"))?;
            return add_at_positions(&x2, img_positions, ds);
        }
        Ok(x2)
    }
}
