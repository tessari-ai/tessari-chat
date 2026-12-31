//! Single DiT transformer block weights and self/cross/local/FF composition.

use candle_core::{DType, Tensor};
use num_traits::ToPrimitive;

use crate::error::{Error, Result};
use crate::nn::math::{linear, repeat_kv_heads};

use super::dit::SfxDitConfig;
use super::ditmath::{
    adaln_plain_rmsnorm, gate_sigmoid_1_minus, mlp_two_silu, modulation_plane, packed_swiglu,
    partial_neox_rope, value_mask_attention,
};

#[derive(Clone, Debug)]
pub struct SfxDitLayerWeights {
    pub self_norm: Tensor,
    pub cross_norm: Tensor,
    pub ff_norm: Tensor,
    pub self_qkv: Tensor,
    pub self_out: Tensor,
    pub self_q_norm: Tensor,
    pub self_k_norm: Tensor,
    pub cross_q: Tensor,
    pub cross_kv: Tensor,
    pub cross_out: Tensor,
    pub cross_q_norm: Tensor,
    pub cross_k_norm: Tensor,
    pub local_w1: Tensor,
    pub local_b1: Tensor,
    pub local_w2: Tensor,
    pub local_b2: Tensor,
    pub ff_proj: Tensor,
    pub ff_bias: Tensor,
    pub ff_out: Tensor,
    pub ff_out_bias: Tensor,
    pub mod_table: Tensor,
}

#[derive(Clone, Copy, Debug)]
pub struct BlockAux<'a> {
    pub context_proj: &'a Tensor,
    pub local_cond: &'a Tensor,
    pub modulation: &'a Tensor,
}

fn scale_sqrt_head(hd: usize) -> Result<f64> {
    let hf = hd
        .to_f64()
        .ok_or_else(|| Error::validation("head_dim f64 conversion failed"))?;
    Ok(1.0 / hf.sqrt())
}

fn merge_heads(t: &Tensor) -> Result<Tensor> {
    let tr = t.transpose(1, 2)?;
    let b = tr.dims()[0];
    let l = tr.dims()[1];
    let last = tr.dims()[2]
        .checked_mul(tr.dims()[3])
        .ok_or_else(|| Error::validation("merge_heads width overflow"))?;
    Ok(tr.reshape((b, l, last))?)
}

pub fn dit_self_attn(
    x: &Tensor,
    lw: &SfxDitLayerWeights,
    value_mask: Option<&Tensor>,
    cfg: &SfxDitConfig,
) -> Result<Tensor> {
    if x.rank() != 3 || x.dims()[2] != cfg.embed_dim {
        return Err(Error::validation("dit_self_attn input shape mismatch"));
    }
    let b = x.dims()[0];
    let l = x.dims()[1];
    let hd = cfg.head_dim;
    let q_w = cfg
        .num_heads
        .checked_mul(hd)
        .ok_or_else(|| Error::validation("q width overflow"))?;
    let kv_w = cfg
        .num_kv_heads
        .checked_mul(hd)
        .ok_or_else(|| Error::validation("kv width overflow"))?;
    let v_off = q_w
        .checked_add(kv_w)
        .ok_or_else(|| Error::validation("v offset overflow"))?;

    let packed = linear(x, &lw.self_qkv, None)?;
    let q_raw = packed.narrow(2, 0, q_w)?;
    let k_raw = packed.narrow(2, q_w, kv_w)?;
    let v_raw = packed.narrow(2, v_off, kv_w)?;

    let q4 = q_raw
        .reshape((b, l, cfg.num_heads, hd))?
        .to_dtype(DType::F32)?;
    let k4 = k_raw
        .reshape((b, l, cfg.num_kv_heads, hd))?
        .to_dtype(DType::F32)?;
    let v4 = v_raw
        .reshape((b, l, cfg.num_kv_heads, hd))?
        .to_dtype(DType::F32)?;

    let qn = crate::nn::math::rms_norm(&q4, &lw.self_q_norm, cfg.qk_norm_eps)?.transpose(1, 2)?;
    let kn = crate::nn::math::rms_norm(&k4, &lw.self_k_norm, cfg.qk_norm_eps)?.transpose(1, 2)?;
    let vn = v4.transpose(1, 2)?;

    let qr = partial_neox_rope(&qn, cfg.rotary_dims, 0, cfg.rope_theta)?;
    let kr = partial_neox_rope(&kn, cfg.rotary_dims, 0, cfg.rope_theta)?;
    let kr_g = repeat_kv_heads(&kr, cfg.num_heads)?;
    let vr_g = repeat_kv_heads(&vn, cfg.num_heads)?;

    let att = value_mask_attention(&qr, &kr_g, &vr_g, value_mask, scale_sqrt_head(hd)?)?;
    linear(&merge_heads(&att)?, &lw.self_out, None)
}

pub fn dit_cross_attn(
    x: &Tensor,
    context_proj: &Tensor,
    lw: &SfxDitLayerWeights,
    cfg: &SfxDitConfig,
) -> Result<Tensor> {
    if x.rank() != 3
        || context_proj.rank() != 3
        || x.dims()[2] != cfg.embed_dim
        || context_proj.dims()[2] != cfg.embed_dim
    {
        return Err(Error::validation("dit_cross_attn shape mismatch"));
    }
    let b = x.dims()[0];
    let l = x.dims()[1];
    let cl = context_proj.dims()[1];
    if cl == 0 || context_proj.dims()[0] != b {
        return Err(Error::validation(
            "dit_cross_attn context batch/length mismatch",
        ));
    }
    let hd = cfg.head_dim;
    let kv_w = cfg
        .num_kv_heads
        .checked_mul(hd)
        .ok_or_else(|| Error::validation("cross kv width overflow"))?;

    let query = crate::nn::math::rms_norm(x, &lw.cross_norm, cfg.norm_eps)?;
    let q4 = linear(&query, &lw.cross_q, None)?.reshape((b, l, cfg.num_heads, hd))?;
    let qn = crate::nn::math::rms_norm(&q4, &lw.cross_q_norm, cfg.qk_norm_eps)?.transpose(1, 2)?;

    let kv = linear(context_proj, &lw.cross_kv, None)?;
    let k_raw = kv
        .narrow(2, 0, kv_w)?
        .reshape((b, cl, cfg.num_kv_heads, hd))?;
    let v_raw = kv
        .narrow(2, kv_w, kv_w)?
        .reshape((b, cl, cfg.num_kv_heads, hd))?;
    let kn =
        crate::nn::math::rms_norm(&k_raw, &lw.cross_k_norm, cfg.qk_norm_eps)?.transpose(1, 2)?;
    let vn = v_raw.transpose(1, 2)?;

    let kr_g = repeat_kv_heads(&kn, cfg.num_heads)?;
    let vr_g = repeat_kv_heads(&vn, cfg.num_heads)?;
    let att = value_mask_attention(&qn, &kr_g, &vr_g, None, scale_sqrt_head(hd)?)?;
    linear(&merge_heads(&att)?, &lw.cross_out, None)
}

pub fn dit_block_forward(
    x: &Tensor,
    lw: &SfxDitLayerWeights,
    aux: BlockAux<'_>,
    value_mask: Option<&Tensor>,
    cfg: &SfxDitConfig,
) -> Result<Tensor> {
    if x.rank() != 3 || x.dims()[2] != cfg.embed_dim {
        return Err(Error::validation("dit_block_forward x shape invalid"));
    }
    if aux.context_proj.rank() != 3 || aux.context_proj.dims()[2] != cfg.embed_dim {
        return Err(Error::validation(
            "dit_block_forward context_proj last dim must equal H",
        ));
    }
    if aux.modulation.rank() != 3
        || aux.modulation.dims()[1] != 6
        || aux.modulation.dims()[2] != cfg.embed_dim
    {
        return Err(Error::validation(
            "dit_block_forward modulation must be [B, 6, H]",
        ));
    }

    let shift_s = modulation_plane(aux.modulation, 0)?;
    let scale_s = modulation_plane(aux.modulation, 1)?;
    let n_s = adaln_plain_rmsnorm(x, &lw.self_norm, &scale_s, &shift_s, cfg.norm_eps)?;
    let y_self = dit_self_attn(&n_s, lw, value_mask, cfg)?;
    let g2 = gate_sigmoid_1_minus(&modulation_plane(aux.modulation, 2)?)?;
    let mut cur = x
        .to_dtype(DType::F32)?
        .broadcast_add(&y_self.broadcast_mul(&g2)?)?;

    let cross_out = dit_cross_attn(&cur, aux.context_proj, lw, cfg)?;
    cur = cur.broadcast_add(&cross_out)?;

    if cfg.local_dim > 0 {
        if aux.local_cond.rank() != 3 || aux.local_cond.dims()[2] != cfg.local_dim {
            return Err(Error::validation("local_cond shape mismatch"));
        }
        let m = cfg.num_memory_tokens;
        let expected_len = m
            .checked_add(aux.local_cond.dims()[1])
            .ok_or_else(|| Error::validation("local length overflow"))?;
        if expected_len != cur.dims()[1] {
            return Err(Error::validation(
                "local length + memory_tokens must equal sequence length",
            ));
        }
        let local = mlp_two_silu(
            aux.local_cond,
            &lw.local_w1,
            Some(&lw.local_b1),
            &lw.local_w2,
            Some(&lw.local_b2),
        )?;
        let prefix = cur.narrow(1, 0, m)?;
        let zero = prefix.broadcast_sub(&prefix)?;
        let local_full = Tensor::cat(&[&zero, &local], 1)?;
        cur = cur.broadcast_add(&local_full)?;
    }

    let shift_f = modulation_plane(aux.modulation, 3)?;
    let scale_f = modulation_plane(aux.modulation, 4)?;
    let n_f = adaln_plain_rmsnorm(&cur, &lw.ff_norm, &scale_f, &shift_f, cfg.norm_eps)?;
    let ff = packed_swiglu(
        &n_f,
        &lw.ff_proj,
        Some(&lw.ff_bias),
        &lw.ff_out,
        Some(&lw.ff_out_bias),
    )?;
    let g5 = gate_sigmoid_1_minus(&modulation_plane(aux.modulation, 5)?)?;
    Ok(cur.broadcast_add(&ff.broadcast_mul(&g5)?)?)
}
