//! T5Gemma encoder pure math: Gemma RMSNorm, softcap, GQA attention with key mask and blocks.

use candle_core::{DType, Device, Tensor, D};
use num_traits::ToPrimitive;

use crate::error::{Error, Result};
use crate::nn::math::{apply_rope_half, linear, repeat_kv_heads, rotary_cos_sin};

use super::config::T5GemmaConfig;
use super::t5weights::{T5EncoderWeights, T5LayerWeights};

pub fn gemma_rms_norm(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    if !eps.is_finite() || eps <= 0.0 {
        return Err(Error::validation(
            "gemma_rms_norm eps must be positive finite",
        ));
    }
    let one_plus = weight.to_dtype(DType::F32)?.affine(1.0, 1.0)?;
    crate::nn::math::rms_norm(x, &one_plus, eps)
}

pub fn softcap_logits(scores: &Tensor, cap: f32) -> Result<Tensor> {
    if !cap.is_finite() || cap < 0.0 {
        return Err(Error::validation(
            "softcap cap must be finite and non-negative",
        ));
    }
    if cap == 0.0 {
        return Ok(scores.to_dtype(DType::F32)?);
    }
    let cf = f64::from(cap);
    Ok(scores
        .to_dtype(DType::F32)?
        .affine(1.0 / cf, 0.0)?
        .tanh()?
        .affine(cf, 0.0)?)
}

pub fn scaled_token_embedding(table: &Tensor, ids: &[u32]) -> Result<Tensor> {
    if table.rank() != 2 || table.dims()[1] == 0 || ids.is_empty() {
        return Err(Error::validation("embedding table shape or ids invalid"));
    }
    let vocab = table.dims()[0];
    for &id in ids {
        let u = usize::try_from(id).map_err(|_| Error::validation("token id usize conversion"))?;
        if u >= vocab {
            return Err(Error::validation("token id exceeds embedding vocab size"));
        }
    }
    let ids_t = Tensor::from_vec(ids.to_vec(), (ids.len(),), table.device())?;
    let rows = table.index_select(&ids_t, 0)?;
    let h_f = table.dims()[1]
        .to_f64()
        .ok_or_else(|| Error::validation("hidden size f64 conversion failed"))?;
    Ok(rows.to_dtype(DType::F32)?.affine(h_f.sqrt(), 0.0)?)
}

pub fn tanh_gelu_value(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6_f32 * x * (1.0 + 0.044715_f32 * x * x)).tanh())
}

pub fn tanh_gelu_tensor(x: &Tensor) -> Result<Tensor> {
    Ok(x.to_dtype(DType::F32)?.gelu()?)
}

pub fn key_padding_mask_2d(seq_len: usize, valid_len: usize, device: &Device) -> Result<Tensor> {
    if seq_len == 0 || valid_len > seq_len {
        return Err(Error::validation(
            "key padding mask invalid seq_len or valid_len",
        ));
    }
    let mut flat = Vec::with_capacity(seq_len.saturating_mul(seq_len));
    for _q in 0..seq_len {
        for k in 0..seq_len {
            flat.push(if k < valid_len { 0.0_f32 } else { -f32::MAX });
        }
    }
    Ok(Tensor::from_vec(flat, (seq_len, seq_len), device)?)
}

fn softmax_lastdim_f32(scores: &Tensor) -> Result<Tensor> {
    let s = scores.to_dtype(DType::F32)?;
    let mx = s.max_keepdim(D::Minus1)?;
    let ex = s.broadcast_sub(&mx)?.exp()?;
    let sum = ex.sum_keepdim(D::Minus1)?;
    Ok(ex.broadcast_div(&sum)?)
}

pub fn t5_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    cfg: &T5GemmaConfig,
    mask: Option<&Tensor>,
) -> Result<(Tensor, Tensor)> {
    if q.rank() != 4 || k.rank() != 4 || v.rank() != 4 || cfg.query_pre_attn_scalar <= 0.0 {
        return Err(Error::validation(
            "t5_attention expects rank-4 q/k/v and positive scalar",
        ));
    }
    let l = q.dims()[2];
    if l == 0 || k.dims()[2] != l || v.dims()[2] != l || !cfg.query_pre_attn_scalar.is_finite() {
        return Err(Error::validation(
            "t5_attention sequence lengths or scalar invalid",
        ));
    }
    let qf = q.to_dtype(DType::F32)?.contiguous()?;
    let kr = repeat_kv_heads(k, q.dims()[1])?.to_dtype(DType::F32)?;
    let vr = repeat_kv_heads(v, q.dims()[1])?
        .to_dtype(DType::F32)?
        .contiguous()?;
    let kt = kr.transpose(2, 3)?.contiguous()?;
    let scale = 1.0 / cfg.query_pre_attn_scalar.sqrt();
    let scores = qf.matmul(&kt)?.affine(scale, 0.0)?;
    let capped = softcap_logits(&scores, cfg.attn_logit_softcap)?;
    let with_mask = if let Some(m) = mask {
        let ml = m
            .to_dtype(DType::F32)?
            .to_device(q.device())?
            .reshape((1, 1, l, l))?;
        capped.broadcast_add(&ml)?
    } else {
        capped
    };
    let probs = softmax_lastdim_f32(&with_mask)?;
    let out = probs.contiguous()?.matmul(&vr)?;
    Ok((out, probs))
}

pub fn t5_layer_forward(
    x: &Tensor,
    lw: &T5LayerWeights,
    cfg: &T5GemmaConfig,
    mask: Option<&Tensor>,
) -> Result<Tensor> {
    if x.rank() != 3 || x.dims()[2] != cfg.hidden_size {
        return Err(Error::validation(
            "t5_layer_forward expects [B, L, hidden] input",
        ));
    }
    let b = x.dims()[0];
    let l = x.dims()[1];
    let hd = cfg.head_dim;
    let q_dim = cfg
        .num_attention_heads
        .checked_mul(hd)
        .ok_or_else(|| Error::validation("q_dim overflow"))?;
    cfg.num_key_value_heads
        .checked_mul(hd)
        .ok_or_else(|| Error::validation("kv_dim overflow"))?;

    let a = gemma_rms_norm(x, &lw.pre_sa_ln, f64::from(cfg.rms_norm_eps))?;
    let q = linear(&a, &lw.q_proj, None)?
        .reshape((b, l, cfg.num_attention_heads, hd))?
        .transpose(1, 2)?;
    let k = linear(&a, &lw.k_proj, None)?
        .reshape((b, l, cfg.num_key_value_heads, hd))?
        .transpose(1, 2)?;
    let v = linear(&a, &lw.v_proj, None)?
        .reshape((b, l, cfg.num_key_value_heads, hd))?
        .transpose(1, 2)?;
    let (cos, sin) = rotary_cos_sin(0, l, hd, f64::from(cfg.rope_theta), x.device())?;
    let qr = apply_rope_half(&q, &cos, &sin)?;
    let kr = apply_rope_half(&k, &cos, &sin)?;
    let (attn, _probs) = t5_attention(&qr, &kr, &v, cfg, mask)?;
    let attn_flat = attn.transpose(1, 2)?.contiguous()?.reshape((b, l, q_dim))?;
    let o = linear(&attn_flat, &lw.o_proj, None)?;
    let a2 = gemma_rms_norm(&o, &lw.post_sa_ln, f64::from(cfg.rms_norm_eps))?;
    let h1 = x.to_dtype(DType::F32)?.broadcast_add(&a2)?;

    let f = gemma_rms_norm(&h1, &lw.pre_ff_ln, f64::from(cfg.rms_norm_eps))?;
    let gate = tanh_gelu_tensor(&linear(&f, &lw.mlp_gate, None)?)?;
    let up = linear(&f, &lw.mlp_up, None)?;
    let m = linear(&gate.broadcast_mul(&up)?, &lw.mlp_down, None)?;
    let f2 = gemma_rms_norm(&m, &lw.post_ff_ln, f64::from(cfg.rms_norm_eps))?;
    Ok(h1.broadcast_add(&f2)?)
}

pub fn t5_encode(
    weights: &T5EncoderWeights,
    cfg: &T5GemmaConfig,
    ids: &[u32],
    valid_len: usize,
) -> Result<Tensor> {
    t5_encode_with_mask_mode(weights, cfg, ids, valid_len, true)
}

pub fn t5_encode_with_mask_mode(
    weights: &T5EncoderWeights,
    cfg: &T5GemmaConfig,
    ids: &[u32],
    valid_len: usize,
    use_mask: bool,
) -> Result<Tensor> {
    if ids.is_empty() || valid_len > ids.len() {
        return Err(Error::validation("t5_encode empty ids or valid_len > len"));
    }
    let dev = weights.final_norm.device();
    let mut x = scaled_token_embedding(&weights.embed_tokens, ids)?.unsqueeze(0)?;
    let mask = if use_mask {
        Some(key_padding_mask_2d(ids.len(), valid_len, dev)?)
    } else {
        None
    };
    for lw in &weights.layers {
        x = t5_layer_forward(&x, lw, cfg, mask.as_ref())?;
    }
    gemma_rms_norm(&x, &weights.final_norm, f64::from(cfg.rms_norm_eps))
}
