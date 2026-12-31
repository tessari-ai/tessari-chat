//! Talker conditioning encoder: speaker projection, Perceiver prompt resampler and emotion bias.

#[cfg(test)]
use candle_core::Device;
use candle_core::{DType, Tensor};
use num_traits::ToPrimitive;

use super::super::conds::T3Conditionals;
use super::block::linear_bias;
use crate::error::{Error, Result};

#[derive(Debug)]
pub(crate) struct AttentionWeights {
    pub(crate) norm_w: Tensor,
    pub(crate) norm_b: Tensor,
    pub(crate) q_w: Tensor,
    pub(crate) q_b: Tensor,
    pub(crate) k_w: Tensor,
    pub(crate) k_b: Tensor,
    pub(crate) v_w: Tensor,
    pub(crate) v_b: Tensor,
    pub(crate) proj_w: Tensor,
    pub(crate) proj_b: Tensor,
}

#[derive(Debug)]
pub(crate) struct CondEncoderWeights {
    pub(crate) spkr_w: Tensor,
    pub(crate) spkr_b: Tensor,
    pub(crate) emo_w: Tensor,
    pub(crate) pre_q: Tensor,
    pub(crate) attn: AttentionWeights,
}

#[cfg(test)]
impl CondEncoderWeights {
    pub(crate) fn tiny_for_test(
        hidden: usize,
        spk_in: usize,
        pre_q_len: usize,
        device: &Device,
    ) -> Result<Self> {
        let det = |n: usize, salt: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 19 + salt * 31) % 23) as f32 - 11.0) * 0.05)
                .collect()
        };
        let w2 = |r: usize, c: usize, s: usize| -> candle_core::Result<Tensor> {
            Tensor::from_vec(det(r * c, s), (r, c), device)
        };
        let w1 = |n: usize, s: usize| -> candle_core::Result<Tensor> {
            Tensor::from_vec(det(n, s), n, device)
        };
        let aw = AttentionWeights {
            norm_w: w1(hidden, 1)?,
            norm_b: w1(hidden, 2)?,
            q_w: w2(hidden, hidden, 3)?,
            q_b: w1(hidden, 4)?,
            k_w: w2(hidden, hidden, 5)?,
            k_b: w1(hidden, 6)?,
            v_w: w2(hidden, hidden, 7)?,
            v_b: w1(hidden, 8)?,
            proj_w: w2(hidden, hidden, 9)?,
            proj_b: w1(hidden, 10)?,
        };
        Ok(Self {
            spkr_w: w2(hidden, spk_in, 11)?,
            spkr_b: w1(hidden, 12)?,
            emo_w: w2(hidden, 1, 13)?,
            pre_q: Tensor::from_vec(det(pre_q_len * hidden, 14), (1, pre_q_len, hidden), device)?,
            attn: aw,
        })
    }
}

fn layer_norm(x: &Tensor, w: &Tensor, b: &Tensor, eps: f64) -> Result<Tensor> {
    if x.dims().is_empty() {
        return Err(Error::validation("layer_norm input rank must be >= 1"));
    }
    let mean = x.mean_keepdim(candle_core::D::Minus1)?;
    let diff = x.broadcast_sub(&mean)?;
    let var = diff.sqr()?.mean_keepdim(candle_core::D::Minus1)?;
    let std = var.affine(1.0, eps)?.sqrt()?;
    Ok(diff
        .broadcast_div(&std)?
        .broadcast_mul(w)?
        .broadcast_add(b)?)
}

fn softmax_last(x: &Tensor) -> candle_core::Result<Tensor> {
    let m = x.max_keepdim(candle_core::D::Minus1)?;
    let e = x.broadcast_sub(&m)?.exp()?;
    e.broadcast_div(&e.sum_keepdim(candle_core::D::Minus1)?)
}

fn attention_block2(
    x1: &Tensor,
    x2: &Tensor,
    w: &AttentionWeights,
    num_heads: usize,
) -> Result<Tensor> {
    let d1 = x1.dims();
    let d2 = x2.dims();
    let hidden = w.norm_w.dims()[0];
    if d1.len() != 3
        || d2.len() != 3
        || d1[2] != hidden
        || d2[2] != hidden
        || num_heads == 0
        || !hidden.is_multiple_of(num_heads)
    {
        return Err(Error::validation("attention_block2 shape/heads mismatch"));
    }
    let head_dim = hidden / num_heads;
    let (b_sz, l1) = (d1[0], d1[1]);
    let l2 = d2[1];

    let x1n = layer_norm(x1, &w.norm_w, &w.norm_b, 1e-5)?;
    let x2n = layer_norm(x2, &w.norm_w, &w.norm_b, 1e-5)?;
    let q = linear_bias(&x1n, &w.q_w, Some(&w.q_b))?;
    let k = linear_bias(&x2n, &w.k_w, Some(&w.k_b))?;
    let v = linear_bias(&x2n, &w.v_w, Some(&w.v_b))?;

    let qh = q
        .reshape((b_sz, l1, num_heads, head_dim))?
        .transpose(1, 2)?
        .contiguous()?;
    let kh = k
        .reshape((b_sz, l2, num_heads, head_dim))?
        .transpose(1, 2)?
        .contiguous()?;
    let vh = v
        .reshape((b_sz, l2, num_heads, head_dim))?
        .transpose(1, 2)?
        .contiguous()?;

    let scale = head_dim.to_f64().unwrap_or(256.0).powf(-0.5);
    let scores = qh.matmul(&kh.transpose(2, 3)?)?.affine(scale, 0.0)?;
    let probs = softmax_last(&scores.to_dtype(DType::F32)?)?;
    let attn = probs
        .matmul(&vh)?
        .transpose(1, 2)?
        .reshape((b_sz, l1, hidden))?;
    let proj = linear_bias(&attn, &w.proj_w, Some(&w.proj_b))?;
    Ok(x1.broadcast_add(&proj)?)
}

fn perceiver_forward(
    w: &AttentionWeights,
    pre_q: &Tensor,
    h: &Tensor,
    num_heads: usize,
) -> Result<Tensor> {
    if h.dims().len() != 3 || pre_q.dims().len() != 3 {
        return Err(Error::validation(
            "perceiver_forward expects 3D prompt context and pre_q",
        ));
    }
    let b_sz = h.dims()[0];
    let lq = pre_q.dims()[1];
    let hidden = pre_q.dims()[2];
    let expand_zeros = Tensor::zeros((b_sz, lq, hidden), DType::F32, h.device())?;
    let q_batched = pre_q.broadcast_add(&expand_zeros)?;
    let pre_att = attention_block2(&q_batched, h, w, num_heads)?;
    attention_block2(&pre_att, &pre_att, w, num_heads)
}

/// Runs conditioning encoder over speaker embedding, optional prompt speech embeddings and emotion tensor.
pub(crate) fn cond_encoder_forward(
    w: &CondEncoderWeights,
    cond: &T3Conditionals,
    prompt_speech_emb: Option<&Tensor>,
) -> Result<Tensor> {
    if cond.clap_emb.is_some() {
        return Err(Error::validation(
            "clap_emb is not supported by talker conditioning",
        ));
    }
    let spk_dims = cond.speaker_emb.dims();
    if spk_dims.is_empty() {
        return Err(Error::validation("speaker_emb rank must be >= 1"));
    }
    let spk_dim = *spk_dims.last().map_or(&256, |v| v);
    if spk_dim == 0 || cond.speaker_emb.dims().contains(&0) {
        return Err(Error::validation("speaker_emb contains zero dimension"));
    }
    let spk_total = spk_dims.iter().product::<usize>();
    let b_sz = spk_total / spk_dim;
    if !spk_total.is_multiple_of(spk_dim) || b_sz == 0 {
        return Err(Error::validation("speaker_emb invalid total elements"));
    }
    let hidden = w.spkr_b.dims()[0];
    if w.spkr_w.dims() != [hidden, spk_dim] {
        return Err(Error::validation(
            "spkr_enc weight input dim mismatch with speaker_emb",
        ));
    }

    let spk_2d = cond.speaker_emb.reshape((b_sz, spk_dim))?;
    let spkr_proj = spk_2d.matmul(&w.spkr_w.t()?)?.broadcast_add(&w.spkr_b)?;
    let cond_spkr = spkr_proj.reshape((b_sz, 1, hidden))?;

    let ea_flat = cond.emotion_adv.reshape((b_sz, 1))?;
    let emo_2d = ea_flat.matmul(&w.emo_w.t()?)?.to_dtype(DType::F32)?;
    let cond_emo = emo_2d.reshape((b_sz, 1, hidden))?;

    let mut parts = vec![cond_spkr];
    if let Some(pe) = prompt_speech_emb {
        if pe.dims().len() != 3 || pe.dims()[0] != b_sz || pe.dims()[2] != hidden {
            return Err(Error::validation("prompt_speech_emb batch/hidden mismatch"));
        }
        let per_out = perceiver_forward(&w.attn, &w.pre_q, pe, 4)?;
        parts.push(per_out);
    }
    parts.push(cond_emo);
    let refs: Vec<&Tensor> = parts.iter().collect();
    Ok(Tensor::cat(&refs, 1)?)
}
