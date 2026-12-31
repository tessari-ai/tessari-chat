//! FSMN multi-head self-attention block computations for S3Tokenizer.

use candle_core::{DType, Tensor};
use num_traits::ToPrimitive;

use super::encoder::{layer_norm_rows, linear_3d, BlockWeights};
use crate::error::{Error, Result};

fn softmax_last_dim(x: &Tensor) -> candle_core::Result<Tensor> {
    let m = x.max_keepdim(D::Minus1)?;
    let e = x.broadcast_sub(&m)?.exp()?;
    e.broadcast_div(&e.sum_keepdim(D::Minus1)?)
}

use candle_core::D;

fn apply_rope(x4: &Tensor, cos_b: &Tensor, sin_b: &Tensor, half: usize) -> Result<Tensor> {
    let l = x4.narrow(3, 0, half)?;
    let r = x4.narrow(3, half, half)?;
    let rot = Tensor::cat(&[r.neg()?, l], 3)?;
    Ok(x4
        .broadcast_mul(cos_b)?
        .broadcast_add(&rot.broadcast_mul(sin_b)?)?)
}

/// Depthwise FSMN convolution on time-major `(B, T, C)` tensor via explicit window loop with symmetric pad.
fn fsmn_depthwise(x: &Tensor, fsmn_w: &Tensor, mask_pad: &Tensor, kernel: usize) -> Result<Tensor> {
    let d = x.dims();
    if d.len() != 3 || kernel == 0 || fsmn_w.dims().len() != 3 || fsmn_w.dims()[2] != kernel {
        return Err(Error::validation("fsmn_depthwise shape mismatch"));
    }
    let (b_sz, t_len, c_dim) = (d[0], d[1], d[2]);
    let dev = x.device();
    let xv = x.broadcast_mul(mask_pad)?.flatten_all()?.to_vec1::<f32>()?;
    let kvw = fsmn_w.flatten_all()?.to_vec1::<f32>()?;
    let left_pad = (kernel - 1) / 2;
    let padded_time = t_len
        .checked_add(kernel - 1)
        .ok_or_else(|| Error::validation("fsmn padded time overflow"))?;
    let mut padded = vec![0.0f32; b_sz * padded_time * c_dim];
    for b in 0..b_sz {
        for t in 0..t_len {
            for c in 0..c_dim {
                padded[(b * padded_time + (t + left_pad)) * c_dim + c] =
                    xv[(b * t_len + t) * c_dim + c];
            }
        }
    }
    let mut out = vec![0.0f32; b_sz * t_len * c_dim];
    for b in 0..b_sz {
        for t in 0..t_len {
            for c in 0..c_dim {
                let wbase = c * kernel;
                let mut acc = 0.0f32;
                for k in 0..kernel {
                    acc += padded[(b * padded_time + (t + k)) * c_dim + c] * kvw[wbase + k];
                }
                out[(b * t_len + t) * c_dim + c] = acc;
            }
        }
    }
    let ot = Tensor::from_vec(out, (b_sz, t_len, c_dim), dev)?;
    Ok(ot
        .broadcast_add(&x.broadcast_mul(mask_pad)?)?
        .broadcast_mul(mask_pad)?)
}

#[derive(Clone, Copy)]
pub(crate) struct AttnBlockCtx<'a> {
    pub mask_bias: &'a Tensor,
    pub mask_pad: &'a Tensor,
    pub cos_b: &'a Tensor,
    pub sin_b: &'a Tensor,
}

/// Executes one pre-LayerNorm FSMN attention + MLP residual block.
pub(crate) fn block_forward(
    x: &Tensor,
    w: &BlockWeights,
    ctx: AttnBlockCtx<'_>,
    n_head: usize,
    head_dim: usize,
) -> Result<Tensor> {
    let mask_bias = ctx.mask_bias;
    let mask_pad = ctx.mask_pad;
    let cos_b = ctx.cos_b;
    let sin_b = ctx.sin_b;
    let d = x.dims();
    if d.len() != 3 || n_head == 0 || head_dim == 0 || !head_dim.is_multiple_of(2) {
        return Err(Error::validation(
            "block_forward expects 3D input and valid head dims",
        ));
    }
    let n_state = n_head
        .checked_mul(head_dim)
        .ok_or_else(|| Error::validation("n_head*head_dim overflow"))?;
    if d[2] != n_state {
        return Err(Error::validation(
            "block_forward channel dim mismatch with n_head*head_dim",
        ));
    }
    let (b_sz, t_seq) = (d[0], d[1]);
    let half = head_dim / 2;

    let xn = layer_norm_rows(x, &w.attn_ln_w, &w.attn_ln_b, 1e-5)?;
    let q4 = linear_3d(&xn, &w.q_w, Some(&w.q_b))?.reshape((b_sz, t_seq, n_head, head_dim))?;
    let k4 = linear_3d(&xn, &w.k_w, None)?.reshape((b_sz, t_seq, n_head, head_dim))?;
    let v4 = linear_3d(&xn, &w.v_w, Some(&w.v_b))?.reshape((b_sz, t_seq, n_head, head_dim))?;

    let q_rope = apply_rope(&q4, cos_b, sin_b, half)?;
    let k_rope = apply_rope(&k4, cos_b, sin_b, half)?;

    let dk_f = head_dim
        .to_f64()
        .ok_or_else(|| Error::validation("head_dim f64 overflow"))?;
    let scale = dk_f.powf(-0.25);
    let q_s = q_rope.permute((0, 2, 1, 3))?.affine(scale, 0.0)?;
    let k_s = k_rope.permute((0, 2, 3, 1))?.affine(scale, 0.0)?;
    let v_p = v4.permute((0, 2, 1, 3))?;

    let qk = q_s
        .matmul(&k_s)?
        .broadcast_add(mask_bias)?
        .to_dtype(DType::F32)?;
    let probs = softmax_last_dim(&qk)?;
    let attn_flat = probs
        .matmul(&v_p)?
        .permute((0, 2, 1, 3))?
        .reshape((b_sz, t_seq, n_state))?;

    let fsm_mem = fsmn_depthwise(
        &v4.reshape((b_sz, t_seq, n_state))?,
        &w.fsmn_w,
        mask_pad,
        31,
    )?;
    let attn_total = linear_3d(&attn_flat, &w.out_w, Some(&w.out_b))?.broadcast_add(&fsm_mem)?;
    let x1 = x.broadcast_add(&attn_total)?;

    let xn2 = layer_norm_rows(&x1, &w.mlp_ln_w, &w.mlp_ln_b, 1e-5)?;
    let mlp_h = linear_3d(&xn2, &w.mlp0_w, Some(&w.mlp0_b))?.gelu_erf()?;
    let mlp_o = linear_3d(&mlp_h, &w.mlp2_w, Some(&w.mlp2_b))?;
    Ok(x1.broadcast_add(&mlp_o)?)
}
