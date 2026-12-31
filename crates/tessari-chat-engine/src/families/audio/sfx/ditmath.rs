//! DiT pure math primitives: modulation planes, gates, AdaLN, partial RoPE, SwiGLU and SDPA.

use candle_core::{DType, Tensor, D};

use crate::error::{Error, Result};
use crate::nn::math::{apply_rope_half, linear, rotary_cos_sin};

pub const MOD_PLANES: [usize; 6] = [1, 0, 2, 4, 3, 5];

pub fn modulation_plane(modulation: &Tensor, role: usize) -> Result<Tensor> {
    if role >= 6 || modulation.rank() != 3 || modulation.dims()[1] != 6 {
        return Err(Error::validation(
            "modulation expects [B, 6, H] and role in 0..6",
        ));
    }
    let idx = MOD_PLANES
        .get(role)
        .copied()
        .ok_or_else(|| Error::validation("MOD_PLANES index lookup failed"))?;
    Ok(modulation.to_dtype(DType::F32)?.narrow(1, idx, 1)?)
}

pub fn gate_sigmoid_1_minus(plane: &Tensor) -> Result<Tensor> {
    let x = plane.to_dtype(DType::F32)?.affine(-1.0, 1.0)?;
    Ok(x.neg()?.exp()?.affine(1.0, 1.0)?.recip()?)
}

pub fn adaln_plain_rmsnorm(
    x: &Tensor,
    gamma: &Tensor,
    scale: &Tensor,
    shift: &Tensor,
    eps: f64,
) -> Result<Tensor> {
    let last = x.dims().last().copied().unwrap_or(0);
    if x.rank() < 2
        || last == 0
        || scale.dims().last().copied() != Some(last)
        || shift.dims().last().copied() != Some(last)
    {
        return Err(Error::validation(
            "adaln scale/shift last dim must match input last dim",
        ));
    }
    let n = crate::nn::math::rms_norm(x, gamma, eps)?;
    let s = scale
        .to_dtype(DType::F32)?
        .to_device(n.device())?
        .affine(1.0, 1.0)?;
    let sh = shift.to_dtype(DType::F32)?.to_device(n.device())?;
    Ok(n.broadcast_mul(&s)?.broadcast_add(&sh)?)
}

pub fn partial_neox_rope(
    x: &Tensor,
    rotary_dims: usize,
    start_pos: usize,
    theta: f64,
) -> Result<Tensor> {
    if x.rank() != 4 || !theta.is_finite() || theta <= 0.0 {
        return Err(Error::validation(
            "partial_neox_rope expects rank-4 input and positive theta",
        ));
    }
    let d = x.dims()[3];
    if rotary_dims > d || !rotary_dims.is_multiple_of(2) {
        return Err(Error::validation(
            "rotary_dims must be even and <= head_dim",
        ));
    }
    if rotary_dims == 0 {
        return Ok(x.to_dtype(DType::F32)?);
    }
    let l = x.dims()[2];
    let xf = x.to_dtype(DType::F32)?;
    let head = xf.narrow(3, 0, rotary_dims)?;
    let (cos, sin) = rotary_cos_sin(start_pos, l, rotary_dims, theta, x.device())?;
    let rotated = apply_rope_half(&head, &cos, &sin)?;
    if rotary_dims == d {
        return Ok(rotated);
    }
    let tail_len = d
        .checked_sub(rotary_dims)
        .ok_or_else(|| Error::validation("rotary tail length underflow"))?;
    let tail = xf.narrow(3, rotary_dims, tail_len)?;
    Ok(Tensor::cat(&[&rotated, &tail], 3)?)
}

pub fn packed_swiglu(
    input: &Tensor,
    w: &Tensor,
    b: Option<&Tensor>,
    w_out: &Tensor,
    b_out: Option<&Tensor>,
) -> Result<Tensor> {
    let packed = linear(input, w, b)?;
    let last = packed.dims().last().copied().unwrap_or(0);
    if last == 0 || !last.is_multiple_of(2) {
        return Err(Error::validation(
            "packed SwiGLU projection width must be positive even",
        ));
    }
    let half = last / 2;
    let axis = packed.rank().saturating_sub(1);
    let up = packed.narrow(axis, 0, half)?;
    let gate = packed.narrow(axis, half, half)?;
    let act = gate.silu()?.broadcast_mul(&up)?;
    linear(&act, w_out, b_out)
}

fn softmax_lastdim(scores: &Tensor) -> Result<Tensor> {
    let s = scores.to_dtype(DType::F32)?;
    let mx = s.max_keepdim(D::Minus1)?;
    let ex = s.broadcast_sub(&mx)?.exp()?;
    let sum = ex.sum_keepdim(D::Minus1)?;
    Ok(ex.broadcast_div(&sum)?)
}

pub fn value_mask_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    value_mask: Option<&Tensor>,
    scale: f64,
) -> Result<Tensor> {
    if q.rank() != 4 || k.rank() != 4 || v.rank() != 4 || !scale.is_finite() {
        return Err(Error::validation(
            "value_mask_attention expects rank-4 q/k/v and finite scale",
        ));
    }
    let b = q.dims()[0];
    let lk = k.dims()[2];
    if lk == 0 || v.dims()[2] != lk {
        return Err(Error::validation(
            "value_mask_attention k/v sequence mismatch",
        ));
    }
    let qf = q
        .to_dtype(DType::F32)?
        .to_device(q.device())?
        .contiguous()?;
    let kf = k
        .to_dtype(DType::F32)?
        .to_device(q.device())?
        .transpose(2, 3)?
        .contiguous()?;
    let scores = qf.matmul(&kf)?.affine(scale, 0.0)?;
    let probs = softmax_lastdim(&scores)?;
    let mut vv = v.to_dtype(DType::F32)?.to_device(q.device())?;
    if let Some(vm) = value_mask {
        let vmf = vm.to_dtype(DType::F32)?.to_device(q.device())?;
        let expected_flat = b
            .checked_mul(lk)
            .ok_or_else(|| Error::validation("value_mask flat size overflow"))?;
        let vm4 = if vmf.elem_count() == expected_flat {
            vmf.reshape((b, 1, lk, 1))?
        } else if vmf.rank() == 4 && vmf.dims()[2] == lk && vmf.dims()[3] == 1 {
            vmf
        } else {
            return Err(Error::validation(
                "value_mask shape invalid (expect [B,1,T,1])",
            ));
        };
        vv = vv.broadcast_mul(&vm4)?;
    }
    let vv = vv.contiguous()?;
    let probs_c = probs.contiguous()?;
    Ok(probs_c.matmul(&vv)?)
}

pub fn mlp_two_silu(
    x: &Tensor,
    w1: &Tensor,
    b1: Option<&Tensor>,
    w2: &Tensor,
    b2: Option<&Tensor>,
) -> Result<Tensor> {
    let h = linear(x, w1, b1)?;
    let act = h.to_dtype(DType::F32)?.silu()?;
    linear(&act, w2, b2)
}
