//! DiT and condition encoder building blocks (attention, encoder layer, DiT adaLN layer).

use candle_core::{DType, Tensor};

use crate::error::{Error, Result};

use super::math::{apply_rope_half, linear, rms_norm, rope_cos_sin, swiglu};

const NORM_EPS: f64 = 1e-6;
const ROPE_BASE: f64 = 1_000_000.0;

/// Bias-free attention projections and per-head QK RMSNorm weights.
#[derive(Clone, Debug)]
pub struct AceAttnWeights {
    /// Query projection `[num_heads*head_dim, hidden]`.
    pub q_w: Tensor,
    /// Key projection `[num_kv_heads*head_dim, input]`.
    pub k_w: Tensor,
    /// Value projection `[num_kv_heads*head_dim, input]`.
    pub v_w: Tensor,
    /// Output projection `[hidden, num_heads*head_dim]`.
    pub o_w: Tensor,
    /// Query head-dim RMSNorm scale `[head_dim]`.
    pub q_norm: Tensor,
    /// Key head-dim RMSNorm scale `[head_dim]`.
    pub k_norm: Tensor,
}

/// Weights of one pre-norm residual encoder layer (attention plus SwiGLU MLP).
#[derive(Clone, Debug)]
pub struct EncoderLayerWeights {
    /// Self-attention projections and QK norms.
    pub attn: AceAttnWeights,
    /// Pre-attention RMSNorm scale.
    pub input_ln: Tensor,
    /// Pre-MLP RMSNorm scale.
    pub post_ln: Tensor,
    /// SwiGLU gate projection.
    pub gate_w: Tensor,
    /// SwiGLU up projection.
    pub up_w: Tensor,
    /// SwiGLU down projection.
    pub down_w: Tensor,
}

/// Weights of one DiT layer with adaLN modulation, self-attention, cross-attention and SwiGLU MLP.
#[derive(Clone, Debug)]
pub struct DiTLayerWeights {
    /// Per-layer modulation table `[1, 6, hidden]`.
    pub scale_shift_table: Tensor,
    /// Pre-self-attention RMSNorm scale.
    pub self_norm: Tensor,
    /// Pre-cross-attention RMSNorm scale.
    pub cross_norm: Tensor,
    /// Pre-MLP RMSNorm scale.
    pub mlp_norm: Tensor,
    /// Self-attention weights.
    pub self_attn: AceAttnWeights,
    /// Cross-attention weights.
    pub cross_attn: AceAttnWeights,
    /// SwiGLU gate projection.
    pub gate_w: Tensor,
    /// SwiGLU up projection.
    pub up_w: Tensor,
    /// SwiGLU down projection.
    pub down_w: Tensor,
}

fn run_attention(
    w: &AceAttnWeights,
    hidden: &Tensor,
    enc: Option<&Tensor>,
    heads: usize,
    kv_heads: usize,
    window: Option<usize>,
) -> Result<Tensor> {
    let b = hidden.dims()[0];
    let q_len = hidden.dims()[1];
    let hd = w.q_norm.elem_count();
    if heads == 0 || kv_heads == 0 || hd == 0 || !heads.is_multiple_of(kv_heads) {
        return Err(Error::validation("invalid attention head geometry"));
    }
    let q = linear(hidden, &w.q_w, None)?;
    let qn = rms_norm(&q.reshape((b, q_len, heads, hd))?, &w.q_norm, NORM_EPS)?
        .transpose(1, 2)?
        .contiguous()?;
    let (k4, v4, is_self) = match enc {
        Some(e) => {
            let kl = e.dims()[1];
            let k = linear(e, &w.k_w, None)?;
            let v = linear(e, &w.v_w, None)?;
            let kn = rms_norm(
                &k.reshape((e.dims()[0], kl, kv_heads, hd))?,
                &w.k_norm,
                NORM_EPS,
            )?
            .transpose(1, 2)?
            .contiguous()?;
            let vt = v
                .reshape((e.dims()[0], kl, kv_heads, hd))?
                .transpose(1, 2)?
                .contiguous()?;
            (kn, vt, false)
        }
        None => {
            let k = linear(hidden, &w.k_w, None)?;
            let v = linear(hidden, &w.v_w, None)?;
            let kn = rms_norm(&k.reshape((b, q_len, kv_heads, hd))?, &w.k_norm, NORM_EPS)?
                .transpose(1, 2)?
                .contiguous()?;
            let vt = v
                .reshape((b, q_len, kv_heads, hd))?
                .transpose(1, 2)?
                .contiguous()?;
            (kn, vt, true)
        }
    };
    let (q_use, k_use) = if is_self {
        let (cos, sin) = rope_cos_sin(q_len, hd, ROPE_BASE, hidden.device())?;
        (
            apply_rope_half(&qn, &cos, &sin)?,
            apply_rope_half(&k4, &cos, &sin)?,
        )
    } else {
        (qn, k4)
    };
    let k_rep = crate::nn::math::repeat_kv_heads(&k_use, heads)?;
    let v_rep = crate::nn::math::repeat_kv_heads(&v4, heads)?;
    let mask_t = match (window, is_self) {
        (Some(w_sz), true) => {
            let bias = sliding_window_bias(q_len, k_use.dims()[2], w_sz)?;
            Some(Tensor::from_vec(
                bias,
                (1, 1, q_len, k_use.dims()[2]),
                hidden.device(),
            )?)
        }
        _ => None,
    };
    let out = crate::nn::math::sdpa(&q_use, &k_rep, &v_rep, mask_t.as_ref())?
        .transpose(1, 2)?
        .contiguous()?
        .reshape((b, q_len, heads * hd))?;
    linear(&out, &w.o_w, None)
}

fn mlp_forward(gate_w: &Tensor, up_w: &Tensor, down_w: &Tensor, x: &Tensor) -> Result<Tensor> {
    let g = linear(x, gate_w, None)?;
    let u = linear(x, up_w, None)?;
    linear(&swiglu(&g, &u)?, down_w, None)
}

/// One pre-norm encoder layer with QK-normed half-split RoPE self-attention and SwiGLU MLP.
#[derive(Debug)]
pub struct EncoderLayer {
    pub(crate) w: EncoderLayerWeights,
    pub(crate) heads: usize,
    pub(crate) kv_heads: usize,
}

impl EncoderLayer {
    /// Builds encoder layer from explicit weights and head counts.
    pub fn from_weights(w: EncoderLayerWeights, heads: usize, kv_heads: usize) -> Result<Self> {
        if heads == 0 || kv_heads == 0 || !heads.is_multiple_of(kv_heads) {
            return Err(Error::validation("invalid head counts for EncoderLayer"));
        }
        Ok(Self { w, heads, kv_heads })
    }

    /// Runs encoder layer on `[B, T, hidden]` F32 input returning `[B, T, hidden]`.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h_norm = rms_norm(x, &self.w.input_ln, NORM_EPS)?;
        let attn_out = run_attention(&self.w.attn, &h_norm, None, self.heads, self.kv_heads, None)?;
        let x1 = x.to_dtype(DType::F32)?.broadcast_add(&attn_out)?;
        let mlp_in = rms_norm(&x1, &self.w.post_ln, NORM_EPS)?;
        let mlp_out = mlp_forward(&self.w.gate_w, &self.w.up_w, &self.w.down_w, &mlp_in)?;
        Ok(x1.broadcast_add(&mlp_out)?)
    }
}

/// One DiT adaLN layer (`window = Some(w)` -> symmetric sliding window self-attention else full).
#[derive(Debug)]
pub struct DiTLayer {
    pub(crate) w: DiTLayerWeights,
    pub(crate) heads: usize,
    pub(crate) kv_heads: usize,
    pub(crate) window: Option<usize>,
}

impl DiTLayer {
    /// Builds DiT layer from weights and optional self-attention window (`None` = full attention).
    pub fn from_weights(
        w: DiTLayerWeights,
        heads: usize,
        kv_heads: usize,
        window: Option<usize>,
    ) -> Result<Self> {
        if heads == 0 || kv_heads == 0 || !heads.is_multiple_of(kv_heads) {
            return Err(Error::validation("invalid head counts for DiTLayer"));
        }
        Ok(Self {
            w,
            heads,
            kv_heads,
            window,
        })
    }

    /// Runs DiT layer on `x` `[B, T, hidden]`, `temb_proj` `[B, 6, hidden]` and `enc_hidden` `[B, T_enc, hidden]`.
    pub fn forward(&self, x: &Tensor, temb_proj: &Tensor, enc_hidden: &Tensor) -> Result<Tensor> {
        if temb_proj.dims().len() != 3 || temb_proj.dims()[1] != 6 {
            return Err(Error::validation(
                "temb_proj must have shape [B, 6, hidden]",
            ));
        }
        let modul = self
            .w
            .scale_shift_table
            .to_dtype(DType::F32)?
            .broadcast_add(&temb_proj.to_dtype(DType::F32)?)?;
        let s_shift = modul.narrow(1, 0, 1)?;
        let s_scale = modul.narrow(1, 1, 1)?.affine(1.0, 1.0)?;
        let s_gate = modul.narrow(1, 2, 1)?;
        let c_shift = modul.narrow(1, 3, 1)?;
        let c_scale = modul.narrow(1, 4, 1)?.affine(1.0, 1.0)?;
        let c_gate = modul.narrow(1, 5, 1)?;

        let n1 = rms_norm(x, &self.w.self_norm, NORM_EPS)?;
        let n1m = n1.broadcast_mul(&s_scale)?.broadcast_add(&s_shift)?;
        let sa = run_attention(
            &self.w.self_attn,
            &n1m,
            None,
            self.heads,
            self.kv_heads,
            self.window,
        )?;
        let x1 = x
            .to_dtype(DType::F32)?
            .broadcast_add(&sa.broadcast_mul(&s_gate)?)?;

        let nc = rms_norm(&x1, &self.w.cross_norm, NORM_EPS)?;
        let ca = run_attention(
            &self.w.cross_attn,
            &nc,
            Some(enc_hidden),
            self.heads,
            self.kv_heads,
            None,
        )?;
        let x2 = x1.broadcast_add(&ca)?;

        let nm = rms_norm(&x2, &self.w.mlp_norm, NORM_EPS)?;
        let nmm = nm.broadcast_mul(&c_scale)?.broadcast_add(&c_shift)?;
        let mlp = mlp_forward(&self.w.gate_w, &self.w.up_w, &self.w.down_w, &nmm)?;
        Ok(x2.broadcast_add(&mlp.broadcast_mul(&c_gate)?)?)
    }
}

/// Builds symmetric non-causal sliding window additive bias (`0.0` inside `abs(i-j) <= window`, `f32::MIN` outside).
pub fn sliding_window_bias(seq_q: usize, kv_len: usize, window: usize) -> Result<Vec<f32>> {
    if seq_q == 0 || kv_len == 0 {
        return Err(Error::validation(
            "sliding window dimensions must be positive",
        ));
    }
    let mut out = vec![f32::MIN; seq_q * kv_len];
    for i in 0..seq_q {
        for j in 0..kv_len {
            let lo = i.saturating_sub(window);
            let hi = i.saturating_add(window);
            if j >= lo && j <= hi {
                out[i * kv_len + j] = 0.0;
            }
        }
    }
    Ok(out)
}
