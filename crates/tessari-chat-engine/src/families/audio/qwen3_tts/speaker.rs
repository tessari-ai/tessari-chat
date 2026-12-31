//! Qwen3-TTS Base ECAPA-TDNN speaker encoder (`Blocks` layout, no BatchNorm).

use candle_core::{DType, Tensor};
use num_traits::ToPrimitive;

use crate::error::{Error, Result};
use crate::families::audio::chatterbox::convops::conv1d_op;
use crate::families::audio::mel;

#[derive(Clone, Debug, PartialEq)]
pub struct EcapaConfig {
    pub feature_dim: usize,
    pub channels: usize,
    pub scale: usize,
    pub se_channels: usize,
    pub mfa_channels: usize,
    pub attention_channels: usize,
    pub embedding_dim: usize,
    pub input_kernel: usize,
    pub kernels: [usize; 3],
    pub dilations: [usize; 3],
    pub stats_eps: f32,
}

impl Default for EcapaConfig {
    fn default() -> Self {
        Self {
            feature_dim: 128,
            channels: 512,
            scale: 8,
            se_channels: 128,
            mfa_channels: 1536,
            attention_channels: 128,
            embedding_dim: 2048,
            input_kernel: 5,
            kernels: [3, 3, 3],
            dilations: [2, 3, 4],
            stats_eps: 1e-12,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Conv1dW {
    pub w: Tensor,
    pub b: Tensor,
}

#[derive(Clone, Debug)]
pub struct EcapaBlockWeights {
    pub tdnn1: Conv1dW,
    pub branches: Vec<Conv1dW>,
    pub tdnn2: Conv1dW,
    pub se1: Conv1dW,
    pub se2: Conv1dW,
}

#[derive(Clone, Debug)]
pub struct EcapaWeights {
    pub input: Conv1dW,
    pub blocks: Vec<EcapaBlockWeights>,
    pub mfa: Conv1dW,
    pub asp_tdnn: Conv1dW,
    pub asp_conv: Conv1dW,
    pub fc: Conv1dW,
}

pub fn reflect_pad_bct(x: &Tensor, left: usize, right: usize) -> Result<Tensor> {
    if x.rank() != 3 {
        return Err(Error::validation("reflect_pad_bct expects rank 3"));
    }
    let len = x.dims()[2];
    if len == 0 {
        return Err(Error::validation("reflect_pad_bct zero time len"));
    }
    if left == 0 && right == 0 {
        return Ok(x.clone());
    }
    let total = len
        .checked_add(left)
        .and_then(|v| v.checked_add(right))
        .ok_or_else(|| Error::validation("reflect pad len overflow"))?;
    let left_i = left
        .to_i64()
        .ok_or_else(|| Error::validation("left pad overflow"))?;
    let mut idx = Vec::with_capacity(total);
    for k in 0..total {
        let ki = k
            .to_i64()
            .ok_or_else(|| Error::validation("pad index i64 overflow"))?;
        let src_pos = ki
            .checked_sub(left_i)
            .ok_or_else(|| Error::validation("pad src pos overflow"))?;
        let src = mel::reflect_index(src_pos, len);
        idx.push(u32::try_from(src).map_err(|_| Error::validation("reflect index exceeds u32"))?);
    }
    let idx_t = Tensor::from_vec(idx, (total,), x.device())?;
    Ok(x.index_select(&idx_t, 2)?)
}

fn conv_padded(
    conv: &Conv1dW,
    x: &Tensor,
    kernel: usize,
    dilation: usize,
    relu: bool,
) -> Result<Tensor> {
    if x.rank() != 3 || dilation == 0 || kernel == 0 {
        return Err(Error::validation(
            "ecapa conv invalid input rank or kernel/dilation",
        ));
    }
    let wk = if conv.w.rank() == 2 {
        1
    } else if conv.w.rank() == 3 {
        conv.w.dims()[2]
    } else {
        return Err(Error::validation("ecapa conv w rank"));
    };
    if wk != kernel {
        return Err(Error::validation("ecapa conv kernel mismatch"));
    }
    let pad = dilation
        .checked_mul(kernel.saturating_sub(1))
        .ok_or_else(|| Error::validation("ecapa pad overflow"))?
        / 2;
    let xp = reflect_pad_bct(x, pad, pad)?;
    let w = if conv.w.rank() == 2 {
        conv.w.reshape((conv.w.dims()[0], conv.w.dims()[1], 1))?
    } else {
        conv.w.clone()
    };
    let y = conv1d_op(&xp, &w, Some(&conv.b), 1, 0, dilation)?;
    if relu {
        Ok(y.relu()?)
    } else {
        Ok(y)
    }
}

pub fn tdnn_forward(conv: &Conv1dW, x: &Tensor, kernel: usize, dilation: usize) -> Result<Tensor> {
    conv_padded(conv, x, kernel, dilation, true)
}

pub fn squeeze_excite(se1: &Conv1dW, se2: &Conv1dW, y: &Tensor) -> Result<Tensor> {
    if y.rank() != 3 {
        return Err(Error::validation("squeeze_excite bad rank"));
    }
    let pooled = y.mean_keepdim(2)?;
    let h = conv_padded(se1, &pooled, 1, 1, true)?;
    let g_pre = conv_padded(se2, &h, 1, 1, false)?;
    let gate = g_pre.neg()?.exp()?.affine(1.0, 1.0)?.recip()?;
    Ok(y.broadcast_mul(&gate)?)
}

pub fn res2net_merge(
    branches: &[Conv1dW],
    y: &Tensor,
    width: usize,
    kernel: usize,
    dilation: usize,
    first: usize,
) -> Result<Tensor> {
    if y.rank() != 3 || width == 0 || branches.is_empty() {
        return Err(Error::validation("res2net invalid input"));
    }
    let c_total = y.dims()[1];
    if !c_total.is_multiple_of(width) {
        return Err(Error::validation("res2net bad width"));
    }
    let scale = c_total / width;
    if branches.len() < scale.saturating_sub(first) {
        return Err(Error::validation("res2net branch count < scale"));
    }
    let mut parts = Vec::with_capacity(scale);
    let mut previous: Option<Tensor> = None;
    for i in 0..scale {
        let off = i
            .checked_mul(width)
            .ok_or_else(|| Error::validation("res2net offset overflow"))?;
        let mut chunk = y.narrow(1, off, width)?;
        if let Some(b) = i.checked_sub(first) {
            if b < branches.len() {
                if b > 0 {
                    let prev = previous
                        .as_ref()
                        .ok_or_else(|| Error::validation("res2net previous missing"))?;
                    chunk = chunk.add(prev)?;
                }
                chunk = tdnn_forward(&branches[b], &chunk, kernel, dilation)?;
                previous = Some(chunk.clone());
            }
        }
        parts.push(chunk);
    }
    let refs: Vec<&Tensor> = parts.iter().collect();
    Ok(Tensor::cat(&refs, 1)?)
}

pub fn se_res2net_forward(
    block: &EcapaBlockWeights,
    x: &Tensor,
    cfg: &EcapaConfig,
    block_idx: usize,
) -> Result<Tensor> {
    if cfg.channels == 0
        || cfg.scale < 2
        || !cfg.channels.is_multiple_of(cfg.scale)
        || block_idx >= cfg.kernels.len()
        || block_idx >= cfg.dilations.len()
        || block.branches.len() < cfg.scale - 1
    {
        return Err(Error::validation("ecapa block bad geometry"));
    }
    let y = tdnn_forward(&block.tdnn1, x, 1, 1)?;
    let width = cfg.channels / cfg.scale;
    let nb = cfg.scale - 1;
    let merged = res2net_merge(
        &block.branches[..nb],
        &y,
        width,
        cfg.kernels[block_idx],
        cfg.dilations[block_idx],
        1,
    )?;
    let y2 = tdnn_forward(&block.tdnn2, &merged, 1, 1)?;
    let gated = squeeze_excite(&block.se1, &block.se2, &y2)?;
    Ok(x.broadcast_add(&gated)?)
}

pub fn encode_ecapa_features(
    w: &EcapaWeights,
    cfg: &EcapaConfig,
    mel: &Tensor,
) -> Result<Vec<f32>> {
    if mel.rank() != 3
        || mel.dims()[1] != cfg.feature_dim
        || mel.dims()[2] == 0
        || cfg.channels == 0
        || cfg.scale < 2
        || !cfg.channels.is_multiple_of(cfg.scale)
        || cfg.mfa_channels == 0
        || cfg.embedding_dim == 0
        || w.blocks.len() < 3
    {
        return Err(Error::validation("ecapa invalid input or config"));
    }
    let mut x = tdnn_forward(&w.input, mel, cfg.input_kernel, 1)?;
    let mut feats = Vec::with_capacity(3);
    for (i, block) in w.blocks.iter().enumerate().take(3) {
        x = se_res2net_forward(block, &x, cfg, i)?;
        feats.push(x.clone());
    }
    let fcat = Tensor::cat(&[&feats[0], &feats[1], &feats[2]], 1)?;
    let xm = tdnn_forward(&w.mfa, &fcat, 1, 1)?;

    let mean = xm.mean_keepdim(2)?;
    let delta = xm.broadcast_sub(&mean)?;
    let var_mean = delta.sqr()?.mean_keepdim(2)?;
    let eps = f64::from(cfg.stats_eps);
    let sigma = var_mean.affine(1.0, eps)?.sqrt()?;
    let zeros = xm.affine(0.0, 0.0)?;
    let mean_b = mean.broadcast_add(&zeros)?;
    let sigma_b = sigma.broadcast_add(&zeros)?;
    let att_in = Tensor::cat(&[&xm, &mean_b, &sigma_b], 1)?;

    let att_tdnn = tdnn_forward(&w.asp_tdnn, &att_in, 1, 1)?;
    let att = att_tdnn.tanh()?;
    let scores = conv_padded(&w.asp_conv, &att, 1, 1, false)?;
    let mx = scores.max_keepdim(candle_core::D::Minus1)?;
    let e = scores.broadcast_sub(&mx)?.exp()?;
    let alpha = e.broadcast_div(&e.sum_keepdim(candle_core::D::Minus1)?)?;

    let mean_pooled = xm.broadcast_mul(&alpha)?.sum(2)?;
    let pm = mean_pooled.unsqueeze(2)?;
    let pd = xm.broadcast_sub(&pm)?;
    let var_pooled = pd.sqr()?.broadcast_mul(&alpha)?.sum(2)?;
    let std_pooled = var_pooled.affine(1.0, eps)?.sqrt()?;

    let pooled = Tensor::cat(&[&mean_pooled, &std_pooled], 1)?;
    let two_m = cfg
        .mfa_channels
        .checked_mul(2)
        .ok_or_else(|| Error::validation("pooled dim overflow"))?;
    let pooled_bct = pooled.reshape((pooled.dims()[0], two_m, 1))?;
    let out_t = conv_padded(&w.fc, &pooled_bct, 1, 1, false)?;
    let out_vec = out_t
        .reshape((cfg.embedding_dim,))?
        .to_dtype(DType::F32)?
        .to_vec1::<f32>()?;
    if out_vec.len() != cfg.embedding_dim || out_vec.iter().any(|v| !v.is_finite()) {
        return Err(Error::validation("speaker embedding invalid"));
    }
    Ok(out_vec)
}
