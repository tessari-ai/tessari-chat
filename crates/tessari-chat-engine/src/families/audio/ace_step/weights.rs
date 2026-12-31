//! Weight-norm kernel merge (`original0` = `g`, `original1` = `v`) and tracker-aware tensor loaders.

use candle_core::{DType, Device, Tensor};

use crate::error::{Error, Result};
use crate::weights::{SafetensorsSource, StrictLoadTracker};

use super::blocks::{AceAttnWeights, DiTLayerWeights, EncoderLayer, EncoderLayerWeights};

/// Merges PyTorch parametrized weight-norm pair `w = v * (g / sqrt(sum(v^2) over dims >= 1))` in F32.
pub fn merge_weight_norm(g: &Tensor, v: &Tensor) -> Result<Tensor> {
    if v.rank() < 2 {
        return Err(Error::validation("weight_norm v must have rank >= 2"));
    }
    let d0 = v.dims()[0];
    if d0 == 0 || g.elem_count() != d0 {
        return Err(Error::validation(
            "weight_norm g element count must equal v dim 0 size",
        ));
    }
    let vf = v.to_dtype(DType::F32)?;
    let gf = g.to_dtype(DType::F32)?.reshape(d0)?;
    let inner = vf.elem_count() / d0;
    if inner == 0 {
        return Err(Error::validation(
            "weight_norm inner elements count is zero",
        ));
    }
    let v2 = vf.reshape((d0, inner))?.contiguous()?;
    let norms = v2.sqr()?.sum(1)?.sqrt()?;
    let scale = gf.broadcast_div(&norms)?;
    let mut sh = vec![1usize; vf.rank()];
    sh[0] = d0;
    let scale_b = scale.reshape(candle_core::Shape::from(sh))?;
    Ok(vf.broadcast_mul(&scale_b)?)
}

/// Loads and merges a weight-norm conv block at `prefix_aio` and records both `original0`/`original1` keys.
pub fn load_merged_weight_norm_conv(
    source: &SafetensorsSource,
    tracker: &mut StrictLoadTracker,
    prefix_aio: &str,
    use_bias: bool,
    device: &Device,
) -> Result<(Tensor, Option<Tensor>)> {
    let g_key = format!("{prefix_aio}parametrizations.weight.original0");
    let v_key = format!("{prefix_aio}parametrizations.weight.original1");
    let g = load_tensor_recorded(source, tracker, &g_key, device)?;
    let v = load_tensor_recorded(source, tracker, &v_key, device)?;
    let w = merge_weight_norm(&g, &v)?;
    drop(g);
    drop(v);
    let bias = if use_bias {
        let b_key = format!("{prefix_aio}bias");
        Some(load_tensor_recorded(source, tracker, &b_key, device)?)
    } else {
        None
    };
    Ok((w, bias))
}

/// Loads linear weight (and optional bias) by exact AIO key names, recording each fetched key on tracker.
pub fn load_linear_pair(
    source: &SafetensorsSource,
    tracker: &mut StrictLoadTracker,
    weight_key_aio: &str,
    bias_key_aio: Option<&str>,
    device: &Device,
) -> Result<(Tensor, Option<Tensor>)> {
    let w = load_tensor_recorded(source, tracker, weight_key_aio, device)?;
    let b = match bias_key_aio {
        Some(bk) => Some(load_tensor_recorded(source, tracker, bk, device)?),
        None => None,
    };
    Ok((w, b))
}

/// Loads a single tensor by exact AIO key name in F32 on `device` and records its AIO key on tracker.
pub(crate) fn load_tensor_recorded(
    source: &SafetensorsSource,
    tracker: &mut StrictLoadTracker,
    key_aio: &str,
    device: &Device,
) -> Result<Tensor> {
    let t = source.tensor_as(key_aio, DType::F32, device)?;
    tracker.record_loaded(key_aio)?;
    Ok(t)
}

/// Loads one 11-key `AceStepEncoderLayer` from AIO `layer_prefix_aio` (ending with `.`) and records all keys.
pub(crate) fn load_encoder_layer(
    source: &SafetensorsSource,
    tracker: &mut StrictLoadTracker,
    layer_prefix_aio: &str,
    heads: usize,
    kv_heads: usize,
    device: &candle_core::Device,
) -> Result<EncoderLayer> {
    let lin = |name: &str, trk: &mut StrictLoadTracker| -> Result<(Tensor, Option<Tensor>)> {
        load_linear_pair(
            source,
            trk,
            &format!("{layer_prefix_aio}{name}.weight"),
            None,
            device,
        )
    };
    let q_w = lin("self_attn.q_proj", tracker)?.0;
    let k_w = lin("self_attn.k_proj", tracker)?.0;
    let v_w = lin("self_attn.v_proj", tracker)?.0;
    let o_w = lin("self_attn.o_proj", tracker)?.0;
    let gate_w = lin("mlp.gate_proj", tracker)?.0;
    let up_w = lin("mlp.up_proj", tracker)?.0;
    let down_w = lin("mlp.down_proj", tracker)?.0;
    let q_norm = load_tensor_recorded(
        source,
        tracker,
        &format!("{layer_prefix_aio}self_attn.q_norm.weight"),
        device,
    )?;
    let k_norm = load_tensor_recorded(
        source,
        tracker,
        &format!("{layer_prefix_aio}self_attn.k_norm.weight"),
        device,
    )?;
    let input_ln = load_tensor_recorded(
        source,
        tracker,
        &format!("{layer_prefix_aio}input_layernorm.weight"),
        device,
    )?;
    let post_ln = load_tensor_recorded(
        source,
        tracker,
        &format!("{layer_prefix_aio}post_attention_layernorm.weight"),
        device,
    )?;
    EncoderLayer::from_weights(
        EncoderLayerWeights {
            attn: AceAttnWeights {
                q_w,
                k_w,
                v_w,
                o_w,
                q_norm,
                k_norm,
            },
            input_ln,
            post_ln,
            gate_w,
            up_w,
            down_w,
        },
        heads,
        kv_heads,
    )
}

/// Loads one bias-free 19-key DiT `DiTLayerWeights` from `layer_prefix_aio` (ending with `.`).
pub(crate) fn load_dit_layer_weights(
    source: &SafetensorsSource,
    tracker: &mut StrictLoadTracker,
    layer_prefix_aio: &str,
    device: &Device,
) -> Result<DiTLayerWeights> {
    let w = |sub: &str, trk: &mut StrictLoadTracker| -> Result<Tensor> {
        load_tensor_recorded(
            source,
            trk,
            &format!("{layer_prefix_aio}{sub}.weight"),
            device,
        )
    };
    let sa = AceAttnWeights {
        q_w: w("self_attn.q_proj", tracker)?,
        k_w: w("self_attn.k_proj", tracker)?,
        v_w: w("self_attn.v_proj", tracker)?,
        o_w: w("self_attn.o_proj", tracker)?,
        q_norm: w("self_attn.q_norm", tracker)?,
        k_norm: w("self_attn.k_norm", tracker)?,
    };
    let ca = AceAttnWeights {
        q_w: w("cross_attn.q_proj", tracker)?,
        k_w: w("cross_attn.k_proj", tracker)?,
        v_w: w("cross_attn.v_proj", tracker)?,
        o_w: w("cross_attn.o_proj", tracker)?,
        q_norm: w("cross_attn.q_norm", tracker)?,
        k_norm: w("cross_attn.k_norm", tracker)?,
    };
    Ok(DiTLayerWeights {
        scale_shift_table: load_tensor_recorded(
            source,
            tracker,
            &format!("{layer_prefix_aio}scale_shift_table"),
            device,
        )?,
        self_norm: w("self_attn_norm", tracker)?,
        cross_norm: w("cross_attn_norm", tracker)?,
        mlp_norm: w("mlp_norm", tracker)?,
        self_attn: sa,
        cross_attn: ca,
        gate_w: w("mlp.gate_proj", tracker)?,
        up_w: w("mlp.up_proj", tracker)?,
        down_w: w("mlp.down_proj", tracker)?,
    })
}
