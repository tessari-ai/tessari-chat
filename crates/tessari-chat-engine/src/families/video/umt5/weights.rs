//! Streaming per-matrix FP8 scaled dequantization and strict 412-key accounting helpers.

use std::collections::BTreeSet;

use candle_core::{DType, Device, Tensor};

use crate::error::{Error, Result};
use crate::weights::fp8::dequantize_fp8_from_source;
use crate::weights::safetensors::SafetensorsSource;
use crate::weights::tracker::StrictLoadTracker;

pub use crate::weights::fp8::e4m3fn_to_f32;

const MAX_MATRIX_F32_BYTES: usize = 350_000_000;

/// Classification of every tensor key in UMT5 safetensors for strict accounting.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Umt5KeyClass {
    Fp8LinearWeight,
    Fp8ScaleWeight,
    RelativeBias,
    LayerNormWeight,
    SharedEmbedding,
    TokenizerSpieceBlob,
    ScaledFp8Marker,
}

#[cfg(test)]
pub(crate) fn dequantize_fp8_scaled_vec(bytes: &[u8], scale: f32) -> Vec<f32> {
    bytes.iter().map(|&b| e4m3fn_to_f32(b) * scale).collect()
}

pub(crate) fn dequantize_fp8_linear_weight(
    source: &SafetensorsSource,
    linear_prefix: &str,
    device: &Device,
) -> Result<Tensor> {
    let w_key = format!("{linear_prefix}.weight");
    let shape = source.shape(&w_key)?;
    let mut numel = 1usize;
    for &d in shape {
        numel = numel
            .checked_mul(d)
            .ok_or_else(|| Error::validation("umt5 matrix element count overflow"))?;
    }
    let f32_bytes = numel
        .checked_mul(4)
        .ok_or_else(|| Error::validation("umt5 matrix f32 byte size overflow"))?;
    if f32_bytes > MAX_MATRIX_F32_BYTES {
        return Err(Error::OutOfMemory {
            detail: format!("umt5 transient matrix f32 buffer {f32_bytes} exceeds budget cap"),
        });
    }
    dequantize_fp8_from_source(source, linear_prefix, DType::F32, device)
}

pub(crate) fn linear_2d(x: &Tensor, weight: &Tensor) -> Result<Tensor> {
    let dims = x.dims();
    let last = dims
        .last()
        .copied()
        .ok_or_else(|| Error::validation("linear_2d input rank must be >= 1"))?;
    let wd = weight.dims();
    if wd.len() != 2 || wd[1] != last || last == 0 {
        return Err(Error::validation(format!(
            "linear_2d weight {:?} incompatible with input {:?}",
            wd, dims
        )));
    }
    let rows = x
        .elem_count()
        .checked_div(last)
        .ok_or_else(|| Error::validation("linear_2d row division failed"))?;
    let x2 = x.reshape((rows, last))?.to_dtype(weight.dtype())?;
    let y2 = x2.matmul(&weight.t()?)?;
    let mut out_shape: Vec<usize> = dims[..dims.len().saturating_sub(1)].to_vec();
    out_shape.push(wd[0]);
    Ok(y2.reshape(out_shape.as_slice())?.to_dtype(x.dtype())?)
}

pub(crate) fn streaming_fp8_linear(
    x: &Tensor,
    source: &SafetensorsSource,
    linear_prefix: &str,
    tracker: &mut StrictLoadTracker,
) -> Result<Tensor> {
    let y = {
        let w = dequantize_fp8_linear_weight(source, linear_prefix, x.device())?;
        linear_2d(x, &w)?
    };
    tracker.record_loaded(&format!("{linear_prefix}.weight"))?;
    tracker.record_loaded(&format!("{linear_prefix}.scale_weight"))?;
    Ok(y)
}

pub(crate) fn gather_shared_embedding_rows(
    source: &SafetensorsSource,
    token_ids: &[u32],
    d_model: usize,
    device: &Device,
) -> Result<Tensor> {
    if token_ids.is_empty() || d_model == 0 {
        return Err(Error::validation(
            "embedding gather requires positive length and width",
        ));
    }
    let sh = source.shape("shared.weight")?;
    let rows_count = sh
        .first()
        .copied()
        .ok_or_else(|| Error::validation("shared.weight must be 2D"))?;
    if sh.get(1).copied() != Some(d_model) {
        return Err(Error::validation(format!(
            "shared.weight shape {:?} does not match d_model {d_model}",
            sh
        )));
    }
    let row_bytes = d_model
        .checked_mul(2)
        .ok_or_else(|| Error::validation("shared row byte length overflow"))?;
    let row_bytes_u64 =
        u64::try_from(row_bytes).map_err(|_| Error::validation("row byte u64 overflow"))?;
    let cap = token_ids
        .len()
        .checked_mul(d_model)
        .ok_or_else(|| Error::validation("embedding gather capacity overflow"))?;
    let mut flat: Vec<f32> = Vec::with_capacity(cap);
    for &t in token_ids {
        let ti = usize::try_from(t).map_err(|_| Error::validation("token id usize overflow"))?;
        if ti >= rows_count {
            return Err(Error::validation(format!(
                "token id {t} outside shared embedding rows {rows_count}"
            )));
        }
        let off = u64::from(t)
            .checked_mul(row_bytes_u64)
            .ok_or_else(|| Error::validation("embedding row byte offset overflow"))?;
        let raw = source.raw_bytes_range("shared.weight", off, row_bytes_u64)?;
        if raw.len() != row_bytes {
            return Err(Error::WeightsInvalid {
                detail: format!("shared row byte length {} != {row_bytes}", raw.len()),
            });
        }
        for c in raw.as_chunks::<2>().0 {
            flat.push(half::f16::from_le_bytes([c[0], c[1]]).to_f32());
        }
    }
    let l = token_ids.len();
    Ok(Tensor::from_vec(flat, (1usize, l, d_model), &Device::Cpu)?.to_device(device)?)
}

#[cfg(test)]
pub(crate) fn umt5_synthetic_412_keys() -> Vec<String> {
    let mut out = vec![
        "shared.weight".to_string(),
        "encoder.final_layer_norm.weight".to_string(),
        "scaled_fp8".to_string(),
        "spiece_model".to_string(),
    ];
    for b in 0..24usize {
        let base = format!("encoder.block.{b}");
        for qn in ["q", "k", "v", "o"] {
            out.push(format!("{base}.layer.0.SelfAttention.{qn}.weight"));
            out.push(format!("{base}.layer.0.SelfAttention.{qn}.scale_weight"));
        }
        out.push(format!(
            "{base}.layer.0.SelfAttention.relative_attention_bias.weight"
        ));
        out.push(format!("{base}.layer.0.layer_norm.weight"));
        for wn in ["wi_0", "wi_1", "wo"] {
            out.push(format!("{base}.layer.1.DenseReluDense.{wn}.weight"));
            out.push(format!("{base}.layer.1.DenseReluDense.{wn}.scale_weight"));
        }
        out.push(format!("{base}.layer.1.layer_norm.weight"));
    }
    out.sort();
    out
}

pub(crate) fn umt5_expected_and_source_keys(
    all_keys: &[String],
) -> (BTreeSet<String>, BTreeSet<String>) {
    let source: BTreeSet<String> = all_keys.iter().cloned().collect();
    let expected: BTreeSet<String> = all_keys
        .iter()
        .filter(|k| k.as_str() != "scaled_fp8")
        .cloned()
        .collect();
    (expected, source)
}

#[cfg(test)]
pub(crate) fn classify_umt5_key(key: &str) -> Option<Umt5KeyClass> {
    if key == "scaled_fp8" {
        return Some(Umt5KeyClass::ScaledFp8Marker);
    }
    if key == "spiece_model" {
        return Some(Umt5KeyClass::TokenizerSpieceBlob);
    }
    if key == "shared.weight" {
        return Some(Umt5KeyClass::SharedEmbedding);
    }
    if key == "encoder.final_layer_norm.weight" {
        return Some(Umt5KeyClass::LayerNormWeight);
    }
    let rest = key.strip_prefix("encoder.block.")?;
    let (b_str, suf) = rest.split_once('.')?;
    let b: usize = b_str.parse().ok()?;
    if b >= 24 {
        return None;
    }
    if suf == "layer.0.SelfAttention.relative_attention_bias.weight" {
        return Some(Umt5KeyClass::RelativeBias);
    }
    if matches!(
        suf,
        "layer.0.layer_norm.weight" | "layer.1.layer_norm.weight"
    ) {
        return Some(Umt5KeyClass::LayerNormWeight);
    }
    if let Some(inner) = suf.strip_prefix("layer.0.SelfAttention.") {
        if matches!(inner, "q.weight" | "k.weight" | "v.weight" | "o.weight") {
            return Some(Umt5KeyClass::Fp8LinearWeight);
        }
        if matches!(
            inner,
            "q.scale_weight" | "k.scale_weight" | "v.scale_weight" | "o.scale_weight"
        ) {
            return Some(Umt5KeyClass::Fp8ScaleWeight);
        }
    }
    if let Some(inner) = suf.strip_prefix("layer.1.DenseReluDense.") {
        if matches!(inner, "wi_0.weight" | "wi_1.weight" | "wo.weight") {
            return Some(Umt5KeyClass::Fp8LinearWeight);
        }
        if matches!(
            inner,
            "wi_0.scale_weight" | "wi_1.scale_weight" | "wo.scale_weight"
        ) {
            return Some(Umt5KeyClass::Fp8ScaleWeight);
        }
    }
    None
}
