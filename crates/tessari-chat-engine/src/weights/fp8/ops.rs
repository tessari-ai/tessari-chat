//! FP8 E4M3FN decode and scale broadcast dequantization.

use candle_core::{DType, Device, Shape, Tensor};
use safetensors::Dtype;

use crate::error::{Error, Result};
use crate::weights::common::weights_err;
use crate::weights::safetensors::SafetensorsSource;

/// Exact FP8 E4M3FN byte to f32 decode.
pub fn e4m3fn_to_f32(byte: u8) -> f32 {
    crate::weights::bytes::decode_f8_e4m3(byte)
}

/// Dequantize raw E4M3FN bytes of given shape and multiply by `scale` (scalar, [out,1] or [out]).
pub fn dequantize_fp8(
    weight_bytes: &[u8],
    shape: &[usize],
    scale: &Tensor,
    out_dtype: DType,
    device: &Device,
) -> Result<Tensor> {
    let mut numel = 1usize;
    for d in shape {
        numel = numel
            .checked_mul(*d)
            .ok_or_else(|| weights_err("fp8 shape element count overflow"))?;
    }
    if numel != weight_bytes.len() {
        return Err(weights_err(format!(
            "fp8 byte length {} does not match shape element count {numel}",
            weight_bytes.len()
        )));
    }

    let fvals: Vec<f32> = weight_bytes.iter().map(|b| e4m3fn_to_f32(*b)).collect();
    let w_cpu = Tensor::from_vec(fvals, Shape::from(shape.to_vec()), &Device::Cpu)?;
    let w = w_cpu.to_device(device)?;

    let s_prep = if scale.elem_count() == 1 {
        scale.reshape(Shape::from(Vec::<usize>::new()))
    } else if scale.rank() == 1
        && !shape.is_empty()
        && scale.dims()[0] == shape[0]
        && shape.len() >= 2
    {
        scale.reshape((shape[0], 1))
    } else {
        Ok(scale.clone())
    }?;
    let s_dev = s_prep.to_device(device)?.to_dtype(DType::F32)?;
    let scaled = w.broadcast_mul(&s_dev).map_err(|e| {
        weights_err(format!(
            "fp8 scale broadcast failed (scale {:?}, w {:?}): {e}",
            s_dev.dims(),
            w.dims()
        ))
    })?;
    Ok(scaled.to_dtype(out_dtype)?)
}

/// Load `<prefix>.weight` (F8_E4M3) and `<prefix>.scale_weight` (or `.weight_scale`) and dequantize.
pub fn dequantize_fp8_from_source(
    source: &SafetensorsSource,
    prefix: &str,
    out_dtype: DType,
    device: &Device,
) -> Result<Tensor> {
    let w_key = format!("{prefix}.weight");
    let w_dtype = source.dtype(&w_key)?;
    if w_dtype != Dtype::F8_E4M3 {
        return Err(weights_err(format!(
            "tensor '{w_key}' dtype {w_dtype:?} is not F8_E4M3"
        )));
    }
    let shape = source.shape(&w_key)?.to_vec();
    let bytes = source.raw_bytes(&w_key)?;
    let s1 = format!("{prefix}.scale_weight");
    let s2 = format!("{prefix}.weight_scale");
    let s_key = if source.contains(&s1) {
        s1
    } else if source.contains(&s2) {
        s2
    } else {
        return Err(Error::WeightsNotFound {
            name: format!("{s1} or {s2}"),
        });
    };
    let scale = source.tensor(&s_key, &Device::Cpu)?.to_device(device)?;
    dequantize_fp8(&bytes, &shape, &scale, out_dtype, device)
}
