//! Safe little-endian byte slice to candle Tensor decoders (shared by readers).

use candle_core::{Device, Shape, Tensor};

use crate::error::Result;

/// Decode IEEE-754 FP8 E4M3FN byte to f32 (exact bit-level formula).
pub(crate) fn decode_f8_e4m3(byte: u8) -> f32 {
    let neg = byte & 0x80 != 0;
    let sign = if neg { -1.0f32 } else { 1.0f32 };
    let exp = (byte >> 3) & 0x0F;
    let mant = byte & 0x07;
    if exp == 0 {
        if mant == 0 {
            if neg {
                -0.0
            } else {
                0.0
            }
        } else {
            sign * (f32::from(mant) / 512.0)
        }
    } else if exp == 15 && mant == 7 {
        f32::NAN
    } else {
        let p = i32::from(exp) - 7;
        sign * (1.0 + f32::from(mant) / 8.0) * 2.0f32.powi(p)
    }
}

pub(crate) fn tensor_from_f32_le(bytes: &[u8], shape: Shape, dev: &Device) -> Result<Tensor> {
    let v: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    Ok(Tensor::from_vec(v, shape, &Device::Cpu)?.to_device(dev)?)
}

pub(crate) fn tensor_from_f16_le(bytes: &[u8], shape: Shape, dev: &Device) -> Result<Tensor> {
    let v: Vec<half::f16> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| half::f16::from_le_bytes(*c))
        .collect();
    Ok(Tensor::from_vec(v, shape, &Device::Cpu)?.to_device(dev)?)
}

pub(crate) fn tensor_from_bf16_le(bytes: &[u8], shape: Shape, dev: &Device) -> Result<Tensor> {
    let v: Vec<half::bf16> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| half::bf16::from_le_bytes(*c))
        .collect();
    Ok(Tensor::from_vec(v, shape, &Device::Cpu)?.to_device(dev)?)
}

pub(crate) fn tensor_from_f64_le(bytes: &[u8], shape: Shape, dev: &Device) -> Result<Tensor> {
    let v: Vec<f64> = bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect();
    Ok(Tensor::from_vec(v, shape, &Device::Cpu)?.to_device(dev)?)
}

pub(crate) fn tensor_from_i64_le(bytes: &[u8], shape: Shape, dev: &Device) -> Result<Tensor> {
    let v: Vec<i64> = bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| i64::from_le_bytes(*c))
        .collect();
    Ok(Tensor::from_vec(v, shape, &Device::Cpu)?.to_device(dev)?)
}

pub(crate) fn tensor_from_i32_le(bytes: &[u8], shape: Shape, dev: &Device) -> Result<Tensor> {
    let v: Vec<i32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| i32::from_le_bytes(*c))
        .collect();
    Ok(Tensor::from_vec(v, shape, &Device::Cpu)?.to_device(dev)?)
}

pub(crate) fn tensor_from_i16_le(bytes: &[u8], shape: Shape, dev: &Device) -> Result<Tensor> {
    let v: Vec<i16> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| i16::from_le_bytes(*c))
        .collect();
    Ok(Tensor::from_vec(v, shape, &Device::Cpu)?.to_device(dev)?)
}

pub(crate) fn tensor_from_u32_le(bytes: &[u8], shape: Shape, dev: &Device) -> Result<Tensor> {
    let v: Vec<u32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    Ok(Tensor::from_vec(v, shape, &Device::Cpu)?.to_device(dev)?)
}

pub(crate) fn tensor_from_u8(bytes: &[u8], shape: Shape, dev: &Device) -> Result<Tensor> {
    Ok(Tensor::from_vec(bytes.to_vec(), shape, &Device::Cpu)?.to_device(dev)?)
}

/// I8 (signed two's complement bytes) decoded into F32 preserving signs without `as`.
pub(crate) fn tensor_from_i8_as_f32(bytes: &[u8], shape: Shape, dev: &Device) -> Result<Tensor> {
    let v: Vec<f32> = bytes
        .iter()
        .map(|b| f32::from(i8::from_le_bytes([*b])))
        .collect();
    Ok(Tensor::from_vec(v, shape, &Device::Cpu)?.to_device(dev)?)
}

/// FP8 E4M3 bytes decoded into F32.
pub(crate) fn tensor_from_f8_e4m3(bytes: &[u8], shape: Shape, dev: &Device) -> Result<Tensor> {
    let v: Vec<f32> = bytes.iter().map(|b| decode_f8_e4m3(*b)).collect();
    Ok(Tensor::from_vec(v, shape, &Device::Cpu)?.to_device(dev)?)
}
