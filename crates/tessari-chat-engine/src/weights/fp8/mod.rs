//! FP8 E4M3FN decode and scaled dequantization into candle tensors.

mod ops;

pub use ops::{dequantize_fp8, dequantize_fp8_from_source, e4m3fn_to_f32};

#[cfg(test)]
mod tests;
