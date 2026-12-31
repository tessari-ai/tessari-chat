//! INT8 tensorwise and groupwise Hadamard (convrot) quantization math and linear layer.

mod hadamard;
mod linear;
mod quant;

pub use hadamard::{hadamard_normalized, rotate_activation_groups, validate_group_size};
pub use linear::RotatedInt8Linear;
pub use quant::{
    dequantize_int8_weight_rows, int8_matmul_rowwise, parse_comfy_quant, quantize_activation_rows,
    ComfyQuantConfig,
};

#[cfg(test)]
mod real_tests;
#[cfg(test)]
mod test_gpu_dequant;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod toy_tests;
