//! Bounded-memory pure-Rust model weight readers and strict load accounting.
//!
//! Formats and quantization families live in their own module directories per `R-011`.

pub mod convrot;
pub mod fp8;
pub mod gguf;
pub mod lora;
pub mod pt;
pub mod safetensors;
pub mod tracker;

pub(crate) mod bytes;
pub(crate) mod common;

pub use convrot::{
    dequantize_int8_weight_rows, hadamard_normalized, parse_comfy_quant, rotate_activation_groups,
    ComfyQuantConfig, RotatedInt8Linear,
};
pub use fp8::{dequantize_fp8, e4m3fn_to_f32};
pub use gguf::{
    ggml_dtype_code, ggml_dtype_from_code, GgufDirectory, GgufSource, GgufTensorInfo, GgufValue,
};
pub use lora::{load_lora_file, load_lora_model, normalize_module_stem, LoraAdapter, LoraModel};
pub use pt::{
    parse_pickle, InstanceData, PickleValue, PtCheckpoint, StorageRefSpec, TensorRebuildSpec,
};
pub use safetensors::{st_dtype_byte_size, SafetensorsSource, StTensorEntry};
pub use tracker::StrictLoadTracker;

#[cfg(test)]
pub(crate) mod test_support;
