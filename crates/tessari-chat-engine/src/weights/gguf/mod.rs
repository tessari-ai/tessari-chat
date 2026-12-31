//! GGUF v2/v3 header directory and per-tensor seek reader into candle tensors.

mod directory;
mod kv;
mod layout;
mod meta;
mod packed;
mod source;
mod types;

pub use packed::{PackedGguf, MAX_U8_METADATA_ARRAY_BYTES};
pub use source::GgufSource;
pub use types::{ggml_dtype_code, ggml_dtype_from_code, GgufDirectory, GgufTensorInfo, GgufValue};

#[cfg(test)]
mod bounds_tests;
#[cfg(test)]
mod bridge_tests;
#[cfg(test)]
mod fixtures;
#[cfg(test)]
mod guards_tests;
#[cfg(test)]
mod header_tests;
#[cfg(test)]
mod mapping_tests;
#[cfg(test)]
mod smoke_tests;
