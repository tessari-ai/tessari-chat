//! Streaming safetensors source with strict header/offset validation.

mod source;

pub use source::{st_dtype_byte_size, SafetensorsSource, StTensorEntry};

#[cfg(test)]
mod bounds_tests;
#[cfg(test)]
mod test_source;
