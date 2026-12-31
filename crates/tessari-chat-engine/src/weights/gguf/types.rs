//! GGUF header value types, tensor directory entry types and GGML dtype codes.

use std::collections::BTreeMap;

use candle_core::quantized::GgmlDType;

use crate::error::{Error, Result};

/// Maximum GGUF metadata string byte length (16 MiB).
pub const GGUF_MAX_STRING_BYTES: u64 = 16 * 1024 * 1024;
/// Maximum tensor count accepted by the header reader.
pub const GGUF_MAX_TENSORS: u64 = 10_000_000;
/// Maximum metadata key/value pairs accepted by the header reader.
pub const GGUF_MAX_METADATA_KV: u64 = 1_000_000;
/// Maximum array element count accepted by the header reader.
pub const GGUF_MAX_ARRAY_ELEMENTS: u64 = 10_000_000;
/// Maximum nested metadata array depth.
pub const GGUF_MAX_ARRAY_DEPTH: usize = 8;
/// Maximum tensor rank accepted by the header reader.
pub const GGUF_MAX_TENSOR_DIMS: usize = 64;
/// Default GGUF data alignment when `general.alignment` is absent.
pub const GGUF_DEFAULT_ALIGNMENT: u64 = 32;
/// Maximum single tensor payload size accepted by GGUF seek loader (8 GiB).
pub const GGUF_MAX_SINGLE_TENSOR_BYTES: u64 = crate::weights::common::MAX_SINGLE_TENSOR_BYTES;

/// Typed GGUF metadata value (never an untyped JSON tree).
#[derive(Clone, Debug, PartialEq)]
pub enum GgufValue {
    /// `u8` scalar.
    U8(u8),
    /// `i8` scalar.
    I8(i8),
    /// `u16` scalar.
    U16(u16),
    /// `i16` scalar.
    I16(i16),
    /// `u32` scalar.
    U32(u32),
    /// `i32` scalar.
    I32(i32),
    /// `f32` scalar.
    F32(f32),
    /// `f64` scalar.
    F64(f64),
    /// `u64` scalar.
    U64(u64),
    /// `i64` scalar.
    I64(i64),
    /// Boolean scalar (`0`/`1` in GGUF encoding).
    Bool(bool),
    /// UTF-8 string value.
    Str(String),
    /// Homogeneous typed array of GGUF values.
    Array(Vec<GgufValue>),
}

/// One tensor's directory entry with validated absolute byte offset and size.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GgufTensorInfo {
    /// Tensor name in the GGUF directory.
    pub name: String,
    /// GGML storage data type.
    pub dtype: GgmlDType,
    /// Logical row-major dimensions (GGUF inner-most-first dims reversed).
    pub shape: Vec<usize>,
    /// Tensor byte offset relative to start of GGUF tensor data section.
    pub rel_offset: u64,
    /// Absolute byte offset of tensor payload from file start.
    pub absolute_offset: u64,
    /// Exact tensor payload size in bytes.
    pub size_bytes: u64,
}

/// Header-only GGUF directory; payload tensors are never read into memory here.
#[derive(Clone, Debug)]
pub struct GgufDirectory {
    /// GGUF format version (2 or 3).
    pub version: u32,
    /// Typed GGUF key-value metadata.
    pub metadata: BTreeMap<String, GgufValue>,
    /// Tensor entries keyed by tensor name.
    pub tensors: BTreeMap<String, GgufTensorInfo>,
    /// Tensor data alignment in bytes (`general.alignment`, default 32).
    pub alignment: u64,
    /// Absolute file offset where tensor data section begins.
    pub data_offset: u64,
}

impl GgufDirectory {
    /// Sorted tensor names in deterministic order.
    pub fn keys(&self) -> Vec<String> {
        self.tensors.keys().cloned().collect()
    }

    /// Number of tensors listed in the directory.
    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }
}

/// Map GGML on-disk type code to candle `GgmlDType` (verified against candle 0.11.1).
pub fn ggml_dtype_from_code(code: u32) -> Result<GgmlDType> {
    let dt = match code {
        0 => GgmlDType::F32,
        1 => GgmlDType::F16,
        2 => GgmlDType::Q4_0,
        3 => GgmlDType::Q4_1,
        6 => GgmlDType::Q5_0,
        7 => GgmlDType::Q5_1,
        8 => GgmlDType::Q8_0,
        9 => GgmlDType::Q8_1,
        10 => GgmlDType::Q2K,
        11 => GgmlDType::Q3K,
        12 => GgmlDType::Q4K,
        13 => GgmlDType::Q5K,
        14 => GgmlDType::Q6K,
        15 => GgmlDType::Q8K,
        30 => GgmlDType::BF16,
        _ => {
            return Err(Error::WeightsInvalid {
                detail: format!("unknown GGML dtype code {code}"),
            })
        }
    };
    Ok(dt)
}

/// Inverse of `ggml_dtype_from_code`: candle `GgmlDType` to GGML on-disk code.
pub fn ggml_dtype_code(dtype: GgmlDType) -> u32 {
    match dtype {
        GgmlDType::F32 => 0,
        GgmlDType::F16 => 1,
        GgmlDType::Q4_0 => 2,
        GgmlDType::Q4_1 => 3,
        GgmlDType::Q5_0 => 6,
        GgmlDType::Q5_1 => 7,
        GgmlDType::Q8_0 => 8,
        GgmlDType::Q8_1 => 9,
        GgmlDType::Q2K => 10,
        GgmlDType::Q3K => 11,
        GgmlDType::Q4K => 12,
        GgmlDType::Q5K => 13,
        GgmlDType::Q6K => 14,
        GgmlDType::Q8K => 15,
        GgmlDType::BF16 => 30,
    }
}
