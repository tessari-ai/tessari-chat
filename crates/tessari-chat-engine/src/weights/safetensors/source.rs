//! Streaming safetensors reader with bounded header and strict offset validation.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use candle_core::{DType, Device, Shape, Tensor};
use safetensors::Dtype;
use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

use crate::weights::bytes;
use crate::weights::common::{read_range_at, weights_err};

/// Maximum safetensors JSON header byte length (64 MiB).
pub const ST_MAX_HEADER_BYTES: u64 = 64 * 1024 * 1024;
/// Maximum single tensor payload byte size accepted by seek reader (8 GiB).
pub const ST_MAX_SINGLE_TENSOR_BYTES: u64 = 8 * 1024 * 1024 * 1024;

/// Typed safetensors per-tensor JSON header entry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StTensorEntry {
    /// Safetensors element dtype.
    pub dtype: Dtype,
    /// Tensor logical dimensions.
    pub shape: Vec<usize>,
    /// Half-open byte range `[start, end)` relative to data section start.
    pub data_offsets: [u64; 2],
}

#[derive(Deserialize)]
#[serde(untagged)]
enum StRawEntry {
    Tensor(StTensorEntry),
    Skip(serde::de::IgnoredAny),
}

/// Byte width for safetensors element dtypes supported by this reader.
pub fn st_dtype_byte_size(dtype: Dtype) -> Result<usize> {
    match dtype {
        Dtype::U8 | Dtype::I8 | Dtype::F8_E4M3 | Dtype::F8_E5M2 => Ok(1),
        Dtype::F16 | Dtype::BF16 | Dtype::I16 | Dtype::U16 => Ok(2),
        Dtype::F32 | Dtype::I32 | Dtype::U32 => Ok(4),
        Dtype::F64 | Dtype::I64 | Dtype::U64 => Ok(8),
        other => Err(weights_err(format!(
            "unsupported safetensors dtype {other:?} (sub-byte, bool or complex not supported)"
        ))),
    }
}

/// Read-only streaming safetensors source (header resident, tensors seeked on demand).
#[derive(Clone, Debug)]
pub struct SafetensorsSource {
    path: PathBuf,
    data_start: u64,
    entries: BTreeMap<String, StTensorEntry>,
}

impl SafetensorsSource {
    /// Open file and validate JSON header sizes and every tensor's byte bounds.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let p = path.as_ref();
        let mut f = File::open(p)?;
        let file_len = f.seek(SeekFrom::End(0))?;
        f.seek(SeekFrom::Start(0))?;
        if file_len < 8 {
            return Err(weights_err("safetensors header shorter than 8 bytes (EOF)"));
        }
        let mut len_buf = [0u8; 8];
        f.read_exact(&mut len_buf)?;
        let h_len = u64::from_le_bytes(len_buf);
        if h_len == 0 || h_len > ST_MAX_HEADER_BYTES {
            return Err(weights_err(format!(
                "safetensors header length {h_len} invalid (cap {ST_MAX_HEADER_BYTES})"
            )));
        }
        if h_len > file_len.saturating_sub(8) {
            return Err(weights_err(format!(
                "safetensors header length {h_len} exceeds remaining file bytes (EOF)"
            )));
        }
        let n = usize::try_from(h_len).map_err(|_| weights_err("header size overflow"))?;
        let mut hbytes = vec![0u8; n];
        f.read_exact(&mut hbytes)?;
        let raw_map: BTreeMap<String, StRawEntry> = serde_json::from_slice(&hbytes)
            .map_err(|e| weights_err(format!("invalid safetensors header JSON: {e}")))?;
        let data_start = h_len
            .checked_add(8)
            .ok_or_else(|| weights_err("data_start overflow"))?;

        let mut entries = BTreeMap::new();
        for (k, raw) in raw_map {
            if k == "__metadata__" {
                if let StRawEntry::Skip(_) = raw {
                    continue;
                }
            }
            let entry = match raw {
                StRawEntry::Tensor(e) => e,
                StRawEntry::Skip(_) => {
                    return Err(weights_err(format!(
                        "malformed safetensors header entry for '{k}' (unexpected fields or missing dtype/shape/data_offsets)"
                    )))
                }
            };
            if entry.shape.len() > 64 {
                return Err(weights_err(format!(
                    "tensor '{k}' rank {} exceeds max 64",
                    entry.shape.len()
                )));
            }
            let mut n_elems = 1usize;
            for d in &entry.shape {
                n_elems = n_elems
                    .checked_mul(*d)
                    .ok_or_else(|| weights_err(format!("shape overflow for '{k}'")))?;
            }
            let esz = st_dtype_byte_size(entry.dtype)?;
            let expected_bytes = n_elems
                .checked_mul(esz)
                .and_then(|v| u64::try_from(v).ok())
                .ok_or_else(|| weights_err(format!("expected byte size overflow for '{k}'")))?;
            let [start, end] = entry.data_offsets;
            let byte_len = end.checked_sub(start).ok_or_else(|| {
                weights_err(format!("data_offsets end {end} < start {start} for '{k}'"))
            })?;
            let abs_end = data_start
                .checked_add(end)
                .ok_or_else(|| weights_err(format!("absolute end overflow for '{k}'")))?;
            if abs_end > file_len {
                return Err(weights_err(format!(
                    "tensor '{k}' data_offsets end {abs_end} past EOF (file size {file_len})"
                )));
            }
            if byte_len != expected_bytes {
                return Err(weights_err(format!(
                    "data_offsets byte length {byte_len} != expected shape bytes {expected_bytes} for '{k}'"
                )));
            }
            if byte_len > ST_MAX_SINGLE_TENSOR_BYTES {
                return Err(weights_err(format!(
                    "tensor '{k}' byte_len {byte_len} exceeds max cap"
                )));
            }
            entries.insert(k, entry);
        }

        Ok(Self {
            path: p.to_path_buf(),
            data_start,
            entries,
        })
    }

    fn entry(&self, name: &str) -> Result<&StTensorEntry> {
        self.entries
            .get(name)
            .ok_or_else(|| Error::WeightsNotFound {
                name: name.to_string(),
            })
    }

    /// Path to the `.safetensors` file.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Number of tensor entries (excluding `__metadata__`).
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether zero tensor entries are present.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Whether exact tensor name `name` exists in header.
    pub fn contains(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    /// Sorted tensor names.
    pub fn keys(&self) -> Vec<String> {
        self.entries.keys().cloned().collect()
    }

    /// Logical shape of tensor `name`.
    pub fn shape(&self, name: &str) -> Result<&[usize]> {
        Ok(self.entry(name)?.shape.as_slice())
    }

    /// Safetensors dtype of tensor `name`.
    pub fn dtype(&self, name: &str) -> Result<Dtype> {
        Ok(self.entry(name)?.dtype)
    }

    /// Reads full raw byte payload of tensor `name`.
    pub fn raw_bytes(&self, name: &str) -> Result<Vec<u8>> {
        let e = self.entry(name)?;
        let len = e.data_offsets[1] - e.data_offsets[0];
        self.raw_bytes_range(name, 0, len)
    }

    /// Reads bounded byte slice `[byte_offset, byte_offset + byte_len)` of tensor payload.
    pub fn raw_bytes_range(&self, name: &str, byte_offset: u64, byte_len: u64) -> Result<Vec<u8>> {
        let e = self.entry(name)?;
        let total = e.data_offsets[1] - e.data_offsets[0];
        let end_rel = byte_offset
            .checked_add(byte_len)
            .ok_or_else(|| weights_err("range overflow"))?;
        if end_rel > total {
            return Err(weights_err(format!(
                "range [{byte_offset}, {end_rel}) exceeds tensor '{name}' byte length {total}"
            )));
        }
        let abs_off = self
            .data_start
            .checked_add(e.data_offsets[0])
            .and_then(|v| v.checked_add(byte_offset))
            .ok_or_else(|| weights_err("absolute range offset overflow"))?;
        read_range_at(&self.path, abs_off, byte_len)
    }

    /// Loads non-FP8 tensor `name` onto `device` using its storage dtype.
    pub fn tensor(&self, name: &str, device: &Device) -> Result<Tensor> {
        let e = self.entry(name)?;
        let bytes = self.raw_bytes(name)?;
        let shape = Shape::from(e.shape.clone());
        match e.dtype {
            Dtype::F32 => bytes::tensor_from_f32_le(&bytes, shape, device),
            Dtype::F16 => bytes::tensor_from_f16_le(&bytes, shape, device),
            Dtype::BF16 => bytes::tensor_from_bf16_le(&bytes, shape, device),
            Dtype::F64 => bytes::tensor_from_f64_le(&bytes, shape, device),
            Dtype::I64 => bytes::tensor_from_i64_le(&bytes, shape, device),
            Dtype::I32 => bytes::tensor_from_i32_le(&bytes, shape, device),
            Dtype::I16 => bytes::tensor_from_i16_le(&bytes, shape, device),
            Dtype::U32 => bytes::tensor_from_u32_le(&bytes, shape, device),
            Dtype::U8 => bytes::tensor_from_u8(&bytes, shape, device),
            Dtype::I8 => bytes::tensor_from_i8_as_f32(&bytes, shape, device),
            Dtype::F8_E4M3 => bytes::tensor_from_f8_e4m3(&bytes, shape, device),
            other => Err(weights_err(format!(
                "tensor decode unsupported dtype {other:?}"
            ))),
        }
    }

    /// Loads tensor `name` onto `device` converted to `dtype` (supports `F8_E4M3`).
    pub fn tensor_as(&self, name: &str, dtype: DType, device: &Device) -> Result<Tensor> {
        Ok(self.tensor(name, device)?.to_dtype(dtype)?)
    }
}
