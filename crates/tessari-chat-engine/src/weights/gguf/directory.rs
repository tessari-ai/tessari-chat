//! GGUF header parser producing validated GgufDirectory (no payload reads).

use std::collections::{BTreeMap, BTreeSet};
use std::io::{Read, Seek, SeekFrom};

use candle_core::quantized::GgmlDType;

use crate::error::{Error, Result};
use crate::weights::common::{map_read_err, weights_err};

use super::meta::{read_string, read_u32, read_u64, read_value_typed};
use super::types::{
    ggml_dtype_from_code, GgufDirectory, GgufTensorInfo, GgufValue, GGUF_DEFAULT_ALIGNMENT,
    GGUF_MAX_METADATA_KV, GGUF_MAX_SINGLE_TENSOR_BYTES, GGUF_MAX_TENSORS, GGUF_MAX_TENSOR_DIMS,
};

fn align_up(v: u64, alignment: u64) -> Result<u64> {
    let mask = alignment
        .checked_sub(1)
        .ok_or_else(|| weights_err("alignment underflow"))?;
    let sum = v
        .checked_add(mask)
        .ok_or_else(|| weights_err("data offset alignment overflow"))?;
    Ok(sum & !mask)
}

struct RawInfo {
    name: String,
    shape: Vec<usize>,
    dtype: GgmlDType,
    rel_offset: u64,
    size_bytes: u64,
}

impl GgufDirectory {
    /// Parse GGUF header from seekable reader without loading tensor payloads.
    pub fn read_from<R: Read + Seek>(reader: &mut R) -> Result<Self> {
        let cur_pos = reader.stream_position()?;
        let file_len = reader.seek(SeekFrom::End(0))?;
        reader.seek(SeekFrom::Start(cur_pos))?;

        let mut magic = [0u8; 4];
        reader
            .read_exact(&mut magic)
            .map_err(|e| map_read_err(e, "GGUF magic"))?;
        if magic != *b"GGUF" {
            return Err(weights_err("bad GGUF magic (expected b\"GGUF\")"));
        }
        let version = read_u32(reader, "GGUF version")?;
        if version != 2 && version != 3 {
            return Err(weights_err(format!(
                "unsupported GGUF version {version} (expected 2 or 3)"
            )));
        }
        let tensor_count = read_u64(reader, "GGUF tensor count")?;
        if tensor_count > GGUF_MAX_TENSORS {
            return Err(weights_err(format!(
                "tensor count {tensor_count} exceeds max {GGUF_MAX_TENSORS}"
            )));
        }
        let kv_count = read_u64(reader, "GGUF metadata kv count")?;
        if kv_count > GGUF_MAX_METADATA_KV {
            return Err(weights_err(format!(
                "metadata kv count {kv_count} exceeds max {GGUF_MAX_METADATA_KV}"
            )));
        }

        // BTreeMap::new() allocates nothing upfront; every iteration reads exact
        // bytes and aborts on first EOF, so counts never pre-allocate attacker RAM.
        let mut metadata = BTreeMap::new();
        for _ in 0..kv_count {
            let key = read_string(reader, file_len)?;
            let tag = read_u32(reader, "metadata value type")?;
            let val = read_value_typed(reader, file_len, tag, 0)?;
            if metadata.insert(key.clone(), val).is_some() {
                return Err(weights_err(format!("duplicate metadata key '{key}'")));
            }
        }

        let alignment = match metadata.get("general.alignment") {
            None => GGUF_DEFAULT_ALIGNMENT,
            Some(GgufValue::U32(a)) => u64::from(*a),
            Some(GgufValue::U64(a)) => *a,
            Some(other) => {
                return Err(weights_err(format!(
                    "general.alignment must be UINT32/UINT64, got {other:?}"
                )))
            }
        };
        if alignment == 0 || !alignment.is_power_of_two() {
            return Err(weights_err(format!(
                "invalid alignment {alignment} (must be positive power of two)"
            )));
        }

        let mut raw_infos = Vec::new();
        let mut seen_names = BTreeSet::new();
        for _ in 0..tensor_count {
            let name = read_string(reader, file_len)?;
            if name.is_empty() {
                return Err(weights_err("empty tensor name in GGUF header"));
            }
            let n_dims = usize::try_from(read_u32(reader, "tensor rank")?)
                .map_err(|_| weights_err("tensor rank overflow"))?;
            if n_dims == 0 || n_dims > GGUF_MAX_TENSOR_DIMS {
                return Err(weights_err(format!(
                    "tensor '{name}' invalid rank {n_dims}"
                )));
            }
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                let d = usize::try_from(read_u64(reader, "tensor dimension")?)
                    .map_err(|_| weights_err("tensor dimension overflow"))?;
                if d == 0 {
                    return Err(weights_err(format!("tensor '{name}' has zero dimension")));
                }
                dims.push(d);
            }
            let code = read_u32(reader, "tensor dtype code")?;
            let dtype = ggml_dtype_from_code(code)?;
            let rel_offset = read_u64(reader, "tensor rel_offset")?;
            let mut n_elems = 1usize;
            for d in &dims {
                n_elems = n_elems
                    .checked_mul(*d)
                    .ok_or_else(|| weights_err(format!("element count overflow for '{name}'")))?;
            }
            let block = dtype.block_size();
            if block == 0 || !n_elems.is_multiple_of(block) {
                return Err(weights_err(format!(
                    "tensor '{name}' elements {n_elems} not divisible by dtype block size {block}"
                )));
            }
            let size_usize = (n_elems / block)
                .checked_mul(dtype.type_size())
                .ok_or_else(|| weights_err(format!("size overflow for '{name}'")))?;
            let size_bytes = u64::try_from(size_usize)
                .map_err(|_| weights_err(format!("size_bytes overflow for '{name}'")))?;
            if size_bytes > GGUF_MAX_SINGLE_TENSOR_BYTES {
                return Err(weights_err(format!(
                    "tensor '{name}' size_bytes {size_bytes} exceeds max tensor cap"
                )));
            }
            dims.reverse();
            if !seen_names.insert(name.clone()) {
                return Err(weights_err(format!("duplicate tensor name '{name}'")));
            }
            raw_infos.push(RawInfo {
                name,
                shape: dims,
                dtype,
                rel_offset,
                size_bytes,
            });
        }

        let header_end = reader.stream_position()?;
        let data_offset = align_up(header_end, alignment)?;
        if data_offset > file_len {
            return Err(weights_err(format!(
                "data_offset {data_offset} exceeds file length {file_len} (EOF)"
            )));
        }

        let mut tensors = BTreeMap::new();
        for r in raw_infos {
            let absolute_offset = data_offset
                .checked_add(r.rel_offset)
                .ok_or_else(|| weights_err(format!("offset overflow for '{}'", r.name)))?;
            let end = absolute_offset
                .checked_add(r.size_bytes)
                .ok_or_else(|| weights_err(format!("end overflow for '{}'", r.name)))?;
            if end > file_len {
                return Err(weights_err(format!(
                    "tensor '{}' needs bytes up to {end} past EOF (file size {file_len})",
                    r.name
                )));
            }
            tensors.insert(
                r.name.clone(),
                GgufTensorInfo {
                    name: r.name,
                    dtype: r.dtype,
                    shape: r.shape,
                    rel_offset: r.rel_offset,
                    absolute_offset,
                    size_bytes: r.size_bytes,
                },
            );
        }

        reader.seek(SeekFrom::Start(data_offset))?;
        Ok(Self {
            version,
            metadata,
            tensors,
            alignment,
            data_offset,
        })
    }

    /// Look up tensor directory entry by exact name.
    pub fn tensor_info(&self, name: &str) -> Result<&GgufTensorInfo> {
        self.tensors
            .get(name)
            .ok_or_else(|| Error::WeightsNotFound {
                name: name.to_string(),
            })
    }
}
