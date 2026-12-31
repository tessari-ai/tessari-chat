//! Packed multi-model GGUF directory reader with logical tensor names and embedded sidecars.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use candle_core::quantized::GgmlDType;

use crate::error::{Error, Result};
use crate::weights::common::{map_read_err, weights_err};

use super::kv::{extract_sidecars, into_public_metadata, read_kv_pairs, KvEntry};
use super::layout::{logical_names, logical_shapes};
use super::meta::{read_string, read_u32, read_u64};
use super::types::{
    ggml_dtype_from_code, GgufDirectory, GgufTensorInfo, GgufValue, GGUF_DEFAULT_ALIGNMENT,
    GGUF_MAX_METADATA_KV, GGUF_MAX_SINGLE_TENSOR_BYTES, GGUF_MAX_TENSORS, GGUF_MAX_TENSOR_DIMS,
};
use super::GgufSource;

/// Maximum byte count accepted for a single raw `u8` metadata array (128 MiB).
pub const MAX_U8_METADATA_ARRAY_BYTES: u64 = 128 * 1024 * 1024;

/// Validated packed GGUF file pairing logical tensor directory with embedded sidecar files.
#[derive(Clone, Debug)]
pub struct PackedGguf {
    source: GgufSource,
    sidecars: BTreeMap<String, Vec<u8>>,
}

impl PackedGguf {
    /// Open a packed GGUF file and parse logical tensor directory plus embedded sidecars.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let p = path.as_ref();
        let mut file = File::open(p)?;
        let (directory, sidecars) = parse_packed_directory(&mut file)?;
        let source = GgufSource::from_directory(p.to_path_buf(), directory)?;
        Ok(Self { source, sidecars })
    }

    /// Underlying seek reader keyed by logical tensor names.
    pub fn gguf_source(&self) -> &GgufSource {
        &self.source
    }

    /// Validated GGUF header directory with logical names and exact shapes.
    pub fn directory(&self) -> &GgufDirectory {
        self.source.directory()
    }

    /// Read one embedded sidecar file's exact bytes by relative path.
    pub fn sidecar(&self, name: &str) -> Result<&[u8]> {
        self.sidecars
            .get(name)
            .map(Vec::as_slice)
            .ok_or_else(|| Error::WeightsNotFound {
                name: name.to_string(),
            })
    }

    /// All extracted embedded sidecar files keyed by safe relative path.
    pub fn sidecars(&self) -> &BTreeMap<String, Vec<u8>> {
        &self.sidecars
    }
}

struct RawEntry {
    phys_name: String,
    dims: Vec<usize>,
    n_elems: u64,
    dtype: GgmlDType,
    rel_offset: u64,
    size_bytes: u64,
}

fn align_up(v: u64, alignment: u64) -> Result<u64> {
    let mask = alignment
        .checked_sub(1)
        .ok_or_else(|| weights_err("alignment underflow"))?;
    Ok(v.checked_add(mask)
        .ok_or_else(|| weights_err("data offset overflow"))?
        & !mask)
}

fn read_raw_tensor<R: Read + Seek>(reader: &mut R, file_len: u64) -> Result<RawEntry> {
    let phys_name = read_string(reader, file_len)?;
    if phys_name.is_empty() {
        return Err(weights_err("empty physical tensor name"));
    }
    let n_dims = usize::try_from(read_u32(reader, "tensor rank")?)
        .map_err(|_| weights_err("tensor rank overflow"))?;
    if n_dims == 0 || n_dims > GGUF_MAX_TENSOR_DIMS {
        return Err(weights_err(format!("invalid tensor rank {n_dims}")));
    }
    let mut dims = Vec::with_capacity(n_dims);
    let mut n_elems: u64 = 1;
    for _ in 0..n_dims {
        let d = read_u64(reader, "tensor dimension")?;
        if d == 0 {
            return Err(weights_err("zero tensor dimension"));
        }
        n_elems = n_elems
            .checked_mul(d)
            .ok_or_else(|| weights_err("element count overflow"))?;
        dims.push(usize::try_from(d).map_err(|_| weights_err("dimension usize overflow"))?);
    }
    let code = read_u32(reader, "tensor dtype code")?;
    let dtype = ggml_dtype_from_code(code)?;
    let rel_offset = read_u64(reader, "tensor rel_offset")?;
    let block = dtype.block_size();
    let n_elems_usize = usize::try_from(n_elems).map_err(|_| weights_err("n_elems overflow"))?;
    if block == 0 || !n_elems_usize.is_multiple_of(block) {
        return Err(weights_err("element count not divisible by block size"));
    }
    let block_u64 = u64::try_from(block).map_err(|_| weights_err("block u64"))?;
    let tsize_u64 = u64::try_from(dtype.type_size()).map_err(|_| weights_err("type_size u64"))?;
    let size_bytes = (n_elems / block_u64)
        .checked_mul(tsize_u64)
        .ok_or_else(|| weights_err("tensor byte size overflow"))?;
    if size_bytes > GGUF_MAX_SINGLE_TENSOR_BYTES {
        return Err(weights_err("tensor size exceeds cap"));
    }
    Ok(RawEntry {
        phys_name,
        dims,
        n_elems,
        dtype,
        rel_offset,
        size_bytes,
    })
}

/// Parse a packed GGUF header into a logical-name directory and extracted sidecar map.
pub(crate) fn parse_packed_directory<R: Read + Seek>(
    reader: &mut R,
) -> Result<(GgufDirectory, BTreeMap<String, Vec<u8>>)> {
    let cur_pos = reader.stream_position()?;
    let file_len = reader.seek(SeekFrom::End(0))?;
    reader.seek(SeekFrom::Start(cur_pos))?;
    let mut magic = [0u8; 4];
    reader
        .read_exact(&mut magic)
        .map_err(|e| map_read_err(e, "GGUF magic"))?;
    if magic != *b"GGUF" {
        return Err(weights_err("bad GGUF magic"));
    }
    let version = read_u32(reader, "GGUF version")?;
    if version != 2 && version != 3 {
        return Err(weights_err(format!("unsupported GGUF version {version}")));
    }
    let tensor_count = read_u64(reader, "GGUF tensor count")?;
    if tensor_count > GGUF_MAX_TENSORS {
        return Err(weights_err("tensor count exceeds cap"));
    }
    let kv_count = read_u64(reader, "GGUF metadata kv count")?;
    if kv_count > GGUF_MAX_METADATA_KV {
        return Err(weights_err("metadata kv count exceeds cap"));
    }
    let kvs = read_kv_pairs(reader, file_len, kv_count)?;
    let mut raw = Vec::new();
    for _ in 0..tensor_count {
        raw.push(read_raw_tensor(reader, file_len)?);
    }
    let phys_names: Vec<String> = raw.iter().map(|r| r.phys_name.clone()).collect();
    let dims_ne: Vec<Vec<usize>> = raw.iter().map(|r| r.dims.clone()).collect();
    let n_elems: Vec<u64> = raw.iter().map(|r| r.n_elems).collect();
    let lnames = logical_names(&kvs, &phys_names)?;
    let shapes = logical_shapes(&kvs, &dims_ne, &n_elems)?;
    let sidecars = extract_sidecars(&kvs)?;

    let alignment = match kvs.get("general.alignment") {
        None => GGUF_DEFAULT_ALIGNMENT,
        Some(KvEntry::Val(v)) => match v {
            GgufValue::U32(a) => u64::from(*a),
            GgufValue::U64(a) => *a,
            _ => return Err(weights_err("invalid general.alignment type")),
        },
        Some(_) => return Err(weights_err("invalid general.alignment type")),
    };
    if alignment == 0 || !alignment.is_power_of_two() {
        return Err(weights_err("alignment must be positive power of two"));
    }
    let header_end = reader.stream_position()?;
    let data_offset = align_up(header_end, alignment)?;
    if data_offset > file_len {
        return Err(weights_err("data_offset past EOF"));
    }

    let mut tensors = BTreeMap::new();
    let mut seen = BTreeSet::new();
    for ((r, lname), shape) in raw.into_iter().zip(lnames).zip(shapes) {
        if !seen.insert(lname.clone()) {
            return Err(weights_err(format!(
                "duplicate logical tensor name '{lname}'"
            )));
        }
        let absolute_offset = data_offset
            .checked_add(r.rel_offset)
            .ok_or_else(|| weights_err("absolute offset overflow"))?;
        let end = absolute_offset
            .checked_add(r.size_bytes)
            .ok_or_else(|| weights_err("tensor end overflow"))?;
        if end > file_len {
            return Err(weights_err("tensor payload extends past EOF"));
        }
        tensors.insert(
            lname.clone(),
            GgufTensorInfo {
                name: lname,
                dtype: r.dtype,
                shape,
                rel_offset: r.rel_offset,
                absolute_offset,
                size_bytes: r.size_bytes,
            },
        );
    }

    let metadata = into_public_metadata(kvs);
    reader
        .seek(SeekFrom::Start(data_offset))
        .map_err(|e| map_read_err(e, "seek to data_offset"))?;
    Ok((
        GgufDirectory {
            version,
            metadata,
            tensors,
            alignment,
            data_offset,
        },
        sidecars,
    ))
}
