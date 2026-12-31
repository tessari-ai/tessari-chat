//! `PtCheckpoint` pure-Rust `.pt` zip loader with strict stride/offset gather.

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use candle_core::{Device, Shape, Tensor};
use zip::result::ZipError;

use crate::error::{Error, Result};

use super::gather::gather_contiguous_bytes;
use super::pickle::parse_pickle;
use super::types::{
    tensor_not_found, validate_storage_key, PickleValue, PtElemKind, TensorRebuildSpec,
    PICKLE_MAX_INPUT_BYTES, PT_MAX_STORAGE_BYTES,
};
use crate::weights::bytes;
use crate::weights::common::weights_err;

/// Pure-Rust `.pt` zip+pickle checkpoint (pickle parsed at open, storages seeked on demand).
pub struct PtCheckpoint {
    path: PathBuf,
    root: PickleValue,
    storage_dir_prefix: String,
    // Guards single underlying zip Seek cursor across short sync reads (no .await inside).
    zip: Mutex<zip::ZipArchive<BufReader<File>>>,
}

impl std::fmt::Debug for PtCheckpoint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PtCheckpoint")
            .field("path", &self.path)
            .finish()
    }
}

fn zip_err_to_error(e: ZipError, ctx: &str) -> Error {
    if matches!(e, ZipError::FileNotFound) {
        Error::WeightsNotFound {
            name: ctx.to_string(),
        }
    } else {
        weights_err(format!("zip error reading '{ctx}': {e}"))
    }
}

impl PtCheckpoint {
    /// Open `.pt` archive, locate `*/data.pkl`, run pickle VM once and index entries.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let p = path.as_ref();
        let f = File::open(p)?;
        let mut zip = zip::ZipArchive::new(BufReader::new(f))
            .map_err(|e| zip_err_to_error(e, "open .pt zip"))?;
        if zip.len() > 200_000 {
            return Err(weights_err("too many zip entries in .pt"));
        }
        let mut pkl_idx = None;
        let mut prefix = String::new();
        for i in 0..zip.len() {
            let entry = zip
                .by_index(i)
                .map_err(|e| zip_err_to_error(e, "index .pt entry"))?;
            let name = entry.name().to_string();
            drop(entry);
            if name == "data.pkl" || name.ends_with("/data.pkl") {
                prefix = name
                    .strip_suffix("data.pkl")
                    .map(str::to_string)
                    .unwrap_or_default();
                pkl_idx = Some(i);
                break;
            }
        }
        let idx = pkl_idx.ok_or_else(|| weights_err("data.pkl entry not found in .pt zip"))?;
        let pkl_bytes = {
            let entry = zip
                .by_index(idx)
                .map_err(|e| zip_err_to_error(e, "open data.pkl"))?;
            let size = entry.size();
            let max_pkl = u64::try_from(PICKLE_MAX_INPUT_BYTES)
                .map_err(|_| weights_err("pickle cap u64 conversion"))?;
            if size > max_pkl {
                return Err(weights_err(format!(
                    "data.pkl uncompressed size {size} exceeds 64 MiB cap"
                )));
            }
            let limit = size
                .checked_add(1)
                .ok_or_else(|| weights_err("data.pkl size overflow"))?;
            let mut buf = Vec::with_capacity(usize::try_from(size).unwrap_or(0).min(1_048_576));
            entry
                .take(limit)
                .read_to_end(&mut buf)
                .map_err(|e| weights_err(format!("reading data.pkl failed: {e}")))?;
            let buf_len_u64 =
                u64::try_from(buf.len()).map_err(|_| weights_err("pkl len u64 overflow"))?;
            if buf_len_u64 != size {
                return Err(weights_err("data.pkl read byte count mismatch"));
            }
            buf
        };
        let root = parse_pickle(&pkl_bytes)?;
        Ok(Self {
            path: p.to_path_buf(),
            root,
            storage_dir_prefix: format!("{prefix}data/"),
            zip: Mutex::new(zip),
        })
    }

    /// Path to the underlying `.pt` zip archive.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Enumerate dotted paths of all tensor leaves in deterministic order.
    pub fn tensor_paths(&self) -> Vec<String> {
        super::tree::tensor_paths_of(&self.root)
    }

    fn lookup(&self, segments: &[&str]) -> Result<&PickleValue> {
        super::tree::lookup_path(&self.root, segments)
            .ok_or_else(|| tensor_not_found(&segments.join(".")))
    }

    /// Looks up a tensor rebuild spec by nested key segments.
    pub fn tensor_spec_segments(&self, segments: &[&str]) -> Result<TensorRebuildSpec> {
        let v = self.lookup(segments)?;
        match v {
            PickleValue::Tensor(s) => Ok(s.clone()),
            _ => Err(weights_err(format!(
                "path '{}' is not a tensor",
                segments.join(".")
            ))),
        }
    }

    /// Looks up a tensor rebuild spec by dotted path (e.g. `"model.weight"`).
    pub fn tensor_spec(&self, dotted_path: &str) -> Result<TensorRebuildSpec> {
        if dotted_path.is_empty() {
            return Err(tensor_not_found(dotted_path));
        }
        let parts: Vec<&str> = dotted_path.split('.').collect();
        self.tensor_spec_segments(&parts)
    }

    /// Reads contiguous logical bytes (strides/offset applied) by segments.
    pub fn raw_tensor_bytes_segments(&self, segments: &[&str]) -> Result<Vec<u8>> {
        let spec = self.tensor_spec_segments(segments)?;
        // Validate storage key BEFORE touching zip entries (zip-slip boundary).
        validate_storage_key(&spec.storage_key)?;
        let kind = PtElemKind::from_storage_class(&spec.storage_class)?;
        let elem_size = kind.elem_size();
        let entry_name = format!("{}{}", self.storage_dir_prefix, spec.storage_key);

        // Read raw storage bytes inside a short scoped lock (released before gather).
        let storage = {
            let mut guard = self
                .zip
                .lock()
                .map_err(|_| weights_err("pt zip mutex poisoned"))?;
            let entry = guard
                .by_name(&entry_name)
                .map_err(|e| zip_err_to_error(e, &entry_name))?;
            let size = entry.size();
            if size > PT_MAX_STORAGE_BYTES {
                return Err(weights_err(format!(
                    "storage entry '{entry_name}' size {size} exceeds 4 GiB cap"
                )));
            }
            let numel_u64 = u64::try_from(spec.storage_numel)
                .map_err(|_| weights_err("storage numel u64 overflow"))?;
            let esz_u64 =
                u64::try_from(elem_size).map_err(|_| weights_err("elem size u64 overflow"))?;
            let expected_bytes = numel_u64
                .checked_mul(esz_u64)
                .ok_or_else(|| weights_err("expected storage bytes overflow"))?;
            if expected_bytes != size {
                return Err(weights_err(format!(
                    "storage '{entry_name}' byte size {size} != numel*elem_size {expected_bytes}"
                )));
            }
            let limit = size
                .checked_add(1)
                .ok_or_else(|| weights_err("storage read limit overflow"))?;
            let mut buf = Vec::new();
            entry
                .take(limit)
                .read_to_end(&mut buf)
                .map_err(|e| weights_err(format!("reading storage '{entry_name}' failed: {e}")))?;
            let buf_len_u64 =
                u64::try_from(buf.len()).map_err(|_| weights_err("storage len u64 overflow"))?;
            if buf_len_u64 != size || !buf.len().is_multiple_of(elem_size) {
                return Err(weights_err("storage read byte count mismatch"));
            }
            buf
        };

        gather_contiguous_bytes(&storage, elem_size, &spec)
    }

    /// Reads contiguous logical tensor bytes by dotted path.
    pub fn raw_tensor_bytes(&self, dotted_path: &str) -> Result<Vec<u8>> {
        if dotted_path.is_empty() {
            return Err(tensor_not_found(dotted_path));
        }
        let parts: Vec<&str> = dotted_path.split('.').collect();
        self.raw_tensor_bytes_segments(&parts)
    }

    /// Materializes tensor by nested key segments onto `device`.
    pub fn tensor_segments(&self, segments: &[&str], device: &Device) -> Result<Tensor> {
        let spec = self.tensor_spec_segments(segments)?;
        let kind = PtElemKind::from_storage_class(&spec.storage_class)?;
        let bytes = self.raw_tensor_bytes_segments(segments)?;
        let shape = Shape::from(spec.shape.clone());
        match kind {
            PtElemKind::F32 => bytes::tensor_from_f32_le(&bytes, shape, device),
            PtElemKind::BF16 => bytes::tensor_from_bf16_le(&bytes, shape, device),
            PtElemKind::F16 => bytes::tensor_from_f16_le(&bytes, shape, device),
            PtElemKind::F64 => bytes::tensor_from_f64_le(&bytes, shape, device),
            PtElemKind::I64 => bytes::tensor_from_i64_le(&bytes, shape, device),
            PtElemKind::I32 => bytes::tensor_from_i32_le(&bytes, shape, device),
            PtElemKind::I16 => bytes::tensor_from_i16_le(&bytes, shape, device),
            PtElemKind::U8 => bytes::tensor_from_u8(&bytes, shape, device),
            PtElemKind::I8 => bytes::tensor_from_i8_as_f32(&bytes, shape, device),
        }
    }

    /// Materializes tensor by dotted path onto `device`.
    pub fn tensor(&self, dotted_path: &str, device: &Device) -> Result<Tensor> {
        if dotted_path.is_empty() {
            return Err(tensor_not_found(dotted_path));
        }
        let parts: Vec<&str> = dotted_path.split('.').collect();
        self.tensor_segments(&parts, device)
    }
}
