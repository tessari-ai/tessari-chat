//! Reusable synthetic GGUF and safetensors header builders for photo-family tests.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use candle_core::quantized::GgmlDType;
use serde::Serialize;

use crate::error::{Error, Result};
use crate::weights::gguf::ggml_dtype_code;

fn to_u64(n: usize) -> Result<u64> {
    u64::try_from(n).map_err(|_| Error::validation("usize to u64 overflow"))
}

fn to_u32(n: usize) -> Result<u32> {
    u32::try_from(n).map_err(|_| Error::validation("usize to u32 overflow"))
}

fn map_je(e: serde_json::Error) -> Error {
    Error::validation(format!("serde_json error: {e}"))
}

pub(crate) struct TempDir {
    pub(crate) path: PathBuf,
}

impl TempDir {
    pub(crate) fn new() -> Result<Self> {
        let base =
            std::env::temp_dir().join(format!("tessari-w004-catalog-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&base)?;
        Ok(Self { path: base })
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn push_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

/// Write a tiny header-valid GGUF file (tensor slots spaced by 64 KiB, all payload zeros).
pub(crate) fn write_test_gguf(path: &Path, tensors: &[(&str, Vec<u64>, GgmlDType)]) -> Result<()> {
    let mut header = Vec::with_capacity(4096);
    header.extend_from_slice(b"GGUF");
    push_u32(&mut header, 3);
    push_u64(&mut header, to_u64(tensors.len())?);
    push_u64(&mut header, 0);
    for (i, (name, dims_ggml, dtype)) in tensors.iter().enumerate() {
        push_u64(&mut header, to_u64(name.len())?);
        header.extend_from_slice(name.as_bytes());
        push_u32(&mut header, to_u32(dims_ggml.len())?);
        for &d in dims_ggml {
            push_u64(&mut header, d);
        }
        push_u32(&mut header, ggml_dtype_code(*dtype));
        push_u64(&mut header, to_u64(i)?.saturating_mul(65_536));
    }
    let data_offset = to_u64(header.len())?.div_ceil(32) * 32;
    let total_len = data_offset + to_u64(tensors.len())? * 65_536 + 65_536;
    let mut file_bytes = header;
    file_bytes.resize(
        usize::try_from(total_len).map_err(|_| Error::validation("total_len usize overflow"))?,
        0,
    );
    fs::write(path, &file_bytes)?;
    Ok(())
}

#[derive(Serialize)]
struct StEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

/// Write a minimal valid BF16 safetensors file from `(key, shape)` entries.
pub(crate) fn write_test_safetensors(path: &Path, entries: &[(&str, Vec<usize>)]) -> Result<()> {
    let mut map = BTreeMap::new();
    let mut cursor: u64 = 0;
    for (k, shape) in entries {
        let mut numel: u64 = 1;
        for &d in shape {
            numel = numel
                .checked_mul(to_u64(d)?)
                .ok_or_else(|| Error::validation("numel overflow"))?;
        }
        let bytes = numel
            .checked_mul(2)
            .ok_or_else(|| Error::validation("st size overflow"))?;
        let end = cursor
            .checked_add(bytes)
            .ok_or_else(|| Error::validation("st offset overflow"))?;
        map.insert(
            (*k).to_string(),
            StEntry {
                dtype: "BF16".to_string(),
                shape: shape.clone(),
                data_offsets: [cursor, end],
            },
        );
        cursor = end;
    }
    let mut hjson = serde_json::to_vec(&map).map_err(map_je)?;
    while !hjson.len().is_multiple_of(8) {
        hjson.push(b' ');
    }
    let mut out = Vec::with_capacity(
        8 + hjson.len()
            + usize::try_from(cursor).map_err(|_| Error::validation("cursor usize overflow"))?,
    );
    push_u64(&mut out, to_u64(hjson.len())?);
    out.extend_from_slice(&hjson);
    out.resize(
        out.len()
            .checked_add(
                usize::try_from(cursor).map_err(|_| Error::validation("cursor usize overflow"))?,
            )
            .ok_or_else(|| Error::validation("out len overflow"))?,
        0,
    );
    fs::write(path, &out)?;
    Ok(())
}

pub(crate) fn qwen_dit_tensors(q_dtype: GgmlDType) -> Vec<(&'static str, Vec<u64>, GgmlDType)> {
    let mut v = vec![
        ("img_in.weight", vec![64, 16], GgmlDType::BF16),
        ("txt_in.in_layer.weight", vec![16, 16], GgmlDType::BF16),
        ("proj_out.weight", vec![16, 64], GgmlDType::BF16),
    ];
    for i in 0..32 {
        v.push((
            Box::leak(format!("transformer_blocks.{i}.attn.to_q.weight").into_boxed_str()),
            vec![128, 2],
            q_dtype,
        ));
    }
    v
}

pub(crate) fn wan_dit_tensors() -> Vec<(&'static str, Vec<u64>, GgmlDType)> {
    let mut v = vec![(
        "patch_embedding.weight",
        vec![16, 16, 3, 3],
        GgmlDType::BF16,
    )];
    for i in 0..40 {
        v.push((
            Box::leak(format!("blocks.{i}.self_attn.q.weight").into_boxed_str()),
            vec![128, 2],
            GgmlDType::Q5K,
        ));
    }
    v
}
