//! Bounded packed-GGUF metadata reader with raw u8 blob arrays and sidecar extraction.

use std::collections::{BTreeMap, BTreeSet};
use std::io::{Read, Seek};
use std::path::{Component, Path};

use crate::error::Result;
use crate::weights::common::{map_read_err, weights_err};

use super::meta::{read_string, read_u32, read_u64, read_value_typed};
use super::packed::MAX_U8_METADATA_ARRAY_BYTES;
use super::types::{GgufValue, GGUF_MAX_ARRAY_DEPTH, GGUF_MAX_ARRAY_ELEMENTS};

/// Metadata entry retaining `u8` arrays as raw bytes instead of `Vec<GgufValue>`.
pub(crate) enum KvEntry {
    Val(GgufValue),
    U8Blob(Vec<u8>),
}

fn remaining_bytes<R: Read + Seek>(reader: &mut R, file_len: u64) -> Result<u64> {
    let pos = reader.stream_position()?;
    Ok(file_len.saturating_sub(pos))
}

fn min_elem_bytes(elem_tag: u32) -> u64 {
    match elem_tag {
        0 | 1 | 7 => 1,
        2..=3 => 2,
        4..=6 => 4,
        _ => 8,
    }
}

fn read_array_entry<R: Read + Seek>(
    reader: &mut R,
    file_len: u64,
    depth: usize,
) -> Result<KvEntry> {
    if depth > GGUF_MAX_ARRAY_DEPTH {
        return Err(weights_err(format!(
            "array depth {depth} exceeds max {GGUF_MAX_ARRAY_DEPTH}"
        )));
    }
    let elem_tag = read_u32(reader, "array element type")?;
    if elem_tag > 12 {
        return Err(weights_err(format!(
            "unknown array element type {elem_tag}"
        )));
    }
    let count = read_u64(reader, "array element count")?;
    if elem_tag == 0 {
        if count > MAX_U8_METADATA_ARRAY_BYTES {
            return Err(weights_err(format!(
                "u8 array count {count} exceeds byte cap {MAX_U8_METADATA_ARRAY_BYTES}"
            )));
        }
        let rem = remaining_bytes(reader, file_len)?;
        if count > rem {
            return Err(weights_err(format!(
                "u8 array count {count} exceeds remaining file bytes {rem}"
            )));
        }
        let n = usize::try_from(count).map_err(|_| weights_err("u8 array usize overflow"))?;
        let mut raw = vec![0u8; n];
        reader
            .read_exact(&mut raw)
            .map_err(|e| map_read_err(e, "u8 array payload"))?;
        return Ok(KvEntry::U8Blob(raw));
    }
    if count > GGUF_MAX_ARRAY_ELEMENTS {
        return Err(weights_err(format!(
            "array count {count} exceeds max {GGUF_MAX_ARRAY_ELEMENTS}"
        )));
    }
    let min_need = count
        .checked_mul(min_elem_bytes(elem_tag))
        .ok_or_else(|| weights_err("array byte count overflow"))?;
    let rem = remaining_bytes(reader, file_len)?;
    if min_need > rem {
        return Err(weights_err(format!(
            "array count {count} needs >= {min_need} bytes, only {rem} remaining"
        )));
    }
    let cap = usize::try_from(count.min(4096)).map_err(|_| weights_err("cap overflow"))?;
    let next_depth = depth
        .checked_add(1)
        .ok_or_else(|| weights_err("array depth overflow"))?;
    let mut items = Vec::with_capacity(cap);
    for _ in 0..count {
        items.push(read_value_typed(reader, file_len, elem_tag, next_depth)?);
    }
    Ok(KvEntry::Val(GgufValue::Array(items)))
}

/// Read all metadata KVs preserving sidecar `u8` blobs without 24-byte expansion.
pub(crate) fn read_kv_pairs<R: Read + Seek>(
    reader: &mut R,
    file_len: u64,
    kv_count: u64,
) -> Result<BTreeMap<String, KvEntry>> {
    let mut out = BTreeMap::new();
    for _ in 0..kv_count {
        let key = read_string(reader, file_len)?;
        let tag = read_u32(reader, "metadata value type")?;
        let entry = if tag == 9 {
            read_array_entry(reader, file_len, 0)?
        } else {
            KvEntry::Val(read_value_typed(reader, file_len, tag, 0)?)
        };
        if out.insert(key.clone(), entry).is_some() {
            return Err(weights_err(format!("duplicate metadata key '{key}'")));
        }
    }
    Ok(out)
}

fn safe_sidecar_name(name: &str) -> bool {
    if name.is_empty() || name.contains('\\') || name.contains('\0') {
        return false;
    }
    let p = Path::new(name);
    !p.is_absolute()
        && p.components()
            .all(|c| matches!(c, Component::Normal(seg) if !seg.is_empty()))
}

fn str_array<'a>(v: &'a KvEntry, ctx: &str) -> Result<Vec<&'a str>> {
    match v {
        KvEntry::Val(GgufValue::Array(items)) => items
            .iter()
            .map(|it| match it {
                GgufValue::Str(s) => Ok(s.as_str()),
                _ => Err(weights_err(format!("{ctx} must be string array"))),
            })
            .collect(),
        _ => Err(weights_err(format!("{ctx} must be string array"))),
    }
}

fn u64_array(v: &KvEntry, ctx: &str) -> Result<Vec<u64>> {
    match v {
        KvEntry::Val(GgufValue::Array(items)) => items
            .iter()
            .map(|it| match it {
                GgufValue::U64(x) => Ok(*x),
                _ => Err(weights_err(format!("{ctx} must be u64 array"))),
            })
            .collect(),
        _ => Err(weights_err(format!("{ctx} must be u64 array"))),
    }
}

fn insert_sidecar(
    sidecars: &mut BTreeMap<String, Vec<u8>>,
    seen: &mut BTreeSet<String>,
    name: &str,
    bytes: Vec<u8>,
) -> Result<()> {
    if !seen.insert(name.to_string()) {
        return Err(weights_err(format!("duplicate sidecar name '{name}'")));
    }
    sidecars.insert(name.to_string(), bytes);
    Ok(())
}

/// Extract and validate all embedded sidecars from metadata entries.
pub(crate) fn extract_sidecars(
    kvs: &BTreeMap<String, KvEntry>,
) -> Result<BTreeMap<String, Vec<u8>>> {
    let mut sidecars = BTreeMap::new();
    let Some(names_entry) = kvs.get("audiocpp.embedded_files.names") else {
        return Ok(sidecars);
    };
    let names = str_array(names_entry, "audiocpp.embedded_files.names")?;
    for n in &names {
        if !safe_sidecar_name(n) {
            return Err(weights_err(format!(
                "disallowed embedded sidecar path '{n}'"
            )));
        }
    }
    let mut seen = BTreeSet::new();
    if let Some(data_entry) = kvs.get("audiocpp.embedded_files.data") {
        let blob: &[u8] = match data_entry {
            KvEntry::U8Blob(b) => b.as_slice(),
            _ => return Err(weights_err("embedded_files.data must be u8 array")),
        };
        let off_entry = kvs
            .get("audiocpp.embedded_files.offsets")
            .ok_or_else(|| weights_err("embedded_files.offsets missing"))?;
        let offsets = u64_array(off_entry, "audiocpp.embedded_files.offsets")?;
        let want_len = names
            .len()
            .checked_add(1)
            .ok_or_else(|| weights_err("names count overflow"))?;
        if offsets.len() != want_len || offsets.first() != Some(&0) {
            return Err(weights_err(
                "embedded_files.offsets length or start invalid",
            ));
        }
        let blen = u64::try_from(blob.len()).map_err(|_| weights_err("blob len overflow"))?;
        for i in 0..names.len() {
            let start = offsets[i];
            let end = offsets[i + 1];
            if start > end || end > blen {
                return Err(weights_err("embedded_files offset outside blob range"));
            }
            let s = usize::try_from(start).map_err(|_| weights_err("start overflow"))?;
            let e = usize::try_from(end).map_err(|_| weights_err("end overflow"))?;
            insert_sidecar(&mut sidecars, &mut seen, names[i], blob[s..e].to_vec())?;
        }
    } else if let Some(contents_entry) = kvs.get("audiocpp.embedded_files.contents") {
        let contents = str_array(contents_entry, "audiocpp.embedded_files.contents")?;
        if contents.len() != names.len() {
            return Err(weights_err("embedded_files.contents length mismatch"));
        }
        for (n, c) in names.iter().zip(contents) {
            insert_sidecar(&mut sidecars, &mut seen, n, c.as_bytes().to_vec())?;
        }
    } else {
        return Err(weights_err(
            "embedded_files.names present without data or contents",
        ));
    }
    Ok(sidecars)
}

/// Convert retained non-blob metadata entries into public `GgufDirectory` values.
pub(crate) fn into_public_metadata(kvs: BTreeMap<String, KvEntry>) -> BTreeMap<String, GgufValue> {
    let mut metadata = BTreeMap::new();
    for (k, entry) in kvs {
        if k == "audiocpp.embedded_files.data" {
            continue;
        }
        match entry {
            KvEntry::Val(v) => {
                metadata.insert(k, v);
            }
            KvEntry::U8Blob(b) if b.len() <= 4096 => {
                let arr = GgufValue::Array(b.into_iter().map(GgufValue::U8).collect());
                metadata.insert(k, arr);
            }
            KvEntry::U8Blob(_) => {}
        }
    }
    metadata
}
