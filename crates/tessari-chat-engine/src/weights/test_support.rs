//! Shared test builders for synthetic GGUF and safetensors byte files.

use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Map, Value};

use super::gguf::GgufValue;

static DIR_COUNTER: AtomicUsize = AtomicUsize::new(0);

fn run_salt() -> u128 {
    static SALT: OnceLock<u128> = OnceLock::new();
    *SALT.get_or_init(|| {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(1)
    })
}

pub fn unique_temp_dir(tag: &str) -> PathBuf {
    let n = DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir =
        std::env::temp_dir().join(format!("tessari_engine_w003_{}_{}_{}", tag, run_salt(), n));
    std::fs::create_dir_all(&dir).expect("create test temp dir");
    dir
}

fn align_up(v: u64, align: u64) -> u64 {
    debug_assert!(align.is_power_of_two() && align > 0);
    (v + align - 1) & !(align - 1)
}

fn write_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn write_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn write_gguf_string(out: &mut Vec<u8>, s: &str) {
    write_u64(out, s.len() as u64);
    out.extend_from_slice(s.as_bytes());
}

fn value_tag(v: &GgufValue) -> u32 {
    match v {
        GgufValue::U8(_) => 0,
        GgufValue::I8(_) => 1,
        GgufValue::U16(_) => 2,
        GgufValue::I16(_) => 3,
        GgufValue::U32(_) => 4,
        GgufValue::I32(_) => 5,
        GgufValue::F32(_) => 6,
        GgufValue::Bool(_) => 7,
        GgufValue::Str(_) => 8,
        GgufValue::Array(_) => 9,
        GgufValue::U64(_) => 10,
        GgufValue::I64(_) => 11,
        GgufValue::F64(_) => 12,
    }
}

fn write_gguf_value_body(out: &mut Vec<u8>, v: &GgufValue) {
    match v {
        GgufValue::U8(x) => out.push(*x),
        GgufValue::I8(x) => out.push(x.to_le_bytes()[0]),
        GgufValue::U16(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::I16(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::U32(x) => write_u32(out, *x),
        GgufValue::I32(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::F32(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::F64(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::U64(x) => write_u64(out, *x),
        GgufValue::I64(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::Bool(x) => out.push(u8::from(*x)),
        GgufValue::Str(s) => write_gguf_string(out, s),
        GgufValue::Array(items) => {
            write_u32(out, items.first().map(value_tag).unwrap_or(4));
            write_u64(out, items.len() as u64);
            for item in items {
                write_gguf_value_body(out, item);
            }
        }
    }
}

pub struct RawTensorSpec {
    pub name: String,
    pub dtype_code: u32,
    /// GGUF on-disk inner-most-first dims (parser reverses into logical shape).
    pub gguf_dims: Vec<u64>,
    pub bytes: Vec<u8>,
}

pub fn build_gguf_v3(
    alignment: u32,
    include_alignment_kv: bool,
    metadata: &[(&str, GgufValue)],
    tensors: &[RawTensorSpec],
) -> Vec<u8> {
    let mut header = Vec::new();
    header.extend_from_slice(b"GGUF");
    write_u32(&mut header, 3);
    write_u64(&mut header, tensors.len() as u64);
    let extra_kv = usize::from(include_alignment_kv);
    write_u64(&mut header, (metadata.len() + extra_kv) as u64);
    if include_alignment_kv {
        write_gguf_string(&mut header, "general.alignment");
        write_u32(&mut header, 4); // UINT32
        write_u32(&mut header, alignment);
    }
    for (k, v) in metadata {
        write_gguf_string(&mut header, k);
        write_u32(&mut header, value_tag(v));
        write_gguf_value_body(&mut header, v);
    }

    let layout_align = if alignment > 0 && alignment.is_power_of_two() {
        u64::from(alignment)
    } else {
        32u64
    };
    let mut running_offset = 0u64;
    let align64 = layout_align;
    for t in tensors {
        write_gguf_string(&mut header, &t.name);
        write_u32(&mut header, t.gguf_dims.len() as u32);
        for d in &t.gguf_dims {
            write_u64(&mut header, *d);
        }
        write_u32(&mut header, t.dtype_code);
        write_u64(&mut header, running_offset);
        running_offset = align_up(running_offset + t.bytes.len() as u64, align64);
    }

    let data_offset = align_up(header.len() as u64, layout_align) as usize;
    let mut out = header;
    out.resize(data_offset, 0);
    let mut cursor = data_offset;
    for t in tensors {
        out.resize(cursor, 0);
        out.extend_from_slice(&t.bytes);
        cursor = data_offset
            + align_up(
                u64::try_from(cursor - data_offset).expect("cursor") + t.bytes.len() as u64,
                align64,
            ) as usize;
    }
    out
}

pub fn write_bytes(path: &Path, bytes: &[u8]) -> PathBuf {
    let mut f = File::create(path).expect("create fixture file");
    f.write_all(bytes).expect("write fixture bytes");
    f.sync_all().expect("sync fixture bytes");
    path.to_path_buf()
}

pub fn write_safetensors_raw(
    path: &Path,
    entries: &[(String, &str, Vec<usize>, Vec<u8>)],
    metadata_json: Option<&str>,
    custom_overrides: Option<(&str, &str)>,
) -> PathBuf {
    let mut map = Map::new();
    let mut running = 0u64;
    let mut payload = Vec::new();
    for (name, dtype, shape, bytes) in entries {
        let start = running;
        let end = start + bytes.len() as u64;
        running = end;
        payload.extend_from_slice(bytes);
        if let Some((key, json_override)) = custom_overrides {
            if key == name {
                let patched: Value =
                    serde_json::from_str(json_override).expect("valid override json");
                map.insert(name.clone(), patched);
                continue;
            }
        }
        let mut e = Map::new();
        e.insert("dtype".into(), Value::String((*dtype).to_string()));
        e.insert(
            "shape".into(),
            Value::Array(shape.iter().map(|d| Value::from(*d as u64)).collect()),
        );
        e.insert(
            "data_offsets".into(),
            Value::Array(vec![Value::from(start), Value::from(end)]),
        );
        map.insert(name.clone(), Value::Object(e));
    }
    if let Some(meta) = metadata_json {
        map.insert(
            "__metadata__".into(),
            serde_json::from_str(meta).expect("meta json"),
        );
    }
    let header_json = serde_json::to_vec(&Value::Object(map)).expect("serialize st header");
    let mut out = Vec::with_capacity(8 + header_json.len() + payload.len());
    out.extend_from_slice(&(header_json.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_json);
    out.extend_from_slice(&payload);
    write_bytes(path, &out)
}

pub fn bytes_to_f32_vec(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

pub fn f32_to_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}
