//! Internal bounded reader helpers for GGUF scalar/array metadata values.

use std::io::{Read, Seek};

use crate::error::Result;
use crate::weights::common::{map_read_err, weights_err};

use super::types::{
    GgufValue, GGUF_MAX_ARRAY_DEPTH, GGUF_MAX_ARRAY_ELEMENTS, GGUF_MAX_STRING_BYTES,
};

pub(crate) fn read_u8<R: Read>(r: &mut R, ctx: &str) -> Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b).map_err(|e| map_read_err(e, ctx))?;
    Ok(b[0])
}

pub(crate) fn read_u16<R: Read>(r: &mut R, ctx: &str) -> Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b).map_err(|e| map_read_err(e, ctx))?;
    Ok(u16::from_le_bytes(b))
}

pub(crate) fn read_u32<R: Read>(r: &mut R, ctx: &str) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| map_read_err(e, ctx))?;
    Ok(u32::from_le_bytes(b))
}

pub(crate) fn read_u64<R: Read>(r: &mut R, ctx: &str) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|e| map_read_err(e, ctx))?;
    Ok(u64::from_le_bytes(b))
}

pub(super) fn read_string<R: Read + Seek>(r: &mut R, file_len: u64) -> Result<String> {
    let len = read_u64(r, "GGUF string length")?;
    if len > GGUF_MAX_STRING_BYTES {
        return Err(weights_err(format!(
            "GGUF string length {len} exceeds max {GGUF_MAX_STRING_BYTES}"
        )));
    }
    let pos = r.stream_position()?;
    let remaining = file_len.saturating_sub(pos);
    if len > remaining {
        return Err(weights_err(format!(
            "GGUF string length {len} exceeds remaining file bytes {remaining} (EOF)"
        )));
    }
    let n = usize::try_from(len).map_err(|_| weights_err("string length overflow"))?;
    let mut buf = vec![0u8; n];
    r.read_exact(&mut buf)
        .map_err(|e| map_read_err(e, "string bytes"))?;
    String::from_utf8(buf).map_err(|_| weights_err("invalid UTF-8 in GGUF string"))
}

fn fixed_size_bytes(tag: u32) -> u64 {
    match tag {
        0 | 1 | 7 => 1,
        2..=3 => 2,
        4..=6 => 4,
        10..=12 => 8,
        _ => 1, // STRING / ARRAY min size prefix heuristic handled via count bound
    }
}

pub(super) fn read_value_typed<R: Read + Seek>(
    r: &mut R,
    file_len: u64,
    tag: u32,
    depth: usize,
) -> Result<GgufValue> {
    if depth > GGUF_MAX_ARRAY_DEPTH {
        return Err(weights_err(format!(
            "metadata array depth {depth} exceeds max {GGUF_MAX_ARRAY_DEPTH}"
        )));
    }
    match tag {
        0 => Ok(GgufValue::U8(read_u8(r, "u8")?)),
        1 => Ok(GgufValue::I8(i8::from_le_bytes([read_u8(r, "i8")?]))),
        2 => Ok(GgufValue::U16(read_u16(r, "u16")?)),
        3 => Ok(GgufValue::I16(i16::from_le_bytes(
            read_u16(r, "i16")?.to_le_bytes(),
        ))),
        4 => Ok(GgufValue::U32(read_u32(r, "u32")?)),
        5 => Ok(GgufValue::I32(i32::from_le_bytes(
            read_u32(r, "i32")?.to_le_bytes(),
        ))),
        6 => Ok(GgufValue::F32(f32::from_le_bytes(
            read_u32(r, "f32")?.to_le_bytes(),
        ))),
        7 => match read_u8(r, "bool")? {
            0 => Ok(GgufValue::Bool(false)),
            1 => Ok(GgufValue::Bool(true)),
            other => Err(weights_err(format!("invalid GGUF bool byte {other}"))),
        },
        8 => Ok(GgufValue::Str(read_string(r, file_len)?)),
        9 => {
            let elem_tag = read_u32(r, "array element type")?;
            let count = read_u64(r, "array element count")?;
            if count > GGUF_MAX_ARRAY_ELEMENTS {
                return Err(weights_err(format!(
                    "array element count {count} exceeds max {GGUF_MAX_ARRAY_ELEMENTS}"
                )));
            }
            let pos_now = r.stream_position()?;
            let rem_now = file_len.saturating_sub(pos_now);
            let min_bytes = count
                .checked_mul(fixed_size_bytes(elem_tag))
                .ok_or_else(|| weights_err("array byte count overflow"))?;
            if min_bytes > rem_now {
                return Err(weights_err(format!(
                    "array element count {count} needs >= {min_bytes} bytes, only {rem_now} remaining (EOF)"
                )));
            }
            let cap = usize::try_from(count.min(65_536))
                .map_err(|_| weights_err("array capacity overflow"))?;
            let mut items = Vec::with_capacity(cap);
            let next_depth = depth
                .checked_add(1)
                .ok_or_else(|| weights_err("array depth overflow"))?;
            for _ in 0..count {
                items.push(read_value_typed(r, file_len, elem_tag, next_depth)?);
            }
            Ok(GgufValue::Array(items))
        }
        10 => Ok(GgufValue::U64(read_u64(r, "u64")?)),
        11 => Ok(GgufValue::I64(i64::from_le_bytes(
            read_u64(r, "i64")?.to_le_bytes(),
        ))),
        12 => Ok(GgufValue::F64(f64::from_le_bytes(
            read_u64(r, "f64")?.to_le_bytes(),
        ))),
        _ => Err(weights_err(format!(
            "unknown GGUF metadata value type {tag}"
        ))),
    }
}
