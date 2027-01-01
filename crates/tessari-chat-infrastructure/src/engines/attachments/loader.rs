//! Off-thread attachment loader producing typed `PreparedAttachment` entries.

use std::collections::{BTreeMap, HashMap};
use std::io::Read;
use std::path::Path;
use std::sync::{Mutex, OnceLock};

use tessari_chat_core::engines::PreparedAttachment;

/// Per-file inline UTF-8 text byte cap.
pub const MAX_TEXT_FILE_BYTES: usize = 128 * 1024;
/// Total inline UTF-8 text byte cap across one prepared attachment batch.
pub const MAX_TOTAL_INLINE_TEXT_BYTES: usize = 256 * 1024;

pub const MAX_IMAGE_BYTES: u64 = 20_971_520;
pub const MAX_IMAGE_DIMENSION: u32 = 8_192;
pub const MAX_IMAGE_PIXELS: u64 = 64_000_000;

const PNG_SIG: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];
const JPEG_SIG: [u8; 3] = [255, 216, 255];

pub fn node_extname(path: &str) -> String {
    let name = path.rsplit('/').next().unwrap_or(path);
    match name.rfind('.') {
        Some(idx) if idx > 0 => name[idx..].to_ascii_lowercase(),
        _ => String::new(),
    }
}

pub fn media_type_for_extension(ext: &str) -> Option<&'static str> {
    match ext {
        ".png" => Some("image/png"),
        ".jpg" | ".jpeg" => Some("image/jpeg"),
        ".webp" => Some("image/webp"),
        ".gif" => Some("image/gif"),
        _ => None,
    }
}

pub fn sniff_image_media_type(data: &[u8]) -> Option<&'static str> {
    if data.starts_with(&PNG_SIG) {
        return Some("image/png");
    }
    if data.starts_with(&JPEG_SIG) {
        return Some("image/jpeg");
    }
    if data.starts_with(b"GIF87a") || data.starts_with(b"GIF89a") {
        return Some("image/gif");
    }
    if data.len() >= 12 && data.starts_with(b"RIFF") && &data[8..12] == b"WEBP" {
        return Some("image/webp");
    }
    None
}

fn be_u16(b: &[u8]) -> u16 {
    u16::from_be_bytes([b[0], b[1]])
}

pub fn image_dimensions(data: &[u8], media_type: &str) -> Option<(u32, u32)> {
    let (w, h) = match media_type {
        "image/png" => {
            if data.len() < 24 || &data[12..16] != b"IHDR" {
                return None;
            }
            (
                u32::from_be_bytes([data[16], data[17], data[18], data[19]]),
                u32::from_be_bytes([data[20], data[21], data[22], data[23]]),
            )
        }
        "image/gif" => {
            if data.len() < 10 {
                return None;
            }
            (
                u32::from(u16::from_le_bytes([data[6], data[7]])),
                u32::from(u16::from_le_bytes([data[8], data[9]])),
            )
        }
        "image/jpeg" => {
            let mut pos = 2usize;
            loop {
                while pos < data.len() && data[pos] == 0xFF {
                    pos += 1;
                }
                if pos >= data.len() {
                    return None;
                }
                let marker = data[pos];
                pos += 1;
                if marker == 0xD8 || marker == 0x01 || (0xD0..=0xD7).contains(&marker) {
                    continue;
                }
                if marker == 0xD9 || pos + 2 > data.len() {
                    return None;
                }
                let seg_len = usize::from(be_u16(&data[pos..pos + 2]));
                if seg_len < 2 || pos + seg_len > data.len() {
                    return None;
                }
                let is_sof = matches!(
                    marker,
                    0xC0..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF
                );
                if is_sof {
                    if seg_len < 7 {
                        return None;
                    }
                    let h = u32::from(be_u16(&data[pos + 3..pos + 5]));
                    let w = u32::from(be_u16(&data[pos + 5..pos + 7]));
                    return (w > 0 && h > 0).then_some((w, h));
                }
                pos += seg_len;
            }
        }
        "image/webp" => {
            if data.len() < 16 || &data[12..16] != b"VP8X" {
                return webp_simple_dimensions(data);
            }
            if data.len() < 30 {
                return None;
            }
            let w1 = u32::from(data[24]) | (u32::from(data[25]) << 8) | (u32::from(data[26]) << 16);
            let h1 = u32::from(data[27]) | (u32::from(data[28]) << 8) | (u32::from(data[29]) << 16);
            (w1.saturating_add(1), h1.saturating_add(1))
        }
        _ => return None,
    };
    (w > 0 && h > 0).then_some((w, h))
}

fn webp_simple_dimensions(data: &[u8]) -> Option<(u32, u32)> {
    if data.len() < 30 || &data[12..16] != b"VP8 " && &data[12..16] != b"VP8L" {
        return None;
    }
    if &data[12..16] == b"VP8 " {
        if data[23] != 0x9D || data[24] != 0x01 || data[25] != 0x2A {
            return None;
        }
        let w = u32::from(u16::from_le_bytes([data[26], data[27]]) & 0x3FFF);
        let h = u32::from(u16::from_le_bytes([data[28], data[29]]) & 0x3FFF);
        (w > 0 && h > 0).then_some((w, h))
    } else {
        if data[20] != 0x2F || data.len() < 25 {
            return None;
        }
        let bits = u32::from_le_bytes([data[21], data[22], data[23], data[24]]);
        let w = (bits & 0x3FFF).saturating_add(1);
        let h = ((bits >> 14) & 0x3FFF).saturating_add(1);
        Some((w, h))
    }
}

pub fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    let mut i = 0usize;
    while i < input.len() {
        let b0 = input[i];
        let b1 = input.get(i + 1).copied();
        let b2 = input.get(i + 2).copied();
        let triple =
            (u32::from(b0) << 16) | (u32::from(b1.unwrap_or(0)) << 8) | u32::from(b2.unwrap_or(0));
        let i0 = usize::try_from((triple >> 18) & 0x3F).unwrap_or(0);
        let i1 = usize::try_from((triple >> 12) & 0x3F).unwrap_or(0);
        out.push(char::from(TABLE[i0]));
        out.push(char::from(TABLE[i1]));
        match (b1, b2) {
            (Some(_), Some(_)) => {
                let i2 = usize::try_from((triple >> 6) & 0x3F).unwrap_or(0);
                let i3 = usize::try_from(triple & 0x3F).unwrap_or(0);
                out.push(char::from(TABLE[i2]));
                out.push(char::from(TABLE[i3]));
            }
            (Some(_), None) => {
                let i2 = usize::try_from((triple >> 6) & 0x3F).unwrap_or(0);
                out.push(char::from(TABLE[i2]));
                out.push('=');
            }
            (None, _) => {
                out.push('=');
                out.push('=');
            }
        }
        i += 3;
    }
    out
}

/// Validates PNG/JPEG/WebP/GIF magic + dimensions + limits with the exact `read_image` contract.
pub fn validate_image_bytes(
    display: &str,
    extension: &str,
    bytes: &[u8],
) -> Result<(&'static str, u32, u32), String> {
    let declared = media_type_for_extension(extension);
    let sniffed = sniff_image_media_type(bytes);
    let media_type = match (declared, sniffed) {
        (Some(d), Some(s)) => {
            if d != s {
                return Err(format!(
                    "cannot read \"{display}\": the {extension} extension declares {d}, but the bytes use a different image format; rename the file to match its actual format if it is PNG/JPEG/WebP/GIF, or convert it to one of those formats"
                ));
            }
            d
        }
        (Some(_), None) => {
            return Err(format!(
                "cannot read \"{display}\": the bytes do not decode as a supported PNG/JPEG/WebP/GIF image; the file may be truncated or corrupt"
            ));
        }
        (None, Some(s)) => s,
        (None, None) => {
            return Err(format!(
                "cannot read \"{display}\": the file content is not a supported image format; read_image accepts PNG/JPEG/WebP/GIF"
            ));
        }
    };

    let Some((w, h)) = image_dimensions(bytes, media_type) else {
        return Err(format!(
            "cannot read \"{display}\": the bytes do not decode as a supported PNG/JPEG/WebP/GIF image; the file may be truncated or corrupt"
        ));
    };
    if w > MAX_IMAGE_DIMENSION || h > MAX_IMAGE_DIMENSION {
        return Err(format!(
            "cannot read \"{display}\": at least one image side exceeds the {MAX_IMAGE_DIMENSION}px limit; downscale the image and read the smaller copy"
        ));
    }
    let pixels = u64::from(w).saturating_mul(u64::from(h));
    if pixels > MAX_IMAGE_PIXELS {
        return Err(format!(
            "cannot read \"{display}\": the image exceeds the {MAX_IMAGE_PIXELS}-pixel decoded-size limit; downscale the image and read the smaller copy"
        ));
    }
    Ok((media_type, w, h))
}

fn is_secret_like_path(raw: &str) -> bool {
    let normalized = raw.replace('\\', "/").to_ascii_lowercase();
    for part in normalized.split('/') {
        if part == ".ssh" || part == ".env" || part.starts_with(".env.") {
            return true;
        }
        if part.starts_with("id_rsa") {
            return true;
        }
        if let Some((_, ext)) = part.rsplit_once('.') {
            if matches!(ext, "pem" | "key" | "p12" | "pfx") {
                return true;
            }
        }
    }
    false
}

fn read_capped(path: &Path, cap: usize) -> std::io::Result<Vec<u8>> {
    let mut f = std::fs::File::open(path)?;
    let limit = u64::try_from(cap).unwrap_or(u64::MAX).saturating_add(1);
    let mut buf = Vec::with_capacity(cap.min(16 * 1024));
    f.by_ref().take(limit).read_to_end(&mut buf)?;
    Ok(buf)
}

const MAX_SESSION_ATTACHMENT_CACHE: usize = 128;

// Mutex<HashMap> over DashMap: no dashmap dep in this crate (Cargo.toml frozen);
// critical section is pure in-memory get/clone or insert, never over disk I/O or `.await`.
fn session_attachment_cache() -> &'static Mutex<HashMap<String, PreparedAttachment>> {
    static CACHE: OnceLock<Mutex<HashMap<String, PreparedAttachment>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn cached_attachment(raw_path: &str) -> Option<PreparedAttachment> {
    if is_secret_like_path(raw_path) {
        return None;
    }
    session_attachment_cache()
        .lock()
        .ok()
        .and_then(|map| map.get(raw_path).cloned())
}

fn cache_prepared_attachment(raw_path: &str, entry: &PreparedAttachment) {
    if entry.image_data_url.is_none() && entry.text_content.is_none() {
        return;
    }
    if let Ok(mut map) = session_attachment_cache().lock() {
        if map.len() >= MAX_SESSION_ATTACHMENT_CACHE {
            map.clear();
        }
        map.insert(raw_path.to_string(), entry.clone());
    }
}

/// Prepares every unique attachment path once on a blocking worker.
pub fn prepare_attachments_blocking(paths: &[String]) -> BTreeMap<String, PreparedAttachment> {
    let mut out: BTreeMap<String, PreparedAttachment> = BTreeMap::new();
    let mut text_budget = MAX_TOTAL_INLINE_TEXT_BYTES;

    for raw_path in paths {
        if out.contains_key(raw_path) {
            continue;
        }
        if let Some(cached) = cached_attachment(raw_path) {
            if let Some(tc) = cached.text_content.as_ref() {
                if text_budget == 0 {
                    let mut budget_entry = cached;
                    budget_entry.text_content = None;
                    budget_entry.detail = format!(
                        "inline text budget ({MAX_TOTAL_INLINE_TEXT_BYTES} bytes) exhausted; path kept"
                    );
                    out.insert(raw_path.clone(), budget_entry);
                    continue;
                }
                text_budget = text_budget.saturating_sub(tc.len());
            }
            out.insert(raw_path.clone(), cached);
            continue;
        }
        let mut entry = PreparedAttachment {
            path: raw_path.clone(),
            image_data_url: None,
            mime_type: None,
            text_content: None,
            detail: String::new(),
        };
        let path = Path::new(raw_path);
        let meta = match std::fs::metadata(path) {
            Ok(m) => m,
            Err(e) => {
                entry.detail = format!("unreadable or missing (path kept): {e}");
                out.insert(raw_path.clone(), entry);
                continue;
            }
        };
        if !meta.is_file() {
            entry.detail = "not a regular file (directory or special entry; path kept)".to_string();
            out.insert(raw_path.clone(), entry);
            continue;
        }
        if is_secret_like_path(raw_path) {
            entry.detail =
                "secret-like file name (.env/.ssh/key material); content never inlined (path kept)"
                    .to_string();
            out.insert(raw_path.clone(), entry);
            continue;
        }

        let ext = node_extname(raw_path);
        if media_type_for_extension(&ext).is_some() {
            if meta.len() > MAX_IMAGE_BYTES {
                entry.detail = format!(
                    "image exceeds {MAX_IMAGE_BYTES}-byte limit ({} bytes); not inlined",
                    meta.len()
                );
            } else {
                match std::fs::read(path) {
                    Ok(bytes) => match validate_image_bytes(raw_path, &ext, &bytes) {
                        Ok((mime, w, h)) => {
                            entry.detail =
                                format!("{mime} image, {w}x{h} px, {} bytes", bytes.len());
                            entry.image_data_url =
                                Some(format!("data:{mime};base64,{}", base64_encode(&bytes)));
                            entry.mime_type = Some(mime.to_string());
                        }
                        Err(reason) => {
                            entry.detail = reason;
                        }
                    },
                    Err(e) => {
                        entry.detail = format!("image file read failed: {e}");
                    }
                }
            }
            cache_prepared_attachment(raw_path, &entry);
            out.insert(raw_path.clone(), entry);
            continue;
        }

        if text_budget == 0 {
            entry.detail = format!(
                "inline text budget ({MAX_TOTAL_INLINE_TEXT_BYTES} bytes) exhausted; path kept ({})",
                meta.len()
            );
            out.insert(raw_path.clone(), entry);
            continue;
        }
        let per_file_cap = MAX_TEXT_FILE_BYTES.min(text_budget);
        match read_capped(path, per_file_cap) {
            Ok(buf) => {
                let check_len = buf.len().min(per_file_cap);
                let valid = match std::str::from_utf8(&buf[..check_len]) {
                    Ok(s) => s.len(),
                    Err(e) if e.error_len().is_none() => e.valid_up_to(),
                    Err(_) => {
                        entry.detail = format!(
                            "binary/non-UTF-8 file ({} bytes); content not inlined (path kept)",
                            meta.len()
                        );
                        out.insert(raw_path.clone(), entry);
                        continue;
                    }
                };
                let text = String::from_utf8_lossy(&buf[..valid]).into_owned();
                text_budget = text_budget.saturating_sub(text.len());
                entry.detail = if meta.len() > u64::try_from(valid).unwrap_or(u64::MAX) {
                    format!(
                        "text file truncated: showing first {valid} of {} bytes",
                        meta.len()
                    )
                } else {
                    format!("text file, {} bytes", meta.len())
                };
                entry.text_content = Some(text);
            }
            Err(e) => {
                entry.detail = format!("file read failed: {e}");
            }
        }
        cache_prepared_attachment(raw_path, &entry);
        out.insert(raw_path.clone(), entry);
    }

    out
}
