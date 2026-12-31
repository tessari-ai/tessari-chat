//! PNG recipe store: temporary-file plus rename writes, `tEXt` chunks, 256px thumb and JSON sidecar.

use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, BufWriter, Cursor, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use image::{DynamicImage, RgbImage};

use crate::error::{Error, Result};

use super::recipe::ImageRecipe;

const MAX_CHUNK_BYTES: u32 = 64 * 1024 * 1024;
const PNG_SIG: &[u8; 8] = b"\x89PNG\r\n\x1a\n";

/// Paths written by `save_recipe_png` (each renamed from a temporary file in `output_dir`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SavedPngPaths {
    /// Path to the saved main PNG file.
    pub png_path: PathBuf,
    /// Path to the saved thumbnail PNG file.
    pub thumb_path: PathBuf,
    /// Path to the JSON sidecar recipe file.
    pub recipe_path: PathBuf,
}

/// Standard reflected IEEE CRC-32 (`0xEDB88320`, initial and final XOR all-ones).
pub(crate) fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
        }
    }
    !crc
}

fn build_text_chunk(keyword: &str, text: &str) -> Result<Vec<u8>> {
    if keyword.is_empty() || keyword.len() > 79 || !keyword.is_ascii() {
        return Err(Error::validation("tEXt keyword must be 1..=79 ASCII bytes"));
    }
    let mut body = Vec::with_capacity(keyword.len().saturating_add(1).saturating_add(text.len()));
    body.extend_from_slice(keyword.as_bytes());
    body.push(0);
    body.extend_from_slice(text.as_bytes());
    let mut type_and_data = Vec::with_capacity(body.len().saturating_add(4));
    type_and_data.extend_from_slice(b"tEXt");
    type_and_data.extend_from_slice(&body);
    let len = u32::try_from(body.len()).map_err(|_| Error::validation("tEXt chunk too large"))?;
    let mut out = Vec::with_capacity(type_and_data.len().saturating_add(8));
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(&type_and_data);
    out.extend_from_slice(&crc32_ieee(&type_and_data).to_be_bytes());
    Ok(out)
}

fn encode_plain_png(rgb: &RgbImage) -> Result<Vec<u8>> {
    let (w, h) = rgb.dimensions();
    if w == 0 || h == 0 {
        return Err(Error::validation("refusing to encode 0-sized PNG image"));
    }
    let mut cursor = Cursor::new(Vec::new());
    {
        let mut enc = png::Encoder::new(&mut cursor, w, h);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc
            .write_header()
            .map_err(|e| Error::validation(format!("png write_header failed: {e}")))?;
        writer
            .write_image_data(rgb.as_raw())
            .map_err(|e| Error::validation(format!("png write_image_data failed: {e}")))?;
        writer
            .finish()
            .map_err(|e| Error::validation(format!("png finish failed: {e}")))?;
    }
    Ok(cursor.into_inner())
}

/// Encode RGB pixels and insert UTF-8 `tEXt` chunks between `IHDR` and `IDAT` with valid CRC32.
/// UTF-8 payload keeps non-ASCII prompts and recipe strings byte-exact.
fn encode_png_with_recipe(
    rgb: &RgbImage,
    recipe_json: &str,
    parameters_text: &str,
) -> Result<Vec<u8>> {
    let base = encode_plain_png(rgb)?;
    if base.len() < 33 || &base[..8] != PNG_SIG || &base[12..16] != b"IHDR" {
        return Err(Error::validation("png encoder output missing IHDR header"));
    }
    let ihdr_len = usize::try_from(u32::from_be_bytes([base[8], base[9], base[10], base[11]]))
        .map_err(|_| Error::validation("IHDR length conversion failed"))?;
    let after_ihdr = 8usize
        .checked_add(12)
        .and_then(|v| v.checked_add(ihdr_len))
        .ok_or_else(|| Error::validation("IHDR end offset overflow"))?;
    if after_ihdr > base.len() {
        return Err(Error::validation("IHDR chunk extends past encoded PNG"));
    }
    let t_recipe = build_text_chunk("tessari", recipe_json)?;
    let t_params = build_text_chunk("parameters", parameters_text)?;
    let cap = base
        .len()
        .checked_add(t_recipe.len())
        .and_then(|v| v.checked_add(t_params.len()))
        .ok_or_else(|| Error::validation("PNG output capacity overflow"))?;
    let mut out = Vec::with_capacity(cap);
    out.extend_from_slice(&base[..after_ihdr]);
    out.extend_from_slice(&t_recipe);
    out.extend_from_slice(&t_params);
    out.extend_from_slice(&base[after_ihdr..]);
    Ok(out)
}

fn safe_job_component(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        "frame".to_string()
    } else {
        out
    }
}

fn atomic_write_bytes(dir: &Path, final_path: &Path, bytes: &[u8]) -> Result<()> {
    let tmp_name = format!(".tmp-{}-write.png", uuid::Uuid::new_v4());
    let tmp_path = dir.join(tmp_name);
    let write_result = (|| -> Result<()> {
        let f = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)?;
        let mut w = BufWriter::new(f);
        w.write_all(bytes)?;
        w.flush()?;
        w.get_ref().sync_all()?;
        drop(w);
        fs::rename(&tmp_path, final_path)?;
        Ok(())
    })();
    if write_result.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    write_result
}

fn ensure_private_dir(dir: &Path) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        let mut b = fs::DirBuilder::new();
        b.recursive(true).mode(0o700).create(dir)?;
    }
    #[cfg(not(unix))]
    fs::create_dir_all(dir)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(dir, fs::Permissions::from_mode(0o700))?;
    }
    Ok(())
}

/// Write PNG pixels with embedded `tessari` + `parameters` `tEXt`, 256px `.thumb.png` and JSON sidecar.
/// Every file is written to a temporary name in `output_dir`, flushed to disk and renamed.
pub fn save_recipe_png(
    rgb: &RgbImage,
    recipe: &ImageRecipe,
    output_dir: &Path,
) -> Result<SavedPngPaths> {
    ensure_private_dir(output_dir)?;
    let canon_dir = output_dir.canonicalize()?;
    let stem = format!(
        "job-{}-{}",
        safe_job_component(&recipe.job_id),
        recipe.index_in_batch
    );
    let png_path = canon_dir.join(format!("{stem}.png"));
    let thumb_path = canon_dir.join(format!("{stem}.thumb.png"));
    let recipe_path = canon_dir.join(format!("{stem}.json"));

    let recipe_json = serde_json::to_string(recipe)
        .map_err(|e| Error::validation(format!("recipe JSON encode failed: {e}")))?;
    let png_bytes = encode_png_with_recipe(rgb, &recipe_json, &recipe.a1111_parameters())?;
    let thumb_img = DynamicImage::ImageRgb8(rgb.clone()).thumbnail(256, 256);
    let thumb_bytes = encode_plain_png(&thumb_img.to_rgb8())?;
    let sidecar_bytes = serde_json::to_vec_pretty(recipe)
        .map_err(|e| Error::validation(format!("sidecar JSON encode failed: {e}")))?;

    atomic_write_bytes(&canon_dir, &thumb_path, &thumb_bytes)?;
    atomic_write_bytes(&canon_dir, &recipe_path, &sidecar_bytes)?;
    atomic_write_bytes(&canon_dir, &png_path, &png_bytes)?;

    Ok(SavedPngPaths {
        png_path,
        thumb_path,
        recipe_path,
    })
}

/// Read `tessari` `tEXt` UTF-8 recipe from PNG via bounded streaming chunk walk (read-only).
pub fn read_recipe_png(path: &Path) -> Result<Option<ImageRecipe>> {
    let file = File::open(path)?;
    let mut r = BufReader::new(file);
    let mut sig = [0u8; 8];
    r.read_exact(&mut sig)?;
    if &sig != PNG_SIG {
        return Err(Error::validation("file is not a PNG (bad signature)"));
    }
    loop {
        let mut hdr = [0u8; 8];
        r.read_exact(&mut hdr)?;
        let len = u32::from_be_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
        if len > MAX_CHUNK_BYTES {
            return Err(Error::validation(format!(
                "PNG chunk length {len} exceeds {MAX_CHUNK_BYTES} byte cap"
            )));
        }
        let ctype = &hdr[4..8];
        if ctype == b"IEND" {
            return Ok(None);
        }
        if ctype == b"tEXt" {
            let n =
                usize::try_from(len).map_err(|_| Error::validation("chunk len usize overflow"))?;
            let mut data = vec![0u8; n];
            r.read_exact(&mut data)?;
            let _crc_skip = r.seek(SeekFrom::Current(4))?;
            if let Some(nul) = data.iter().position(|&b| b == 0) {
                if &data[..nul] == b"tessari" {
                    let text = std::str::from_utf8(&data[nul.saturating_add(1)..])
                        .map_err(|e| Error::validation(format!("tessari chunk not UTF-8: {e}")))?;
                    let recipe: ImageRecipe = serde_json::from_str(text).map_err(|e| {
                        Error::validation(format!("tessari recipe JSON invalid: {e}"))
                    })?;
                    return Ok(Some(recipe));
                }
            }
        } else {
            let skip = len
                .checked_add(4)
                .ok_or_else(|| Error::validation("chunk skip overflow"))?;
            let _new_pos = r.seek(SeekFrom::Current(i64::from(skip)))?;
        }
    }
}
