//! Unit tests for PNG `tEXt` recipe roundtrip, foreign PNGs, thumbs, perms, names and chunk bounds.

use std::io::Cursor;
use std::path::{Path, PathBuf};

use image::{Rgb, RgbImage};

use super::png_store::crc32_ieee;
use super::test_recipe::sample_recipe;
use super::{decode_image_bounded, read_recipe_png, save_recipe_png};
use crate::error::{Error, Result};

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new() -> Result<Self> {
        let base = std::env::temp_dir().join(format!("tessari-png-store-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&base)?;
        Ok(Self { path: base })
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn assert_same_rgb(a: &RgbImage, b: &RgbImage) -> Result<()> {
    assert_eq!(a.dimensions(), b.dimensions(), "RGB dimensions mismatch");
    assert_eq!(a.as_raw(), b.as_raw(), "RGB pixel bytes not identical");
    Ok(())
}

#[test]
fn png_store_rgb_roundtrip_and_both_t_ext_chunks_with_crc_decoder() -> Result<()> {
    let tmp = TempDir::new()?;
    let out_dir = tmp.path.join("gallery");
    let mut src = RgbImage::new(96, 64);
    for (x, y, p) in src.enumerate_pixels_mut() {
        let r = u8::try_from(x % 251).map_err(|_| Error::validation("x u8"))?;
        let g = u8::try_from(y % 251).map_err(|_| Error::validation("y u8"))?;
        let b = u8::try_from((x + y) % 251).map_err(|_| Error::validation("xy u8"))?;
        *p = Rgb([r, g, b]);
    }
    let r = sample_recipe("Красный автомобиль у моря, закат", "batch-uuid-0");
    let saved = save_recipe_png(&src, &r, &out_dir)?;
    assert!(
        saved.png_path.is_file(),
        "PNG must exist at {:?}",
        saved.png_path
    );
    assert!(saved.thumb_path.is_file(), "thumb PNG must exist");
    assert!(
        saved.recipe_path.is_file(),
        "recipe JSON sidecar must exist"
    );

    let decoded = decode_image_bounded(&saved.png_path)?;
    assert_same_rgb(&src, &decoded.to_rgb8())?;

    let raw = std::fs::read(&saved.png_path)?;
    let mut dec = png::Decoder::new(Cursor::new(raw));
    dec.set_transformations(png::Transformations::IDENTITY);
    let reader = dec
        .read_info()
        .map_err(|e| Error::validation(format!("png reader failed CRC/info: {e}")))?;
    let kws: Vec<&str> = reader
        .info()
        .uncompressed_latin1_text
        .iter()
        .map(|c| c.keyword.as_str())
        .collect();
    assert!(
        kws.contains(&"tessari"),
        "tessari tEXt chunk missing (keywords={kws:?})"
    );
    assert!(
        kws.contains(&"parameters"),
        "parameters tEXt chunk missing (keywords={kws:?})"
    );

    let read_back = read_recipe_png(&saved.png_path)?;
    assert_eq!(
        read_back,
        Some(r),
        "recipe read back from PNG must equal exact recipe incl. Cyrillic"
    );

    let side_json = std::fs::read_to_string(&saved.recipe_path)
        .map_err(|e| Error::validation(format!("read sidecar: {e}")))?;
    let from_json: crate::media_io::ImageRecipe = serde_json::from_str(&side_json)
        .map_err(|e| Error::validation(format!("sidecar parse: {e}")))?;
    assert_eq!(from_json.full_prompt, "Красный автомобиль у моря, закат");
    Ok(())
}

#[test]
fn png_store_foreign_png_returns_none_bytes_unchanged_and_own_png_found() -> Result<()> {
    let tmp = TempDir::new()?;
    let foreign_path = tmp.path.join("foreign.png");
    let mut fimg = RgbImage::new(32, 32);
    for p in fimg.pixels_mut() {
        *p = Rgb([12, 200, 77]);
    }
    fimg.save(&foreign_path)
        .map_err(|e| Error::validation(format!("write foreign png: {e}")))?;
    let before_bytes = std::fs::read(&foreign_path)?;

    assert_eq!(
        read_recipe_png(&foreign_path)?,
        None,
        "foreign PNG without tessari chunk must return Ok(None)"
    );
    let after_bytes = std::fs::read(&foreign_path)?;
    assert_eq!(
        before_bytes, after_bytes,
        "foreign PNG bytes must remain byte-identical"
    );

    let own_r = sample_recipe("собственная картинка", "own-1");
    let saved = save_recipe_png(&fimg, &own_r, &tmp.path)?;
    assert_eq!(read_recipe_png(&saved.png_path)?, Some(own_r));
    assert_eq!(read_recipe_png(&foreign_path)?, None);
    Ok(())
}

#[test]
fn png_store_thumb_max_256_private_dir_safe_name_and_no_tmp_leftovers() -> Result<()> {
    let tmp = TempDir::new()?;
    let out_dir = tmp.path.join("fresh-out");
    let src = RgbImage::from_pixel(1024, 768, Rgb([50, 60, 70]));
    let mut r = sample_recipe("../../etc/passwd", "../../evil job/id");
    r.full_prompt = "../../etc/passwd".to_string();
    let saved = save_recipe_png(&src, &r, &out_dir)?;

    assert!(
        out_dir.is_dir(),
        "output_dir must be created by save_recipe_png"
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&out_dir)?.permissions().mode() & 0o777;
        assert_eq!(
            mode, 0o700,
            "output_dir unix mode must be 0o700, got {mode:o}"
        );
    }
    let thumb = image::open(&saved.thumb_path)
        .map_err(|e| Error::validation(format!("open thumb: {e}")))?;
    assert!(
        thumb.width() <= 256 && thumb.height() <= 256,
        "thumb dims {:?} exceed 256 max side",
        (thumb.width(), thumb.height())
    );
    assert!(thumb.width() > 0 && thumb.height() > 0);

    let fname = saved
        .png_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    assert!(
        !fname.contains('/') && !fname.contains(".."),
        "unsafe filename {fname}"
    );
    assert!(
        !fname.contains("etc/passwd"),
        "prompt text must never appear in filename"
    );
    let canon_parent = saved
        .png_path
        .parent()
        .ok_or_else(|| Error::validation("png has no parent"))?
        .canonicalize()?;
    assert_eq!(canon_parent, out_dir.canonicalize()?);
    let leftovers = count_tmp_in(&out_dir)?;
    assert_eq!(leftovers, 0, "no .tmp-* files left after success");
    Ok(())
}

fn count_tmp_in(dir: &Path) -> Result<usize> {
    let mut n = 0usize;
    for entry in std::fs::read_dir(dir)? {
        let p = entry?.path();
        if p.file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|s| s.contains(".tmp-"))
        {
            n = n.saturating_add(1);
        }
    }
    Ok(n)
}

#[test]
fn png_store_crc32_known_vector_and_structural_png_validity() -> Result<()> {
    assert_eq!(
        crc32_ieee(b"123456789"),
        0xCBF4_3926,
        "standard IEEE CRC-32 check vector"
    );
    assert_eq!(crc32_ieee(b""), 0);

    let tmp = TempDir::new()?;
    let src = RgbImage::from_pixel(16, 16, Rgb([1, 2, 3]));
    let r = sample_recipe("test", "crc-job");
    let saved = save_recipe_png(&src, &r, &tmp.path)?;
    let raw = std::fs::read(&saved.png_path)?;
    let mut reader = png::Decoder::new(Cursor::new(raw))
        .read_info()
        .map_err(|e| Error::validation(format!("png read_info: {e}")))?;
    let out_sz = reader
        .output_buffer_size()
        .ok_or_else(|| Error::validation("png output buffer size limit exceeded"))?;
    let mut buf = vec![0u8; out_sz];
    let info = reader
        .next_frame(&mut buf)
        .map_err(|e| Error::validation(format!("png next_frame: {e}")))?;
    assert_eq!((info.width, info.height), (16, 16));
    Ok(())
}

#[test]
fn png_store_read_recipe_refuses_oversized_or_truncated_chunk_before_alloc() -> Result<()> {
    let tmp = TempDir::new()?;
    let bad_len = tmp.path.join("bad-len.png");
    let mut bytes = b"\x89PNG\r\n\x1a\n".to_vec();
    bytes.extend_from_slice(&0x2000_0000u32.to_be_bytes());
    bytes.extend_from_slice(b"tEXt");
    std::fs::write(&bad_len, &bytes)?;
    let res = read_recipe_png(&bad_len);
    assert!(
        res.is_err(),
        "oversized chunk header must be refused before allocation"
    );

    let trunc = tmp.path.join("trunc.png");
    let mut tbytes = b"\x89PNG\r\n\x1a\n".to_vec();
    tbytes.extend_from_slice(&100u32.to_be_bytes());
    tbytes.extend_from_slice(b"tEXt");
    tbytes.extend_from_slice(&[0u8; 4]);
    std::fs::write(&trunc, &tbytes)?;
    assert!(
        read_recipe_png(&trunc).is_err(),
        "truncated chunk body must be refused"
    );
    Ok(())
}
