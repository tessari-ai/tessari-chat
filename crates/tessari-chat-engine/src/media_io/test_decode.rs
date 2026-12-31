//! Security and behavior tests for bounded image decoding (decompression bomb + alpha math).

use std::fs;
use std::io::Cursor;
use std::path::PathBuf;

use image::{DynamicImage, ImageFormat, Rgb, RgbaImage};
use png::{BitDepth, ColorType, Encoder};

use super::{decode_image_with_limits, decode_rgb_white_composited, rgba_to_white_rgb};
use crate::error::{Error, Result};

fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = 0u32.wrapping_sub(crc & 1);
            crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
        }
    }
    !crc
}

fn chunk_bytes(kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let mut body = Vec::with_capacity(4 + data.len());
    body.extend_from_slice(kind);
    body.extend_from_slice(data);
    out.extend_from_slice(&body);
    out.extend_from_slice(&crc32_ieee(&body).to_be_bytes());
    out
}

fn write_bomb_header_png(path: &PathBuf, width: u32, height: u32) -> Result<()> {
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    let mut bytes = b"\x89PNG\r\n\x1a\n".to_vec();
    bytes.extend_from_slice(&chunk_bytes(b"IHDR", &ihdr));
    // Minimal valid empty zlib stream + IEND (limits must refuse before any pixel allocation).
    let zdata = [0x78, 0x9cu8, 0x03, 0x00, 0x00, 0x00, 0x00, 0x01];
    bytes.extend_from_slice(&chunk_bytes(b"IDAT", &zdata));
    bytes.extend_from_slice(&chunk_bytes(b"IEND", &[]));
    fs::write(path, &bytes)?;
    Ok(())
}

#[test]
fn media_io_crc32_helper_matches_standard_vector() -> Result<()> {
    assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);
    assert_eq!(crc32_ieee(b""), 0);
    Ok(())
}

#[test]
fn media_io_hostile_png_header_100000x100000_refused_under_limits() -> Result<()> {
    let tmp = std::env::temp_dir().join(format!("te-bomb-{}.png", uuid::Uuid::new_v4()));
    write_bomb_header_png(&tmp, 100_000, 100_000)?;
    let meta_len = fs::metadata(&tmp)?.len();
    assert!(meta_len < 200, "crafted bomb file itself must be tiny");
    let res = decode_image_with_limits(&tmp, 16_384, 512 * 1024 * 1024);
    let _ = fs::remove_file(&tmp);
    assert!(
        matches!(res, Err(Error::Validation { .. })),
        "100000x100000 PNG must be refused with Error::Validation, got {res:?}"
    );
    Ok(())
}

#[test]
fn media_io_png_roundtrip_and_white_alpha_compositing_exact() -> Result<()> {
    let tmp = std::env::temp_dir().join(format!("te-rgb-{}.png", uuid::Uuid::new_v4()));
    let mut buf = Vec::new();
    {
        let mut enc = Encoder::new(&mut buf, 2, 1);
        enc.set_color(ColorType::Rgb);
        enc.set_depth(BitDepth::Eight);
        let mut writer = enc
            .write_header()
            .map_err(|e| Error::validation(format!("png header: {e}")))?;
        writer
            .write_image_data(&[10, 20, 30, 200, 150, 100])
            .map_err(|e| Error::validation(format!("png data: {e}")))?;
        writer
            .finish()
            .map_err(|e| Error::validation(format!("png finish: {e}")))?;
    }
    fs::write(&tmp, &buf)?;
    let rgb = decode_rgb_white_composited(&tmp)?;
    let _ = fs::remove_file(&tmp);
    assert_eq!(rgb.dimensions(), (2, 1));
    assert_eq!(rgb.get_pixel(0, 0), &Rgb([10, 20, 30]));
    assert_eq!(rgb.get_pixel(1, 0), &Rgb([200, 150, 100]));

    let mut rgba = RgbaImage::new(3, 1);
    rgba.put_pixel(0, 0, image::Rgba([100, 50, 0, 0])); // transparent -> white
    rgba.put_pixel(1, 0, image::Rgba([10, 20, 30, 255])); // opaque -> unchanged
    rgba.put_pixel(2, 0, image::Rgba([0, 0, 0, 128])); // half alpha black over white -> 127 or 128 per formula
    let flat = rgba_to_white_rgb(&rgba)?;
    assert_eq!(flat.get_pixel(0, 0), &Rgb([255, 255, 255]));
    assert_eq!(flat.get_pixel(1, 0), &Rgb([10, 20, 30]));
    let p2 = flat.get_pixel(2, 0);
    assert!(
        p2[0] == 127 || p2[0] == 128,
        "half-alpha blend got {:?}",
        p2
    );

    // Also verify DynamicImage PNG reader path roundtrip through cursor encoding differs from bomb.
    let mut c = Cursor::new(Vec::new());
    DynamicImage::ImageRgb8(rgb.clone())
        .write_to(&mut c, ImageFormat::Png)
        .map_err(|e| Error::validation(format!("dynamic encode: {e}")))?;
    assert!(c.get_ref().len() > 30);
    Ok(())
}
