//! Condition image resizing/cropping and VAE latent tensor packing helpers.

use std::path::Path;

use candle_core::{DType, Device, Tensor};
use image::RgbImage;
use num_traits::ToPrimitive;

use crate::error::{Error, Result};
use crate::families::image::qwen_te::py_round_ties_even;

use super::request::PhotoFrameSpec;

/// Compute `(width, height)` from target pixel area and aspect ratio (`round(v/32)*32` ties-even).
pub fn calculate_condition_dims(target_area: u64, ratio: f64) -> Result<(u32, u32)> {
    if target_area == 0 || !ratio.is_finite() || ratio <= 0.0 {
        return Err(Error::validation(
            "target_area > 0 and positive finite ratio required",
        ));
    }
    let area_f = target_area
        .to_f64()
        .ok_or_else(|| Error::validation("target_area to f64"))?;
    let w = (area_f * ratio).sqrt();
    let h = w / ratio;
    let wb = py_round_ties_even(w / 32.0) * 32.0;
    let hb = py_round_ties_even(h / 32.0) * 32.0;
    let wu = wb
        .to_u32()
        .filter(|&v| v >= 32)
        .ok_or_else(|| Error::validation("condition width rounded below 32 or out of u32 range"))?;
    let hu = hb.to_u32().filter(|&v| v >= 32).ok_or_else(|| {
        Error::validation("condition height rounded below 32 or out of u32 range")
    })?;
    Ok((wu, hu))
}

/// Load one condition image path, apply optional `(left, top, right, bottom)` crop and resize to multiples of 32.
pub fn load_condition_rgb(
    path: &Path,
    crop: Option<(u32, u32, u32, u32)>,
    target_area: u64,
) -> Result<RgbImage> {
    let dyn_img = crate::media_io::decode_image_bounded(path)?;
    let cropped = match crop {
        Some((l, t, r, b)) => {
            let (w0, h0) = (dyn_img.width(), dyn_img.height());
            if l >= r || t >= b || r > w0 || b > h0 {
                return Err(Error::validation(format!(
                    "crop box ({l},{t},{r},{b}) out of image bounds {w0}x{h0}"
                )));
            }
            let cw = r
                .checked_sub(l)
                .ok_or_else(|| Error::validation("crop w underflow"))?;
            let ch = b
                .checked_sub(t)
                .ok_or_else(|| Error::validation("crop h underflow"))?;
            dyn_img.crop_imm(l, t, cw, ch).to_rgb8()
        }
        None => dyn_img.to_rgb8(),
    };
    let ratio = f64::from(cropped.width()) / f64::from(cropped.height());
    let (iw, ih) = calculate_condition_dims(target_area, ratio)?;
    let out: RgbImage =
        image::imageops::resize(&cropped, iw, ih, image::imageops::FilterType::CatmullRom);
    Ok(out)
}

/// Build ordered condition RGB images for a frame spec (input refs, anchor, extra refs; anchor last in Edit).
pub fn prepare_condition_rgb_list(req: &PhotoFrameSpec, target_area: u64) -> Result<Vec<RgbImage>> {
    let mut ordered = Vec::new();
    for p in &req.input_refs {
        ordered.push((p.clone(), None));
    }
    if let Some(a) = &req.anchor_image {
        ordered.push((a.clone(), req.anchor_crop));
    }
    let anchor_last_in_extra = req.anchor_image.is_none()
        && req.anchor_source_job_id.is_some()
        && !req.extra_refs.is_empty();
    let last_extra_idx = req.extra_refs.len().saturating_sub(1);
    for (i, p) in req.extra_refs.iter().enumerate() {
        let c = if anchor_last_in_extra && i == last_extra_idx {
            req.anchor_crop
        } else {
            None
        };
        ordered.push((p.clone(), c));
    }
    let mut out = Vec::with_capacity(ordered.len());
    for (path, crop) in ordered {
        out.push(load_condition_rgb(&path, crop, target_area)?);
    }
    Ok(out)
}

/// Pack 5D `[1, 64, 1, H_lat, W_lat]` VAE latents to 2D `[H_lat*W_lat, 64]` token rows.
pub fn pack_vae_latents_to_2d(z: &Tensor) -> Result<Tensor> {
    if z.rank() != 5 || z.dims()[0] != 1 || z.dims()[1] != 64 || z.dims()[2] != 1 {
        return Err(Error::validation(
            "expected 5D [1,64,1,H,W] VAE latents to pack",
        ));
    }
    let h = z.dims()[3];
    let w = z.dims()[4];
    let area = h
        .checked_mul(w)
        .ok_or_else(|| Error::validation("H*W overflow"))?;
    Ok(z.contiguous()?
        .reshape((64usize, area))?
        .transpose(0usize, 1usize)?
        .contiguous()?)
}

/// Unpack 2D `[H_lat*W_lat, 64]` target latents back to 5D `[1, 64, 1, H_lat, W_lat]`.
pub fn unpack_target_2d_to_5d(lat: &Tensor, h_lat: usize, w_lat: usize) -> Result<Tensor> {
    let area = h_lat
        .checked_mul(w_lat)
        .ok_or_else(|| Error::validation("H*W overflow"))?;
    if lat.rank() != 2 || lat.dims()[1] != 64 || lat.dims()[0] != area {
        return Err(Error::validation("expected 2D [H*W,64] latents to unpack"));
    }
    Ok(lat
        .t()?
        .contiguous()?
        .reshape((1usize, 64usize, 1usize, h_lat, w_lat))?
        .contiguous()?)
}

/// Convert an `RgbImage` into `[1, 4, H, W]` F32 RGBA tensor in `[0, 1]` with opaque alpha `1.0`.
pub fn rgb_to_vae_rgba_tensor(img: &RgbImage, device: &Device) -> Result<Tensor> {
    let h = usize::try_from(img.height()).map_err(|_| Error::validation("h usize"))?;
    let w = usize::try_from(img.width()).map_err(|_| Error::validation("w usize"))?;
    let mut data = Vec::with_capacity(4usize.saturating_mul(h).saturating_mul(w));
    for c in 0..4usize {
        for y in 0..h {
            for x in 0..w {
                let p = img.get_pixel(
                    u32::try_from(x).map_err(|_| Error::validation("x u32"))?,
                    u32::try_from(y).map_err(|_| Error::validation("y u32"))?,
                );
                if c < 3 {
                    data.push(f32::from(p[c]) / 255.0);
                } else {
                    data.push(1.0f32);
                }
            }
        }
    }
    Ok(Tensor::from_vec(data, (1usize, 4usize, h, w), &Device::Cpu)?.to_device(device)?)
}

fn unit_to_u8_255(v: f32) -> Result<u8> {
    let u = ((v + 1.0) * 0.5).clamp(0.0, 1.0) * 255.0;
    (u + 0.5)
        .floor()
        .to_u8()
        .ok_or_else(|| Error::validation("u8 pixel conversion out of range"))
}

/// Convert decoded VAE output `[1, 4, 1, H, W]` in `[-1, 1]` to 8-bit `RgbImage` (first 3 channels).
pub fn vae_decoded_to_rgb(decoded: &Tensor) -> Result<RgbImage> {
    if decoded.rank() != 5
        || decoded.dims()[0] != 1
        || decoded.dims()[1] != 4
        || decoded.dims()[2] != 1
    {
        return Err(Error::validation("expected decoded VAE tensor [1,4,1,H,W]"));
    }
    let h = decoded.dims()[3];
    let w = decoded.dims()[4];
    let area = h
        .checked_mul(w)
        .ok_or_else(|| Error::validation("H*W overflow"))?;
    let rgb = decoded
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .narrow(1usize, 0, 3)?
        .reshape((3usize, area))?;
    let planes = rgb.to_vec2::<f32>()?;
    let rp = planes
        .first()
        .ok_or_else(|| Error::validation("R plane missing"))?;
    let gp = planes
        .get(1)
        .ok_or_else(|| Error::validation("G plane missing"))?;
    let bp = planes
        .get(2)
        .ok_or_else(|| Error::validation("B plane missing"))?;
    let mut bytes = Vec::with_capacity(area.saturating_mul(3));
    for i in 0..area {
        bytes.push(unit_to_u8_255(
            *rp.get(i).ok_or_else(|| Error::validation("R idx"))?,
        )?);
        bytes.push(unit_to_u8_255(
            *gp.get(i).ok_or_else(|| Error::validation("G idx"))?,
        )?);
        bytes.push(unit_to_u8_255(
            *bp.get(i).ok_or_else(|| Error::validation("B idx"))?,
        )?);
    }
    let wu = u32::try_from(w).map_err(|_| Error::validation("w u32"))?;
    let hu = u32::try_from(h).map_err(|_| Error::validation("h u32"))?;
    RgbImage::from_raw(wu, hu, bytes)
        .ok_or_else(|| Error::validation("RGB image from_raw mismatch"))
}
