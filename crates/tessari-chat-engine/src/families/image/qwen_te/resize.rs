//! Exact separable two-pass BICUBIC (`a = -0.5`) RGB resize in pure Rust.

use image::RgbImage;
use num_traits::ToPrimitive;

use crate::error::{Error, Result};

fn to_f64_usize(v: usize) -> Result<f64> {
    v.to_f64()
        .ok_or_else(|| Error::validation("usize to f64 overflow"))
}

fn round_clamp_u8(v: f64) -> Result<u8> {
    let rounded = (v + 0.5).floor().clamp(0.0, 255.0);
    rounded
        .to_u8()
        .ok_or_else(|| Error::validation("u8 pixel conversion failed"))
}

/// Precompute normalized 1D cubic convolution weights per output coordinate.
/// Out-of-bounds taps are dropped and remaining weights normalized to sum to 1.
fn cubic_weights(in_n: usize, out_n: usize) -> Result<Vec<Vec<(usize, f64)>>> {
    if in_n == 0 || out_n == 0 {
        return Err(Error::validation(
            "bicubic resize dimensions must be positive",
        ));
    }
    let a = -0.5f64;
    let scale = to_f64_usize(in_n)? / to_f64_usize(out_n)?;
    let fscale = scale.max(1.0);
    let support = 2.0 * fscale;
    let in_n_i64 = i64::try_from(in_n).map_err(|_| Error::validation("in_n i64 overflow"))?;

    let mut table = Vec::with_capacity(out_n);
    for oi in 0..out_n {
        let center = (to_f64_usize(oi)? + 0.5) * scale - 0.5;
        let lo = (center - support)
            .ceil()
            .to_i64()
            .ok_or_else(|| Error::validation("cubic window lo i64"))?;
        let hi = (center + support)
            .floor()
            .to_i64()
            .ok_or_else(|| Error::validation("cubic window hi i64"))?;

        let mut taps: Vec<(usize, f64)> = Vec::new();
        let mut sum_w = 0.0f64;
        for x in lo..=hi {
            if x < 0 || x >= in_n_i64 {
                continue;
            }
            let t = (x.to_f64().ok_or_else(|| Error::validation("x f64"))? - center) / fscale;
            let at = t.abs();
            let w = if at < 1.0 {
                (a + 2.0) * at * at * at - (a + 3.0) * at * at + 1.0
            } else if at < 2.0 {
                a * at * at * at - 5.0 * a * at * at + 8.0 * a * at - 4.0 * a
            } else {
                continue;
            };
            let ux = usize::try_from(x).map_err(|_| Error::validation("x usize"))?;
            taps.push((ux, w));
            sum_w += w;
        }
        if sum_w.abs() < 1e-12 {
            return Err(Error::validation("cubic weights zero sum"));
        }
        for tap in &mut taps {
            tap.1 /= sum_w;
        }
        table.push(taps);
    }
    Ok(table)
}

/// Resize `src` (`RgbImage`) to `(w_out, h_out)` with bicubic filter (`a=-0.5`, uint8 intermediate).
pub(crate) fn bicubic_pillow_resize(src: &RgbImage, w_out: u32, h_out: u32) -> Result<RgbImage> {
    let (w0_u32, h0_u32) = src.dimensions();
    let w0 = usize::try_from(w0_u32).map_err(|_| Error::validation("w0 usize"))?;
    let h0 = usize::try_from(h0_u32).map_err(|_| Error::validation("h0 usize"))?;
    let wb = usize::try_from(w_out).map_err(|_| Error::validation("wb usize"))?;
    let hb = usize::try_from(h_out).map_err(|_| Error::validation("hb usize"))?;
    let src_raw = src.as_raw();

    let wx = cubic_weights(w0, wb)?;
    let wy = cubic_weights(h0, hb)?;

    // Horizontal pass with uint8 intermediate rounding.
    let inter_cap = h0
        .checked_mul(wb)
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| Error::validation("horizontal buffer size overflow"))?;
    let mut inter = vec![0u8; inter_cap];
    for y in 0..h0 {
        for ox in 0..wb {
            for c in 0..3usize {
                let mut acc = 0.0f64;
                for &(ix, w) in &wx[ox] {
                    let idx = ((y * w0 + ix) * 3) + c;
                    let byte = *src_raw
                        .get(idx)
                        .ok_or_else(|| Error::validation("src pixel index OOB"))?;
                    acc += f64::from(byte) * w;
                }
                let v = round_clamp_u8(acc)?;
                inter[(y * wb + ox) * 3 + c] = v;
            }
        }
    }

    let out_cap = hb
        .checked_mul(wb)
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| Error::validation("output buffer size overflow"))?;
    let mut out = vec![0u8; out_cap];
    for oy in 0..hb {
        for ox in 0..wb {
            for c in 0..3usize {
                let mut acc = 0.0f64;
                for &(iy, w) in &wy[oy] {
                    let idx = ((iy * wb + ox) * 3) + c;
                    let byte = *inter
                        .get(idx)
                        .ok_or_else(|| Error::validation("inter pixel index OOB"))?;
                    acc += f64::from(byte) * w;
                }
                out[(oy * wb + ox) * 3 + c] = round_clamp_u8(acc)?;
            }
        }
    }

    RgbImage::from_raw(w_out, h_out, out)
        .ok_or_else(|| Error::validation("bicubic output RgbImage size mismatch"))
}
