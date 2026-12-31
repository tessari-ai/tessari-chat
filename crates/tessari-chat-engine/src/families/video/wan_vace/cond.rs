//! Pure VACE conditioning math (inactive/reactive, 64-ch mask, reference slot, 96-ch assembly).

use candle_core::{DType, Device, Tensor};

use crate::error::{Error, Result};
use crate::families::video::wan_vae::WanVae;

use super::config::{VACE_FRAMES_CHANNELS, VACE_MASK_CHANNELS};

pub(crate) fn compose_vace_negative(neg: &str, composition_variety: bool, cfg: f64) -> String {
    if composition_variety && cfg > 1.0 {
        let suffix = crate::prompt::centered_negative_suffix(true);
        if neg.is_empty() {
            suffix.to_string()
        } else {
            format!("{neg}, {suffix}")
        }
    } else {
        neg.to_string()
    }
}

pub(crate) fn vace_inactive_reactive(
    cv01: &Tensor,
    mask5: &Tensor,
    strength: f32,
) -> Result<(Tensor, Tensor)> {
    if cv01.rank() != 5 || mask5.rank() != 5 || cv01.dims()[1] != 3 || mask5.dims()[1] != 1 {
        return Err(Error::validation(
            "vace_inactive_reactive expects [B,3,T,H,W] and [B,1,T,H,W]",
        ));
    }
    let cv = cv01.to_dtype(DType::F32)?;
    let m = mask5.to_device(cv.device())?.to_dtype(DType::F32)?;
    let cv_c = cv.affine(1.0, -0.5)?;
    let m_eff = m.affine(f64::from(strength), 0.0)?;
    let inv_m = m_eff.affine(-1.0, 1.0)?;
    let inactive = cv_c.broadcast_mul(&inv_m)?.affine(1.0, 0.5)?;
    let reactive = cv_c.broadcast_mul(&m_eff)?.affine(1.0, 0.5)?;
    Ok((inactive, reactive))
}

pub(crate) fn vace_mask_64ch(
    mask_5d_1ch: &Tensor,
    t_lat: usize,
    h_lat: usize,
    w_lat: usize,
    prepend_ref_zeros: bool,
) -> Result<Tensor> {
    let d = mask_5d_1ch.dims();
    if d.len() != 5 || d[1] != 1 || t_lat == 0 || h_lat == 0 || w_lat == 0 {
        return Err(Error::validation(
            "vace_mask_64ch invalid mask shape or latent dims",
        ));
    }
    let (b, l) = (d[0], d[2]);
    let h_px = h_lat
        .checked_mul(8)
        .ok_or_else(|| Error::validation("h_lat*8 overflow"))?;
    let w_px = w_lat
        .checked_mul(8)
        .ok_or_else(|| Error::validation("w_lat*8 overflow"))?;
    if d[3] != h_px || d[4] != w_px {
        return Err(Error::validation(
            "vace_mask_64ch spatial dims must be 8*h_lat and 8*w_lat",
        ));
    }
    let m = mask_5d_1ch.to_dtype(DType::F32)?;
    // Pixel shuffle: axes (b, l, hb, ph, wb, pw) -> (b, ph, pw, l, hb, wb) -> ch = ph*8 + pw.
    let shuffled = m
        .reshape((b, l, h_lat, 8usize, w_lat, 8usize))?
        .permute((0usize, 3usize, 5usize, 1usize, 2usize, 4usize))?
        .contiguous()?
        .reshape((b, VACE_MASK_CHANNELS, l, h_lat, w_lat))?;
    let m64 = if l == t_lat {
        shuffled
    } else {
        let mut idx: Vec<u32> = Vec::with_capacity(t_lat);
        for ti in 0..t_lat {
            let num = ti
                .checked_mul(2)
                .and_then(|v| v.checked_add(1))
                .and_then(|v| v.checked_mul(l))
                .ok_or_else(|| Error::validation("nearest-exact index mul overflow"))?;
            let den = t_lat
                .checked_mul(2)
                .ok_or_else(|| Error::validation("nearest-exact denom overflow"))?;
            let src_t = (num / den).min(l - 1);
            idx.push(u32::try_from(src_t).map_err(|_| Error::validation("src_t u32 overflow"))?);
        }
        let idx_t = Tensor::from_vec(idx, (t_lat,), &Device::Cpu)?.to_device(shuffled.device())?;
        shuffled.index_select(&idx_t, 2)?
    };
    if prepend_ref_zeros {
        let z = Tensor::zeros(
            (b, VACE_MASK_CHANNELS, 1usize, h_lat, w_lat),
            DType::F32,
            m64.device(),
        )?;
        Ok(Tensor::cat(&[&z, &m64], 2)?)
    } else {
        Ok(m64)
    }
}

pub(crate) fn prepend_vace_ref_frames(
    ref_mu: &Tensor,
    vace_frames_32: &Tensor,
    mask64: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let d = vace_frames_32.dims();
    if ref_mu.rank() != 5
        || d.len() != 5
        || d[1] != VACE_FRAMES_CHANNELS
        || mask64.dims()[1] != VACE_MASK_CHANNELS
    {
        return Err(Error::validation(
            "prepend_vace_ref_frames channel dims mismatch",
        ));
    }
    let (b, h_lat, w_lat) = (d[0], d[3], d[4]);
    if ref_mu.dims()[0] != b
        || ref_mu.dims()[1] != 16
        || ref_mu.dims()[3] != h_lat
        || ref_mu.dims()[4] != w_lat
    {
        return Err(Error::validation(
            "ref_mu batch/latent dims do not match vace_frames",
        ));
    }
    let rm = ref_mu.to_dtype(DType::F32)?;
    let mean_half = WanVae::process_latent_out(&rm.affine(0.0, 0.0)?)?;
    let ref_slot = Tensor::cat(&[&rm, &mean_half], 1)?;
    let vf_out = Tensor::cat(&[&ref_slot, vace_frames_32], 2)?;
    let mz = Tensor::zeros(
        (b, VACE_MASK_CHANNELS, 1usize, h_lat, w_lat),
        DType::F32,
        mask64.device(),
    )?;
    let m_out = Tensor::cat(&[&mz, mask64], 2)?;
    Ok((vf_out, m_out))
}

pub(crate) fn assemble_vace_context_96(vace_frames_32: &Tensor, mask64: &Tensor) -> Result<Tensor> {
    let d = vace_frames_32.dims();
    if d.len() != 5
        || d[1] != VACE_FRAMES_CHANNELS
        || mask64.dims().len() != 5
        || mask64.dims()[1] != VACE_MASK_CHANNELS
    {
        return Err(Error::validation(
            "assemble_vace_context_96 expects 32ch frames and 64ch mask",
        ));
    }
    let in16 = WanVae::process_latent_in(&vace_frames_32.narrow(1, 0, 16)?)?;
    let re16 = WanVae::process_latent_in(&vace_frames_32.narrow(1, 16, 16)?)?;
    Ok(Tensor::cat(&[&in16, &re16, mask64], 1)?)
}
