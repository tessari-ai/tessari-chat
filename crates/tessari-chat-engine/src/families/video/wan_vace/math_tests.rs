//! Marker and literal tensor math tests for VACE conditioning and injection helpers.

use candle_core::{DType, Device, Tensor};

use super::cond::{
    assemble_vace_context_96, prepend_vace_ref_frames, vace_inactive_reactive, vace_mask_64ch,
};
use super::config::{vace_target_for_main, VACE_LAYERS_MAPPING};
use crate::error::Result;
use crate::families::video::wan_vae::WanVae;
use crate::ops::{LinearKind, LinearLayer};

pub(crate) fn max_abs(a: &Tensor, b: &Tensor) -> Result<f32> {
    let av = a
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let bv = b
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    assert_eq!(
        av.len(),
        bv.len(),
        "shape mismatch {:?} vs {:?}",
        a.dims(),
        b.dims()
    );
    let mut m = 0.0f32;
    for (x, y) in av.iter().zip(bv.iter()) {
        m = m.max((x - y).abs());
    }
    Ok(m)
}

pub(crate) fn scale_lin(scale: f32, dim: usize, dev: &Device) -> Result<LinearLayer> {
    let mut w = vec![0.0f32; dim * dim];
    for i in 0..dim {
        w[i * dim + i] = scale;
    }
    Ok(LinearLayer {
        kind: LinearKind::Dense {
            weight: Tensor::from_vec(w, (dim, dim), dev)?,
            bias: None,
        },
        adapters: Vec::new(),
        bias: Some(Tensor::zeros((dim,), DType::F32, dev)?),
        bias_diff: None,
    })
}

#[test]
fn vace_96ch_concat_order_marker_and_latent_norm_halves() -> Result<()> {
    let dev = Device::Cpu;
    let in_mu = Tensor::from_vec(
        (0..16 * 2 * 2 * 2)
            .map(|i| (i % 37) as f32 * 0.1)
            .collect::<Vec<f32>>(),
        (1usize, 16usize, 2usize, 2usize, 2usize),
        &dev,
    )?;
    let re_mu = Tensor::from_vec(
        (0..16 * 2 * 2 * 2)
            .map(|i| (i % 29) as f32 * 0.2 - 1.0)
            .collect::<Vec<f32>>(),
        (1usize, 16usize, 2usize, 2usize, 2usize),
        &dev,
    )?;
    let vf32 = Tensor::cat(&[&in_mu, &re_mu], 1)?;
    let mask64 = Tensor::from_vec(
        (0..64 * 2 * 2 * 2)
            .map(|i| (i % 11) as f32 * 0.05)
            .collect::<Vec<f32>>(),
        (1usize, 64usize, 2usize, 2usize, 2usize),
        &dev,
    )?;
    let out = assemble_vace_context_96(&vf32, &mask64)?;
    assert_eq!(out.dims(), &[1, 96, 2, 2, 2]);
    let want_in = WanVae::process_latent_in(&in_mu)?;
    let want_re = WanVae::process_latent_in(&re_mu)?;
    assert!(
        max_abs(&out.narrow(1, 0, 16)?, &want_in)? < 1e-6,
        "channels 0..16 wrong"
    );
    assert!(
        max_abs(&out.narrow(1, 16, 16)?, &want_re)? < 1e-6,
        "channels 16..32 wrong"
    );
    assert!(
        max_abs(&out.narrow(1, 32, 64)?, &mask64)? < 1e-6,
        "channels 32..96 mask wrong"
    );
    Ok(())
}

#[test]
fn vace_mask_64ch_pixel_shuffle_channel_mapping_marker() -> Result<()> {
    let dev = Device::Cpu;
    let vals: Vec<f32> = (0..4 * 16 * 16).map(|i| (i % 503) as f32 + 1.0).collect();
    let mask = Tensor::from_vec(vals, (1usize, 1usize, 4usize, 16usize, 16usize), &dev)?;
    let out = vace_mask_64ch(&mask, 4, 2, 2, false)?;
    assert_eq!(out.dims(), &[1, 64, 4, 2, 2]);
    let got = out.flatten_all()?.to_vec1::<f32>()?;
    let src = mask.flatten_all()?.to_vec1::<f32>()?;
    for t in 0..4usize {
        for ch in 0..64usize {
            let ph = ch / 8;
            let pw = ch % 8;
            for hb in 0..2usize {
                for wb in 0..2usize {
                    let o_idx = (((ch * 4 + t) * 2 + hb) * 2) + wb;
                    let y = hb * 8 + ph;
                    let x = wb * 8 + pw;
                    let s_idx = ((t * 16 + y) * 16) + x;
                    assert!(
                        (got[o_idx] - src[s_idx]).abs() < 1e-5,
                        "pixel shuffle mismatch at t={t} ch={ch} hb={hb} wb={wb}"
                    );
                }
            }
        }
    }
    let with_ref = vace_mask_64ch(&mask, 4, 2, 2, true)?;
    assert_eq!(with_ref.dims(), &[1, 64, 5, 2, 2]);
    let wr = with_ref.flatten_all()?.to_vec1::<f32>()?;
    for ch in 0..64usize {
        for h in 0..2usize {
            for w in 0..2usize {
                let zero_idx = ((ch * 5) * 2 + h) * 2 + w;
                assert_eq!(wr[zero_idx], 0.0, "prepended ref mask slot must be zeros");
            }
        }
    }
    Ok(())
}

#[test]
fn vace_inactive_reactive_mask_strength_literals() -> Result<()> {
    let dev = Device::Cpu;
    let mut cv_vals = Vec::new();
    for _c in 0..3 {
        cv_vals.extend_from_slice(&[0.2f32, 0.8, 0.4, 0.6]);
    }
    let cv = Tensor::from_vec(cv_vals, (1usize, 3usize, 1usize, 2usize, 2usize), &dev)?;
    let m1 = Tensor::ones((1usize, 1usize, 1usize, 2usize, 2usize), DType::F32, &dev)?;
    let (in1, re1) = vace_inactive_reactive(&cv, &m1, 1.0)?;
    let half = Tensor::from_vec(
        vec![0.5f32; 12],
        (1usize, 3usize, 1usize, 2usize, 2usize),
        &dev,
    )?;
    assert!(
        max_abs(&in1, &half)? < 1e-6,
        "mask=1 strength=1 -> inactive=0.5"
    );
    assert!(
        max_abs(&re1, &cv)? < 1e-6,
        "mask=1 strength=1 -> reactive=cv01"
    );

    let m0 = Tensor::zeros((1usize, 1usize, 1usize, 2usize, 2usize), DType::F32, &dev)?;
    let (in0, re0) = vace_inactive_reactive(&cv, &m0, 1.0)?;
    assert!(max_abs(&in0, &cv)? < 1e-6, "mask=0 -> inactive=cv01");
    assert!(max_abs(&re0, &half)? < 1e-6, "mask=0 -> reactive=0.5");

    let (inh, reh) = vace_inactive_reactive(&cv, &m1, 0.5)?;
    let mut wh_vals = Vec::new();
    for _c in 0..3 {
        wh_vals.extend_from_slice(&[0.35f32, 0.65, 0.45, 0.55]);
    }
    let want_h = Tensor::from_vec(wh_vals, (1usize, 3usize, 1usize, 2usize, 2usize), &dev)?;
    assert!(
        max_abs(&inh, &want_h)? < 1e-6 && max_abs(&reh, &want_h)? < 1e-6,
        "strength=0.5 mask scale wrong"
    );
    Ok(())
}

#[test]
fn vace_reference_slot_prepend_and_mean_zero_roundtrip() -> Result<()> {
    let dev = Device::Cpu;
    let ref_mu = Tensor::from_vec(
        vec![0.3f32; 16 * 2 * 2],
        (1usize, 16usize, 1usize, 2usize, 2usize),
        &dev,
    )?;
    let vf32 = Tensor::ones((1usize, 32usize, 3usize, 2usize, 2usize), DType::F32, &dev)?;
    let mask64 = Tensor::ones((1usize, 64usize, 3usize, 2usize, 2usize), DType::F32, &dev)?;
    let (vf_out, m_out) = prepend_vace_ref_frames(&ref_mu, &vf32, &mask64)?;
    assert_eq!(vf_out.dims(), &[1, 32, 4, 2, 2]);
    assert_eq!(m_out.dims(), &[1, 64, 4, 2, 2]);
    let s0_in = vf_out.narrow(2, 0, 1)?.narrow(1, 0, 16)?;
    assert!(
        max_abs(&s0_in, &ref_mu)? < 1e-6,
        "ref mu must be first temporal slot channels 0..16"
    );
    let s0_m = vf_out.narrow(2, 0, 1)?.narrow(1, 16, 16)?;
    let expected_mean = WanVae::process_latent_out(&ref_mu.affine(0.0, 0.0)?)?;
    assert!(
        max_abs(&s0_m, &expected_mean)? < 1e-6,
        "second half of ref slot must be latents_mean"
    );
    let z_in = WanVae::process_latent_in(&s0_m)?;
    assert!(
        z_in.abs()?
            .flatten_all()?
            .to_vec1::<f32>()?
            .iter()
            .all(|v| v.abs() < 1e-5),
        "mean slot normalizes to exact 0"
    );
    let rest = vf_out.narrow(2, 1, 3)?;
    assert!(
        max_abs(&rest, &vf32)? < 1e-6,
        "video frames follow ref temporal slot"
    );
    assert!(
        m_out
            .narrow(2, 0, 1)?
            .abs()?
            .flatten_all()?
            .to_vec1::<f32>()?
            .iter()
            .all(|&v| v == 0.0),
        "ref mask slot zeros"
    );
    assert!(max_abs(&m_out.narrow(2, 1, 3)?, &mask64)? < 1e-6);
    Ok(())
}

#[test]
fn vace_layers_mapping_literal_target_indices() -> Result<()> {
    assert_eq!(
        VACE_LAYERS_MAPPING,
        [
            (0, 0),
            (5, 1),
            (10, 2),
            (15, 3),
            (20, 4),
            (25, 5),
            (30, 6),
            (35, 7)
        ]
    );
    assert_eq!(vace_target_for_main(0), Some(0));
    assert_eq!(vace_target_for_main(5), Some(1));
    assert_eq!(vace_target_for_main(35), Some(7));
    assert_eq!(vace_target_for_main(1), None);
    assert_eq!(vace_target_for_main(39), None);
    Ok(())
}
