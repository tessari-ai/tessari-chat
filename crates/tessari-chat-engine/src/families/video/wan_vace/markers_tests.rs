//! Injection placement and latent trim/pixel conversion marker tests.

use candle_core::{Device, Tensor};

use super::config::vace_target_for_main;
use super::dit::{apply_vace_residual, vace_block_input_tokens};
use super::math_tests::{max_abs, scale_lin};
use super::stage::{rgb_to_pixels01, trim_and_map_latent_out};
use crate::error::Result;
use crate::families::video::wan_vae::WanVae;

#[test]
fn vace_block0_before_proj_and_residual_marker_literals() -> Result<()> {
    let dev = Device::Cpu;
    let c = Tensor::from_vec(vec![1.0f32, 2.0], (1usize, 1usize, 2usize), &dev)?;
    let x_orig = Tensor::from_vec(vec![10.0f32, 20.0], (1usize, 1usize, 2usize), &dev)?;
    let bp = scale_lin(2.0, 2, &dev)?;
    let with_bp = vace_block_input_tokens(Some(&bp), &c, &x_orig)?;
    let want_bp = Tensor::from_vec(vec![12.0f32, 24.0], (1usize, 1usize, 2usize), &dev)?;
    assert!(
        max_abs(&with_bp, &want_bp)? < 1e-6,
        "block 0 before_proj(c) + x_orig expected [12, 24]"
    );

    let without_bp = vace_block_input_tokens(None, &c, &x_orig)?;
    assert!(
        max_abs(&without_bp, &c)? < 1e-6,
        "blocks 1..7 must pass c unchanged (no before_proj, no x_orig add)"
    );

    let x_main = Tensor::from_vec(vec![100.0f32, 200.0], (1usize, 1usize, 2usize), &dev)?;
    let c_skip = Tensor::from_vec(vec![3.0f32, -2.0], (1usize, 1usize, 2usize), &dev)?;
    let inj = apply_vace_residual(&x_main, &c_skip, 1.0)?;
    let want_inj = Tensor::from_vec(vec![103.0f32, 198.0], (1usize, 1usize, 2usize), &dev)?;
    assert!(max_abs(&inj, &want_inj)? < 1e-6);
    let half_inj = apply_vace_residual(&x_main, &c_skip, 0.5)?;
    assert!(
        max_abs(
            &half_inj,
            &Tensor::from_vec(vec![101.5f32, 199.0], (1usize, 1usize, 2usize), &dev)?
        )? < 1e-6
    );
    Ok(())
}

#[test]
fn vace_tiny_2main_stream_injection_after_block0_only() -> Result<()> {
    let dev = Device::Cpu;
    // 2 main blocks of markers, 1 vace branch mapped at main block 0 only (mapping (0,0) used).
    let x_orig = Tensor::from_vec(vec![1.0f32, 1.0], (1usize, 1usize, 2usize), &dev)?;
    let mut x = x_orig.clone();
    // main block 0 adds +10
    x = x.affine(1.0, 10.0)?;
    let mut c_state = Tensor::from_vec(vec![5.0f32, 5.0], (1usize, 1usize, 2usize), &dev)?;
    assert_eq!(vace_target_for_main(0), Some(0));
    let bp = scale_lin(1.0, 2, &dev)?;
    let c_in = vace_block_input_tokens(Some(&bp), &c_state, &x_orig)?;
    // vace block forward simulated by +1 transform on c
    let c_next = c_in.affine(1.0, 1.0)?;
    let c_skip = c_next.affine(2.0, 0.0)?;
    x = apply_vace_residual(&x, &c_skip, 1.0)?;
    c_state = c_next;

    // main block 1 adds +100 and is NOT a vace target (main block 1 not in mapping)
    assert_eq!(vace_target_for_main(1), None);
    x = x.affine(1.0, 100.0)?;
    // Expected: x_orig=1 -> +10 = 11; c_in = bp(5)+x_orig = 6 -> c_next=7 -> c_skip=14 -> x=25; then main1 +100 -> 125.
    let want = Tensor::from_vec(vec![125.0f32, 125.0], (1usize, 1usize, 2usize), &dev)?;
    assert!(
        max_abs(&x, &want)? < 1e-6,
        "2-main stream exact residual order expected 125, got {x:?}"
    );
    assert_eq!(c_state.flatten_all()?.to_vec1::<f32>()?, vec![7.0, 7.0]);
    Ok(())
}

#[test]
fn vace_trim_latent_slices_ref_frames_and_maps_mean_std() -> Result<()> {
    let dev = Device::Cpu;
    let z = Tensor::randn(0f32, 1f32, (1usize, 16usize, 4usize, 2usize, 2usize), &dev)?;
    let trimmed = trim_and_map_latent_out(&z, 1, 3)?;
    assert_eq!(trimmed.dims(), &[1, 16, 3, 2, 2]);
    let want = WanVae::process_latent_out(&z.narrow(2, 1, 3)?)?;
    assert!(max_abs(&trimmed, &want)? < 1e-6);
    let no_trim = trim_and_map_latent_out(&z.narrow(2, 0, 3)?, 0, 3)?;
    assert!(max_abs(&no_trim, &WanVae::process_latent_out(&z.narrow(2, 0, 3)?)?)? < 1e-6);
    Ok(())
}

#[test]
fn vace_rgb_to_pixels01_layout_and_range_literals() -> Result<()> {
    let dev = Device::Cpu;
    // 2 frames, H=1, W=2 -> 4 pixels * 3 channels = 12 bytes.
    let bytes: Vec<u8> = (0..12u8).map(|i| i * 20).collect();
    let t = rgb_to_pixels01(&bytes, 2, 2, 1, &dev)?;
    assert_eq!(t.dims(), &[1, 3, 2, 1, 2]);
    // Packed input order [t,y,x,c]: pixel0=(0,0,0)->(0,20,40), pixel1=(20? -> i*20 for i=3,4,5)=(60,80,100), etc.
    let mut want = vec![0.0f32; 12];
    for ti in 0..2usize {
        for wi in 0..2usize {
            for c in 0..3usize {
                let src_idx = (ti * 2 + wi) * 3 + c;
                let dst_idx = (c * 2 + ti) * 2 + wi;
                want[dst_idx] = f32::from(bytes[src_idx]) / 255.0;
            }
        }
    }
    assert!(
        max_abs(
            &t,
            &Tensor::from_vec(want, (1usize, 3usize, 2usize, 1usize, 2usize), &dev)?
        )? < 1e-6
    );
    Ok(())
}
