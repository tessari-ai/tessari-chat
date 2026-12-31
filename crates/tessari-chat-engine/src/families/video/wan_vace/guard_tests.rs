//! Cancellation cleanup, path-metachar argv safety and real-weight VACE DiT preflight tests.

use std::fs;
use std::process::Command;

use candle_core::{DType, Device, Tensor};

use super::config::vace_normal_sigmas;
use super::dit::VaceDit;
use super::loader::load_vace_block_strict;
use super::spec::vace_partials_and_finals;
use super::tests::{make_temp_dir, REAL_VACE_GGUF};
use crate::cancel::CancelToken;
use crate::error::{Error, Result};
use crate::families::video::wan::write_partials_then_commit;
use crate::families::video::wan_vae::{WanVae, WanVaeConfig};
use crate::media_io::container::{probe_video, VideoEncoder, FFPROBE_BIN};
use crate::sampler::UniPcSampler;
use crate::weights::gguf::GgufSource;
use crate::weights::safetensors::SafetensorsSource;

#[test]
fn vace_cancel_during_unipc_returns_cancelled_and_leaves_zero_files() -> Result<()> {
    let dir = make_temp_dir("cancel")?;
    let (finals, partials) = vace_partials_and_finals(&dir.0, "cancelled_clip");
    let cancel = CancelToken::new();
    let sig = vace_normal_sigmas(4, 3.0)?;
    let init = Tensor::zeros((1usize, 2usize, 2usize, 2usize), DType::F32, &Device::Cpu)?;
    let sampler = UniPcSampler::new(Default::default())?;

    let res = write_partials_then_commit(&cancel, &partials, &finals, |ps| {
        for p in ps {
            fs::write(p, b"partial")?;
        }
        let c_inner = cancel.clone();
        let mut model = |x: &Tensor, _s: f64| -> Result<Tensor> {
            c_inner.cancel();
            Ok(x.clone())
        };
        let r = sampler.sample(&init, &sig, &mut model, &cancel, &mut |_| {});
        match r {
            Err(e @ Error::Cancelled) => Err(e),
            Ok(_) => Err(Error::validation("cancelled UniPC run must fail")),
            Err(e) => Err(e),
        }
    });
    assert!(
        matches!(res, Err(Error::Cancelled)),
        "expected Cancelled error, got {res:?}"
    );
    assert_eq!(
        fs::read_dir(&dir.0)?.count(),
        0,
        "cancel must leave zero files in output dir"
    );
    Ok(())
}

#[test]
fn vace_shell_metachar_paths_work_as_single_argv_in_real_ffmpeg_io() -> Result<()> {
    let dir = make_temp_dir("metachar")?;
    let sub = dir.0.join("dir with spaces ;$(touch PWNED) `id` 图片");
    fs::create_dir_all(&sub)?;
    let mp4 = sub.join("clip (1) [x].mp4");
    let frames: u32 = 33;
    let rgb = vec![128u8; 64 * 64 * 3 * frames as usize];
    let enc = VideoEncoder::new(64, 64, 16)?;
    let cancel = CancelToken::new();
    enc.encode_mp4(&rgb, frames, &mp4, std::slice::from_ref(&dir.0), &cancel)?;
    let pr = probe_video(&mp4, std::slice::from_ref(&dir.0))?;
    assert_eq!((pr.width, pr.height, pr.nb_read_frames), (64, 64, 33));
    assert!(
        !sub.join("PWNED").exists(),
        "shell substitution must not create PWNED file"
    );

    // Also run the exact external ffprobe argv from Step 7 verify on this path with metachars.
    let out = Command::new(FFPROBE_BIN)
        .args([
            "-v",
            "error",
            "-protocol_whitelist",
            "file",
            "-count_frames",
            "-show_entries",
            "stream=width,height,avg_frame_rate,nb_read_frames",
            "-of",
            "json",
        ])
        .arg(&mp4)
        .output()
        .map_err(|e| Error::validation(format!("ffprobe spawn: {e}")))?;
    assert!(out.status.success(), "ffprobe failed on metachar path");
    Ok(())
}

#[test]
#[ignore = "R-016 real-weight VACE preflight, owner=user, tracking=GOAL-021/W007 T-027 48 streamed blocks"]
fn vace_real_dit_48_blocks_tiny_forward_preflight() -> Result<()> {
    let dev = Device::new_metal(0)?;
    let src = GgufSource::open(REAL_VACE_GGUF)?;
    let cfg = crate::families::video::wan::WanDitConfig::wan_2_1_14b();
    let vdit = VaceDit::load(&src, cfg.clone(), dev.clone())?;

    // Independently strict-load vace block 0 and block 7 weights with per-block trackers.
    let vb0 = load_vace_block_strict(0, &src_path(&src)?, &cfg, &dev)?;
    assert!(
        vb0.before_proj.is_some(),
        "vace block 0 must have before_proj"
    );
    drop(vb0);
    let vb7 = load_vace_block_strict(7, &src_path(&src)?, &cfg, &dev)?;
    assert!(
        vb7.before_proj.is_none(),
        "vace block 7 must NOT have before_proj"
    );
    drop(vb7);

    // Tiny grid (T=2, H=16, W=16 latent) -> L = 2*8*8 = 128 tokens over all 40 main + 8 vace blocks.
    let x_lat = Tensor::randn(
        0f32,
        1f32,
        (1usize, 16usize, 2usize, 16usize, 16usize),
        &dev,
    )?;
    let vace_96 = Tensor::randn(
        0f32,
        1f32,
        (1usize, 96usize, 2usize, 16usize, 16usize),
        &dev,
    )?;
    let raw_ctx = Tensor::randn(0f32, 1f32, (1usize, 8usize, 4096usize), &dev)?;
    let ctx = vdit.project_context(&raw_ctx)?;
    let v = vdit.forward_velocity(&x_lat, 500.0, &ctx, &vace_96, 1.0)?;
    assert_eq!(v.dims(), x_lat.dims());
    let vals = v.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
    assert!(vals.iter().all(|x| x.is_finite()));
    let mean = vals.iter().map(|&x| f64::from(x)).sum::<f64>() / vals.len() as f64;
    let std = (vals
        .iter()
        .map(|&x| (f64::from(x) - mean).powi(2))
        .sum::<f64>()
        / vals.len() as f64)
        .sqrt();
    println!("VACE_PREFLIGHT_OK tiny 48-block velocity std={std:.5} L=128");
    assert!(std > 1e-5);

    // Also verify real VAE encode/decode interface on tiny T_lat=1 slice.
    let vsrc = SafetensorsSource::open(
        "/Users/boogvar/.tessari.ai/tessari-chat/models/media/video/vae/wan_2.1_vae.safetensors",
    )?;
    let vae = WanVae::load(&vsrc, WanVaeConfig::wan_2_1(), dev.clone())?;
    let px_in = Tensor::randn(
        0.5f32,
        0.2f32,
        (1usize, 3usize, 1usize, 32usize, 32usize),
        &dev,
    )?;
    let px01 = (px_in.clamp(0.0, 1.0))?;
    let mu = vae.encode_pixels(&px01)?;
    assert_eq!(mu.dims(), &[1, 16, 1, 4, 4]);
    Ok(())
}

fn src_path(src: &GgufSource) -> Result<std::path::PathBuf> {
    Ok(src.path().to_path_buf())
}
