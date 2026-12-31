//! Tiny VAE residual shape, VAE normalization literals, DiT sinusoidal timestep and WAV/sidecar tests.

use std::path::Path;

use candle_core::{Device, Tensor};
use serde_json::Value;
use sha2::{Digest, Sha256};

use super::dit::timestep_sinusoidal;
use super::request::MusicRequest;
use super::sidecar::{write_music_artifacts, MusicSidecarRecord};
use super::vae::{vae_decode_audio_normalize, ResidualUnit, ResidualUnitWeights};
use crate::error::ErrorCategory;
use crate::weights::test_support::unique_temp_dir;

fn dev() -> Device {
    Device::Cpu
}

fn vals(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 31 + seed * 11) % 97) as f32) / 48.0 - 1.0)
        .collect()
}

#[test]
fn ace_step_tiny_vae_residual_block_forward_shape() {
    let c = 8usize;
    let w = ResidualUnitWeights {
        snake1_alpha: Tensor::from_vec(vec![0.1f32; c], c, &dev()).unwrap(),
        snake1_beta: Tensor::from_vec(vec![0.2f32; c], c, &dev()).unwrap(),
        conv1_w: Tensor::from_vec(vals(c * c * 7, 3), (c, c, 7), &dev()).unwrap(),
        conv1_b: Tensor::from_vec(vec![0.05f32; c], c, &dev()).unwrap(),
        snake2_alpha: Tensor::from_vec(vec![0.1f32; c], c, &dev()).unwrap(),
        snake2_beta: Tensor::from_vec(vec![0.2f32; c], c, &dev()).unwrap(),
        conv2_w: Tensor::from_vec(vals(c * c, 4), (c, c, 1), &dev()).unwrap(),
        conv2_b: Tensor::from_vec(vec![0.02f32; c], c, &dev()).unwrap(),
    };
    let unit = ResidualUnit::from_weights(w, 3).unwrap();
    let x = Tensor::from_vec(vals(2 * c * 24, 5), (2, c, 24), &dev()).unwrap();
    let out = unit.forward(&x).unwrap();
    assert_eq!(out.dims(), &[2, c, 24]);
    let a = x.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    let b = out.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    assert!(a.iter().zip(b.iter()).any(|(p, q)| (p - q).abs() > 1e-4));
}

#[test]
fn ace_step_vae_decode_audio_normalize_literal_unbiased_std() {
    let raw = Tensor::from_vec(
        vec![0.0f32, 2.0, 4.0, 6.0, 1.0, 3.0, 5.0, 7.0],
        (1, 2, 4),
        &dev(),
    )
    .unwrap();
    let out = vae_decode_audio_normalize(&raw)
        .unwrap()
        .to_vec3::<f32>()
        .unwrap();
    let scale = 5.0 * 6.0f32.sqrt();
    for (ch, row) in out[0].iter().enumerate() {
        for (i, v) in row.iter().enumerate() {
            let orig = if ch == 0 {
                (2 * i) as f32
            } else {
                (2 * i + 1) as f32
            };
            assert!((*v - orig / scale).abs() < 1e-5);
        }
    }
    let const_raw = Tensor::ones((1, 2, 4), candle_core::DType::F32, &dev()).unwrap();
    let const_out = vae_decode_audio_normalize(&const_raw)
        .unwrap()
        .to_vec3::<f32>()
        .unwrap();
    assert!((const_out[0][0][0] - 1.0).abs() < 1e-6);
}

#[test]
fn ace_step_dit_timestep_sinusoidal_cos_then_sin() {
    let got = timestep_sinusoidal(&[0.0f32, 1.0], 4, 1000.0).unwrap();
    assert_eq!(got.len(), 8);
    assert_eq!(&got[0..4], &[1.0, 1.0, 0.0, 0.0]);
    let exp1 = [
        1000.0f32.cos(),
        10.0f32.cos(),
        1000.0f32.sin(),
        10.0f32.sin(),
    ];
    for (a, b) in got[4..8].iter().zip(exp1) {
        assert!((a - b).abs() < 1e-4, "got {a} expected {b}");
    }
    assert!(timestep_sinusoidal(&[1.0], 3, 1000.0).is_err());
}

#[test]
fn ace_step_write_music_artifacts_stereo_wav_and_sidecar_parity() {
    let dir = unique_temp_dir("ace_wav_write");
    let mut samples = Vec::with_capacity(9600);
    for i in 0..4800 {
        let v = (0.2 * (i as f32 * 0.05).sin()).max(-0.95);
        samples.push(v);
        samples.push(-v * 0.5);
    }
    let req = MusicRequest::default();
    let art = write_music_artifacts(&dir, &samples, 48_000, 2, &req, 42).unwrap();
    assert_eq!(art.channels, 2);
    assert_eq!(art.sample_rate, 48_000);
    assert!((art.duration_sec - 0.1).abs() < 1e-6);
    assert!(art.path.is_file() && art.sidecar_path.is_file());
    let mut reader = hound::WavReader::open(&art.path).unwrap();
    assert_eq!(reader.spec().channels, 2);
    assert_eq!(reader.spec().sample_rate, 48_000);
    let read_samples: Vec<f32> = reader.samples::<f32>().map(|s| s.unwrap()).collect();
    assert_eq!(read_samples.len(), 9600);
    assert!(read_samples
        .iter()
        .zip(samples.iter())
        .all(|(a, b)| (a - b).abs() < 1e-6));
    let bytes = std::fs::read(&art.path).unwrap();
    let sha = Sha256::digest(&bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();
    assert_eq!(art.sha256, sha);
    let rec: MusicSidecarRecord =
        serde_json::from_slice(&std::fs::read(&art.sidecar_path).unwrap()).unwrap();
    assert!(rec.licence.contains("apache-2.0"));
    assert!(!rec.model_attribution.is_empty());
    assert!(rec.synthetic_media);
    assert_eq!(rec.sha256_wav, sha);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ace_step_non_finite_and_bad_wav_refusal_zero_files() {
    let dir_ok = unique_temp_dir("ace_wav_pos");
    write_music_artifacts(
        &dir_ok,
        &[0.1f32, -0.1],
        48_000,
        1,
        &MusicRequest::default(),
        1,
    )
    .unwrap();
    let mut cases: Vec<(Vec<f32>, u32, u16)> = vec![
        (vec![f32::NAN, 0.1], 48_000, 1),
        (vec![0.1f32, f32::INFINITY], 48_000, 1),
        (vec![0.1f32, 0.2], 0, 1),
        (vec![0.1f32, 0.2], 48_000, 3),
        (Vec::new(), 48_000, 2),
    ];
    for (idx, (s, sr, ch)) in cases.drain(..).enumerate() {
        let d = unique_temp_dir(&format!("ace_wav_bad_{idx}"));
        let sub = d.join("out");
        let err = write_music_artifacts(&sub, &s, sr, ch, &MusicRequest::default(), 1).unwrap_err();
        assert_eq!(err.category(), ErrorCategory::Validation);
        let count = if Path::new(&sub).exists() {
            std::fs::read_dir(&sub).unwrap().count()
        } else {
            0
        };
        assert_eq!(count, 0, "refusal must leave zero files");
        let _ = std::fs::remove_dir_all(&d);
    }
    let _ = std::fs::remove_dir_all(&dir_ok);
}

#[test]
fn ace_step_sidecar_schema_keys_present_in_serialized_json() {
    let dir = unique_temp_dir("ace_side_schema");
    let art = write_music_artifacts(
        &dir,
        &[0.2f32, -0.2, 0.3, -0.3],
        48_000,
        2,
        &MusicRequest::default(),
        7,
    )
    .unwrap();
    let v: Value = serde_json::from_slice(&std::fs::read(&art.sidecar_path).unwrap()).unwrap();
    for k in [
        "licence",
        "model_attribution",
        "attribution",
        "sha256_wav",
        "synthetic_media",
        "sample_rate",
        "channels",
    ] {
        assert!(v.get(k).is_some(), "sidecar missing key {k}");
    }
    assert_eq!(v["synthetic_media"].as_bool(), Some(true));
    assert_eq!(v["attribution"], v["model_attribution"]);
    let _ = std::fs::remove_dir_all(&dir);
}
