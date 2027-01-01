//! Unit tests for staged-rename WAV and JSON sidecar pair writer.

use std::fs;

use crate::cancel::CancelToken;

use super::sidecar::{commit_wav_and_sidecar, sha256_bytes_hex, Qwen3TtsSidecar};
use super::synth_tests::{file_count, meta, TempDirGuard};
use super::tensor_tests::{is_val, Res};

#[test]
fn synth_atomic_writer_writes_verified_wav_and_sidecar_pair() -> Res<()> {
    let td = TempDirGuard::new("commit");
    let dir = td.make()?;
    let samples: Vec<f32> = (0..4800usize)
        .map(|i| (i as f32 * 0.01).sin() * 0.5)
        .collect();
    let cancel = CancelToken::new();
    let art = commit_wav_and_sidecar(dir, "pair_ok", &samples, 24000, &meta(), &cancel)?;
    assert!(art.path.is_file() && art.sidecar_path.is_file());
    let wav_bytes = fs::read(&art.path)?;
    assert_eq!(art.sha256, sha256_bytes_hex(&wav_bytes));
    let sc: Qwen3TtsSidecar = serde_json::from_slice(&fs::read(&art.sidecar_path)?)?;
    assert_eq!(sc.sha256_wav, art.sha256);
    assert!(sc.synthetic_media);
    assert_eq!(sc.channels, 1);
    assert_eq!(sc.sample_rate, 24000);
    assert!((sc.duration_s - 0.2).abs() < 1e-9);
    assert_eq!(art.channels, 1);
    assert!((art.duration_sec - 0.2).abs() < 1e-9);
    let reader = hound::WavReader::open(&art.path)?;
    assert_eq!(reader.spec().sample_format, hound::SampleFormat::Float);
    assert_eq!(reader.spec().bits_per_sample, 32);
    let read_samples: Vec<f32> = reader
        .into_samples::<f32>()
        .collect::<std::result::Result<Vec<_>, _>>()?;
    assert_eq!(read_samples, samples);
    assert_eq!(
        file_count(dir),
        2,
        "no leftover tmp/partial files after commit"
    );

    assert!(commit_wav_and_sidecar(dir, "pair_ok", &samples, 24000, &meta(), &cancel).is_err());
    assert_eq!(
        file_count(dir),
        2,
        "overwrite refusal leaves existing pair untouched"
    );
    Ok(())
}

#[test]
fn synth_commit_refuses_bad_input_and_unsafe_stem_without_files() -> Res<()> {
    let td = TempDirGuard::new("bad_commit");
    let dir = td.make()?;
    let cancel = CancelToken::new();
    assert!(is_val(commit_wav_and_sidecar(
        dir,
        "../escape",
        &[0.1],
        24000,
        &meta(),
        &cancel
    )));
    assert!(is_val(commit_wav_and_sidecar(
        dir,
        "nan_in",
        &[f32::NAN, 0.1],
        24000,
        &meta(),
        &cancel
    )));
    assert!(is_val(commit_wav_and_sidecar(
        dir,
        "empty_in",
        &[],
        24000,
        &meta(),
        &cancel
    )));
    assert_eq!(file_count(dir), 0);
    assert!(!td.0.parent().unwrap().join("escape.wav").exists());
    Ok(())
}
