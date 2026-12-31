//! Unit and golden tests for windows, frame counts, mel filterbanks, STFT mel and silence trim.

use std::path::PathBuf;

use serde::Deserialize;

use super::mel::{
    mel_basis_from_bytes, periodic_hann, reflect_pad_indices, s3gen_mel,
    stft_frame_count_center_false, trim_indices_top_db, ve_mel, ve_mel_frame_count,
};

#[derive(Deserialize)]
struct MelMeta {
    trim_top_db20: TrimSpec,
    reflect_test: ReflectSpec,
    real_ref_trim: RealTrimSpec,
}

#[derive(Deserialize)]
struct TrimSpec {
    expected_start: usize,
    expected_end: usize,
}

#[derive(Deserialize)]
struct ReflectSpec {
    expected_padded_indices: Vec<usize>,
}

#[derive(Deserialize)]
struct RealTrimSpec {
    expected_start: usize,
    expected_end: usize,
}

fn f32_vec_from_le(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn flatten(rows: &[Vec<f32>]) -> Vec<f32> {
    rows.iter().flat_map(|r| r.iter().copied()).collect()
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    dot / (na * nb).sqrt().max(1e-30)
}

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut diff = 0.0f64;
    let mut norm = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = f64::from(x - y);
        diff += d * d;
        let yf = f64::from(y);
        norm += yf * yf;
    }
    diff.sqrt() / norm.sqrt().max(1e-30)
}

fn meta() -> MelMeta {
    serde_json::from_str(include_str!("chatterbox/fixtures/mel_unit_fixture.json"))
        .expect("mel fixture metadata parses")
}

fn blobs_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(3)
        .expect("three ancestors above engine crate is repository root")
        .join(".bgv/projects/tessari-chat/reports/goal-021-evidence/w005_golden_blobs")
}

#[test]
fn test_audio_periodic_hann_literal_values_and_formula() {
    let h4 = periodic_hann(4);
    assert_eq!(h4.len(), 4);
    for (got, exp) in h4.iter().zip([0.0, 0.5, 1.0, 0.5].iter()) {
        assert!((got - exp).abs() < 1e-6, "hann(4) mismatch {got} vs {exp}");
    }
    let h400 = periodic_hann(400);
    assert_eq!(h400.len(), 400);
    for (n, got) in h400.iter().enumerate() {
        let exp = (0.5 - 0.5 * (2.0 * std::f64::consts::PI * n as f64 / 400.0).cos()) as f32;
        assert!((got - exp).abs() < 1e-6, "hann(400)[{n}] {got} vs {exp}");
    }
}

#[test]
fn test_audio_exported_ve_window_matches_periodic_hann_formula() {
    let exported = f32_vec_from_le(include_bytes!("chatterbox/fixtures/ve_hann_window.bin"));
    assert_eq!(exported.len(), 400);
    let formula = periodic_hann(400);
    for (e, f) in exported.iter().zip(formula.iter()) {
        assert!((e - f).abs() < 1e-6, "exported window {e} vs formula {f}");
    }
}

#[test]
fn test_audio_ve_mel_frame_count_boundaries() {
    assert_eq!(ve_mel_frame_count(96_000), 601);
    assert_eq!(ve_mel_frame_count(96_001), 601);
    assert_eq!(ve_mel_frame_count(160), 2);
    assert_eq!(ve_mel_frame_count(159), 1);
    assert_eq!(ve_mel_frame_count(0), 1);
}

#[test]
fn test_audio_stft_center_false_frame_count_formula() {
    assert_eq!(stft_frame_count_center_false(25_440, 1_920, 480), 50);
    assert_eq!(stft_frame_count_center_false(25_450, 1_920, 480), 50);
    assert_eq!(stft_frame_count_center_false(1_920, 1_920, 480), 1);
    assert_eq!(stft_frame_count_center_false(1_919, 1_920, 480), 0);
    assert_eq!(stft_frame_count_center_false(25_440, 1_920, 0), 0);
}

#[test]
fn test_audio_mel_basis_loader_shape_and_validation() {
    let raw = include_bytes!("chatterbox/fixtures/ve_mel_basis.bin");
    let loaded = mel_basis_from_bytes(raw, 40, 201);
    assert!(loaded.is_ok(), "ve basis bytes must load: {loaded:?}");
    let flat = loaded.unwrap_or_default();
    assert_eq!(flat.len(), 40 * 201);
    assert_eq!(flat[0].to_bits(), f32_vec_from_le(&raw[..4])[0].to_bits());
    assert!(flat.iter().all(|v| v.is_finite() && *v >= 0.0));

    let short = &raw[..raw.len() - 4];
    let bad = mel_basis_from_bytes(short, 40, 201);
    assert!(bad.is_err(), "truncated mel basis must be refused");
    assert_eq!(
        bad.unwrap_err().category(),
        crate::error::ErrorCategory::Validation
    );
}

#[test]
fn test_audio_ve_mel_matches_golden_fixture() {
    let input = f32_vec_from_le(include_bytes!("chatterbox/fixtures/mel_ve_input.bin"));
    let expected = f32_vec_from_le(include_bytes!("chatterbox/fixtures/mel_ve_expected.bin"));
    let got = ve_mel(&input);
    assert!(got.is_ok(), "ve_mel failed: {got:?}");
    let rows = got.unwrap_or_default();
    assert_eq!(rows.len(), 40, "40 mel bands expected");
    assert!(
        rows.iter().all(|r| r.len() == 26),
        "26 frames expected per band"
    );
    let flat = flatten(&rows);
    assert_eq!(flat.len(), expected.len());
    let cos = cosine(&flat, &expected);
    let err = rel_l2(&flat, &expected);
    assert!(
        cos > 0.999 && err < 0.01,
        "ve_mel fixture cosine={cos} rel_l2={err}"
    );
}

#[test]
fn test_audio_s3gen_mel_matches_golden_fixture() {
    let input = f32_vec_from_le(include_bytes!("chatterbox/fixtures/mel_s3_input.bin"));
    let expected = f32_vec_from_le(include_bytes!("chatterbox/fixtures/mel_s3_expected.bin"));
    let got = s3gen_mel(&input);
    assert!(got.is_ok(), "s3gen_mel failed: {got:?}");
    let rows = got.unwrap_or_default();
    assert_eq!(rows.len(), 80, "80 mel bands expected");
    assert!(
        rows.iter().all(|r| r.len() == 50),
        "50 frames expected per band"
    );
    let flat = flatten(&rows);
    assert_eq!(flat.len(), expected.len());
    let cos = cosine(&flat, &expected);
    let err = rel_l2(&flat, &expected);
    assert!(
        cos > 0.999 && err < 0.01,
        "s3gen_mel fixture cosine={cos} rel_l2={err}"
    );
}

#[test]
fn test_audio_trim_silence_indices_matches_golden_and_zero_signal() {
    let m = meta();
    let input = f32_vec_from_le(include_bytes!("chatterbox/fixtures/trim_fixture_input.bin"));
    let got = trim_indices_top_db(&input, 20.0);
    assert_eq!(
        got,
        (m.trim_top_db20.expected_start, m.trim_top_db20.expected_end)
    );
    let zeros = vec![0.0f32; 5_000];
    assert_eq!(trim_indices_top_db(&zeros, 20.0), (0, 5_000));
}

#[test]
fn test_audio_reflect_pad_indices_match_reference() {
    let m = meta();
    let got = reflect_pad_indices(10, 15);
    assert_eq!(got.len(), 40);
    assert_eq!(got, m.reflect_test.expected_padded_indices);
}

#[test]
#[ignore = "requires local reference voice blobs in .bgv evidence directory"]
fn chatterbox_ve_mel_matches_python_golden() {
    let m = meta();
    let bdir = blobs_dir();
    assert!(bdir.is_dir(), "blobs dir missing: {}", bdir.display());
    let pcm_bytes = std::fs::read(bdir.join("ref16_pcm.bin")).expect("read ref16 pcm blob");
    let pcm = f32_vec_from_le(&pcm_bytes);
    let tr = trim_indices_top_db(&pcm, 20.0);
    assert_eq!(
        tr,
        (m.real_ref_trim.expected_start, m.real_ref_trim.expected_end),
        "real ref trim bounds mismatch"
    );
    let s = tr.0;
    let e = tr.1;
    assert_eq!(e - s, 68_096);
    let mel = ve_mel(&pcm[s..e]).expect("ve_mel on trimmed reference pcm");
    assert_eq!(mel.len(), 40);
    assert!(mel.iter().all(|r| r.len() == 426));
    // Golden blob is exported in (T=426, 40) time-major layout; transpose into band-major [40, T].
    let blob = f32_vec_from_le(
        &std::fs::read(bdir.join("ve_mel_on_trimmed_pcm.bin")).expect("read ve mel blob"),
    );
    assert_eq!(blob.len(), 426 * 40);
    let mut expected = vec![vec![0.0f32; 426]; 40];
    for t in 0..426 {
        for band in 0..40 {
            expected[band][t] = blob[t * 40 + band];
        }
    }
    let flat_got = flatten(&mel);
    let flat_exp = flatten(&expected);
    let cos = cosine(&flat_got, &flat_exp);
    let err = rel_l2(&flat_got, &flat_exp);
    println!("VE_REAL_MEL cosine={cos:.6} rel_l2={err:.6}");
    assert!(
        cos > 0.999 && err < 0.01,
        "ve real mel cosine={cos} rel_l2={err}"
    );
}
