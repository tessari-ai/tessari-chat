//! Unit tests for linear audio resampling ratios, values and bounds.

use super::resample::resample_linear;
use crate::error::ErrorCategory;

fn dft_bin_amplitude(samples: &[f32], freq_hz: f64, sample_rate: f64) -> f64 {
    let n = samples.len() as f64;
    let mut re = 0.0f64;
    let mut im = 0.0f64;
    for (i, &s) in samples.iter().enumerate() {
        let phase = 2.0 * std::f64::consts::PI * freq_hz * (i as f64) / sample_rate;
        re += f64::from(s) * phase.cos();
        im -= f64::from(s) * phase.sin();
    }
    2.0 * (re * re + im * im).sqrt() / n
}

#[test]
fn test_audio_resample_length_ratio_24k_to_16k_and_inverse() {
    let one_sec_24k = vec![0.25f32; 24_000];
    let one_sec_16k = vec![0.25f32; 16_000];

    let down = resample_linear(&one_sec_24k, 24_000, 16_000);
    let up = resample_linear(&one_sec_16k, 16_000, 24_000);
    let odd = resample_linear(&vec![0.1f32; 1_000], 24_000, 16_000);

    assert!(down.is_ok(), "downsample must succeed: {down:?}");
    assert_eq!(down.unwrap_or_default().len(), 16_000);
    assert_eq!(up.unwrap_or_default().len(), 24_000);
    assert_eq!(odd.unwrap_or_default().len(), 666);
}

#[test]
fn test_audio_resample_linear_ramp_values_exact() {
    let ramp = [0.0f32, 1.0, 2.0, 3.0];
    let down = resample_linear(&ramp, 4, 2).unwrap_or_default();
    let up = resample_linear(&[0.0f32, 2.0, 4.0], 2, 4).unwrap_or_default();
    let same = resample_linear(&ramp, 16_000, 16_000).unwrap_or_default();

    assert_eq!(down, vec![0.0, 2.0], "downsample positions 0.0 and 2.0");
    assert_eq!(
        up,
        vec![0.0, 1.0, 2.0, 3.0, 4.0, 4.0],
        "upsample midpoint blend"
    );
    assert_eq!(
        same,
        ramp.to_vec(),
        "identity sample rate preserves samples"
    );
}

#[test]
fn test_audio_resample_rejects_zero_sample_rate() {
    let a = resample_linear(&[0.1, 0.2], 0, 16_000);
    let b = resample_linear(&[0.1, 0.2], 24_000, 0);

    assert!(a.is_err() && a.as_ref().unwrap_err().category() == ErrorCategory::Validation);
    assert!(b.is_err() && b.as_ref().unwrap_err().category() == ErrorCategory::Validation);
}

#[test]
fn test_audio_resample_1khz_sine_attenuation_under_1_percent() {
    let n_in = 12_000usize;
    let input: Vec<f32> = (0..n_in)
        .map(|i| {
            let t = i as f64 / 24_000.0;
            (2.0 * std::f64::consts::PI * 1_000.0 * t).sin() as f32
        })
        .collect();

    let out = resample_linear(&input, 24_000, 16_000).expect("resample 1 kHz sine");
    assert_eq!(out.len(), 8_000);
    let amp_in = dft_bin_amplitude(&input, 1_000.0, 24_000.0);
    let amp_out = dft_bin_amplitude(&out, 1_000.0, 16_000.0);
    let atten = (amp_in - amp_out) / amp_in;
    assert!(
        atten < 0.01,
        "1 kHz linear attenuation {atten} must be < 0.01"
    );
}
