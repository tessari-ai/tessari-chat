//! Non-ignored unit tests for Kaldi fbank shape, CMVN zero-mean property and CAMPPlus key helpers.

use candle_core::Device;

use super::fbank::{extract_feature_80, kaldi_fbank_80};
use super::CampPlus;

#[test]
fn chatterbox_camp_fbank_frame_count_and_finiteness() {
    let wav: Vec<f32> = (0..4000)
        .map(|i| ((i * 17 % 211) as f32 - 105.0) * 0.02)
        .collect();
    let rows = kaldi_fbank_80(&wav).expect("fbank ok on 4000 samples");
    // m = 1 + (4000 - 400) / 160 = 1 + 3600/160 = 23
    assert_eq!(
        rows.len(),
        23,
        "Kaldi snip_edges frame count for 4000 samples"
    );
    for r in &rows {
        assert_eq!(r.len(), 80);
        assert!(r
            .iter()
            .all(|v| v.is_finite() && *v >= 0.0 || v.is_finite()));
    }
    assert!(
        kaldi_fbank_80(&wav[..399]).is_err(),
        "shorter than 400-sample frame refused"
    );
}

#[test]
fn chatterbox_camp_extract_feature_zero_mean_per_band() {
    let wav: Vec<f32> = (0..5000).map(|i| (i as f32 * 0.13).sin() * 0.5).collect();
    let t = extract_feature_80(&Device::Cpu, &wav).expect("extract feature ok");
    let m = 1 + (5000 - 400) / 160;
    assert_eq!(t.dims(), &[1, m, 80]);
    let arr = t.to_vec3::<f32>().expect("vec3");
    let frames = &arr[0];
    let mf = m as f64;
    for band in 0..80 {
        let mean: f64 = frames.iter().map(|r| f64::from(r[band])).sum::<f64>() / mf;
        assert!(
            mean.abs() < 1e-3,
            "CMVN mean for band {band} expected ~0, got {mean}"
        );
    }
    // Non-constant speech-like waveform must retain non-zero variance in band 0.
    let var0: f64 = frames
        .iter()
        .map(|r| f64::from(r[0]) * f64::from(r[0]))
        .sum::<f64>()
        / mf;
    assert!(
        var0 > 1e-6,
        "fbank band variance must not collapse to constant"
    );
}

#[test]
fn chatterbox_camp_strict_key_helpers_nonempty_and_allowlisted() {
    let (p, n) = CampPlus::expected_camp_key_sets();
    assert_eq!(p.len(), 815);
    assert_eq!(n.len(), 122);
    assert!(CampPlus::validate_camp_key_sets(&p.union(&n).cloned().collect()).is_ok());
}
