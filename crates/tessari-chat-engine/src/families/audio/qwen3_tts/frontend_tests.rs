//! Unit tests for Slaney mel frontend, reflect padding and squeeze-excite.

use candle_core::{Device, Tensor};

use super::super::mel;
use super::melbank::{
    compute_qwen3_speaker_mel, mel_triangle_raw, slaney_filterbank, slaney_hz_to_mel,
    slaney_mel_to_hz,
};
use super::speaker::{reflect_pad_bct, squeeze_excite, Conv1dW};
use super::tensor_tests::{is_val, Res};

#[test]
fn frontend_slancy_hz_mel_roundtrip_and_constants() -> Res<()> {
    assert_eq!(slaney_hz_to_mel(1000.0), 15.0);
    assert_eq!(slaney_mel_to_hz(15.0), 1000.0);
    assert!((slaney_hz_to_mel(500.0) - 7.5).abs() < 1e-12);
    for hz in [0.0f64, 100.0, 700.0, 999.0, 1000.0, 3000.0, 12000.0] {
        let rt = slaney_mel_to_hz(slaney_hz_to_mel(hz));
        assert!((hz - rt).abs() < 1e-4, "round-trip {hz} -> {rt}");
    }
    let expected_2k = 15.0 + (2000.0f64 / 1000.0).ln() / 0.06875177742094912;
    assert!((slaney_hz_to_mel(2000.0) - expected_2k).abs() < 1e-12);
    let expected_below = 999.0 / (200.0 / 3.0);
    assert!((slaney_hz_to_mel(999.0) - expected_below).abs() < 1e-12);
    Ok(())
}

#[test]
fn frontend_slaney_filterbank_raw_peak_and_enorm() -> Res<()> {
    let fb = slaney_filterbank(24000, 1024, 128, 0.0, 12000.0)?;
    assert_eq!(fb.n_mels, 128);
    assert_eq!(fb.n_freq, 513);
    assert_eq!(fb.weights.len(), 128 * 513);
    assert_eq!(fb.row_hz.len(), 128);
    for m in [0usize, 15, 40, 127] {
        let [l, c, r] = fb.row_hz[m];
        assert!(l < c && c < r, "row {m} widths [{l}, {c}, {r}]");
        assert_eq!(mel_triangle_raw(c, l, c, r), 1.0, "raw peak at center == 1");
        assert_eq!(mel_triangle_raw(l, l, c, r), 0.0);
        assert_eq!(mel_triangle_raw(r, l, c, r), 0.0);
        let enorm = 2.0 / (r - l).max(1e-12);
        let row = &fb.weights[m * 513..(m + 1) * 513];
        let max_w = row.iter().copied().fold(0.0f64, f64::max);
        assert!(
            max_w > 0.5 * enorm && max_w <= enorm + 1e-9,
            "row {m} peak {max_w} vs enorm {enorm}"
        );
        assert!(row.iter().all(|&w| w >= 0.0 && w.is_finite()));
        let sum: f64 = row.iter().sum();
        assert!(sum > 0.0);
        for k in (0..513).step_by(7) {
            let f = 24000.0 * 0.5 * k as f64 / 512.0;
            let expect = mel_triangle_raw(f, l, c, r) * enorm;
            assert!(
                (row[k] - expect).abs() < 1e-9,
                "row {m} bin {k}: {} vs {expect}",
                row[k]
            );
        }
    }
    Ok(())
}

#[test]
fn frontend_qwen3_speaker_mel_sine_16k_shapes_floor_and_determinism() -> Res<()> {
    let dev = Device::Cpu;
    let n_in = 16000usize;
    let mut samples = Vec::with_capacity(n_in);
    for i in 0..n_in {
        let phase = 2.0 * std::f64::consts::PI * 440.0 * i as f64 / 16000.0;
        samples.push(phase.sin() as f32);
    }
    let m1 = compute_qwen3_speaker_mel(&samples, 16000, &dev)?;
    let expected_frames = mel::stft_frame_count_center_false(24000 + 2 * 384, 1024, 256);
    assert_eq!(expected_frames, 93);
    assert_eq!(m1.dims(), &[1, 128, expected_frames]);
    let v3 = m1.to_vec3::<f32>()?;
    let floor = 1e-5f32.ln() - 1e-4;
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    let mut low_sum = 0.0f64;
    let mut high_sum = 0.0f64;
    for (r, row) in v3[0].iter().enumerate().take(128) {
        for &v in row.iter().take(expected_frames) {
            assert!(v.is_finite());
            min_v = min_v.min(v);
            max_v = max_v.max(v);
            if r < 32 {
                low_sum += f64::from(v);
            } else if r >= 96 {
                high_sum += f64::from(v);
            }
        }
    }
    assert!(min_v >= floor, "mel min {min_v} < ln(1e-5) floor {floor}");
    assert!(
        max_v - min_v > 1.0,
        "mel must not be flat: {min_v}..{max_v}"
    );
    assert!(
        low_sum > high_sum,
        "440 Hz tone energy should concentrate in low mel rows"
    );
    let m2 = compute_qwen3_speaker_mel(&samples, 16000, &dev)?;
    assert_eq!(
        m1.flatten_all()?.to_vec1::<f32>()?,
        m2.flatten_all()?.to_vec1::<f32>()?
    );
    assert!(is_val(compute_qwen3_speaker_mel(&[], 24000, &dev)));
    assert!(is_val(compute_qwen3_speaker_mel(&samples, 0, &dev)));
    Ok(())
}

#[test]
fn frontend_reflect_pad_matches_reflect_index() -> Res<()> {
    let dev = Device::Cpu;
    let x = Tensor::from_vec(vec![10.0f32, 20.0, 30.0, 40.0, 50.0], (1, 1, 5), &dev)?;
    let padded = reflect_pad_bct(&x, 1, 1)?;
    assert_eq!(padded.dims(), &[1, 1, 7]);
    assert_eq!(
        padded.to_vec3::<f32>()?,
        vec![vec![vec![20.0, 10.0, 20.0, 30.0, 40.0, 50.0, 40.0]]]
    );
    let same = reflect_pad_bct(&x, 0, 0)?;
    assert_eq!(same.to_vec3::<f32>()?, x.to_vec3::<f32>()?);
    let one = Tensor::from_vec(vec![7.5f32], (1, 1, 1), &dev)?;
    let p2 = reflect_pad_bct(&one, 2, 2)?;
    assert_eq!(
        p2.to_vec3::<f32>()?,
        vec![vec![vec![7.5, 7.5, 7.5, 7.5, 7.5]]]
    );
    Ok(())
}

#[test]
fn frontend_squeeze_excite_hand_computed_values() -> Res<()> {
    let dev = Device::Cpu;
    let y = Tensor::from_vec(
        vec![2.0f32, 2.0, 2.0, 2.0, -1.0, -1.0, -1.0, -1.0],
        (1, 2, 4),
        &dev,
    )?;
    let se1 = Conv1dW {
        w: Tensor::from_vec(vec![1.0f32, -1.0], (1, 2, 1), &dev)?,
        b: Tensor::from_vec(vec![0.0f32], (1,), &dev)?,
    };
    let se2 = Conv1dW {
        w: Tensor::from_vec(vec![2.0f32, -1.0], (2, 1, 1), &dev)?,
        b: Tensor::from_vec(vec![0.0f32, 1.0], (2,), &dev)?,
    };
    let out = squeeze_excite(&se1, &se2, &y)?;
    assert_eq!(out.dims(), &[1, 2, 4]);
    let ov = out.to_vec3::<f32>()?;
    let s0 = 1.0f32 / (1.0 + (-6.0f32).exp());
    let s1 = 1.0f32 / (1.0 + (2.0f32).exp());
    for t in 0..4usize {
        assert!((ov[0][0][t] - 2.0 * s0).abs() < 1e-5);
        assert!((ov[0][1][t] - -s1).abs() < 1e-5);
    }
    let se1_relu = Conv1dW {
        w: se1.w.clone(),
        b: Tensor::from_vec(vec![-10.0f32], (1,), &dev)?,
    };
    let out_relu = squeeze_excite(&se1_relu, &se2, &y)?;
    let orv = out_relu.to_vec3::<f32>()?;
    let gate1 = 1.0f32 / (1.0 + (-1.0f32).exp());
    for t in 0..4usize {
        assert!(
            (orv[0][0][t] - 1.0).abs() < 1e-5,
            "relu-clamped gate0 gives 0.5*2=1.0"
        );
        assert!((orv[0][1][t] - -gate1).abs() < 1e-5);
    }
    Ok(())
}
