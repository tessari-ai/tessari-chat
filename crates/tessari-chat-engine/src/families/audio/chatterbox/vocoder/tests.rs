//! Non-ignored unit tests for HiFT vocoder primitives (Snake, conv wrappers, ISTFT, weight norm, fade).

use candle_core::{Device, Tensor};

use super::stft::{istft_from_complex_16, stft_real_imag_16};
use super::{apply_trim_fade, expected_mel2wav_keys, validate_mel2wav_key_set};
use crate::families::audio::chatterbox::ops::{
    conv1d_op, conv_transpose1d_op, merge_weight_norm, snake_act,
};

#[test]
fn chatterbox_s3gen_snake_activation_literal_values() {
    let dev = Device::Cpu;
    let x = Tensor::from_vec(vec![0.0f32, 0.5, -0.5], (1, 1, 3), &dev).expect("x");
    let alpha = Tensor::from_vec(vec![1.0f32], 1, &dev).expect("alpha");
    let y = snake_act(&x, &alpha).expect("snake ok");
    let vals = y
        .flatten_all()
        .expect("flat")
        .to_vec1::<f32>()
        .expect("vec");
    let exp1 = 0.5 + (0.5f64).sin().powi(2) / (1.0 + 1e-9);
    let exp2 = -0.5 + (-0.5f64).sin().powi(2) / (1.0 + 1e-9);
    assert!(vals[0].abs() < 1e-6);
    assert!(
        (f64::from(vals[1]) - exp1).abs() < 1e-6,
        "snake(0.5) mismatch: {}",
        vals[1]
    );
    assert!((f64::from(vals[2]) - exp2).abs() < 1e-6);
}

#[test]
fn chatterbox_s3gen_conv_transpose1d_wrapper_vs_naive() {
    let dev = Device::Cpu;
    // x [1, 2, 4], kernel [2, 3, 3] -> stride 2, padding 1 -> L_out = (4-1)*2 - 2 + 3 = 7
    let x_data: Vec<f32> = (0..8).map(|i| (i as f32 - 3.0) * 0.25).collect();
    let w_data: Vec<f32> = (0..18).map(|i| (i as f32 - 8.0) * 0.1).collect();
    let b_data: Vec<f32> = vec![0.1, -0.2, 0.3];
    let x = Tensor::from_vec(x_data.clone(), (1, 2, 4), &dev).expect("x");
    let w = Tensor::from_vec(w_data.clone(), (2, 3, 3), &dev).expect("w");
    let b = Tensor::from_vec(b_data.clone(), 3, &dev).expect("b");
    let y = conv_transpose1d_op(&x, &w, Some(&b), 2, 1).expect("conv_transpose1d ok");
    assert_eq!(y.dims(), &[1, 3, 7]);
    let got = y
        .flatten_all()
        .expect("flat")
        .to_vec1::<f32>()
        .expect("vec");

    let mut exp = [0.0f32; 3 * 7];
    for ci in 0..2 {
        for co in 0..3 {
            for li in 0..4 {
                let inp = x_data[ci * 4 + li];
                for k in 0..3 {
                    let out_pos = (li * 2 + k) as i64 - 1;
                    if (0..7).contains(&out_pos) {
                        exp[co * 7 + out_pos as usize] += inp * w_data[(ci * 3 + co) * 3 + k];
                    }
                }
            }
        }
    }
    for co in 0..3 {
        for t in 0..7 {
            exp[co * 7 + t] += b_data[co];
        }
    }
    let max_d = got
        .iter()
        .zip(exp.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_d < 1e-4, "conv_transpose1d naive max diff {max_d}");
}

#[test]
fn chatterbox_s3gen_conv1d_metal_matches_cpu() {
    let dev_c = Device::Cpu;
    let dev_m = crate::metal_device(0).expect("metal device available");
    let x_data: Vec<f32> = (0..64)
        .map(|i| ((i * 7 % 23) as f32 - 11.0) * 0.13)
        .collect();
    let w_data: Vec<f32> = (0..18)
        .map(|i| ((i * 5 % 19) as f32 - 9.0) * 0.07)
        .collect();
    for (stride, pad, dil) in [(1usize, 2usize, 2usize), (2usize, 1usize, 1usize)] {
        let x_c = Tensor::from_vec(x_data.clone(), (1, 2, 32), &dev_c).expect("xc");
        let w_c = Tensor::from_vec(w_data.clone(), (3, 2, 3), &dev_c).expect("wc");
        let yc = conv1d_op(&x_c, &w_c, None, stride, pad, dil).expect("cpu conv1d");
        let x_m = x_c.to_device(&dev_m).expect("xm");
        let w_m = w_c.to_device(&dev_m).expect("wm");
        let ym = conv1d_op(&x_m, &w_m, None, stride, pad, dil).expect("metal conv1d");
        assert_eq!(yc.dims(), ym.dims(), "CPU/Metal conv1d dims");
        let vc = yc
            .to_device(&dev_c)
            .expect("yc cpu")
            .flatten_all()
            .expect("f")
            .to_vec1::<f32>()
            .expect("v");
        let vm = ym
            .to_device(&dev_c)
            .expect("ym cpu")
            .flatten_all()
            .expect("f")
            .to_vec1::<f32>()
            .expect("v");
        let md = vc
            .iter()
            .zip(vm.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(md < 1e-4, "conv1d Metal vs CPU max diff {md} >= 1e-4");
    }
}

#[test]
fn chatterbox_s3gen_istft_stft_roundtrip_identity() {
    let n = 400usize;
    let x: Vec<f32> = (0..n)
        .map(|i| (0.05 * i as f32).sin() * 0.7 + (0.17 * i as f32).cos() * 0.2)
        .collect();
    let (re, im) = stft_real_imag_16(&x).expect("stft ok");
    assert_eq!(re.len(), 9);
    assert_eq!(im.len(), 9);
    let y = istft_from_complex_16(&re, &im).expect("istft ok");
    let expected_len = (re[0].len() - 1) * 4;
    assert_eq!(y.len(), expected_len);
    let mut max_d = 0.0f32;
    for i in 0..expected_len {
        max_d = max_d.max((y[i] - x[i]).abs());
    }
    assert!(max_d < 1e-3, "ISTFT roundtrip max diff {max_d} >= 1e-3");
}

#[test]
fn chatterbox_s3gen_weight_norm_merge_formula() {
    let dev = Device::Cpu;
    // g shape [2,1,1] = [6, 4], v row0 [3,0,0,0] norm 3 -> scaled [6,0..], row1 [0,0,4,0] norm 4 with g=4 -> [0,0,4,0]
    let v = Tensor::from_vec(
        vec![3.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0, 0.0],
        (2, 2, 2),
        &dev,
    )
    .expect("v");
    let g = Tensor::from_vec(vec![6.0f32, 4.0], (2, 1, 1), &dev).expect("g");
    let w = merge_weight_norm(&g, &v).expect("wn ok");
    assert_eq!(w.dims(), &[2, 2, 2]);
    let vals = w
        .flatten_all()
        .expect("flat")
        .to_vec1::<f32>()
        .expect("vec");
    assert!(
        (vals[0] - 6.0).abs() < 1e-6,
        "merged [0] expected 6, got {}",
        vals[0]
    );
    assert!(
        (vals[6] - 4.0).abs() < 1e-6,
        "merged [6] expected 4, got {}",
        vals[6]
    );
}

#[test]
fn chatterbox_s3gen_trim_fade_and_key_helpers() {
    let mut w = vec![1.0f32; 2000];
    apply_trim_fade(&mut w);
    assert!(
        w[..480].iter().all(|&v| v.abs() < 1e-9),
        "first 480 samples silenced"
    );
    assert!((w[960] - 1.0).abs() < 1e-9, "beyond fade window unchanged");
    let mid_angle = std::f32::consts::PI - (240.0f32 / 479.0f32) * std::f32::consts::PI;
    let expected_mid = (mid_angle.cos() + 1.0) / 2.0;
    assert!(
        (w[480 + 240] - expected_mid).abs() < 1e-5,
        "fade midpoint mismatch"
    );

    let keys = expected_mel2wav_keys();
    assert_eq!(keys.len(), 328);
    assert!(validate_mel2wav_key_set(&keys).is_ok());
}
