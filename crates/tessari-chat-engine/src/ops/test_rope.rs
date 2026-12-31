//! RoPE layout math, inverse property and sinusoidal table tests.

use candle_core::{DType, Device, Tensor};

use super::{apply_rope, sinusoidal_embedding, RopeLayout};

#[test]
fn rope_half_split_and_interleaved_quarter_turn_literals() {
    let dev = Device::Cpu;
    let cos = Tensor::from_vec(vec![0.0f32, 0.0], 2, &dev).expect("cos");
    let sin = Tensor::from_vec(vec![1.0f32, 1.0], 2, &dev).expect("sin");

    let x1 = Tensor::from_vec(vec![1.0f32, 0.0, 0.0, 0.0], (1, 4), &dev).expect("x1");
    let y1 = apply_rope(&x1, &cos, &sin, RopeLayout::HalfSplit);
    assert!(y1.is_ok(), "rope half split failed: {y1:?}");
    assert_eq!(
        y1.expect("y").to_vec2::<f32>().expect("v"),
        vec![vec![0.0, 0.0, 1.0, 0.0]]
    );

    let x2 = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], (1, 4), &dev).expect("x2");
    let y2 = apply_rope(&x2, &cos, &sin, RopeLayout::Interleaved).expect("rope interleaved");
    assert_eq!(
        y2.to_vec2::<f32>().expect("v"),
        vec![vec![-2.0, 1.0, -4.0, 3.0]]
    );
}

#[test]
fn rope_inverse_roundtrip_and_odd_dim_refusal() {
    let dev = Device::Cpu;
    let angles = [0.3f32, 1.1, -0.7, 2.4];
    let cos =
        Tensor::from_vec(angles.iter().map(|a| a.cos()).collect::<Vec<_>>(), 4, &dev).expect("cos");
    let sin =
        Tensor::from_vec(angles.iter().map(|a| a.sin()).collect::<Vec<_>>(), 4, &dev).expect("sin");
    let neg_sin = sin.affine(-1.0, 0.0).expect("neg sin");
    let xv: Vec<f32> = (0..16).map(|i| (i as f32 * 0.37) - 2.5).collect();
    let x = Tensor::from_vec(xv.clone(), (2, 8), &dev).expect("x");

    for layout in [RopeLayout::HalfSplit, RopeLayout::Interleaved] {
        let f = apply_rope(&x, &cos, &sin, layout).expect("fwd");
        let inv = apply_rope(&f, &cos, &neg_sin, layout).expect("inv");
        let got = inv.to_vec2::<f32>().expect("vec2");
        for (r, orig_r) in got.iter().zip(xv.chunks(8)) {
            for (a, b) in r.iter().zip(orig_r.iter()) {
                assert!(
                    (a - b).abs() < 1e-4,
                    "rope roundtrip failed for {layout:?}: {a} vs {b}"
                );
            }
        }
    }

    let x_odd = Tensor::ones((1, 3), DType::F32, &dev).expect("odd");
    let c_odd = Tensor::ones(2, DType::F32, &dev).expect("cos odd");
    match apply_rope(&x_odd, &c_odd, &c_odd, RopeLayout::HalfSplit) {
        Err(e) => assert!(
            format!("{e}").contains("even"),
            "expected even-dim reason, got {e}"
        ),
        Ok(_) => panic!("odd head dim not refused"),
    }
}

#[test]
fn sinusoidal_embedding_zero_position_and_layout() {
    let t = sinusoidal_embedding(4, &[0.0, 1.0]);
    assert!(t.is_ok(), "sinusoidal failed: {t:?}");
    let t = t.expect("t");
    assert_eq!(t.dims(), &[2, 4]);
    let rows = t.to_vec2::<f32>().expect("vec2");
    assert_eq!(
        rows[0],
        vec![0.0, 0.0, 1.0, 1.0],
        "pos 0 sin=0 cos=1 layout [sin...,cos...]"
    );

    assert!(
        sinusoidal_embedding(3, &[0.0]).is_err(),
        "odd dim sinusoidal refused"
    );
}
