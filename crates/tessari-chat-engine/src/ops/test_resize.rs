//! Area resize tests against exact fractions.Fraction golden vectors.

use candle_core::{Device, Tensor};
use serde::Deserialize;

use super::area_resize;

#[derive(Deserialize)]
struct AreaFile {
    cases: Vec<AreaCase>,
}
#[derive(Deserialize)]
struct AreaCase {
    shape: Vec<usize>,
    out_hw: Vec<usize>,
    input: Vec<f64>,
    expected: Vec<f64>,
}

#[test]
fn area_resize_matches_exact_fraction_rationals() {
    let f: AreaFile =
        serde_json::from_str(include_str!("fixtures/area_resize_ref.json")).expect("area json");
    assert_eq!(f.cases.len(), 4);
    for (idx, c) in f.cases.iter().enumerate() {
        let vals: Vec<f32> = c
            .input
            .iter()
            .map(|&v| num_traits::ToPrimitive::to_f32(&v).expect("f32"))
            .collect();
        let x = Tensor::from_vec(
            vals,
            candle_core::Shape::from(c.shape.clone()),
            &Device::Cpu,
        )
        .expect("x");
        let y = area_resize(&x, c.out_hw[0], c.out_hw[1]);
        assert!(y.is_ok(), "case {idx} area_resize failed: {y:?}");
        let y = y.expect("y");
        let mut want_shape = c.shape[..c.shape.len() - 2].to_vec();
        want_shape.extend_from_slice(&c.out_hw);
        assert_eq!(y.dims(), want_shape.as_slice(), "case {idx} shape");
        let got: Vec<f64> = y
            .flatten_all()
            .expect("fl")
            .to_vec1::<f32>()
            .expect("v")
            .iter()
            .map(|v| f64::from(*v))
            .collect();
        let max_d = got
            .iter()
            .zip(c.expected.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(max_d < 1e-5, "case {idx} area resize max diff {max_d}");
    }
}

#[test]
fn area_resize_3d_input_and_zero_output_refused() {
    let vals: Vec<f32> = (0..2 * 4 * 4).map(|i| i as f32).collect();
    let x3 = Tensor::from_vec(vals, (2, 4, 4), &Device::Cpu).expect("x3");
    let y3 = area_resize(&x3, 2, 2);
    assert!(y3.is_ok(), "3D area resize failed: {y3:?}");
    assert_eq!(y3.expect("y").dims(), &[2, 2, 2]);

    match area_resize(&x3, 0, 2) {
        Err(e) => {
            let msg = format!("{e}");
            assert!(
                msg.contains("positive") || msg.contains("zero"),
                "reason: {msg}"
            );
        }
        Ok(_) => panic!("zero out_h not refused"),
    }
}
