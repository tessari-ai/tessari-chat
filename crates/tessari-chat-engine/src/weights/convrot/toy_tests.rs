//! Toy convrot linear forward, rotation invariance and config refusal tests.

use candle_core::{DType, Device, Tensor};

use crate::error::Error;

use super::{
    dequantize_int8_weight_rows, int8_matmul_rowwise, parse_comfy_quant, quantize_activation_rows,
    rotate_activation_groups, ComfyQuantConfig, RotatedInt8Linear,
};

struct ToyData {
    qb: Vec<u8>,
    sw: Vec<f32>,
    x_rows: Vec<Vec<f32>>,
    expected_y_deq: Vec<Vec<f64>>,
    expected_y_orig: Vec<Vec<f64>>,
    expected_y_int8: Vec<Vec<f64>>,
}

fn read_toy() -> ToyData {
    let v: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/convrot_toy_case.json")).expect("toy json");
    let to_m64 = |key: &str| -> Vec<Vec<f64>> {
        v[key]
            .as_array()
            .expect("arr")
            .iter()
            .map(|r| {
                r.as_array()
                    .expect("row")
                    .iter()
                    .map(|x| x.as_f64().expect("v"))
                    .collect()
            })
            .collect()
    };
    let x_f64 = to_m64("x");
    let x_rows = x_f64
        .iter()
        .map(|r| {
            r.iter()
                .map(|&f| {
                    // Test fixture values converted via num_traits (no narrowing `as`).
                    num_traits::ToPrimitive::to_f32(&f).expect("f32 fixture value")
                })
                .collect()
        })
        .collect();
    let mut qb = Vec::new();
    for row in v["q_w_i8"].as_array().expect("q") {
        for x in row.as_array().expect("r") {
            let iv = x.as_i64().expect("i");
            let i8v = i8::try_from(iv).expect("i8 range");
            qb.push(i8v.to_le_bytes()[0]);
        }
    }
    let sw: Vec<f32> = v["scale_w"]
        .as_array()
        .expect("sw")
        .iter()
        .map(|x| num_traits::ToPrimitive::to_f32(&x.as_f64().expect("f")).expect("f32"))
        .collect();
    ToyData {
        qb,
        sw,
        x_rows,
        expected_y_deq: to_m64("expected_y_deq_matmul"),
        expected_y_orig: to_m64("expected_y"),
        expected_y_int8: to_m64("expected_y_int8_i32"),
    }
}

#[test]
fn convrot_toy_linear_invariance_and_exact_integer_forward() {
    let d = read_toy();
    let cfg = ComfyQuantConfig {
        format: "int8_tensorwise".into(),
        convrot: Some(true),
        convrot_groupsize: Some(16),
    };
    let layer =
        RotatedInt8Linear::from_parts(&d.qb, &d.sw, 4, 64, &cfg, DType::F32).expect("layer");
    assert_eq!(layer.quantized_byte_len(), 4 * 64);
    assert_eq!(layer.resident_cpu_bytes(), 4 * 64 + 4 * 4);
    assert_eq!(layer.group_size(), 16);

    let x_flat: Vec<f32> = d.x_rows.iter().flatten().copied().collect();
    let xf = Tensor::from_vec(x_flat.clone(), (3, 64), &Device::Cpu).expect("x tensor");

    // 1. Exact mechanism check: layer output == x_rot @ W_deq^T (actual dequantized stored weights).
    let got = layer
        .forward(&xf)
        .expect("forward")
        .to_vec2::<f32>()
        .expect("vec2");
    for (gr, er) in got.iter().zip(d.expected_y_deq.iter()) {
        for (a, b) in gr.iter().zip(er.iter()) {
            assert!(
                (f64::from(*a) - *b).abs() < 1e-3,
                "mechanism mismatch: got {a} want {b}"
            );
        }
    }

    // 2. Pure rotation orthogonality invariance (x @ R) @ W^T == x @ (W @ R)^T within 1e-4.
    let x_rot = rotate_activation_groups(&xf, 16).expect("x rot");
    let w_orig_64 =
        serde_json::from_str::<serde_json::Value>(include_str!("fixtures/convrot_toy_case.json"))
            .expect("j")["w_orig_float"]
            .as_array()
            .expect("w")
            .iter()
            .flat_map(|r| {
                r.as_array()
                    .expect("r")
                    .iter()
                    .map(|x| num_traits::ToPrimitive::to_f32(&x.as_f64().expect("v")).expect("f"))
            })
            .collect::<Vec<f32>>();
    let w_deq_t = Tensor::from_vec(w_orig_64.clone(), (4, 64), &Device::Cpu).expect("w orig");
    let w_rot_deq = rotate_activation_groups(&w_deq_t, 16).expect("w rot");
    let y_left = x_rot.matmul(&w_deq_t.t().expect("t")).expect("left");
    let y_right = xf.matmul(&w_rot_deq.t().expect("t")).expect("right");
    let a = y_left
        .flatten_all()
        .expect("fl")
        .to_vec1::<f32>()
        .expect("a");
    let b = y_right
        .flatten_all()
        .expect("fl")
        .to_vec1::<f32>()
        .expect("b");
    for (x, y) in a.iter().zip(b.iter()) {
        assert!(
            (x - y).abs() < 1e-3,
            "orthogonal invariance failed: {x} vs {y}"
        );
    }

    // 3. End-to-end closeness to unquantized original W (bounded by real quantization error).
    let mut max_q_err = 0.0f64;
    for (gr, er) in got.iter().zip(d.expected_y_orig.iter()) {
        for (a, b) in gr.iter().zip(er.iter()) {
            max_q_err = max_q_err.max((f64::from(*a) - *b).abs());
        }
    }
    assert!(
        max_q_err < 2.0,
        "quantized output far from original linear: max err {max_q_err}"
    );

    // 4. Exact integer Q_x / I32 accumulation path vs Python big-int oracle.
    let yi = layer
        .forward_quantized_i32(&xf)
        .expect("forward_quantized_i32")
        .to_vec2::<f32>()
        .expect("v");
    for (gr, er) in yi.iter().zip(d.expected_y_int8.iter()) {
        for (a, b) in gr.iter().zip(er.iter()) {
            assert!(
                (f64::from(*a) - *b).abs() < 1e-3,
                "int8 I32 forward mismatch: {a} vs {b}"
            );
        }
    }

    // Component cross-check of quantize + matmul rowwise
    let w_deq =
        dequantize_int8_weight_rows(&d.qb, &d.sw, 4, 64, DType::F32, &Device::Cpu).expect("w deq");
    assert_eq!(w_deq.dims(), &[4, 64]);
    let (qx, sx) = quantize_activation_rows(&x_flat, 3, 64, 16, true).expect("quant act");
    let q_w_i8: Vec<i8> = d.qb.iter().map(|b| i8::from_le_bytes([*b])).collect();
    let manual_i = int8_matmul_rowwise(&qx, &q_w_i8, &sx, &d.sw, 3, 4, 64).expect("int8 matmul");
    let exp_flat: Vec<f64> = d.expected_y_int8.iter().flatten().copied().collect();
    for (a, b) in manual_i.iter().zip(exp_flat.iter()) {
        assert!(
            (f64::from(*a) - *b).abs() < 1e-3,
            "int8_matmul_rowwise mismatch {a} vs {b}"
        );
    }
}

#[test]
fn non_convrot_int8_and_invalid_configs() {
    let qb = vec![4u8, 8, 16, 32];
    let cfg_plain =
        parse_comfy_quant(b"{\"format\":\"int8_tensorwise\",\"convrot\":false}").expect("cfg");
    let layer =
        RotatedInt8Linear::from_parts(&qb, &[0.5], 1, 4, &cfg_plain, DType::F32).expect("plain");
    assert_eq!(layer.group_size(), 0);
    let x = Tensor::from_vec(vec![1.0f32, 1.0, 1.0, 1.0], (1, 4), &Device::Cpu).expect("x");
    let y = layer
        .forward(&x)
        .expect("plain forward")
        .to_vec2::<f32>()
        .expect("vec2");
    assert!(
        (y[0][0] - 30.0).abs() < 1e-5,
        "plain int8 y={} expected 30",
        y[0][0]
    );

    match parse_comfy_quant(b"{\"format\":\"fp8\",\"convrot\":true}") {
        Err(Error::WeightsInvalid { detail }) => {
            assert!(
                detail.contains("format") || detail.contains("int8_tensorwise"),
                "reason: {detail}"
            )
        }
        other => panic!("expected format refusal, got {other:?}"),
    }
    let bad_cfg = ComfyQuantConfig {
        format: "int8_tensorwise".into(),
        convrot: Some(true),
        convrot_groupsize: Some(32),
    };
    match RotatedInt8Linear::from_parts(&[0u8; 64], &[1.0; 1], 1, 64, &bad_cfg, DType::F32) {
        Err(Error::WeightsInvalid { detail }) => {
            assert!(detail.contains("group size"), "reason: {detail}")
        }
        other => panic!("expected group size refusal, got {other:?}"),
    }
}
