//! LinearLayer hand-matrix LoRA residual, quantized base immutability and GGUF source tests.

use std::sync::Arc;

use candle_core::quantized::{GgmlDType, QMatMul, QTensor};
use candle_core::{Device, Module, Tensor};

use super::{LinearKind, LinearLayer, LinearWeightSource};
use crate::error::Error;
use crate::weights::gguf::GgufSource;
use crate::weights::lora::LoraAdapter;
use crate::weights::test_support::{build_gguf_v3, unique_temp_dir, write_bytes, RawTensorSpec};

fn t2(rows: usize, cols: usize, vals: &[f32]) -> Tensor {
    Tensor::from_vec(vals.to_vec(), (rows, cols), &Device::Cpu).expect("tensor 2d")
}

#[test]
fn linear_dense_with_two_lora_adapters_matches_hand_matrix_and_bias_diff() {
    // Base W [3, 4]: rows [1,0,0,0], [0,1,0,0], [0,0,1,0]
    let w = t2(
        3,
        4,
        &[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
    );
    let bias = Tensor::from_vec(vec![0.5f32, -0.5, 1.0], 3, &Device::Cpu).expect("bias");
    // Adapter A (computed by hand earlier): down [[1,0,0,1],[0,1,1,0]] (2x4), up [[1,0],[0,1],[2,2]] (3x2), scale 0.5
    let ad1 = LoraAdapter {
        down: t2(2, 4, &[1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0]),
        up: t2(3, 2, &[1.0, 0.0, 0.0, 1.0, 2.0, 2.0]),
        scale: 0.5,
    };
    // Second adapter small identity scale 0.25: down 1x4 [[1,1,0,0]], up 3x1 [[1],[2],[0]], scale 0.25
    let ad2 = LoraAdapter {
        down: t2(1, 4, &[1.0, 1.0, 0.0, 0.0]),
        up: t2(3, 1, &[1.0, 2.0, 0.0]),
        scale: 0.25,
    };

    let layer = LinearLayer::new(
        LinearKind::Dense {
            weight: w,
            bias: Some(bias),
        },
        vec![ad1.clone(), ad2.clone()],
    )
    .with_bias_diff(Tensor::from_vec(vec![1.0f32, 1.0, -1.0], 3, &Device::Cpu).expect("bd"));

    let x = t2(2, 4, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    let y = layer.forward(&x);
    assert!(y.is_ok(), "LinearLayer::forward failed: {y:?}");
    let got = y.expect("y").to_vec2::<f32>().expect("vec2");

    // Hand computation via pure Python-equivalent algebra in test written explicitly:
    // Row 0: base = [1,2,3] + bias [0.5,-0.5,1] = [1.5, 1.5, 4.0]
    // ad1: h=[5,5], r=[5,5,20]*0.5=[2.5,2.5,10.0]
    // ad2: h2 = [1+2]=3, r2 = [3,6,0]*0.25=[0.75,1.5,0.0]
    // bias_diff = [1,1,-1] -> total row0 = [1.5+2.5+0.75+1, 1.5+2.5+1.5+1, 4.0+10.0+0+(-1)] = [5.75, 6.5, 13.0]
    // Row 1: base = [5,6,7]+[0.5,-0.5,1] = [5.5,5.5,8.0]
    // ad1: h=[13,13] -> r=[6.5,6.5,26.0]; ad2: h2=5+6=11 -> r2=[2.75,5.5,0]; bd=[1,1,-1]
    // total row1 = [5.5+6.5+2.75+1, 5.5+6.5+5.5+1, 8.0+26.0+0-1] = [15.75, 18.5, 33.0]
    assert_eq!(got, vec![vec![5.75, 6.5, 13.0], vec![15.75, 18.5, 33.0]]);

    // Multi-rank input [2, 1, 4] keeps leading shape [2, 1, 3]
    let x3 = Tensor::from_vec(
        vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        (2, 1, 4),
        &Device::Cpu,
    )
    .expect("x3");
    let y3 = layer.forward(&x3).expect("rank3 forward");
    assert_eq!(y3.dims(), &[2, 1, 3]);
}

#[test]
fn quantized_base_qmatmul_preserved_and_lora_adds_residual_without_merging() {
    let dev = Device::Cpu;
    let w_vals: Vec<f32> = (0..4 * 32)
        .map(|i| ((i * 7 % 11) as f32 - 5.0) * 0.5)
        .collect();
    let w = Tensor::from_vec(w_vals, (4, 32), &dev).expect("w");
    let qt = QTensor::quantize(&w, GgmlDType::Q4_0).expect("quantize base");
    let qt_arc = Arc::new(qt);
    let bytes_before = qt_arc.data().expect("raw before").into_owned();

    let qm = QMatMul::from_arc(Arc::clone(&qt_arc)).expect("qmatmul from arc");
    let base_only = LinearLayer::new(LinearKind::Quant(qm.clone()), vec![]);
    // Adapter rank 2, in 32, out 4 non-trivial values
    let down_vals: Vec<f32> = (0..2 * 32).map(|i| (i % 5) as f32 * 0.1 - 0.2).collect();
    let up_vals: Vec<f32> = (0..4 * 2).map(|i| (i % 3) as f32 * 0.2 + 0.1).collect();
    let ad = LoraAdapter {
        down: t2(2, 32, &down_vals),
        up: t2(4, 2, &up_vals),
        scale: 1.25,
    };
    let with_lora = LinearLayer::new(LinearKind::Quant(qm.clone()), vec![ad.clone()]);

    let x_vals: Vec<f32> = (0..3 * 32).map(|i| (i % 9) as f32 * 0.15).collect();
    let x = t2(3, 32, &x_vals);

    let y_base = base_only.forward(&x);
    assert!(y_base.is_ok(), "quant base forward failed: {y_base:?}");
    let y_lora = with_lora.forward(&x);
    assert!(y_lora.is_ok(), "quant+lora forward failed: {y_lora:?}");

    let ref_direct = Module::forward(&qm, &x).expect("ref direct");
    let yb = y_base.expect("yb").to_vec2::<f32>().expect("v");
    let yr = ref_direct.to_vec2::<f32>().expect("ref vec");
    for (r0, r1) in yb.iter().zip(yr.iter()) {
        for (a, b) in r0.iter().zip(r1.iter()) {
            assert!(
                (a - b).abs() < 1e-3,
                "quant base forward differs from QMatMul ref: {a} vs {b}"
            );
        }
    }
    let yl = y_lora.expect("yl").to_vec2::<f32>().expect("vl");
    let diff_sum: f32 = yl
        .iter()
        .zip(&yb)
        .flat_map(|(a, b)| a.iter().zip(b))
        .map(|(a, b)| (a - b).abs())
        .sum();
    assert!(
        diff_sum > 0.1,
        "LoRA residual did not change output (diff_sum={diff_sum})"
    );

    // Quantized base storage bytes must be identical (never mutated or merged)
    let bytes_after = qt_arc.data().expect("raw after").into_owned();
    assert_eq!(
        bytes_before, bytes_after,
        "quantized base weights were mutated!"
    );
}

#[test]
fn linear_from_gguf_source_and_weight_source_trait() {
    let dev = Device::Cpu;
    let w_vals: Vec<f32> = (0..4 * 32)
        .map(|i| ((i * 5 % 13) as f32 - 6.0) * 0.2)
        .collect();
    let w = Tensor::from_vec(w_vals, (4, 32), &dev).expect("w");
    let qt = QTensor::quantize(&w, GgmlDType::Q4_0).expect("quant");
    let raw = qt.data().expect("data").into_owned();

    let f32_bias: Vec<u8> = [0.1f32, 0.2, 0.3, 0.4]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let bytes = build_gguf_v3(
        32,
        true,
        &[],
        &[
            RawTensorSpec {
                name: "blk.0.q.weight".into(),
                dtype_code: 2,
                gguf_dims: vec![32, 4],
                bytes: raw,
            },
            RawTensorSpec {
                name: "blk.0.q.bias".into(),
                dtype_code: 0,
                gguf_dims: vec![4],
                bytes: f32_bias,
            },
        ],
    );
    let path = write_bytes(&unique_temp_dir("lin_gguf").join("l.gguf"), &bytes);
    let src = GgufSource::open(&path).expect("open gguf source");

    let ws: &dyn LinearWeightSource = &src;
    assert!(ws.contains_weight("blk.0.q.weight"));
    assert!(!ws.contains_weight("nope"));

    let layer =
        LinearLayer::from_gguf_source(&src, "blk.0.q.weight", Some("blk.0.q.bias"), &dev, None);
    assert!(layer.is_ok(), "from_gguf_source failed: {layer:?}");
    let layer = layer.expect("layer");
    assert!(layer.adapters.is_empty());
    let x = t2(
        2,
        32,
        &(0..64).map(|i| (i % 7) as f32 * 0.2).collect::<Vec<_>>(),
    );
    let y = layer.forward(&x);
    assert!(y.is_ok(), "gguf linear forward failed: {y:?}");
    assert_eq!(y.expect("y").dims(), &[2, 4]);

    // Missing weight error names WeightsNotFound
    assert!(matches!(
        LinearLayer::from_gguf_source(&src, "missing.w", None, &dev, None),
        Err(Error::WeightsNotFound { .. })
    ));
}

#[test]
fn lora_adapter_wrong_rank_dimension_refused() {
    let w = t2(
        3,
        4,
        &[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
    );
    let bad_ad = LoraAdapter {
        down: t2(2, 5, &[1.0; 10]),
        up: t2(3, 2, &[1.0; 6]),
        scale: 1.0,
    };
    let layer = LinearLayer::new(
        LinearKind::Dense {
            weight: w,
            bias: None,
        },
        vec![bad_ad],
    );
    let x = t2(1, 4, &[1.0, 2.0, 3.0, 4.0]);
    let y = layer.forward(&x);
    match y {
        Err(Error::WeightsInvalid { detail }) => assert!(
            detail.contains("adapter"),
            "expected adapter mismatch reason, got {detail}"
        ),
        other => panic!("expected LoRA adapter refusal, got {other:?}"),
    }
}
