//! Real convrot TE layer and UMT5 FP8 dequantization probes (read-only local files).

use std::path::Path;

use candle_core::{DType, Device, Tensor};

use super::super::fp8::{dequantize_fp8, dequantize_fp8_from_source};
use super::RotatedInt8Linear;
use crate::weights::safetensors::SafetensorsSource;
use crate::weights::SafetensorsSource as _ReexportCheck;

#[test]
#[ignore = "real local INT8 convrot TE single-layer forward CPU & Metal (read-only)"]
fn real_convrot_te_layer_forward() {
    let path = Path::new("/Users/boogvar/.tessari.ai/tessari-chat/models/media/photo/text_encoders/qwen3vl_8b_int8_convrot.safetensors");
    let src = SafetensorsSource::open(path).expect("open convrot TE");
    let prefix = "model.layers.0.self_attn.k_proj";
    let layer = RotatedInt8Linear::from_safetensors(&src, prefix, DType::F32)
        .expect("build convrot linear");
    assert_eq!(layer.in_features(), 4096);
    assert_eq!(layer.out_features(), 1024);
    assert_eq!(layer.group_size(), 256);
    assert_eq!(layer.quantized_byte_len(), 1024 * 4096);

    let x_vals: Vec<f32> = (0..2 * 4096)
        .map(|i| ((i * 13 % 31) as f32 - 15.0) * 0.03)
        .collect();
    let x_cpu = Tensor::from_vec(x_vals.clone(), (2, 4096), &Device::Cpu).expect("x cpu");
    let y_cpu = layer.forward(&x_cpu).expect("cpu forward");
    assert_eq!(y_cpu.dims(), &[2, 1024]);
    let yv = y_cpu
        .flatten_all()
        .expect("flat")
        .to_vec1::<f32>()
        .expect("vec");
    assert!(yv.iter().all(|v| v.is_finite()) && yv.iter().any(|v| v.abs() > 1e-4));

    if let Ok(metal) = crate::metal_device(0) {
        let x_m = x_cpu.to_device(&metal).expect("x to metal");
        let y_m = layer
            .forward(&x_m)
            .expect("metal forward")
            .to_dtype(DType::F32)
            .expect("f32");
        let ym_v = y_m
            .to_device(&Device::Cpu)
            .expect("to cpu")
            .to_vec2::<f32>()
            .expect("vec2");
        let mut max_d = 0.0f32;
        let cpu_rows = y_cpu.to_vec2::<f32>().expect("cpu vec");
        for (cpu_r, m_r) in cpu_rows.iter().zip(ym_v.iter()) {
            for (a, b) in cpu_r.iter().zip(m_r.iter()) {
                max_d = max_d.max((a - b).abs());
            }
        }
        assert!(max_d < 0.05, "CPU vs Metal convrot layer max diff {max_d}");
        println!("REAL CONVROT OK max_cpu_metal_diff={max_d}");
    }
    let _ = std::mem::size_of::<_ReexportCheck>();
}

#[test]
#[ignore = "real UMT5 FP8 scale_weight and dequant slice (read-only)"]
fn real_umt5_fp8_dequant_slice() {
    let path = Path::new("/Users/boogvar/.tessari.ai/tessari-chat/models/media/video/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors");
    let src = SafetensorsSource::open(path).expect("open UMT5");
    let prefix = "encoder.block.0.layer.0.SelfAttention.o";
    let scale = src
        .tensor(&format!("{prefix}.scale_weight"), &Device::Cpu)
        .expect("scale_weight");
    assert_eq!(scale.elem_count(), 1);
    let slice_bytes = src
        .raw_bytes_range(&format!("{prefix}.weight"), 0, 4 * 4096)
        .expect("4 rows slice");
    let y = dequantize_fp8(&slice_bytes, &[4, 4096], &scale, DType::F32, &Device::Cpu)
        .expect("dequant slice");
    assert_eq!(y.dims(), &[4, 4096]);
    let vals = y
        .flatten_all()
        .expect("flat")
        .to_vec1::<f32>()
        .expect("vec");
    assert!(vals.iter().all(|v| v.is_finite()) && vals.iter().any(|v| v.abs() > 0.0));

    // Full helper path on one full layer `o.weight` verifies scale_weight discovery
    let full = dequantize_fp8_from_source(&src, prefix, DType::F32, &Device::Cpu)
        .expect("full layer fp8 deq");
    assert_eq!(full.dims(), &[4096, 4096]);
    let top = full
        .narrow(0, 0, 4)
        .expect("top rows")
        .to_vec2::<f32>()
        .expect("vec2");
    assert!(top.iter().flatten().any(|v| v.abs() > 0.0));
    println!("REAL UMT5 FP8 OK full_shape={:?}", full.dims());
}
