//! Streaming safetensors roundtrip and decode tests.

use std::path::Path;

use super::source::{st_dtype_byte_size, SafetensorsSource};
use crate::error::Error;
use crate::weights::test_support::{
    bytes_to_f32_vec, f32_to_bytes, unique_temp_dir, write_safetensors_raw,
};
use candle_core::{DType, Device};

#[test]
fn st_dtype_byte_sizes_supported_and_subbyte_refused() {
    use safetensors::Dtype;
    for (dt, sz) in [
        (Dtype::U8, 1),
        (Dtype::I8, 1),
        (Dtype::F8_E4M3, 1),
        (Dtype::F16, 2),
        (Dtype::BF16, 2),
        (Dtype::I16, 2),
        (Dtype::U16, 2),
        (Dtype::F32, 4),
        (Dtype::I32, 4),
        (Dtype::U32, 4),
        (Dtype::F64, 8),
        (Dtype::I64, 8),
        (Dtype::U64, 8),
    ] {
        assert_eq!(
            st_dtype_byte_size(dt).ok(),
            Some(sz),
            "byte size for {dt:?}"
        );
    }
    for bad in [
        Dtype::F4,
        Dtype::F6_E2M3,
        Dtype::F6_E3M2,
        Dtype::BOOL,
        Dtype::C64,
    ] {
        match st_dtype_byte_size(bad) {
            Err(Error::WeightsInvalid { detail }) => {
                assert!(detail.contains("dtype"), "reason: {detail}")
            }
            other => panic!("expected dtype size refusal for {bad:?}, got {other:?}"),
        }
    }
}
#[test]
fn st_roundtrip_multiple_dtypes_and_metadata_skip() {
    let f32_vals = vec![1.5f32, -2.0, 3.25, 0.0];
    let e1 = (
        "a.f32".to_string(),
        "F32",
        vec![2, 2],
        f32_to_bytes(&f32_vals),
    );
    let bf: Vec<u8> = [1.0f32, -0.5, 2.5]
        .iter()
        .flat_map(|v| half::bf16::from_f32(*v).to_le_bytes())
        .collect();
    let e2 = ("b.bf16".to_string(), "BF16", vec![3], bf);
    let i8b = vec![128u8, 255u8, 0u8, 127u8];
    let e3 = ("c.i8".to_string(), "I8", vec![4], i8b);
    let i64b: Vec<u8> = [10i64, -20].iter().flat_map(|v| v.to_le_bytes()).collect();
    let e4 = ("d.i64".to_string(), "I64", vec![2], i64b);
    let e5 = (
        "e.f8".to_string(),
        "F8_E4M3",
        vec![3],
        vec![0x38u8, 0xB8, 0x7E],
    );

    let dir = unique_temp_dir("st_roundtrip");
    let p = write_safetensors_raw(
        &dir.join("t.safetensors"),
        &[e1, e2, e3, e4, e5],
        Some("{\"format\":\"pt\"}"),
        None,
    );
    let src = SafetensorsSource::open(&p);
    assert!(src.is_ok(), "SafetensorsSource::open failed: {src:?}");
    let src = src.expect("checked");
    assert_eq!(src.len(), 5);
    assert_eq!(src.keys(), vec!["a.f32", "b.bf16", "c.i8", "d.i64", "e.f8"]);
    assert_eq!(src.shape("a.f32").ok(), Some(&[2usize, 2][..]));
    assert!(matches!(src.dtype("a.f32"), Ok(safetensors::Dtype::F32)));

    let t0 = src.tensor("a.f32", &Device::Cpu).expect("f32 tensor");
    assert_eq!(
        t0.to_vec2::<f32>().ok(),
        Some(vec![vec![1.5, -2.0], vec![3.25, 0.0]])
    );

    let t_bf = src.tensor("b.bf16", &Device::Cpu).expect("bf16 tensor");
    assert_eq!(
        t_bf.to_vec1::<half::bf16>().ok(),
        Some(vec![
            half::bf16::from_f32(1.0),
            half::bf16::from_f32(-0.5),
            half::bf16::from_f32(2.5)
        ])
    );

    let t_i8 = src
        .tensor_as("c.i8", DType::F32, &Device::Cpu)
        .expect("i8 tensor");
    assert_eq!(
        t_i8.to_vec1::<f32>().ok(),
        Some(vec![-128.0, -1.0, 0.0, 127.0])
    );

    let t_i64 = src.tensor("d.i64", &Device::Cpu).expect("i64 tensor");
    assert_eq!(t_i64.dtype(), DType::I64);
    assert_eq!(t_i64.to_vec1::<i64>().ok(), Some(vec![10, -20]));

    let t_f8 = src
        .tensor_as("e.f8", DType::F32, &Device::Cpu)
        .expect("fp8 tensor");
    assert_eq!(t_f8.to_vec1::<f32>().ok(), Some(vec![1.0, -1.0, 448.0]));

    assert!(matches!(
        src.tensor("nope.missing", &Device::Cpu),
        Err(Error::WeightsNotFound { .. })
    ));
}
#[test]
fn st_raw_bytes_range_and_i8_values_exact() {
    let vals = vec![10.0f32, 20.0, 30.0, 40.0, 50.0, 60.0];
    let raw = f32_to_bytes(&vals);
    let dir = unique_temp_dir("st_range");
    let p = write_safetensors_raw(
        &dir.join("r.st"),
        &[("w".into(), "F32", vec![6], raw.clone())],
        None,
        None,
    );
    let src = SafetensorsSource::open(&p).expect("open st");
    assert_eq!(src.raw_bytes("w").ok(), Some(raw.clone()));
    let sub = src.raw_bytes_range("w", 8, 12);
    assert_eq!(sub.ok(), Some(f32_to_bytes(&[30.0, 40.0, 50.0])));
    assert!(
        src.raw_bytes_range("w", 20, 8).is_err(),
        "range past tensor end refused"
    );
    assert!(
        src.raw_bytes_range("w", u64::MAX, 8).is_err(),
        "overflowing range refused"
    );
    assert_eq!(bytes_to_f32_vec(&raw).len(), 6);
}
#[test]
#[ignore = "real safetensors headers on multi-GB local files (read-only, seek slices only)"]
fn real_safetensors_headers_stream_strict() {
    let root = Path::new("/Users/boogvar/.tessari.ai/tessari-chat/models/media");
    let te = SafetensorsSource::open(
        root.join("photo/text_encoders/qwen3vl_8b_int8_convrot.safetensors"),
    )
    .expect("open convrot TE");
    assert_eq!(te.len(), 1258, "convrot TE entry count");
    let norm = te
        .tensor_as(
            "model.layers.0.input_layernorm.weight",
            DType::F32,
            &Device::Cpu,
        )
        .expect("load small norm");
    let nv = norm.to_vec1::<f32>().expect("norm vec");
    assert_eq!(nv.len(), 4096);
    assert!(nv.iter().all(|v| v.is_finite() && *v != 0.0));

    let umt5 = SafetensorsSource::open(
        root.join("video/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors"),
    )
    .expect("open UMT5");
    assert!(umt5.contains("spiece_model"), "spiece_model present");
    let sw = umt5
        .raw_bytes("encoder.block.0.layer.0.SelfAttention.o.scale_weight")
        .expect("read scalar scale_weight");
    assert_eq!(sw.len(), 4);
    let scale = bytes_to_f32_vec(&sw)[0];
    assert!(
        scale.is_finite() && scale > 0.0,
        "positive fp8 scale, got {scale}"
    );
    let slice = umt5
        .raw_bytes_range(
            "encoder.block.0.layer.0.SelfAttention.o.weight",
            0,
            8 * 4096,
        )
        .expect("row slice");
    assert_eq!(slice.len(), 8 * 4096);
    println!(
        "REAL SAFETENSORS OK convrot_keys={} umt5_keys={} scale={scale}",
        te.len(),
        umt5.len()
    );
}
