//! FP8 E4M3FN exhaustive table and scaled dequant tests (Cluster C RED).

use candle_core::{DType, Device, Tensor};
use serde::Deserialize;

use crate::error::Error;

use super::{dequantize_fp8, dequantize_fp8_from_source, e4m3fn_to_f32};
use crate::weights::safetensors::SafetensorsSource;
use crate::weights::test_support::{unique_temp_dir, write_safetensors_raw};

#[derive(Deserialize)]
struct Fp8File {
    cases: Vec<Fp8Case>,
}
#[derive(Deserialize)]
struct Fp8Case {
    byte: u8,
    bits_hex: String,
    #[serde(default)]
    is_nan: bool,
}

#[test]
fn e4m3fn_exhaustive_256_bit_exact_matches_torch() {
    let data: Fp8File =
        serde_json::from_str(include_str!("fixtures/fp8_table.json")).expect("fp8 json");
    assert_eq!(data.cases.len(), 256, "whole-corpus 256 byte domain check");
    for case in &data.cases {
        let got = e4m3fn_to_f32(case.byte);
        if case.is_nan {
            assert!(
                got.is_nan(),
                "byte 0x{:02x} expected NaN, got {got}",
                case.byte
            );
        } else {
            let want_bits = u32::from_str_radix(&case.bits_hex, 16).expect("hex bits");
            assert_eq!(
                got.to_bits(),
                want_bits,
                "byte 0x{:02x} expected bits {:08x}, got {:08x} (val {got})",
                case.byte,
                want_bits,
                got.to_bits()
            );
        }
    }
}

#[test]
fn e4m3fn_named_anchor_values_exact() {
    assert_eq!(e4m3fn_to_f32(0x00).to_bits(), 0.0f32.to_bits());
    assert_eq!(e4m3fn_to_f32(0x80).to_bits(), (-0.0f32).to_bits());
    assert_eq!(e4m3fn_to_f32(0x38), 1.0);
    assert_eq!(e4m3fn_to_f32(0xB8), -1.0);
    assert_eq!(e4m3fn_to_f32(0x7E), 448.0);
    assert_eq!(e4m3fn_to_f32(0xFE), -448.0);
    assert!(e4m3fn_to_f32(0x7F).is_nan());
    assert!(e4m3fn_to_f32(0xFF).is_nan());
    assert_eq!(e4m3fn_to_f32(0x01), 1.0 / 512.0);
}

#[test]
fn fp8_dequantize_scalar_and_row_scales_broadcast() {
    // 2x4 matrix with exact codes: 1.0 (0x38), 2.0 (0x40), 0.5 (0x30 -> exp=6 -> 2^-1), -1.0 (0xB8)
    let bytes = vec![0x38u8, 0x40, 0x30, 0xB8, 0x40, 0x40, 0x38, 0x38];
    // Row 0 = [1, 2, 0.5, -1], row 1 = [2, 2, 1, 1]
    let shape = [2usize, 4usize];

    let row_scale = Tensor::from_vec(vec![2.0f32, 0.5], (2, 1), &Device::Cpu).expect("row scale");
    let y = dequantize_fp8(&bytes, &shape, &row_scale, DType::F32, &Device::Cpu);
    assert!(y.is_ok(), "row scale dequant failed: {y:?}");
    let vals = y.expect("y").to_vec2::<f32>().expect("vec2");
    assert_eq!(
        vals,
        vec![vec![2.0, 4.0, 1.0, -2.0], vec![1.0, 1.0, 0.5, 0.5]]
    );

    let scalar_scale = Tensor::from_vec(vec![0.5f32], 1, &Device::Cpu).expect("scalar scale");
    let ys = dequantize_fp8(&bytes, &shape, &scalar_scale, DType::F32, &Device::Cpu)
        .expect("scalar scale deq");
    assert_eq!(
        ys.to_vec2::<f32>().expect("vec2"),
        vec![vec![0.5, 1.0, 0.25, -0.5], vec![1.0, 1.0, 0.5, 0.5]]
    );
}

#[test]
fn fp8_from_source_reads_scale_weight_and_refuses_non_fp8() {
    let dir = unique_temp_dir("fp8_src");
    let f32_w: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let f32_scale: Vec<u8> = [2.0f32].iter().flat_map(|v| v.to_le_bytes()).collect();
    let entries = vec![
        (
            "enc.0.weight".to_string(),
            "F8_E4M3",
            vec![2, 2],
            vec![0x38u8, 0x40, 0xB8, 0x38],
        ),
        (
            "enc.0.scale_weight".to_string(),
            "F32",
            vec![],
            f32_scale.clone(),
        ),
        ("plain.weight".to_string(), "F32", vec![2, 2], f32_w),
        ("plain.scale_weight".to_string(), "F32", vec![], f32_scale),
    ];
    let p = write_safetensors_raw(&dir.join("m.safetensors"), &entries, None, None);
    let src = SafetensorsSource::open(&p).expect("open synthetic st");

    let ok = dequantize_fp8_from_source(&src, "enc.0", DType::F32, &Device::Cpu);
    assert!(ok.is_ok(), "fp8 source dequant failed: {ok:?}");
    assert_eq!(
        ok.expect("ok").to_vec2::<f32>().expect("vec2"),
        vec![vec![2.0, 4.0], vec![-2.0, 2.0]]
    );

    match dequantize_fp8_from_source(&src, "plain", DType::F32, &Device::Cpu) {
        Err(Error::WeightsInvalid { detail }) => {
            assert!(
                detail.contains("F8_E4M3") || detail.contains("dtype"),
                "reason: {detail}"
            );
        }
        other => panic!("expected non-FP8 refusal, got {other:?}"),
    }
}
