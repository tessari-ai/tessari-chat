//! GGUF tensor bridge (raw bytes, F32/BF16/F16, QMatMul) and real-file tests.

use super::{ggml_dtype_code, GgufDirectory, GgufSource};
use crate::weights::test_support::{
    build_gguf_v3, f32_to_bytes, unique_temp_dir, write_bytes, RawTensorSpec,
};
use candle_core::quantized::gguf_file::Content;
use candle_core::quantized::{GgmlDType, QMatMul, QTensor};
use candle_core::{DType, Device, Module, Tensor};
use std::fs::File;

#[test]
fn gguf_raw_and_float_tensors_roundtrip_exact() {
    let vals: Vec<f32> = (0..8).map(|i| i as f32 * 1.25 - 4.0).collect();
    let f32_bytes = f32_to_bytes(&vals);
    let bf_vals: Vec<half::bf16> = vals.iter().map(|v| half::bf16::from_f32(*v)).collect();
    let bf_bytes: Vec<u8> = bf_vals.iter().flat_map(|b| b.to_le_bytes()).collect();
    let f16_vals: Vec<half::f16> = vals.iter().map(|v| half::f16::from_f32(*v)).collect();
    let f16_bytes: Vec<u8> = f16_vals.iter().flat_map(|b| b.to_le_bytes()).collect();

    let bytes = build_gguf_v3(
        32,
        true,
        &[],
        &[
            RawTensorSpec {
                name: "w.f32".into(),
                dtype_code: 0,
                gguf_dims: vec![4, 2],
                bytes: f32_bytes.clone(),
            },
            RawTensorSpec {
                name: "w.bf16".into(),
                dtype_code: 30,
                gguf_dims: vec![8],
                bytes: bf_bytes,
            },
            RawTensorSpec {
                name: "w.f16".into(),
                dtype_code: 1,
                gguf_dims: vec![8],
                bytes: f16_bytes,
            },
        ],
    );
    let dir = unique_temp_dir("gguf_roundtrip");
    let path = write_bytes(&dir.join("roundtrip.gguf"), &bytes);
    let src = GgufSource::open(&path);
    assert!(src.is_ok(), "GgufSource::open failed: {src:?}");
    let src = src.expect("checked");

    let raw0 = src.raw_tensor_bytes("w.f32");
    assert!(raw0.is_ok(), "raw_tensor_bytes failed: {raw0:?}");
    assert_eq!(raw0.expect("raw"), f32_bytes);

    let t0 = src.tensor_as("w.f32", DType::F32, &Device::Cpu);
    assert!(t0.is_ok(), "tensor f32 failed: {t0:?}");
    let t0 = t0.expect("t0");
    assert_eq!(t0.dims(), &[2, 4]);
    assert_eq!(
        t0.to_vec2::<f32>().ok(),
        Some(vec![vals[0..4].to_vec(), vals[4..8].to_vec()])
    );

    let t_bf = src
        .tensor_as("w.bf16", DType::F32, &Device::Cpu)
        .expect("bf16 tensor");
    assert_eq!(t_bf.to_vec1::<f32>().ok(), Some(vals.clone()));
    let t_f16 = src
        .tensor_as("w.f16", DType::BF16, &Device::Cpu)
        .expect("f16 tensor");
    assert_eq!(t_f16.dtype(), DType::BF16);
}

#[test]
fn gguf_quantized_qtensor_and_qmatmul_match_candle_reference() {
    let dev = Device::Cpu;
    for (ggml_dt, code, rows, cols) in [
        (GgmlDType::Q4_0, 2u32, 8usize, 32usize),
        (GgmlDType::Q5K, 13u32, 4usize, 256usize),
        (GgmlDType::Q4K, 12u32, 4usize, 256usize),
    ] {
        let vals: Vec<f32> = (0..rows * cols)
            .map(|i| ((i * 37 % 23) as f32 - 11.0) * 0.13)
            .collect();
        let w = Tensor::from_vec(vals, (rows, cols), &dev).expect("weight tensor");
        let ref_qt = QTensor::quantize(&w, ggml_dt).expect("quantize reference");
        let raw = ref_qt.data().expect("qtensor raw bytes").into_owned();

        let bytes = build_gguf_v3(
            32,
            true,
            &[],
            &[RawTensorSpec {
                name: "blk.0.weight".into(),
                dtype_code: code,
                gguf_dims: vec![cols as u64, rows as u64],
                bytes: raw.clone(),
            }],
        );
        let dir = unique_temp_dir("gguf_q");
        let path = write_bytes(&dir.join("q.gguf"), &bytes);
        let src = GgufSource::open(&path).expect("open gguf source");

        let got_qt = src.qtensor("blk.0.weight", &Device::Cpu);
        assert!(
            got_qt.is_ok(),
            "qtensor load failed for {ggml_dt:?}: {got_qt:?}"
        );
        let got_qt = got_qt.expect("checked");
        assert_eq!(got_qt.dtype(), ggml_dt);
        assert_eq!(got_qt.shape().dims(), &[rows, cols]);
        let got_bytes = got_qt.data().ok().map(|c| c.into_owned());
        assert_eq!(
            got_bytes,
            Some(raw),
            "quantized block bytes must be identical"
        );

        let ref_qm = QMatMul::from_qtensor(ref_qt).expect("ref qmatmul");
        let got_qm = src
            .qmatmul("blk.0.weight", &Device::Cpu)
            .expect("src qmatmul");
        let x_vals: Vec<f32> = (0..3 * cols).map(|i| (i % 17) as f32 * 0.1).collect();
        let x = Tensor::from_vec(x_vals, (3, cols), &dev).expect("x");
        let y_ref = Module::forward(&ref_qm, &x)
            .expect("ref forward")
            .to_vec2::<f32>()
            .expect("vec2");
        let y_got = Module::forward(&got_qm, &x)
            .expect("got forward")
            .to_vec2::<f32>()
            .expect("vec2");
        for (r0, r1) in y_ref.iter().zip(y_got.iter()) {
            for (a, b) in r0.iter().zip(r1.iter()) {
                assert!(
                    (a - b).abs() < 1e-4,
                    "qmatmul mismatch {a} vs {b} for {ggml_dt:?}"
                );
            }
        }
    }
}

#[test]
fn gguf_directory_matches_candle_content_header_fields() {
    let vals = vec![0.25f32; 64];
    let bytes = build_gguf_v3(
        64,
        true,
        &[("general.name", super::GgufValue::Str("unit".into()))],
        &[
            RawTensorSpec {
                name: "w1".into(),
                dtype_code: 0,
                gguf_dims: vec![8, 8],
                bytes: f32_to_bytes(&vals),
            },
            RawTensorSpec {
                name: "w2".into(),
                dtype_code: 0,
                gguf_dims: vec![16],
                bytes: f32_to_bytes(&vals[..16]),
            },
        ],
    );
    let dir_path = unique_temp_dir("gguf_xchk").join("x.gguf");
    let path = write_bytes(&dir_path, &bytes);

    let our =
        GgufDirectory::read_from(&mut File::open(&path).expect("open ours")).expect("our header");
    let candle =
        Content::read(&mut File::open(&path).expect("open candle")).expect("candle Content::read");
    assert_eq!(
        our.data_offset, candle.tensor_data_offset,
        "data_offset mismatch vs candle"
    );
    assert_eq!(our.tensors.len(), candle.tensor_infos.len());
    for (name, info) in &candle.tensor_infos {
        let o = our.tensors.get(name).expect("our entry present");
        assert_eq!(o.dtype, info.ggml_dtype);
        assert_eq!(ggml_dtype_code(o.dtype), ggml_dtype_code(info.ggml_dtype));
        assert_eq!(o.shape, info.shape.dims(), "shape mismatch on {name}");
        assert_eq!(o.rel_offset, info.offset, "rel_offset mismatch on {name}");
    }
}

#[test]
#[ignore = "real local GGUF headers on disk (read-only)"]
fn real_gguf_directory_matches_reference() {
    let root = std::path::Path::new("/Users/boogvar/.tessari.ai/tessari-chat/models/media");
    let cases = [
        (
            root.join("photo/diffusion_models/qwen-image-2.1-step90000-Q5_K_M.gguf"),
            297usize,
            "transformer_blocks.0.attn.norm_q.weight",
        ),
        (
            root.join("video/diffusion_models/wan2.1-t2v-14b-Q4_K_M.gguf"),
            1095usize,
            "blocks.0.cross_attn.norm_q.weight",
        ),
    ];
    for (idx, (path, expected_count, norm_name)) in cases.into_iter().enumerate() {
        assert!(path.is_file(), "real GGUF missing: {path:?}");
        let src = GgufSource::open(&path).expect("open real gguf");
        assert_eq!(src.keys().len(), expected_count, "tensor count on {path:?}");
        if idx == 0 {
            let mut f = File::open(&path).expect("open candle file");
            let candle = Content::read(&mut f).expect("candle Content::read real qwen");
            assert_eq!(src.directory().data_offset, candle.tensor_data_offset);
            for (name, info) in &candle.tensor_infos {
                let ours = src
                    .directory()
                    .tensors
                    .get(name)
                    .expect("tensor entry present");
                assert_eq!(ours.shape, info.shape.dims(), "shape mismatch {name}");
                assert_eq!(ours.rel_offset, info.offset, "offset mismatch {name}");
                assert_eq!(ours.dtype, info.ggml_dtype, "dtype mismatch {name}");
            }
        } else {
            // Wan DiT has 5D patch_embedding.weight (candle Content::read caps rank at 4).
            let patch = src
                .directory()
                .tensor_info("patch_embedding.weight")
                .expect("wan patch_embedding");
            assert_eq!(
                patch.shape.len(),
                5,
                "Wan patch_embedding should be 5D, got {:?}",
                patch.shape
            );
            // Non-overlap property across all 1095 absolute tensor byte ranges
            let mut spans: Vec<(u64, u64)> = src
                .directory()
                .tensors
                .values()
                .map(|t| (t.absolute_offset, t.size_bytes))
                .collect();
            spans.sort_by_key(|(s, _)| *s);
            for pair in spans.windows(2) {
                assert!(
                    pair[0].0 + pair[0].1 <= pair[1].0,
                    "overlapping Wan tensor byte ranges"
                );
            }
        }
        let ours_t = src
            .tensor_as(norm_name, DType::F32, &Device::Cpu)
            .expect("norm tensor load");
        let vals = ours_t
            .flatten_all()
            .expect("flatten")
            .to_vec1::<f32>()
            .expect("to_vec1");
        assert!(
            !vals.is_empty() && vals.iter().all(|v| v.is_finite()),
            "norm values finite"
        );
        let q_name = if idx == 0 {
            "transformer_blocks.0.attn.to_q.weight"
        } else {
            "blocks.0.self_attn.q.weight"
        };
        let qt = src
            .qtensor(q_name, &Device::Cpu)
            .expect("quantized tensor load");
        assert!(matches!(
            qt.dtype(),
            GgmlDType::Q4K | GgmlDType::Q5K | GgmlDType::Q6K
        ));
        println!(
            "REAL GGUF OK {} tensors={} data_offset={} q_shape={:?}",
            path.display(),
            src.keys().len(),
            src.directory().data_offset,
            qt.shape().dims()
        );
    }
}
