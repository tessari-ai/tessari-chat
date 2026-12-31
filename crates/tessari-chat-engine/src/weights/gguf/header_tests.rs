//! GGUF header parsing and dtype table unit tests.

use super::{ggml_dtype_code, ggml_dtype_from_code, GgufDirectory, GgufValue};
use crate::error::Error;
use crate::weights::test_support::{build_gguf_v3, RawTensorSpec};
use candle_core::quantized::GgmlDType;
use std::io::Cursor;

#[test]
fn ggml_dtype_codes_match_candle_table() {
    let expected = [
        (0, GgmlDType::F32),
        (1, GgmlDType::F16),
        (2, GgmlDType::Q4_0),
        (3, GgmlDType::Q4_1),
        (6, GgmlDType::Q5_0),
        (7, GgmlDType::Q5_1),
        (8, GgmlDType::Q8_0),
        (9, GgmlDType::Q8_1),
        (10, GgmlDType::Q2K),
        (11, GgmlDType::Q3K),
        (12, GgmlDType::Q4K),
        (13, GgmlDType::Q5K),
        (14, GgmlDType::Q6K),
        (15, GgmlDType::Q8K),
        (30, GgmlDType::BF16),
    ];
    for (code, dt) in expected {
        let got = ggml_dtype_from_code(code);
        assert!(
            got.is_ok(),
            "ggml_dtype_from_code({code}) returned Err: {got:?}"
        );
        assert_eq!(got.ok(), Some(dt), "code {code} dtype mismatch");
        assert_eq!(
            ggml_dtype_code(dt),
            code,
            "inverse code for {dt:?} mismatch"
        );
    }
    for bad in [4u32, 5, 16, 29, 31, 999, u32::MAX] {
        assert!(matches!(
            ggml_dtype_from_code(bad),
            Err(Error::WeightsInvalid { .. })
        ));
    }
    assert_eq!(GgmlDType::Q4K.block_size(), 256);
    assert_eq!(GgmlDType::Q4_0.block_size(), 32);
}
#[test]
fn gguf_header_parses_metadata_alignment_and_shapes() {
    let f32_vals: Vec<f32> = (0..32).map(|i| i as f32 * 0.5 - 3.0).collect();
    let f32_bytes: Vec<u8> = f32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let q4_bytes = vec![0xABu8; 18];
    let bytes = build_gguf_v3(
        64,
        true,
        &[
            ("custom.str", GgufValue::Str("hello-gguf".into())),
            ("custom.u64", GgufValue::U64(42)),
            ("custom.neg", GgufValue::I32(-7)),
            (
                "custom.arr",
                GgufValue::Array(vec![GgufValue::U32(1), GgufValue::U32(2)]),
            ),
        ],
        &[
            RawTensorSpec {
                name: "z.linear.weight".into(),
                dtype_code: 0,
                gguf_dims: vec![16, 2],
                bytes: f32_bytes,
            },
            RawTensorSpec {
                name: "a.quant.weight".into(),
                dtype_code: 2,
                gguf_dims: vec![32, 1],
                bytes: q4_bytes,
            },
        ],
    );
    let file_len = bytes.len() as u64;
    let mut cur = Cursor::new(bytes);
    let dir_res = GgufDirectory::read_from(&mut cur);
    assert!(
        dir_res.is_ok(),
        "GgufDirectory::read_from failed: {dir_res:?}"
    );
    let dir = dir_res.expect("checked is_ok");
    assert_eq!(dir.version, 3);
    assert_eq!(dir.alignment, 64);
    assert_eq!(dir.data_offset % 64, 0);
    assert_eq!(
        cur.position(),
        dir.data_offset,
        "reader must stop at data start"
    );
    assert!(dir.data_offset < file_len);
    assert_eq!(
        dir.metadata.get("custom.str"),
        Some(&GgufValue::Str("hello-gguf".into()))
    );
    assert_eq!(
        dir.keys(),
        vec!["a.quant.weight".to_string(), "z.linear.weight".to_string()]
    );
    let z = dir.tensor_info("z.linear.weight").expect("z tensor");
    assert_eq!(z.shape, vec![2, 16]);
    assert_eq!(z.size_bytes, 32 * 4);
    assert_eq!(z.absolute_offset, dir.data_offset + z.rel_offset);
    let q = dir.tensor_info("a.quant.weight").expect("q tensor");
    assert_eq!(q.dtype, GgmlDType::Q4_0);
    assert_eq!(q.size_bytes, 18);
    assert_eq!(q.absolute_offset % 64, 0);
    assert_eq!(z.rel_offset, 0);
    assert_eq!(
        q.rel_offset, 128,
        "second tensor starts after aligned first 128B"
    );
}
#[test]
fn gguf_default_alignment_32_when_kv_absent() {
    let bytes = build_gguf_v3(
        32,
        false,
        &[],
        &[RawTensorSpec {
            name: "t".into(),
            dtype_code: 0,
            gguf_dims: vec![8],
            bytes: vec![0u8; 32],
        }],
    );
    let dir = GgufDirectory::read_from(&mut Cursor::new(bytes));
    assert!(dir.is_ok(), "expected default alignment parse ok: {dir:?}");
    if let Ok(d) = dir {
        assert_eq!(d.alignment, 32);
        assert_eq!(d.data_offset % 32, 0);
    }
}
