//! Bounds, malformed header and from_directory range guards for packed GGUF.

use std::collections::BTreeMap;
use std::io::Cursor;

use candle_core::quantized::GgmlDType;
use candle_core::Device;

use crate::error::Error;

use super::fixtures::{build_file, f32_bytes, kv_raw_arr, kv_u32, two_tensor_bytes, RawT, TestRes};
use super::packed::{parse_packed_directory, MAX_U8_METADATA_ARRAY_BYTES};
use super::{GgufDirectory, GgufSource, GgufTensorInfo};

#[test]
fn array_caps_and_pre_allocation_eof_refused_as_weights_invalid() -> TestRes<()> {
    let over_cap = kv_raw_arr("over_cap_u8", 0, MAX_U8_METADATA_ARRAY_BYTES + 1, &[]);
    let r_cap = parse_packed_directory(&mut Cursor::new(two_tensor_bytes(vec![over_cap])?));
    assert!(
        matches!(&r_cap, Err(Error::WeightsInvalid { detail }) if detail.contains("byte cap")),
        "expected u8 byte cap refusal, got {r_cap:?}"
    );

    let trunc_u8 = kv_raw_arr("trunc_u8", 0, 1_000_000, &[0u8; 10]);
    let r_eof = parse_packed_directory(&mut Cursor::new(two_tensor_bytes(vec![trunc_u8])?));
    assert!(
        matches!(&r_eof, Err(Error::WeightsInvalid { detail }) if !detail.contains("byte cap") && detail.contains("remaining")),
        "expected remaining-bytes EOF refusal (not byte cap), got {r_eof:?}"
    );

    let big_u32 = kv_raw_arr("big_u32", 4, 10_000_001, &[]);
    let r_u32 = parse_packed_directory(&mut Cursor::new(two_tensor_bytes(vec![big_u32])?));
    assert!(
        matches!(&r_u32, Err(Error::WeightsInvalid { detail }) if detail.contains("exceeds max")),
        "expected GGUF_MAX_ARRAY_ELEMENTS refusal, got {r_u32:?}"
    );
    Ok(())
}

#[test]
fn header_magic_version_duplicate_kv_alignment_and_bounds_refused() -> TestRes<()> {
    let good = two_tensor_bytes(Vec::new())?;
    let mut bad_magic = good.clone();
    bad_magic[0] = b'X';
    let mut bad_ver = good.clone();
    bad_ver[4..8].copy_from_slice(&9u32.to_le_bytes());
    let dup = two_tensor_bytes(vec![kv_u32("general.alignment", 32)])?;
    let zero_align = build_file(&[], &[kv_u32("general.alignment", 0)], 32, &[])?;
    let nonpow_align = build_file(&[], &[kv_u32("general.alignment", 24)], 24, &[])?;
    let trunc_payload = build_file(
        &[RawT {
            name: "p",
            dims: &[4],
            code: 0,
            rel_offset: 0,
        }],
        &[],
        32,
        &[0u8; 8],
    )?;
    let truncated_header = good[..good.len() / 3].to_vec();
    let cases = [
        bad_magic,
        bad_ver,
        dup,
        zero_align,
        nonpow_align,
        trunc_payload,
        truncated_header,
    ];
    for bad in cases {
        assert!(matches!(
            parse_packed_directory(&mut Cursor::new(bad)),
            Err(Error::WeightsInvalid { .. })
        ));
    }
    Ok(())
}

#[test]
fn gguf_source_from_directory_checks_bounds_and_reads() -> TestRes<()> {
    let dir_path = crate::weights::test_support::unique_temp_dir("from_dir");
    let file_path = dir_path.join("small.gguf");
    let mut bytes = vec![0u8; 32];
    bytes.extend_from_slice(&f32_bytes(&[5.0, 6.0, 7.0, 8.0]));
    std::fs::write(&file_path, &bytes)?;

    let make_dir = |info: GgufTensorInfo| {
        let mut tensors = BTreeMap::new();
        tensors.insert(info.name.clone(), info);
        GgufDirectory {
            version: 3,
            metadata: BTreeMap::new(),
            tensors,
            alignment: 32,
            data_offset: 32,
        }
    };
    let gi = GgufTensorInfo {
        name: "t".into(),
        dtype: GgmlDType::F32,
        shape: vec![4],
        rel_offset: 0,
        absolute_offset: 32,
        size_bytes: 16,
    };
    let src = GgufSource::from_directory(file_path.clone(), make_dir(gi))?;
    assert_eq!(
        src.tensor("t", &Device::Cpu)?.to_vec1::<f32>()?,
        vec![5.0, 6.0, 7.0, 8.0]
    );
    let _ = std::fs::remove_dir_all(&dir_path);
    Ok(())
}

#[test]
fn from_directory_refuses_pre_data_and_out_of_file_ranges() -> TestRes<()> {
    let dir_path = crate::weights::test_support::unique_temp_dir("from_dir_neg");
    let file_path = dir_path.join("small.gguf");
    std::fs::write(&file_path, vec![0u8; 48])?;
    let base = GgufTensorInfo {
        name: "t".into(),
        dtype: GgmlDType::F32,
        shape: vec![4],
        rel_offset: 0,
        absolute_offset: 32,
        size_bytes: 16,
    };
    let pre_data = GgufTensorInfo {
        absolute_offset: 16,
        rel_offset: 0,
        ..base.clone()
    };
    let out_of_file = GgufTensorInfo {
        absolute_offset: 40,
        rel_offset: 8,
        size_bytes: 16,
        ..base
    };
    for bad in [pre_data, out_of_file] {
        let mut tensors = BTreeMap::new();
        tensors.insert(bad.name.clone(), bad);
        let d = GgufDirectory {
            version: 3,
            metadata: BTreeMap::new(),
            tensors,
            alignment: 32,
            data_offset: 32,
        };
        assert!(matches!(
            GgufSource::from_directory(file_path.clone(), d),
            Err(Error::WeightsInvalid { .. })
        ));
    }
    let _ = std::fs::remove_dir_all(&dir_path);
    Ok(())
}
