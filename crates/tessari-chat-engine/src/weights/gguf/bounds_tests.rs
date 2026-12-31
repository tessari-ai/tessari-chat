//! Hostile GGUF header refusal tests (split for modular size budget).

use super::{GgufDirectory, GgufValue};
use crate::error::Error;
use crate::weights::test_support::{build_gguf_v3, RawTensorSpec};
use std::io::Cursor;

fn assert_refusal_contains<T: std::fmt::Debug>(res: Result<T, Error>, needle: &str) {
    match res {
        Err(Error::WeightsInvalid { detail }) => {
            assert!(
                detail.contains(needle),
                "expected refusal containing '{needle}', got: {detail}"
            );
        }
        other => panic!("expected WeightsInvalid containing '{needle}', got {other:?}"),
    }
}

#[test]
fn gguf_invalid_alignment_and_magic_and_version_refused() {
    for bad_align in [0u32, 3, 24, 48] {
        let b = build_gguf_v3(bad_align, true, &[], &[]);
        assert!(
            matches!(
                GgufDirectory::read_from(&mut Cursor::new(b)),
                Err(Error::WeightsInvalid { .. })
            ),
            "alignment {bad_align} not refused"
        );
    }
    let mut bad_magic = build_gguf_v3(32, false, &[], &[]);
    bad_magic[0] = b'X';
    assert_refusal_contains(
        GgufDirectory::read_from(&mut Cursor::new(bad_magic)),
        "magic",
    );
    for ver in [1u32, 4, 99] {
        let mut b = build_gguf_v3(32, false, &[], &[]);
        b[4..8].copy_from_slice(&ver.to_le_bytes());
        assert_refusal_contains(GgufDirectory::read_from(&mut Cursor::new(b)), "version");
    }
}
#[test]
fn gguf_hostile_counts_strings_and_depth_refused_without_alloc() {
    for (header, kw) in [
        (
            vec![
                b'G', b'G', b'U', b'F', 3, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
            ],
            "tensor count",
        ),
        (
            {
                let mut b = vec![b'G', b'G', b'U', b'F', 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
                b.extend_from_slice(&u64::MAX.to_le_bytes());
                b
            },
            "metadata kv count",
        ),
    ] {
        assert_refusal_contains(GgufDirectory::read_from(&mut Cursor::new(header)), kw);
    }
    // String length >16 MiB cap in tiny buffer
    let mut b3 = Vec::new();
    b3.extend_from_slice(b"GGUF");
    b3.extend_from_slice(&3u32.to_le_bytes());
    b3.extend_from_slice(&0u64.to_le_bytes());
    b3.extend_from_slice(&1u64.to_le_bytes());
    b3.extend_from_slice(&17_000_000u64.to_le_bytes());
    assert_refusal_contains(GgufDirectory::read_from(&mut Cursor::new(b3)), "string");

    // String length plausible cap but larger than remaining file bytes
    let mut b4 = Vec::new();
    b4.extend_from_slice(b"GGUF");
    b4.extend_from_slice(&3u32.to_le_bytes());
    b4.extend_from_slice(&0u64.to_le_bytes());
    b4.extend_from_slice(&1u64.to_le_bytes());
    b4.extend_from_slice(&1000u64.to_le_bytes());
    b4.extend_from_slice(&[0u8; 10]);
    assert_refusal_contains(GgufDirectory::read_from(&mut Cursor::new(b4)), "string");

    let mut arr = GgufValue::U32(1);
    for _ in 0..10 {
        arr = GgufValue::Array(vec![arr]);
    }
    let deep = build_gguf_v3(32, false, &[("deep", arr)], &[]);
    assert_refusal_contains(GgufDirectory::read_from(&mut Cursor::new(deep)), "depth");
}
#[test]
fn gguf_truncated_payload_overflow_and_nonblock_dims_refused() {
    let nonblock = build_gguf_v3(
        32,
        true,
        &[],
        &[RawTensorSpec {
            name: "nb".into(),
            dtype_code: 2,
            gguf_dims: vec![20],
            bytes: vec![0u8; 18],
        }],
    );
    assert_refusal_contains(
        GgufDirectory::read_from(&mut Cursor::new(nonblock)),
        "block",
    );

    let huge = build_gguf_v3(
        32,
        true,
        &[],
        &[RawTensorSpec {
            name: "h".into(),
            dtype_code: 0,
            gguf_dims: vec![u64::MAX / 2, 8],
            bytes: vec![0u8; 64],
        }],
    );
    assert_refusal_contains(GgufDirectory::read_from(&mut Cursor::new(huge)), "overflow");

    let mut trunc = build_gguf_v3(
        32,
        true,
        &[],
        &[RawTensorSpec {
            name: "t".into(),
            dtype_code: 0,
            gguf_dims: vec![16],
            bytes: vec![0u8; 64],
        }],
    );
    let cut = trunc.len() - 60;
    trunc.truncate(cut);
    assert_refusal_contains(GgufDirectory::read_from(&mut Cursor::new(trunc)), "EOF");

    let dup = build_gguf_v3(
        32,
        true,
        &[],
        &[
            RawTensorSpec {
                name: "same".into(),
                dtype_code: 0,
                gguf_dims: vec![4],
                bytes: vec![0u8; 16],
            },
            RawTensorSpec {
                name: "same".into(),
                dtype_code: 0,
                gguf_dims: vec![4],
                bytes: vec![0u8; 16],
            },
        ],
    );
    assert_refusal_contains(GgufDirectory::read_from(&mut Cursor::new(dup)), "duplicate");

    let dir_b = build_gguf_v3(32, true, &[], &[]);
    let dir = GgufDirectory::read_from(&mut Cursor::new(dir_b));
    assert!(dir.is_ok(), "empty valid gguf should parse: {dir:?}");
    if let Ok(d) = dir {
        assert!(matches!(
            d.tensor_info("missing"),
            Err(Error::WeightsNotFound { .. })
        ));
    }
}
