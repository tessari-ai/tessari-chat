//! Mapping, sidecar extraction and logical round-trip tests for packed GGUF files.

use std::io::Cursor;

use candle_core::Device;

use crate::error::Error;

use super::fixtures::{
    blob_sidecar_kvs, build_file, f32_bytes, kv_bytes, kv_i32s, kv_i64s, kv_strs, kv_u32, kv_u64s,
    two_tensor_bytes, RawT, TestRes,
};
use super::packed::parse_packed_directory;
use super::PackedGguf;

#[test]
fn mapping_index_pairs_logical_names_and_exact_shapes() -> TestRes<()> {
    let bytes = two_tensor_bytes(Vec::new())?;
    let (dir, _) = parse_packed_directory(&mut Cursor::new(bytes))?;
    assert_eq!(dir.alignment, 32);
    assert_eq!(dir.tensor_count(), 2);
    assert!(!dir.tensors.contains_key("zz_phys_alpha"));
    assert!(!dir.tensors.contains_key("aa_phys_zeta"));
    let a = dir.tensor_info("model_weights/beta")?;
    assert_eq!(a.shape, vec![1, 4, 3]);
    assert_eq!(a.rel_offset, 0);
    assert_eq!(a.size_bytes, 48);
    assert_eq!(a.absolute_offset, dir.data_offset);
    let b = dir.tensor_info("model_weights/alpha")?;
    assert_eq!(b.shape, vec![2, 2]);
    assert_eq!(b.rel_offset, 64);
    assert_eq!(b.absolute_offset, dir.data_offset + 64);
    Ok(())
}

#[test]
fn mapping_squeezed_conv_rank_uses_exact_shape() -> TestRes<()> {
    let dims: Vec<f32> = (0..672).map(|i| i as f32 * 0.25).collect();
    let payload = f32_bytes(&dims);
    let kvs = vec![
        kv_u32("general.alignment", 32),
        kv_strs(
            "audiocpp.tensor_names",
            &["model_weights/decoder.decoder.6.conv.weight"],
        )?,
        kv_i32s("audiocpp.tensor_ranks", &[3])?,
        kv_i64s("audiocpp.tensor_shapes", &[1, 96, 7])?,
    ];
    let bytes = build_file(
        &[RawT {
            name: "phys_conv",
            dims: &[7, 96],
            code: 0,
            rel_offset: 0,
        }],
        &kvs,
        32,
        &payload,
    )?;
    let (dir, _) = parse_packed_directory(&mut Cursor::new(bytes))?;
    let info = dir.tensor_info("model_weights/decoder.decoder.6.conv.weight")?;
    assert_eq!(info.shape, vec![1, 96, 7]);
    assert_eq!(info.size_bytes, 2688);
    Ok(())
}

#[test]
fn sidecars_blob_and_string_layouts_extracted_and_blob_omitted() -> TestRes<()> {
    for layout in ["blob", "strings"] {
        let kvs = if layout == "blob" {
            blob_sidecar_kvs(
                &["config.json", "sub/vocab.json"],
                &[&b"{\"a\":1}"[..], &b"[1,2]"[..]],
            )?
        } else {
            vec![
                kv_strs(
                    "audiocpp.embedded_files.names",
                    &["config.json", "sub/vocab.json"],
                )?,
                kv_strs("audiocpp.embedded_files.contents", &["{\"a\":1}", "[1,2]"])?,
            ]
        };
        let bytes = two_tensor_bytes(kvs)?;
        let (dir, sc) = parse_packed_directory(&mut Cursor::new(bytes))?;
        assert_eq!(
            sc.get("config.json").map(Vec::as_slice),
            Some(b"{\"a\":1}".as_slice()),
            "{layout}"
        );
        assert_eq!(
            sc.get("sub/vocab.json").map(Vec::as_slice),
            Some(b"[1,2]".as_slice()),
            "{layout}"
        );
        assert!(!dir.metadata.contains_key("audiocpp.embedded_files.data"));
    }
    Ok(())
}

#[test]
fn sidecars_disallowed_names_refused_in_both_layouts() -> TestRes<()> {
    for bad in [
        "../escape.txt",
        "/abs.txt",
        "",
        "a/../../b",
        "sub/./../x",
        "sub\\win",
    ] {
        for layout in ["blob", "strings"] {
            let kvs = if layout == "blob" {
                blob_sidecar_kvs(&[bad], &[b"x"])?
            } else {
                vec![
                    kv_strs("audiocpp.embedded_files.names", &[bad])?,
                    kv_strs("audiocpp.embedded_files.contents", &["x"])?,
                ]
            };
            let bytes = two_tensor_bytes(kvs)?;
            assert!(
                matches!(
                    parse_packed_directory(&mut Cursor::new(bytes)),
                    Err(Error::WeightsInvalid { .. })
                ),
                "disallowed sidecar '{bad}' in {layout} must be refused"
            );
        }
    }
    Ok(())
}

#[test]
fn sidecars_mismatched_offsets_or_contents_refused() -> TestRes<()> {
    let short_offsets = vec![
        kv_strs("audiocpp.embedded_files.names", &["a", "b"])?,
        kv_u64s("audiocpp.embedded_files.offsets", &[0, 1])?,
        kv_bytes("audiocpp.embedded_files.data", b"xy")?,
    ];
    let backwards = vec![
        kv_strs("audiocpp.embedded_files.names", &["a"])?,
        kv_u64s("audiocpp.embedded_files.offsets", &[1, 0])?,
        kv_bytes("audiocpp.embedded_files.data", b"x")?,
    ];
    let past_end = vec![
        kv_strs("audiocpp.embedded_files.names", &["a"])?,
        kv_u64s("audiocpp.embedded_files.offsets", &[0, 99])?,
        kv_bytes("audiocpp.embedded_files.data", b"x")?,
    ];
    let bad_contents_len = vec![
        kv_strs("audiocpp.embedded_files.names", &["a", "b"])?,
        kv_strs("audiocpp.embedded_files.contents", &["only-one"])?,
    ];
    for kvs in [short_offsets, backwards, past_end, bad_contents_len] {
        let bytes = two_tensor_bytes(kvs)?;
        assert!(matches!(
            parse_packed_directory(&mut Cursor::new(bytes)),
            Err(Error::WeightsInvalid { .. })
        ));
    }
    Ok(())
}

#[test]
fn packed_open_roundtrip_loads_logical_tensors_and_sidecars() -> TestRes<()> {
    let dir_path = crate::weights::test_support::unique_temp_dir("packed_open");
    let file_path = dir_path.join("model.gguf");
    let bytes = two_tensor_bytes(blob_sidecar_kvs(&["config.json"], &[b"{\"ok\":true}"])?)?;
    std::fs::write(&file_path, &bytes)?;
    let packed = PackedGguf::open(&file_path).map_err(|e| format!("open failed: {e}"))?;
    assert_eq!(
        packed.directory().tensor_info("model_weights/beta")?.shape,
        vec![1, 4, 3]
    );
    let t0 = packed
        .gguf_source()
        .tensor("model_weights/beta", &Device::Cpu)?;
    let expected0 = vec![vec![
        vec![1.0, 2.0, 3.0],
        vec![4.0, 5.0, 6.0],
        vec![7.0, 8.0, 9.0],
        vec![10.0, 11.0, 12.0],
    ]];
    assert_eq!(t0.to_vec3::<f32>()?, expected0);
    let t1 = packed
        .gguf_source()
        .tensor("model_weights/alpha", &Device::Cpu)?;
    assert_eq!(
        t1.to_vec2::<f32>()?,
        vec![vec![101.0, 102.0], vec![103.0, 104.0]]
    );
    assert_eq!(packed.sidecar("config.json")?, b"{\"ok\":true}");
    assert!(matches!(
        packed.sidecar("absent.json"),
        Err(Error::WeightsNotFound { .. })
    ));
    let _ = std::fs::remove_dir_all(&dir_path);
    Ok(())
}

#[test]
fn logical_metadata_mismatch_and_duplicate_logical_names_refused() -> TestRes<()> {
    let cases = vec![
        build_file(
            &[RawT {
                name: "p",
                dims: &[4],
                code: 0,
                rel_offset: 0,
            }],
            &[
                kv_strs("audiocpp.tensor_names", &["a"])?,
                kv_i32s("audiocpp.tensor_ranks", &[1, 2])?,
                kv_i64s("audiocpp.tensor_shapes", &[4, 4])?,
            ],
            32,
            &[0u8; 64],
        )?,
        build_file(
            &[
                RawT {
                    name: "p1",
                    dims: &[2],
                    code: 0,
                    rel_offset: 0,
                },
                RawT {
                    name: "p2",
                    dims: &[2],
                    code: 0,
                    rel_offset: 32,
                },
            ],
            &[kv_strs("audiocpp.tensor_names", &["dup", "dup"])?],
            32,
            &[0u8; 64],
        )?,
        build_file(
            &[RawT {
                name: "p",
                dims: &[3, 4],
                code: 0,
                rel_offset: 0,
            }],
            &[
                kv_strs("audiocpp.tensor_names", &["a"])?,
                kv_i32s("audiocpp.tensor_ranks", &[3])?,
                kv_i64s("audiocpp.tensor_shapes", &[1, 2, 7])?,
            ],
            32,
            &[0u8; 64],
        )?,
        build_file(
            &[RawT {
                name: "p",
                dims: &[4],
                code: 0,
                rel_offset: 0,
            }],
            &[kv_i32s("audiocpp.tensor_ranks", &[1])?],
            32,
            &[0u8; 64],
        )?,
        build_file(
            &[RawT {
                name: "p",
                dims: &[4],
                code: 0,
                rel_offset: 0,
            }],
            &[
                kv_i32s("audiocpp.tensor_ranks", &[2])?,
                kv_i64s("audiocpp.tensor_shapes", &[4, 4])?,
            ],
            32,
            &[0u8; 64],
        )?,
    ];
    for (idx, bytes) in cases.into_iter().enumerate() {
        assert!(
            matches!(
                parse_packed_directory(&mut Cursor::new(bytes)),
                Err(Error::WeightsInvalid { .. })
            ),
            "mismatch case {idx} must be refused"
        );
    }
    Ok(())
}
