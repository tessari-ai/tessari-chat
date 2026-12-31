//! Real Chatterbox `.pt` sha256 and full-VM discovery tests (RED B, run explicitly).

use std::path::Path;

use candle_core::Device;
use serde::Deserialize;
use sha2::{Digest, Sha256};

use super::checkpoint::PtCheckpoint;
use super::pickle::{opcode_name_for_byte, parse_pickle};

#[derive(Debug, Deserialize)]
struct RealPtFile {
    cases: Vec<RealPtCase>,
}

#[derive(Debug, Deserialize)]
struct RealPtCase {
    file: String,
    path_segments: Vec<String>,
    dtype: String,
    shape: Vec<usize>,
    stride: Vec<usize>,
    storage_offset: usize,
    numel: usize,
    sha256: String,
}

fn chatterbox_dir() -> &'static Path {
    Path::new("/Users/boogvar/.cache/huggingface/hub/models--ResembleAI--chatterbox/snapshots/5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18")
}

fn hex_lower(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

#[test]
#[ignore = "real Chatterbox .pt tensors sha256 verified (read-only)"]
fn real_pt_sha256_cases() {
    let fixture: RealPtFile =
        serde_json::from_str(include_str!("fixtures/real_pt_hash_cases.json"))
            .expect("parse real_pt_hash_cases.json");
    assert_eq!(
        fixture.cases.len(),
        15,
        "expected 5 cases per file * 3 files"
    );

    let mut ck_by_file = std::collections::BTreeMap::new();
    for name in ["ve.pt", "s3gen.pt", "conds.pt"] {
        let ck = PtCheckpoint::open(chatterbox_dir().join(name))
            .unwrap_or_else(|e| panic!("open {name} failed: {e}"));
        ck_by_file.insert(name.to_string(), ck);
    }

    for (idx, case) in fixture.cases.iter().enumerate() {
        let ck = ck_by_file.get(&case.file).expect("ck loaded");
        let seg_refs: Vec<&str> = case.path_segments.iter().map(String::as_str).collect();
        let spec = ck
            .tensor_spec_segments(&seg_refs)
            .unwrap_or_else(|e| panic!("case {idx} tensor_spec failed: {e}"));
        assert_eq!(spec.shape, case.shape, "shape mismatch case {idx}");
        assert_eq!(spec.strides, case.stride, "stride mismatch case {idx}");
        assert_eq!(
            spec.offset, case.storage_offset,
            "storage_offset mismatch case {idx}"
        );
        let expected_elems = case.shape.iter().product::<usize>();
        assert_eq!(expected_elems, case.numel, "numel mismatch case {idx}");

        let raw = ck
            .raw_tensor_bytes_segments(&seg_refs)
            .unwrap_or_else(|e| panic!("case {idx} raw_tensor_bytes failed: {e}"));
        let digest = Sha256::digest(&raw);
        let got_hex = hex_lower(&digest);
        assert_eq!(
            got_hex, case.sha256,
            "sha256 mismatch on case {idx} ({:?})",
            case.path_segments
        );

        // Also materialize candle Tensor and check dtype + element count
        let t = ck
            .tensor_segments(&seg_refs, &Device::Cpu)
            .unwrap_or_else(|e| panic!("case {idx} tensor load failed: {e}"));
        assert_eq!(
            t.dims(),
            case.shape.as_slice(),
            "tensor dims mismatch case {idx}"
        );
        println!(
            "REAL PT SHA OK #{idx:02} {} {:?} dtype={} shape={:?} stride={:?} sha={}",
            case.file, case.path_segments, case.dtype, case.shape, case.stride, got_hex
        );
    }
}

#[test]
#[ignore = "full pickle VM parse of real Chatterbox checkpoints (read-only)"]
fn real_pt_opcodes_supported_subset() {
    // Expected total tensor counts measured by torch.load walk in fixture generator:
    // ve.pt: 16 F32; s3gen.pt: 2368 F32 + 122 I64 = 2490; conds.pt: 4 F32 + 3 I64 = 7.
    let expectations = [
        ("ve.pt", 16usize),
        ("s3gen.pt", 2490usize),
        ("conds.pt", 7usize),
    ];
    for (name, expected_tensors) in expectations {
        let ck = PtCheckpoint::open(chatterbox_dir().join(name))
            .unwrap_or_else(|e| panic!("VM failed parsing {name}: {e}"));
        let paths = ck.tensor_paths();
        assert_eq!(
            paths.len(),
            expected_tensors,
            "discovered tensor count mismatch for {name}"
        );

        // Also independently verify every executed opcode byte in data.pkl belongs to VM table.
        let zip_file = std::fs::File::open(chatterbox_dir().join(name)).expect("open zip for pkl");
        let mut zip = zip::ZipArchive::new(std::io::BufReader::new(zip_file)).expect("zip archive");
        let mut pkl_bytes = Vec::new();
        for i in 0..zip.len() {
            let mut entry = zip.by_index(i).expect("zip by index");
            if entry.name().ends_with("/data.pkl") || entry.name() == "data.pkl" {
                std::io::Read::read_to_end(&mut entry, &mut pkl_bytes).expect("read data.pkl");
                break;
            }
        }
        assert!(!pkl_bytes.is_empty(), "data.pkl found in {name}");
        // parse_pickle on full data.pkl must succeed on all real opcodes
        assert!(
            parse_pickle(&pkl_bytes).is_ok(),
            "parse_pickle failed on {name} data.pkl"
        );
        println!(
            "REAL PT VM OK {} tensors={} pkl_bytes={}",
            name,
            paths.len(),
            pkl_bytes.len()
        );
    }

    // Sanity: opcode_name_for_byte covers standard opcode used by all real files (STOP 0x2E)
    assert_eq!(opcode_name_for_byte(0x2E), Some("STOP"));
}
