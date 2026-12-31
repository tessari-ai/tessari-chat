//! Hostile safetensors header refusal tests.

use super::source::SafetensorsSource;
use crate::error::Error;
use crate::weights::test_support::{unique_temp_dir, write_bytes, write_safetensors_raw};

#[test]
fn st_hostile_headers_refused_at_open_before_allocation() {
    let dir = unique_temp_dir("st_hostile");
    let cases: Vec<(&str, &str, &str)> = vec![
        (
            "h1.st",
            "{\"dtype\":\"F32\",\"shape\":[1000],\"data_offsets\":[0,999999999999]}",
            "EOF",
        ),
        (
            "h2.st",
            "{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[16,4]}",
            "data_offsets",
        ),
        (
            "h3.st",
            "{\"dtype\":\"F32\",\"shape\":[100],\"data_offsets\":[0,16]}",
            "data_offsets",
        ),
        (
            "h4.st",
            "{\"dtype\":\"F64\",\"shape\":[9223372036854775807,8],\"data_offsets\":[0,32]}",
            "overflow",
        ),
    ];
    for (fname, json, kw) in cases {
        let p = write_safetensors_raw(
            &dir.join(fname),
            &[("w".into(), "F32", vec![4], vec![0u8; 16])],
            None,
            Some(("w", json)),
        );
        match SafetensorsSource::open(&p) {
            Err(Error::WeightsInvalid { detail }) => {
                assert!(detail.contains(kw), "{fname} expected '{kw}' in '{detail}'")
            }
            other => panic!("{fname} expected refusal containing '{kw}', got {other:?}"),
        }
    }

    for (name, hlen) in [("hu.st", u64::MAX), ("hc.st", 65u64 * 1024 * 1024)] {
        let mut bomb = Vec::new();
        bomb.extend_from_slice(&hlen.to_le_bytes());
        bomb.extend_from_slice(&[0u8; 16]);
        let pb = write_bytes(&dir.join(name), &bomb);
        match SafetensorsSource::open(&pb) {
            Err(Error::WeightsInvalid { detail }) => {
                assert!(detail.contains("header"), "reason: {detail}")
            }
            other => panic!("expected header refusal, got {other:?}"),
        }
    }

    let mut tr = Vec::new();
    tr.extend_from_slice(&100u64.to_le_bytes());
    tr.extend_from_slice(&[0u8; 10]);
    let pt = write_bytes(&dir.join("ht.st"), &tr);
    match SafetensorsSource::open(&pt) {
        Err(Error::WeightsInvalid { detail }) => {
            assert!(detail.contains("header"), "reason: {detail}")
        }
        other => panic!("expected truncated header refusal, got {other:?}"),
    }
}
