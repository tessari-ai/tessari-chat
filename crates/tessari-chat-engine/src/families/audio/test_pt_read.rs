//! Synthetic `.pt` reader parity test running without local model weights.

use candle_core::Device;
use sha2::{Digest, Sha256};

use crate::error::Result;
use crate::weights::PtCheckpoint;

fn hex_sha256(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

#[test]
fn test_audio_pt_tiny_fixture_raw_bytes_shapes_and_values() -> Result<()> {
    let path = std::env::temp_dir().join(format!(
        "tch_w005_tiny_{}.pt",
        uuid::Uuid::new_v4().simple()
    ));
    std::fs::write(
        &path,
        include_bytes!("chatterbox/fixtures/tiny_tensor_fixture.pt"),
    )?;
    let result = run_checks(&path);
    let _ = std::fs::remove_file(&path);
    result
}

fn run_checks(path: &std::path::Path) -> Result<()> {
    let pt = PtCheckpoint::open(path)?;

    let paths = pt.tensor_paths();
    assert_eq!(
        paths.len(),
        3,
        "expected three tensor leaves, got {paths:?}"
    );
    for key in ["alpha", "indices", "nested.beta"] {
        assert!(
            paths.contains(&key.to_string()),
            "missing tensor path {key}"
        );
    }

    let alpha = pt.tensor("alpha", &Device::Cpu)?;
    assert_eq!(alpha.dims(), &[2, 3]);
    assert_eq!(
        alpha.to_vec2::<f32>()?,
        vec![vec![1.5, -2.0, 3.25], vec![-0.5, 4.5, 0.125]]
    );

    let raw = pt.raw_tensor_bytes("alpha")?;
    assert_eq!(raw.len(), 24);
    let mut expected_le = Vec::with_capacity(24);
    for v in [1.5f32, -2.0, 3.25, -0.5, 4.5, 0.125] {
        expected_le.extend_from_slice(&v.to_le_bytes());
    }
    assert_eq!(hex_sha256(&raw), hex_sha256(&expected_le));

    let idx = pt.tensor("indices", &Device::Cpu)?;
    assert_eq!(idx.dims(), &[4]);
    assert_eq!(idx.to_vec1::<i64>()?, vec![1, 7, 42, -3]);

    let beta = pt.tensor("nested.beta", &Device::Cpu)?;
    assert_eq!(beta.dims(), &[1, 1]);
    assert_eq!(beta.to_vec2::<f32>()?, vec![vec![0.75]]);
    Ok(())
}
