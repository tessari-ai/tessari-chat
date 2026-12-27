// Unit tests for the parent module.

use super::*;
use crate::models_discovery::ModelSource;
use std::sync::atomic::{AtomicU64, Ordering};

fn temp_root(tag: &str) -> PathBuf {
    static SEQ: AtomicU64 = AtomicU64::new(1);
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("tessari-sg-{tag}-{}-{n}", std::process::id()))
}

fn file_at(path: &Path, size: u64) -> DiscoveredModel {
    DiscoveredModel {
        name: path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default(),
        path: path.to_path_buf(),
        source: ModelSource::Tessari,
        size_bytes: size,
        publisher: None,
    }
}

#[test]
fn test_group_strata_download_folders_nested_family_and_shards_returns_one_folder_row() {
    // Arrange
    let root = PathBuf::from("/models/strata");
    let pack_dir = root.join("qwen4-35b-a3b-compact/qwen4-35b-a3b");
    let shard_dir = root.join("qwen4-35b-a3b-shards/qwen4-35b-a3b");
    let mut files = vec![
        file_at(
            &pack_dir.join("Qwen4-35B-A3B-Compact.strata"),
            15_000_000_000,
        ),
        file_at(&pack_dir.join("Qwen4-35B-A3B-MTP.strata"), 375_000_000),
        file_at(&pack_dir.join("Qwen4-35B-A3B-Vision.strata"), 893_000_000),
        file_at(
            &pack_dir.join("Qwen4-35B-A3B-Loop.safetensors"),
            147_000_000,
        ),
        file_at(
            &shard_dir.join("Model-Q4-00001-of-00002.gguf"),
            11_000_000_000,
        ),
        file_at(
            &shard_dir.join("Model-Q4-00002-of-00002.gguf"),
            7_000_000_000,
        ),
    ];
    let outside = file_at(Path::new("/models/plain.gguf"), 5_000_000_000);
    files.push(outside.clone());

    // Act
    let grouped = group_strata_download_folders(&root, files);

    // Assert
    assert_eq!(
        grouped.len(),
        3,
        "expected 2 folder groups + 1 passthrough: {grouped:?}"
    );
    let mut names: Vec<&str> = grouped.iter().map(|m| m.name.as_str()).collect();
    names.sort_unstable();
    assert_eq!(
        names,
        vec!["plain", "qwen4-35b-a3b-compact", "qwen4-35b-a3b-shards"]
    );

    let pack = grouped
        .iter()
        .find(|m| m.name == "qwen4-35b-a3b-compact")
        .expect("pack group present");
    assert_eq!(pack.path, root.join("qwen4-35b-a3b-compact"));
    assert_eq!(
        pack.size_bytes,
        15_000_000_000 + 375_000_000 + 893_000_000 + 147_000_000
    );
    assert_eq!(pack.source, ModelSource::Tessari);

    let shards = grouped
        .iter()
        .find(|m| m.name == "qwen4-35b-a3b-shards")
        .expect("shard group present");
    assert_eq!(shards.path, root.join("qwen4-35b-a3b-shards"));
    assert_eq!(shards.size_bytes, 18_000_000_000);

    assert!(grouped
        .iter()
        .any(|m| m.path == outside.path && m.name == "plain"));
}

#[test]
fn test_group_strata_download_folders_only_sidecars_or_empty_returns_no_group_row() {
    // Arrange
    let root = PathBuf::from("/models/strata");
    let sidecar_only = root.join("only-sidecars/fam");
    let files = vec![
        file_at(&sidecar_only.join("Model-MTP.strata"), 375_000_000),
        file_at(&sidecar_only.join("mmproj-fam.gguf"), 900_000_000),
    ];

    // Act
    let grouped = group_strata_download_folders(&root, files);

    // Assert
    assert!(
        grouped.is_empty(),
        "sidecar-only folder must not emit rows: {grouped:?}"
    );
    assert!(group_strata_download_folders(&root, Vec::new()).is_empty());
}

#[test]
fn test_group_strata_download_folders_loose_files_in_strata_root_stay_ungrouped() {
    // Arrange
    let root = PathBuf::from("/models/strata");
    let loose = file_at(&root.join("loose.gguf"), 42);
    let nested = file_at(&root.join("m1/fam/pack.strata"), 100);

    // Act
    let grouped = group_strata_download_folders(&root, vec![loose.clone(), nested]);

    // Assert
    assert_eq!(grouped.len(), 2);
    assert!(grouped.iter().any(|m| m.path == loose.path));
    assert!(grouped.iter().any(|m| m.path == root.join("m1")));
}

#[test]
fn test_is_strata_model_dir_strata_parent_or_pack_vs_plain_mlx_dir() {
    // Arrange
    let base = temp_root("dirkind");
    let under_strata = base.join("strata/m1");
    std::fs::create_dir_all(&under_strata).expect("mkdir under_strata");
    let plain_mlx = base.join("mlx-model");
    std::fs::create_dir_all(&plain_mlx).expect("mkdir plain_mlx");
    std::fs::write(plain_mlx.join("model.safetensors"), b"st").expect("write st");
    let with_pack = base.join("custom/m2/fam");
    std::fs::create_dir_all(&with_pack).expect("mkdir with_pack");
    std::fs::write(with_pack.join("Qwen4-35B-A3B-Compact.strata"), b"pk").expect("write pk");
    let custom_parent = base.join("custom/m2");

    // Act & Assert
    let cases = [
        (&under_strata, true),
        (&plain_mlx, false),
        (&custom_parent, true),
    ];
    for (dir, expected) in cases {
        assert_eq!(is_strata_model_dir(dir), expected, "dir {dir:?}");
    }
    assert!(!is_strata_model_dir(&base.join("missing")));

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn test_model_folder_for_strata_args_picks_outer_download_folder_and_ignores_outside() {
    // Arrange
    let root = PathBuf::from("/home/u/models/strata");
    let args = vec![
        "--pack".to_string(),
        "/home/u/models/strata/qwen-pack/qwen4/fam/metal/Compact.gguf".to_string(),
        "/other/place/model.gguf".to_string(),
        "--rel".to_string(),
        "relative.gguf".to_string(),
    ];

    // Act
    let got = model_folder_for_strata_args(&root, &args);

    // Assert
    assert_eq!(got, Some(root.join("qwen-pack")));
    assert_eq!(model_folder_for_strata_args(&root, &[]), None);
    assert_eq!(
        model_folder_for_strata_args(&root, &["/elsewhere/a/b.gguf".to_string()]),
        None
    );
}
