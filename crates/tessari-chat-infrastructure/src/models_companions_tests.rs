// Unit tests for the parent module.

use super::*;
use std::sync::atomic::{AtomicU64, Ordering};

fn temp_dir(tag: &str) -> PathBuf {
    static SEQ: AtomicU64 = AtomicU64::new(1);
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("tessari-comp-{tag}-{}-{n}", std::process::id()))
}

#[test]
fn test_is_mmproj_file_name_prefix_and_infix_cases() {
    for good in [
        "mmproj-model.gguf",
        "MMPROJ.gguf",
        "Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf",
    ] {
        assert!(is_mmproj_file_name(good), "{good}");
    }
    for bad in [
        "model.gguf",
        "mm-model.gguf",
        "Qwen4-35B-A3B-Compact.strata",
    ] {
        assert!(!is_mmproj_file_name(bad), "{bad}");
    }
}

#[test]
fn test_role_label_for_companion_names_roles_distinctly() {
    assert_eq!(
        role_label_for_companion("Ternary-2.5-mmproj-Q8_0.gguf"),
        "Image reader (mmproj)"
    );
    assert_eq!(
        role_label_for_companion("Model-MTP.strata"),
        "Draft model (MTP)"
    );
    assert_eq!(
        role_label_for_companion("mtp.safetensors"),
        "Draft model (MTP)"
    );
    assert_eq!(
        role_label_for_companion("mtp-q2_0.gguf"),
        "Draft model (MTP)"
    );
    assert_eq!(
        role_label_for_companion("dflash2.safetensors"),
        "Draft model"
    );
    assert_eq!(
        role_label_for_companion("Qwen4-35B-A3B-Vision.strata"),
        "Vision model"
    );
    assert_eq!(
        role_label_for_companion("Qwen4-35B-A3B-PLE-Q4.gguf"),
        "Per-layer embeddings (PLE)"
    );
}

#[test]
fn test_companions_for_entry_bonsai_pair_returns_mmproj_companion_and_path() {
    // Arrange
    let dir = temp_dir("bonsai").join("kelsey1337/Ternary-Bonsai-GGUF");
    std::fs::create_dir_all(&dir).expect("mkdir bonsai dir");
    let main = dir.join("Ternary-Bonsai-2.5-27B-Uncensored-Q2_0.gguf");
    let mmproj = dir.join("Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf");
    std::fs::write(&main, vec![0u8; 1000]).expect("main");
    std::fs::write(&mmproj, vec![0u8; 629]).expect("mmproj");

    // Act
    let comps = companions_for_entry(&main);

    // Assert
    assert_eq!(comps.len(), 1, "mmproj companion must be listed: {comps:?}");
    assert_eq!(
        comps[0].file_name,
        "Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf"
    );
    assert_eq!(comps[0].size_bytes, 629);
    assert_eq!(comps[0].role, "Image reader (mmproj)");
    assert_eq!(companion_mmproj_for(&main), Some(mmproj));
    assert!(is_companion_weight_name(
        "Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf"
    ));
    assert!(!is_companion_weight_name(
        "Ternary-Bonsai-2.5-27B-Uncensored-Q2_0.gguf"
    ));
    assert!(
        !is_companion_weight_name("Ternary-Bonsai-2.5-27B-Uncensored-Q2_0-mtp.gguf"),
        "full -mtp.gguf model variant is not a small draft sidecar"
    );

    if let Some(root) = dir.ancestors().nth(3) {
        let _ = std::fs::remove_dir_all(root);
    }
}

#[test]
fn test_companions_for_entry_grouped_folder_collects_sidecars_but_not_main_weights() {
    // Arrange
    let root = temp_dir("strata-folder");
    let fam = root.join("qwen4-35b-a3b-compact/qwen4-35b-a3b");
    std::fs::create_dir_all(&fam).expect("mkdir fam");
    std::fs::write(fam.join("Main-Compact.strata"), b"main").expect("main");
    std::fs::write(fam.join("Model-MTP.strata"), b"mtp").expect("mtp");
    std::fs::write(fam.join("mmproj-fam.gguf"), b"mm").expect("mm");
    std::fs::write(fam.join("Model-Loop.safetensors"), b"lp").expect("loop");
    let folder = root.join("qwen4-35b-a3b-compact");

    // Act
    let comps = companions_for_entry(&folder);

    // Assert
    let mut names: Vec<&str> = comps.iter().map(|c| c.file_name.as_str()).collect();
    names.sort_unstable();
    assert_eq!(
        names,
        vec![
            "Model-Loop.safetensors",
            "Model-MTP.strata",
            "mmproj-fam.gguf"
        ]
    );
    assert_eq!(
        companion_mmproj_for(&fam.join("Main-Compact.strata")),
        Some(fam.join("mmproj-fam.gguf"))
    );
    assert_eq!(
        companion_mmproj_for(&fam.join("Nonexistent-Model.strata")),
        Some(fam.join("mmproj-fam.gguf"))
    );
    let other_dir = root.join("no-mmproj/fam");
    std::fs::create_dir_all(&other_dir).expect("mkdir no-mmproj");
    std::fs::write(other_dir.join("Solo.gguf"), b"solo").expect("solo gguf");
    assert_eq!(companion_mmproj_for(&other_dir.join("Solo.gguf")), None);

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn test_is_strata_metal_runtime_file_detects_profile_bin_layout_only() {
    // Arrange
    let base = temp_dir("metalrt");
    let metal_dir = base.join("models/qwen4-35b-a3b/metal/compact");
    std::fs::create_dir_all(metal_dir.join("mtp")).expect("mkdir metal compact");
    std::fs::write(metal_dir.join("profile.bin"), b"prof").expect("profile");
    let compact_gguf = metal_dir.join("Compact.gguf");
    std::fs::write(&compact_gguf, b"gguf").expect("compact gguf");
    let mtp_gguf = metal_dir.join("mtp/mtp-q2_0.gguf");
    std::fs::write(&mtp_gguf, b"mtp").expect("mtp gguf");
    let normal = base.join("models/other/model.gguf");
    std::fs::create_dir_all(normal.parent().expect("parent")).expect("mkdir other");
    std::fs::write(&normal, b"gguf").expect("normal gguf");

    // Act & Assert
    assert!(is_strata_metal_runtime_file(&compact_gguf));
    assert!(is_strata_metal_runtime_file(&mtp_gguf));
    assert!(!is_strata_metal_runtime_file(&normal));

    let _ = std::fs::remove_dir_all(&base);
}
