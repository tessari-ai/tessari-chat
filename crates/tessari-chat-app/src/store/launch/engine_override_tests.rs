//! Tests for explicit GGUF engine override candidate binary resolution (temp fake binaries only).

use std::path::{Path, PathBuf};

use crate::store::launch_1::gguf_candidate_binaries;

fn seed_fake_server_binary(engines_root: &Path, provider: &str) -> PathBuf {
    let bin = engines_root
        .join(provider)
        .join("b100")
        .join("bin")
        .join(tessari_chat_infrastructure::engines::server_binary_name());
    std::fs::create_dir_all(bin.parent().unwrap_or(engines_root)).expect("mkdir bin parent");
    std::fs::write(&bin, b"#!/bin/sh\n").expect("write fake server binary");
    bin
}

fn temp_root(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("tessari-eng-override-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&p);
    std::fs::create_dir_all(&p).expect("mkdir temp root");
    p
}

#[test]
fn test_explicit_engine_override_returns_only_chosen_installed_binary() {
    let root = temp_root("explicit");
    let llama = seed_fake_server_binary(&root, "llama.cpp");
    let tq = seed_fake_server_binary(&root, "turboquant");
    let prism = seed_fake_server_binary(&root, "prism");

    let chosen_tq = gguf_candidate_binaries(&root, "llama.cpp", false, Some("turboquant"))
        .expect("turboquant installed");
    assert_eq!(
        chosen_tq,
        vec![tq.clone()],
        "explicit turboquant override must not include other providers"
    );

    let chosen_prism =
        gguf_candidate_binaries(&root, "llama.cpp", false, Some("prism")).expect("prism installed");
    assert_eq!(chosen_prism, vec![prism]);

    let auto = gguf_candidate_binaries(&root, "llama.cpp", false, None)
        .expect("auto candidates non-empty when installed");
    assert!(
        auto.contains(&llama) && auto.len() >= 2,
        "auto mode keeps multi-candidate fallback list"
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn test_explicit_missing_or_invalid_engine_returns_named_error() {
    let root = temp_root("missing");
    seed_fake_server_binary(&root, "llama.cpp");

    let err_missing = gguf_candidate_binaries(&root, "llama.cpp", false, Some("prism"))
        .expect_err("uninstalled prism must return Err");
    assert!(
        err_missing.contains("prism") && err_missing.contains("not installed"),
        "names missing engine: {err_missing}"
    );

    let err_family = gguf_candidate_binaries(&root, "llama.cpp", false, Some("mlx"))
        .expect_err("mlx cannot be a GGUF llama-server provider");
    assert!(
        err_family.contains("mlx"),
        "names incompatible engine: {err_family}"
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn test_load_model_with_engine_validates_family_and_missing_override_off_tokio() {
    assert!(tokio::runtime::Handle::try_current().is_err());
    let dir = crate::hook_test_support::TempDir::new("eng-override-store");
    let (store, storage) = crate::runtime::tokio_runtime().block_on(async {
        let storage = crate::hook_test_support::open_storage(&dir.0.join("db")).await;
        let engine = crate::hook_test_support::RecordingEngine::new(Vec::new());
        let store = crate::hook_test_support::build_store(&dir.0, &storage, engine);
        (store, storage)
    });
    let cross = futures::executor::block_on(store.load_model_impl_with_engine(
        "/tmp/test-model.gguf".to_string(),
        tessari_chat_ui::views::LoadPreset::Balanced,
        4096,
        tessari_chat_ui::views::Accelerators::default(),
        Some("mlx".to_string()),
    ));
    let cross_err = cross.expect_err("cross-family mlx override on GGUF must be refused");
    assert!(
        cross_err.contains("mlx") && cross_err.contains("not compatible"),
        "cross-family refusal names cause: {cross_err}"
    );

    let missing = futures::executor::block_on(store.load_model_impl_with_engine(
        "/tmp/test-model.gguf".to_string(),
        tessari_chat_ui::views::LoadPreset::Balanced,
        4096,
        tessari_chat_ui::views::Accelerators::default(),
        Some("prism".to_string()),
    ));
    let missing_err =
        missing.expect_err("missing explicit prism must return Err without auto-swap");
    assert!(
        missing_err.contains("prism") && missing_err.contains("not installed"),
        "missing explicit engine names missing binary: {missing_err}"
    );
    drop(store);
    drop(storage);
}
