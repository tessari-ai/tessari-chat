//! Route classification and model discovery for qwen4_fast and Basalt packs.

use std::path::PathBuf;

use crate::store::launch_2::route_load;
use crate::store::LoadRoute;

fn temp_dir(tag: &str) -> PathBuf {
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    std::env::temp_dir().join(format!("tessari-route-{tag}-{}-{n}", std::process::id()))
}

#[test]
fn route_load_classifies_basalt_files_and_q4fast_pack_dirs_not_mlx() {
    let base = temp_dir("kinds");
    std::fs::create_dir_all(&base).expect("mkdir base");

    let basalt = base.join("Qwen4-35B-A3B-NVFP4.basalt");
    std::fs::write(&basalt, b"pack").expect("basalt file");
    assert_eq!(route_load(&basalt), Ok(LoadRoute::Basalt));

    let pack = base.join("qwen4-fast/Qwen4-35B-A3B-iq3_xxs");
    std::fs::create_dir_all(pack.join("iq3_xxs")).expect("mkdir iq");
    std::fs::write(pack.join("iq3_xxs/qwen4_iq.q4iq"), b"q4iq").expect("trunk");
    std::fs::create_dir_all(pack.join("tokenizer-compat")).expect("mkdir tok");
    std::fs::write(pack.join("tokenizer-compat/tokenizer.json"), b"{}").expect("tok");
    assert_eq!(
        route_load(&pack),
        Ok(LoadRoute::Qwen4Fast),
        "pack root dir routes to Qwen4Fast before MLX dir fallback"
    );

    // Incomplete q4fast folder (missing tokenizer) is not treated as q4fast pack.
    let incomplete = base.join("incomplete");
    std::fs::create_dir_all(incomplete.join("iq3_xxs")).expect("mkdir inc");
    std::fs::write(incomplete.join("iq3_xxs/qwen4_iq.q4iq"), b"q4iq").expect("inc trunk");
    assert_ne!(route_load(&incomplete), Ok(LoadRoute::Qwen4Fast));

    // Regular GGUF and safetensors routing unchanged.
    let gguf = base.join("plain.gguf");
    std::fs::write(&gguf, b"GGUF").expect("gguf");
    assert_eq!(route_load(&gguf), Ok(LoadRoute::LlamaCpp));
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn discovery_finds_pack_root_once_and_basalt_file_without_drafter_or_ngram_rows() {
    use tessari_chat_infrastructure::models_discovery::ModelDiscovery;

    let root = temp_dir("disc");
    let pack = root.join("qwen4-fast/Qwen4-35B-A3B-iq3_xxs");
    std::fs::create_dir_all(pack.join("iq3_xxs")).expect("mkdir iq");
    std::fs::create_dir_all(pack.join("tokenizer-compat")).expect("mkdir tok");
    std::fs::write(pack.join("iq3_xxs/qwen4_iq.q4iq"), b"12345").expect("trunk");
    std::fs::write(pack.join("iq3_xxs/dflash2_q4.q4iq"), b"drafter").expect("drafter");
    std::fs::write(
        pack.join("iq3_xxs/Qwen4-35B-A3B-ngram-IQ4_NL.gguf"),
        b"ngram-gguf",
    )
    .expect("ngram gguf");
    std::fs::write(pack.join("tokenizer-compat/tokenizer.json"), b"{}").expect("tok");

    let basalt_dir = root.join("basalt/qwen4-nvfp4");
    std::fs::create_dir_all(&basalt_dir).expect("mkdir basalt");
    let bfile = basalt_dir.join("Qwen4-35B-A3B-NVFP4.basalt");
    std::fs::write(&bfile, b"basalt-pack").expect("basalt file");

    let found = ModelDiscovery::with_only_tessari_root(root.clone()).scan();
    let q4_hits: Vec<_> = found.iter().filter(|m| m.path == pack).collect();
    assert_eq!(
        q4_hits.len(),
        1,
        "exactly one row per qwen4_fast pack root: {found:?}"
    );
    assert_eq!(
        q4_hits[0].size_bytes,
        5 + 7 + 10 + 2,
        "size sums regular files inside pack"
    );
    assert!(
        !found
            .iter()
            .any(|m| m.path.to_string_lossy().contains("dflash2_q4")),
        "drafter never listed as standalone model: {found:?}"
    );
    assert!(
        !found
            .iter()
            .any(|m| m.path.to_string_lossy().contains("ngram-IQ4")),
        "PLE n-gram sidecar never listed as llama.cpp model: {found:?}"
    );
    assert!(
        found.iter().any(|m| m.path == bfile),
        "basalt .basalt file discovered: {found:?}"
    );
    assert_eq!(route_load(&q4_hits[0].path), Ok(LoadRoute::Qwen4Fast));
    assert_eq!(
        crate::store::sidecars::engine_label_for_route(LoadRoute::Qwen4Fast),
        "qwen4_fast"
    );
    assert_eq!(route_load(&bfile), Ok(LoadRoute::Basalt));
    assert_eq!(
        crate::store::sidecars::engine_label_for_route(LoadRoute::Basalt),
        "Basalt"
    );
    let _ = std::fs::remove_dir_all(&root);
}
