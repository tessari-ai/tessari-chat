//! Tests for media model folder isolation from chat model discovery (R-007).

use std::path::Path;

use super::{ModelDiscovery, ModelSource};

#[test]
fn media_section_subtree_excluded_from_chat_model_discovery() {
    static C: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let n = C.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let root = std::env::temp_dir().join(format!(
        "tessari-media-discovery-excl-{}-{n}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&root);

    for (rel, bytes) in [
        ("media/photo/diffusion_models/wan.gguf", b"gguf".as_slice()),
        ("media/photo/vae/qwen_vae.safetensors", b"st".as_slice()),
        ("media/video/diffusion_models/flux.gguf", b"gguf".as_slice()),
        ("strata/qwen4/model.gguf", b"gguf".as_slice()),
        (
            "tessari.ai/my-model/tessari-model.safetensors",
            b"st".as_slice(),
        ),
    ] {
        let p = root.join(rel);
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).expect("mkdir parent");
        }
        std::fs::write(&p, bytes).expect("write fixture file");
    }

    let found = ModelDiscovery::with_only_tessari_root(root.clone()).scan();
    let names: Vec<&str> = found.iter().map(|m| m.name.as_str()).collect();

    assert!(
        found.iter().any(|m| m.source == ModelSource::Tessari
            && m.path.starts_with(Path::new(&root).join("strata"))),
        "control: chat strata model inside root must still be discovered, got {names:?}"
    );
    assert!(
        found
            .iter()
            .any(|m| m.path.starts_with(Path::new(&root).join("tessari.ai"))),
        "control: chat tessari.ai safetensors inside root must still be discovered"
    );
    assert!(
        !found
            .iter()
            .any(|m| m.path.components().any(|c| c.as_os_str() == "media")),
        "media/ subtree must be excluded from chat model discovery, got {names:?}"
    );

    let _ = std::fs::remove_dir_all(&root);
}
