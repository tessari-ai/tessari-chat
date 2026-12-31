//! Opt-in read-only smoke checks of PackedGguf against real downloaded GGUF files.

use std::path::PathBuf;

use super::PackedGguf;

fn models_cache_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../.bgv/projects/tessari-chat/reports/goal-021-evidence/models_cache")
}

#[test]
#[ignore = "reads three multi-GB GGUF headers from goal-021 evidence cache (read-only)"]
fn smoke_packed_real_headers_and_sidecars() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let base_dir = models_cache_dir();
    let cases: [(&str, usize, usize, &[&str]); 3] = [
        (
            "qwen3-tts-12hz-1.7b-customvoice-q8_0.gguf",
            900,
            11,
            &["model_weights/", "speech_tokenizer_weights/"],
        ),
        (
            "qwen3-tts-12hz-1.7b-base-q8_0_v2.gguf",
            976,
            11,
            &["model_weights/", "speech_tokenizer_weights/"],
        ),
        (
            "stable-audio-3-small-sfx-q8_0.gguf",
            1024,
            15,
            &["model_weights/", "t5_weights/"],
        ),
    ];
    for (file_name, expected_count, sidecar_count, prefixes) in cases {
        let path = base_dir.join(file_name);
        assert!(path.is_file(), "missing downloaded file {path:?}");
        let packed = PackedGguf::open(&path)?;
        assert_eq!(
            packed.directory().tensor_count(),
            expected_count,
            "{file_name}"
        );
        assert_eq!(
            packed.sidecars().len(),
            sidecar_count,
            "sidecar count {file_name}"
        );
        for k in packed.directory().keys() {
            assert!(
                prefixes.iter().any(|p| k.starts_with(p)),
                "tensor '{k}' in {file_name} outside expected namespaces"
            );
        }
        if file_name.starts_with("qwen3") {
            let cfg: serde_json::Value = serde_json::from_slice(packed.sidecar("config.json")?)?;
            let st_cfg: serde_json::Value =
                serde_json::from_slice(packed.sidecar("speech_tokenizer/config.json")?)?;
            assert!(cfg.is_object() && st_cfg.is_object(), "Qwen JSON sidecars");
            let conv = packed
                .directory()
                .keys()
                .into_iter()
                .find(|k| k.ends_with("decoder.decoder.6.conv.weight"));
            let key = conv.ok_or("missing decoder.decoder.6.conv.weight key")?;
            let info = packed.directory().tensor_info(&key)?;
            assert_eq!(info.shape, vec![1, 96, 7], "squeezed conv shape for {key}");
        } else {
            let cfg: serde_json::Value =
                serde_json::from_slice(packed.sidecar("model_config.json")?)?;
            assert!(cfg.is_object(), "SFX model_config.json must be object");
            let tok = packed.sidecar("t5gemma-b-b-ul2/tokenizer.json")?;
            assert_eq!(tok.len(), 34_362_429, "SFX T5 tokenizer byte length");
        }
    }
    Ok(())
}
