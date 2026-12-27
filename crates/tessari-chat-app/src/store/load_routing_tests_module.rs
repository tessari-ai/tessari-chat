// Inline tests moved verbatim from store.rs.

use super::{newest_registry_binary, parse_supported_efforts, route_load, LoadRoute};

#[test]
fn parses_supported_effort_levels_from_rejection() {
    // LM Studio/llama.cpp shape, seen in the wild 2026-12-23.
    let error = r#"400 Bad Request: {"error":{"code":400,"message":"reasoning_effort \"high\" is not supported by the chat template, supported levels: low, medium, xhigh","type":"invalid_request_error"}}"#;
    assert_eq!(
        parse_supported_efforts(error),
        Some(vec![
            "low".to_string(),
            "medium".to_string(),
            "xhigh".to_string()
        ])
    );
    // Any other error must not parse.
    assert_eq!(parse_supported_efforts("500 boom"), None);
    assert_eq!(parse_supported_efforts("supported levels:"), None);
    // Qwen4 template rejection text (terminal/serve/qwen4 chat_template.jinja).
    let qwen4 = r#"500 Internal Server Error: {"error":{"message":"Jinja Exception: Unexpected reasoning effort medium. Supported efforts are xhigh, high, low and off."}}"#;
    assert_eq!(
        parse_supported_efforts(qwen4),
        Some(vec![
            "xhigh".to_string(),
            "high".to_string(),
            "low".to_string(),
            "off".to_string()
        ])
    );
}

#[test]
fn turbo_kv_settings_round_trip_strings_and_hint() {
    use tessari_chat_core::engines::CacheType;
    let base = tessari_chat_storage::model_settings::ModelSettingsRecord {
        model_path: "/tmp/model.gguf".to_string(),
        preset: "balanced".to_string(),
        context_k: 16,
        gpu_layers: "all".to_string(),
        threads: 0,
        mlock: false,
        draft_model_path: None,
        draft_max_tokens: 3,
        cache_k: "turbo3".to_string(),
        cache_v: "turbo3".to_string(),
        flash_attn: false,
        ssd_spill: true,
        moe_cache_mib: 0,
        experts_in_ram: false,
        drafting: "mtp".to_string(),
    };
    let s3 = super::settings_from_record(base.clone()).expect("turbo3 record accepted");
    assert_eq!(s3.kv_cache, CacheType::Turbo3);
    assert_eq!(super::cache_flag(s3.kv_cache), "turbo3");

    let mut t4 = base.clone();
    t4.cache_k = "turbo4".to_string();
    t4.cache_v = "turbo4".to_string();
    let s4 = super::settings_from_record(t4).expect("turbo4 record accepted");
    assert_eq!(s4.kv_cache, CacheType::Turbo4);
    assert_eq!(super::cache_flag(s4.kv_cache), "turbo4");

    let mut unknown = base;
    unknown.cache_k = "turbo9".to_string();
    assert!(super::settings_from_record(unknown).is_none());

    assert!(super::turbo_kv_failure_hint(true).contains("TurboQuant"));
    assert!(super::turbo_kv_failure_hint(false).is_empty());
}

#[test]
fn routes_gguf_to_llamacpp() {
    assert_eq!(
        route_load(std::path::Path::new("/models/model.GGUF")).unwrap(),
        LoadRoute::LlamaCpp
    );
}

#[test]
fn routes_safetensors_and_dirs_to_mlx() {
    assert_eq!(
        route_load(std::path::Path::new("/models/weights.safetensors")).unwrap(),
        LoadRoute::Mlx
    );
    // Directory detection asks the filesystem: use a real one.
    let dir = std::env::temp_dir().join(format!("tessari-mlx-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    assert_eq!(route_load(&dir).unwrap(), LoadRoute::Mlx);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn routes_strata_packs_to_strata() {
    assert_eq!(
        route_load(std::path::Path::new("/models/pack.strata")).unwrap(),
        LoadRoute::Strata
    );
    assert_eq!(
        route_load(std::path::Path::new("/models/PACK.STRATA")).unwrap(),
        LoadRoute::Strata
    );
}

#[test]
fn test_route_load_strata_download_folder_returns_strata_and_plain_dir_stays_mlx() {
    let base = std::env::temp_dir().join(format!("tessari-strata-route-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let folder = base.join("strata/qwen4-35b-a3b-shards");
    std::fs::create_dir_all(folder.join("qwen4-35b-a3b")).expect("mkdir shards");
    std::fs::write(
        folder.join("qwen4-35b-a3b/Model-Q4-00001-of-00002.gguf"),
        b"shard1",
    )
    .expect("write shard1");
    let plain_dir = base.join("mlx-weights");
    std::fs::create_dir_all(&plain_dir).expect("mkdir plain");
    std::fs::write(plain_dir.join("model.safetensors"), b"st").expect("write safetensors");

    assert_eq!(
        route_load(&folder).expect("strata folder routes"),
        LoadRoute::Strata
    );
    assert_eq!(
        route_load(&plain_dir).expect("plain dir routes"),
        LoadRoute::Mlx
    );

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn refuses_unknown_formats() {
    assert!(route_load(std::path::Path::new("/models/model.bin")).is_err());
}

#[test]
fn registry_picks_highest_tag() {
    let root = std::env::temp_dir().join(format!("tessari-engines-{}", std::process::id()));
    let bin_a = root.join("llama.cpp/b13494/bin");
    let bin_b = root.join("llama.cpp/b13638/bin");
    std::fs::create_dir_all(&bin_a).unwrap();
    std::fs::create_dir_all(&bin_b).unwrap();
    std::fs::write(bin_a.join("llama-server"), b"").unwrap();
    std::fs::write(bin_b.join("llama-server"), b"").unwrap();
    let picked = newest_registry_binary(&root, "llama.cpp").unwrap();
    assert!(picked.ends_with("b13638/bin/llama-server"));
    std::fs::remove_dir_all(&root).unwrap();
}
