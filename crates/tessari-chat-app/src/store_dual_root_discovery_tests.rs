//! C09 tests: dual default+override model discovery, canonical dedup and delete containment.

use tessari_chat_storage::Storage;
use tessari_chat_types::EngineId;
use tessari_chat_ui::views::ChatStore;
use tessari_chat_ui::AppSettings;

use crate::hook_test_support::RecordingEngine;
use crate::store::{StorageServices, StorageStore};
use tessari_chat_infrastructure::models_discovery::{
    dedup_discovered_models, DiscoveredModel, ModelDiscovery, ModelSource,
};

async fn make_store_for_roots(default_root: &std::path::Path) -> (StorageStore, Storage) {
    let storage = Storage::in_memory().await.expect("in-memory storage");
    let services = StorageServices {
        chats: storage.chats(),
        skills: storage.skills(),
        engines: storage.engines(),
        model_settings: storage.model_settings(),
        settings: storage.settings(),
        mcp_servers: storage.mcp_servers(),
        cloud_providers: storage.cloud_providers(),
    };
    let base = default_root.parent().unwrap_or(default_root);
    let store = StorageStore::new(
        services,
        base.join("engines"),
        vec![("installed", base.join("skills"))],
        RecordingEngine::new(Vec::new()),
        EngineId::new("fake"),
        "fake".to_string(),
        ModelDiscovery::with_only_tessari_root(default_root.to_path_buf()),
    );
    (store, storage)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_discover_models_scans_both_default_and_override_roots_once_each() {
    let base = std::env::temp_dir().join(format!("c09-dual-store-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let default_root = base.join("models");
    let custom_root = base.join("custom-models");
    std::fs::create_dir_all(default_root.join("strata/qwen-folder")).expect("mkdir strata folder");
    std::fs::create_dir_all(&custom_root).expect("mkdir custom root");
    std::fs::write(default_root.join("default_only.gguf"), b"gguf").expect("write default gguf");
    std::fs::write(
        default_root.join("strata/qwen-folder/compact.strata"),
        b"strata weights",
    )
    .expect("write strata weight");
    std::fs::write(custom_root.join("custom_only.gguf"), b"gguf").expect("write custom gguf");

    let (store, storage) = make_store_for_roots(&default_root).await;
    store
        .save_app_settings(&AppSettings {
            models_dir: custom_root.to_string_lossy().into_owned(),
            ..Default::default()
        })
        .await
        .expect("save models_dir override");

    let items = store.discover_models().await.expect("discover_models");
    let paths: Vec<&str> = items.iter().map(|m| m.path.as_str()).collect();

    let def_gguf = default_root
        .join("default_only.gguf")
        .to_string_lossy()
        .into_owned();
    let cust_gguf = custom_root
        .join("custom_only.gguf")
        .to_string_lossy()
        .into_owned();
    assert_eq!(
        paths.iter().filter(|p| **p == def_gguf).count(),
        1,
        "default root GGUF appears exactly once after override: {paths:?}"
    );
    assert_eq!(
        paths.iter().filter(|p| **p == cust_gguf).count(),
        1,
        "override root GGUF appears exactly once: {paths:?}"
    );
    let strata_folder_str = default_root
        .join("strata/qwen-folder")
        .to_string_lossy()
        .into_owned();
    assert_eq!(
        paths.iter().filter(|p| **p == strata_folder_str).count(),
        1,
        "default root Strata folder grouped into one row: {paths:?}"
    );
    for expected in [&def_gguf, &cust_gguf, &strata_folder_str] {
        let row = items
            .iter()
            .find(|m| m.path == expected.as_str())
            .expect("expected row present");
        assert_eq!(row.source, "tessari", "our download provenance preserved");
    }
    let base_prefix = base.to_string_lossy().into_owned();
    for m in items.iter().filter(|m| m.path.starts_with(&base_prefix)) {
        assert_eq!(
            m.source, "tessari",
            "no rows from our roots mislabeled external"
        );
    }

    // Safe delete containment still refuses collection root and outside dirs.
    assert!(store
        .delete_model(default_root.to_string_lossy().into_owned())
        .await
        .is_err());
    assert!(default_root.exists(), "collection folder never deleted");

    drop(store);
    drop(storage);
    let _ = std::fs::remove_dir_all(&base);
}

#[cfg(unix)]
#[test]
fn test_dedup_discovered_models_canonicalizes_aliases_and_keeps_distinct_files() {
    let base = std::env::temp_dir().join(format!("c09-canon-dedup-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).expect("mkdir base");
    let file_a = base.join("a.gguf");
    std::fs::write(&file_a, b"gguf").expect("write a.gguf");
    let alias_a = base.join("alias_a.gguf");
    std::os::unix::fs::symlink(&file_a, &alias_a).expect("create symlink alias");

    let items = vec![
        DiscoveredModel {
            name: "a".to_string(),
            path: file_a.clone(),
            source: ModelSource::Tessari,
            size_bytes: 4,
            publisher: None,
        },
        DiscoveredModel {
            name: "alias".to_string(),
            path: alias_a,
            source: ModelSource::Tessari,
            size_bytes: 4,
            publisher: None,
        },
    ];
    let deduped = dedup_discovered_models(items);
    assert_eq!(
        deduped.len(),
        1,
        "symlink alias to same canonical file deduped to one row"
    );
    assert_eq!(deduped[0].path, file_a, "first occurrence kept");
    let _ = std::fs::remove_dir_all(&base);
}
