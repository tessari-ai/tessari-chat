use std::path::{Path, PathBuf};
use std::sync::Arc;

use futures::stream::{self, BoxStream};
use tessari_chat_constants::DATA_ROOT_ENV;
use tessari_chat_core::engines::{ChatRequest, Engine, EngineEvent};
use tessari_chat_storage::Storage;
use tessari_chat_types::EngineId;
use tessari_chat_ui::views::ChatStore;
use tessari_chat_ui::AppSettings;

use crate::store::{StorageServices, StorageStore};

struct NoopEngine;

impl Engine for NoopEngine {
    fn stream_chat(
        &self,
        _request: ChatRequest,
    ) -> BoxStream<'_, tessari_chat_core::Result<EngineEvent>> {
        Box::pin(stream::iter(vec![Ok(EngineEvent::Done)]))
    }
    fn context_window(&self) -> Option<u64> {
        Some(4096)
    }
}

fn build_store(storage: &Storage, base: &Path) -> StorageStore {
    let services = StorageServices {
        chats: storage.chats(),
        skills: storage.skills(),
        engines: storage.engines(),
        model_settings: storage.model_settings(),
        settings: storage.settings(),
        mcp_servers: storage.mcp_servers(),
        cloud_providers: storage.cloud_providers(),
    };
    StorageStore::new(
        services,
        base.join("engines"),
        vec![("installed", base.join("skills"))],
        Arc::new(NoopEngine),
        EngineId::new("fake"),
        "fake".to_string(),
        tessari_chat_infrastructure::models_discovery::ModelDiscovery::default(),
    )
}

async fn open_disk_with_retry(dir: &Path) -> Storage {
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(6);
    let mut tick = tokio::time::interval(std::time::Duration::from_millis(20));
    loop {
        tick.tick().await;
        match Storage::open_tessarikv(dir).await {
            Ok(s) => return s,
            Err(e) => {
                let locked = e.to_string().contains("locked");
                if !locked || tokio::time::Instant::now() >= deadline {
                    panic!("open disk storage failed (locked={locked}): {e}");
                }
            }
        }
    }
}

#[test]
fn app_settings_models_dir_persists_reopen_without_moving_db_skills_engines_or_env() {
    crate::runtime::tokio_runtime().block_on(async {
        let base = std::env::temp_dir().join(format!(
            "tessari-md-persist-{}-{}",
            std::process::id(),
            tessari_chat_types::ChatId::new()
        ));
        let _ = std::fs::create_dir_all(&base);
        let db_dir = base.join("db");
        let env_before = std::env::var(DATA_ROOT_ENV).ok();
        let custom_models = base.join("custom-weights");

        {
            let storage = open_disk_with_retry(&db_dir).await;
            let store = build_store(&storage, &base);
            storage
                .chats()
                .create_chat(Some("keep-db-chat".to_string()), None)
                .await
                .unwrap_or_else(|e| panic!("create chat: {e}"));
            let s = AppSettings {
                models_dir: custom_models.to_string_lossy().into_owned(),
                ..Default::default()
            };
            store
                .save_app_settings(&s)
                .await
                .unwrap_or_else(|e| panic!("save settings: {e}"));
            assert_eq!(store.load_app_settings().await.models_dir, s.models_dir);
            drop(store);
            drop(storage);
        }

        {
            let storage2 = open_disk_with_retry(&db_dir).await;
            let store2 = build_store(&storage2, &base);
            let loaded = store2.load_app_settings().await;
            assert_eq!(
                loaded.models_dir,
                custom_models.to_string_lossy().into_owned(),
                "models_dir survived real reopen"
            );
            assert_eq!(loaded.system_prompt, "", "other AppSettings fields intact");
            assert!(db_dir.exists(), "DB dir still at original path {db_dir:?}");
            let chats = storage2
                .chats()
                .list_chats()
                .await
                .unwrap_or_else(|e| panic!("list chats after reopen: {e}"));
            assert_eq!(
                chats.len(),
                1,
                "chat stored in original DB still readable (DB was not moved)"
            );
            assert!(base.join("skills").starts_with(&base));
            assert_eq!(
                std::env::var(DATA_ROOT_ENV).ok(),
                env_before,
                "DATA_ROOT_ENV untouched"
            );
            drop(store2);
            drop(storage2);
        }
        let _ = std::fs::remove_dir_all(&base);
    });
}

#[test]
fn models_dir_apply_bridge_refuses_relative_path_and_preserves_stored_setting() {
    crate::runtime::tokio_runtime().block_on(async {
        let storage = Storage::in_memory()
            .await
            .unwrap_or_else(|e| panic!("memory storage: {e}"));
        let base = PathBuf::from("/tmp/tessari-md-bridge-test");
        let store = build_store(&storage, &base);

        let before = store.load_app_settings().await;
        assert_eq!(before.models_dir, "");
        let refused = store
            .models_dir_apply("not-an-absolute-dir".to_string())
            .await;
        assert!(
            refused.is_err(),
            "relative models_dir must be refused, got {refused:?}"
        );
        assert!(
            refused.err().unwrap_or_default().contains("absolute"),
            "refusal names absolute path requirement"
        );
        let after = store.load_app_settings().await;
        assert_eq!(
            after.models_dir, "",
            "stored models_dir unchanged on refused apply"
        );
    });
}

#[test]
fn download_roots_and_library_scan_follow_models_root_override_without_moving_files() {
    crate::runtime::tokio_runtime().block_on(async {
        let base = std::env::temp_dir().join(format!(
            "tessari-md-resolve-{}-{}",
            std::process::id(),
            tessari_chat_types::ChatId::new()
        ));
        let default_models = base.join("models");
        let custom_models = base.join("custom-weights");
        std::fs::create_dir_all(&default_models).unwrap_or_else(|e| panic!("mkdir default: {e}"));
        std::fs::create_dir_all(&custom_models).unwrap_or_else(|e| panic!("mkdir custom: {e}"));
        std::fs::write(default_models.join("default_only.gguf"), b"gguf")
            .unwrap_or_else(|e| panic!("write default gguf: {e}"));
        std::fs::write(custom_models.join("custom_only.gguf"), b"gguf")
            .unwrap_or_else(|e| panic!("write custom gguf: {e}"));

        let storage = Storage::in_memory()
            .await
            .unwrap_or_else(|e| panic!("memory storage: {e}"));
        let discovery =
            tessari_chat_infrastructure::models_discovery::ModelDiscovery::with_only_tessari_root(
                default_models.clone(),
            );
        let services = StorageServices {
            chats: storage.chats(),
            skills: storage.skills(),
            engines: storage.engines(),
            model_settings: storage.model_settings(),
            settings: storage.settings(),
            mcp_servers: storage.mcp_servers(),
            cloud_providers: storage.cloud_providers(),
        };
        let store = StorageStore::new(
            services,
            base.join("engines"),
            vec![("installed", base.join("skills"))],
            Arc::new(NoopEngine),
            EngineId::new("fake"),
            "fake".to_string(),
            discovery,
        );

        let custom_str = custom_models.to_string_lossy().into_owned();
        let updated = AppSettings {
            models_dir: custom_str.clone(),
            ..Default::default()
        };
        store
            .save_app_settings(&updated)
            .await
            .unwrap_or_else(|e| panic!("save models_dir: {e}"));

        let (eff_root, engines_root, skills_dir, base_root) =
            store.debug_models_resolution_for_test();
        assert_eq!(
            eff_root, custom_models,
            "effective models root must honor saved models_dir override"
        );
        assert_eq!(base_root, base, "default models data base root unchanged");
        assert_eq!(
            engines_root,
            base.join("engines"),
            "engines_root never moves to models_dir"
        );
        assert_eq!(
            skills_dir,
            base.join("skills"),
            "skills dir never moves to models_dir"
        );

        let r_mod = tessari_chat_constants::models_dir::scoped_models_dir(&eff_root, "");
        let r_strata = tessari_chat_constants::models_dir::scoped_models_dir(&eff_root, "strata");
        let r_ta = tessari_chat_constants::models_dir::scoped_models_dir(&eff_root, "tessari.ai");
        assert_eq!(r_mod, custom_models);
        assert_eq!(r_strata, custom_models.join("strata"));
        assert_eq!(r_ta, custom_models.join("tessari.ai"));

        let scanned =
            tokio::time::timeout(std::time::Duration::from_secs(20), store.discover_models())
                .await
                .unwrap_or_else(|_| panic!("discover_models timed out"))
                .unwrap_or_else(|e| panic!("discover_models failed: {e}"));
        let paths: Vec<&str> = scanned.iter().map(|m| m.path.as_str()).collect();
        assert!(
            paths
                .iter()
                .any(|p| *p == custom_models.join("custom_only.gguf").to_string_lossy()),
            "library scan must find GGUF in custom models root, got {paths:?}"
        );
        assert!(
            paths
                .iter()
                .any(|p| *p == default_models.join("default_only.gguf").to_string_lossy()),
            "C09: library scan must ALSO find models in original default folder after override, got {paths:?}"
        );
        assert!(
            default_models.join("default_only.gguf").exists(),
            "existing files in default folder NOT moved or deleted"
        );
        assert!(
            custom_models.join("custom_only.gguf").exists(),
            "custom files untouched"
        );

        store
            .save_app_settings(&AppSettings {
                models_dir: "".to_string(),
                ..Default::default()
            })
            .await
            .unwrap_or_else(|e| panic!("reset models_dir: {e}"));
        let (eff_after_reset, _, _, _) = store.debug_models_resolution_for_test();
        assert_eq!(
            eff_after_reset, default_models,
            "reset to '' restores default <data root>/models"
        );
        let scanned_after =
            tokio::time::timeout(std::time::Duration::from_secs(20), store.discover_models())
                .await
                .unwrap_or_else(|_| panic!("discover_models after reset timed out"))
                .unwrap_or_else(|e| panic!("discover_models after reset failed: {e}"));
        assert!(
            scanned_after
                .iter()
                .any(|m| m.path.ends_with("default_only.gguf")),
            "default folder models visible again after reset"
        );

        drop(store);
        drop(storage);
        let _ = std::fs::remove_dir_all(&base);
    });
}

#[test]
fn models_dir_apply_storage_validates_directory_and_reset() {
    crate::runtime::tokio_runtime().block_on(async {
        let base = std::env::temp_dir().join(format!(
            "tessari-md-fs-{}-{}",
            std::process::id(),
            tessari_chat_types::ChatId::new()
        ));
        std::fs::create_dir_all(&base).unwrap_or_else(|e| panic!("mkdir base: {e}"));
        let storage = Storage::in_memory()
            .await
            .unwrap_or_else(|e| panic!("memory storage: {e}"));
        let store = build_store(&storage, &base);

        let plain_file = base.join("plain-file-not-dir");
        std::fs::write(&plain_file, b"not a dir")
            .unwrap_or_else(|e| panic!("write plain file: {e}"));
        let refused_file = store
            .models_dir_apply(plain_file.to_string_lossy().into_owned())
            .await;
        assert!(
            refused_file.is_err(),
            "existing regular file path must be refused as models_dir"
        );
        assert!(
            refused_file.err().unwrap_or_default().contains("directory"),
            "refusal names directory requirement"
        );
        assert_eq!(
            store.load_app_settings().await.models_dir,
            "",
            "stored models_dir unchanged after non-directory refusal"
        );

        let refused_rel = store.models_dir_apply("relative/dir".to_string()).await;
        assert!(
            refused_rel.is_err(),
            "relative path refused on StorageStore override too"
        );

        let target = base.join("new").join("weights");
        let applied = store
            .models_dir_apply(target.to_string_lossy().into_owned())
            .await
            .unwrap_or_else(|e| panic!("creatable models_dir accepted: {e}"));
        assert_eq!(applied, target.to_string_lossy().into_owned());
        assert!(
            target.is_dir(),
            "creatable models_dir folder created during apply"
        );
        let (eff, _, _, _) = store.debug_models_resolution_for_test();
        assert_eq!(
            eff, target,
            "download resolver cache updated by models_dir_apply itself (no prior load)"
        );
        assert_eq!(store.load_app_settings().await.models_dir, applied);

        let reset = store
            .models_dir_apply("   ".to_string())
            .await
            .unwrap_or_else(|e| panic!("blank reset accepted: {e}"));
        assert_eq!(reset, "", "blank resets to default empty setting");
        assert_eq!(store.load_app_settings().await.models_dir, "");

        drop(store);
        drop(storage);
        let _ = std::fs::remove_dir_all(&base);
    });
}
