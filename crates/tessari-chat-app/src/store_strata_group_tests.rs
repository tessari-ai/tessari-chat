//! Integration-level tests for downloaded Strata folder grouping in `discover_models`.

use std::path::Path;
use std::sync::Arc;

use futures::stream::{self, BoxStream};
use tessari_chat_core::engines::{ChatRequest, Engine, EngineEvent};
use tessari_chat_storage::Storage;
use tessari_chat_types::EngineId;
use tessari_chat_ui::views::ChatStore;
use tessari_chat_ui::AppSettings;

use super::{StorageServices, StorageStore};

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

async fn build_store(storage: &Storage, base: &Path) -> StorageStore {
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
        tessari_chat_infrastructure::models_discovery::ModelDiscovery::with_only_tessari_root(
            base.join("models"),
        ),
    )
}

#[test]
fn test_discover_models_hides_mmproj_row_and_attaches_it_as_companion() {
    crate::runtime::tokio_runtime().block_on(async {
        let base = std::env::temp_dir().join(format!("tessari-dsc-mm-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let models_root = base.join("models");
        let bonsai_dir = models_root.join("bonsai-pair");
        std::fs::create_dir_all(&bonsai_dir).expect("mkdir bonsai");
        std::fs::write(
            bonsai_dir.join("Ternary-Bonsai-2.5-27B-Uncensored-Q2_0.gguf"),
            vec![0u8; 1000],
        )
        .expect("main");
        std::fs::write(
            bonsai_dir.join("Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf"),
            vec![0u8; 629],
        )
        .expect("mmproj");

        let storage = Storage::in_memory().await.expect("memory storage");
        let store = build_store(&storage, &base).await;
        store
            .save_app_settings(&AppSettings {
                models_dir: models_root.to_string_lossy().into_owned(),
                ..Default::default()
            })
            .await
            .expect("save models_dir");

        let items = store.discover_models().await.expect("discover_models");
        let ours: Vec<_> = items
            .iter()
            .filter(|m| m.path.starts_with(models_root.to_string_lossy().as_ref()))
            .collect();
        assert_eq!(ours.len(), 1, "only main Bonsai row expected, got {ours:?}");
        let main = &ours[0];
        assert_eq!(main.name, "Ternary-Bonsai-2.5-27B-Uncensored-Q2_0");
        assert_eq!(main.size_bytes, 1000);
        assert_eq!(main.companions.len(), 1, "mmproj must be listed on expand");
        assert_eq!(
            main.companions[0].file_name,
            "Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf"
        );
        assert_eq!(main.companions[0].size_bytes, 629);

        drop(store);
        drop(storage);
        let _ = std::fs::remove_dir_all(&base);
    });
}

#[test]
fn test_discover_models_groups_downloaded_strata_folder_and_skips_partial_only() {
    crate::runtime::tokio_runtime().block_on(async {
        let base = std::env::temp_dir().join(format!("tessari-dsc-grp-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let models_root = base.join("models");

        let pack_dir = models_root.join("strata/w1-test-pack-9f2/qwen4-35b-a3b");
        std::fs::create_dir_all(&pack_dir).expect("mkdir pack");
        std::fs::write(pack_dir.join("Main-Compact.strata"), vec![b'a'; 1000]).expect("main pack");
        std::fs::write(pack_dir.join("M-MTP.strata"), vec![b'b'; 100]).expect("mtp");
        std::fs::write(pack_dir.join("mmproj-M.gguf"), vec![b'c'; 50]).expect("mmproj");

        let shard_dir = models_root.join("strata/w1-test-shards-7c4/qwen4-35b-a3b");
        std::fs::create_dir_all(&shard_dir).expect("mkdir shards");
        std::fs::write(shard_dir.join("M-00001-of-00002.gguf"), vec![b'd'; 300]).expect("s1");
        std::fs::write(shard_dir.join("M-00002-of-00002.gguf"), vec![b'e'; 200]).expect("s2");

        let part_dir = models_root.join("strata/partial-compact/qwen4-35b-a3b");
        std::fs::create_dir_all(&part_dir).expect("mkdir part");
        std::fs::write(part_dir.join("Q.strata.part"), vec![b'f'; 999]).expect("part");
        std::fs::write(part_dir.join("Q.strata.part.chunks"), b"123").expect("chunks");

        std::fs::write(models_root.join("loose.gguf"), vec![b'g'; 77]).expect("loose");

        let storage = Storage::in_memory().await.expect("memory storage");
        let store = build_store(&storage, &base).await;
        store
            .save_app_settings(&AppSettings {
                models_dir: models_root.to_string_lossy().into_owned(),
                ..Default::default()
            })
            .await
            .expect("save models_dir");

        let items = store.discover_models().await.expect("discover_models");

        let ours: Vec<_> = items
            .iter()
            .filter(|m| m.path.starts_with(models_root.to_string_lossy().as_ref()))
            .collect();
        assert_eq!(
            ours.len(),
            3,
            "expected 2 Strata folder rows + 1 loose file; ours={:?}; all_items={:?}",
            ours.iter().map(|m| (&m.name, &m.path)).collect::<Vec<_>>(),
            items
                .iter()
                .map(|m| (&m.name, &m.path, m.engine))
                .collect::<Vec<_>>()
        );

        let pack_row = ours
            .iter()
            .find(|m| m.name == "w1-test-pack-9f2")
            .expect("pack folder row");
        assert_eq!(
            pack_row.path,
            models_root
                .join("strata/w1-test-pack-9f2")
                .to_string_lossy()
        );
        assert_eq!(pack_row.engine, "Strata");
        assert_eq!(pack_row.source, "tessari");
        assert_eq!(pack_row.size_bytes, 1150);

        let shard_row = ours
            .iter()
            .find(|m| m.name == "w1-test-shards-7c4")
            .expect("shard folder row");
        assert_eq!(shard_row.engine, "Strata");
        assert_eq!(shard_row.size_bytes, 500);
        assert!(ours.iter().any(|m| m.name == "loose"));
        assert!(!ours.iter().any(|m| m.name.contains("partial")));

        store
            .delete_model(pack_row.path.clone())
            .await
            .expect("delete grouped folder");
        assert!(!models_root.join("strata/w1-test-pack-9f2").exists());

        assert!(
            store
                .delete_model(models_root.join("strata").to_string_lossy().into_owned())
                .await
                .is_err(),
            "collection root must not be deleted"
        );
        assert!(models_root.join("strata/w1-test-shards-7c4").exists());

        let outside = base.join("outside-model-dir");
        std::fs::create_dir_all(&outside).expect("mkdir outside");
        std::fs::write(outside.join("keep.gguf"), b"keep").expect("outside file");
        assert!(
            store
                .delete_model(outside.to_string_lossy().into_owned())
                .await
                .is_err(),
            "directory outside models root must be refused"
        );
        assert!(outside.join("keep.gguf").exists());

        drop(store);
        drop(storage);
        let _ = std::fs::remove_dir_all(&base);
    });
}
