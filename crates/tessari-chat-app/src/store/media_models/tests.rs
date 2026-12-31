//! Tests for media download planning and pre-network refusal on StorageStore.

use std::path::{Path, PathBuf};

use tessari_chat_types::media_models::{MediaModelRole, MediaModelSection};

use super::{media_download_plan, StorageStore};
use crate::hook_test_support::{build_store, open_storage, RecordingEngine, TempDir};

#[test]
fn media_download_plan_targets_typed_section_and_role_folder() {
    let root = Path::new("/models");
    assert_eq!(
        media_download_plan(
            root,
            MediaModelSection::Photo,
            MediaModelRole::Vae,
            "qwen_vae.safetensors",
        ),
        Ok((
            PathBuf::from("/models/media/photo/vae"),
            "qwen_vae.safetensors".to_string()
        ))
    );
    assert_eq!(
        media_download_plan(
            root,
            MediaModelSection::Audio,
            MediaModelRole::SfxCheckpoint,
            "stable_audio_3_small.safetensors",
        ),
        Ok((
            PathBuf::from("/models/media/audio/sfx"),
            "stable_audio_3_small.safetensors".to_string()
        ))
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn storage_store_media_download_refuses_invalid_input_before_network() {
    let dir = TempDir::new("media-dl-refuse");
    let storage = open_storage(&dir.0).await;
    let engine = RecordingEngine::new(Vec::new());
    let store: StorageStore = build_store(&dir.0, &storage, engine);
    let root = dir.0.join("models");

    let traversal = store.download_media_model(
        "org/repo",
        "../escape.gguf",
        root.clone(),
        MediaModelSection::Video,
        MediaModelRole::DiffusionModel,
    );
    assert!(traversal.is_err(), "traversal filename must be refused");

    let wrong_role = store.download_media_model(
        "org/repo",
        "music.safetensors",
        root.clone(),
        MediaModelSection::Photo,
        MediaModelRole::MusicCheckpoint,
    );
    assert!(
        wrong_role.is_err(),
        "music checkpoint in photo section must be refused"
    );

    let empty_repo = store.download_media_model(
        "  ",
        "ok.safetensors",
        root,
        MediaModelSection::Speech,
        MediaModelRole::SpeechWeights,
    );
    assert!(empty_repo.is_err(), "blank repo id must be refused");
}
