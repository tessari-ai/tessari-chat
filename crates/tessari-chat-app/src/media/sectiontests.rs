//! Cross-crate section placement parity and chat/media discovery separation tests (T-045).
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use tessari_chat_engine::catalog::ModelCatalogRegistry;
use tessari_chat_engine::contract::{FamilyId, ModelDescriptor, TaskKind as T};
use tessari_chat_infrastructure::models_discovery::ModelDiscovery;
use tessari_chat_types::media_models::{
    media_role_dir, MediaModelRole as R, MediaModelSection as S,
};
use tessari_chat_ui::views::media::effects::ModelDownloadSpec;
use tessari_chat_ui::views::media::sections;

static SEQ: AtomicU64 = AtomicU64::new(1);

fn spec_for(family_id: &str, quant_id: &str, file: &str) -> ModelDownloadSpec {
    ModelDownloadSpec {
        key: format!("{family_id}:{quant_id}"),
        family_id: family_id.to_string(),
        quant_id: quant_id.to_string(),
        repo: "org/repo".to_string(),
        file: file.to_string(),
        sha256: None,
    }
}

fn desc_for(family: &str, task: T) -> ModelDescriptor {
    ModelDescriptor {
        family_id: FamilyId::new(family).expect("valid family id"),
        model_id: format!("{family}-model"),
        display_name: format!("{family} Display"),
        description: "parity test descriptor".to_string(),
        modality: task.modality(),
        tasks: vec![task],
        slots: Vec::new(),
        rules: Vec::new(),
        controls: Vec::new(),
        quants: Vec::new(),
        default_quant_id: Some("q0".to_string()),
        license: "Test License".to_string(),
        attribution: "Test Attribution".to_string(),
        is_community_user_import: false,
    }
}

fn write_fixture(path: &Path, bytes: &[u8]) {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).expect("create fixture parent dir");
    }
    std::fs::write(path, bytes).expect("write fixture file");
}

#[test]
fn builtin_catalog_sections_match_downloader_section_placement() {
    let registry = ModelCatalogRegistry::builtin().expect("builtin catalog");
    let descs = registry.descriptors();
    assert!(descs.len() >= 4, "builtin catalog has multiple descriptors");

    let mut seen_sections = HashSet::new();
    for desc in &descs {
        let quant_id = desc
            .quants
            .first()
            .map(|q| q.id.as_str())
            .unwrap_or("q0")
            .to_string();
        let fallback = format!("{}.gguf", desc.model_id);
        let file = desc
            .quants
            .iter()
            .find_map(|q| q.download_file.clone())
            .unwrap_or(fallback);
        let spec = spec_for(desc.family_id.as_str(), &quant_id, &file);
        let (dl_sec, _dl_role) = super::download::section_and_role_for(&spec);
        let ui_place = sections::descriptor_typed_placement(desc);
        assert_eq!(
            ui_place.map(|(s, _)| s),
            Some(dl_sec),
            "UI placement section must equal downloader section for family {}",
            desc.family_id.as_str()
        );
        let role_fits = ui_place
            .map(|(_, r)| r.fits_section(dl_sec))
            .unwrap_or(false);
        assert!(
            role_fits,
            "UI checkpoint role fits downloader section for {}",
            desc.family_id.as_str()
        );
        seen_sections.insert(dl_sec);
    }
    assert!(seen_sections.len() >= 3);
    assert!(seen_sections.contains(&S::Photo));
    assert!(seen_sections.contains(&S::Speech));
    assert!(seen_sections.contains(&S::Audio));

    // Pin both sides to explicit expected content across all 5 section/checkpoint-role pairs,
    // including Video and MusicCheckpoint not present in builtin_plugins().
    let synthetic = [
        (
            "qwen-image-2.1",
            T::TextToImage,
            "qwen-image-q5.gguf",
            S::Photo,
            R::DiffusionModel,
        ),
        (
            "wan-2.1",
            T::TextToVideo,
            "wan2.1-t2v.gguf",
            S::Video,
            R::DiffusionModel,
        ),
        (
            "chatterbox-multilingual",
            T::TextToSpeech,
            "chatterbox-t3.safetensors",
            S::Speech,
            R::SpeechWeights,
        ),
        (
            "ace-step",
            T::TextToMusic,
            "ace-step-music.gguf",
            S::Audio,
            R::MusicCheckpoint,
        ),
        (
            "stable-audio-3-small-sfx",
            T::SoundEffect,
            "stable-audio-3-small-sfx.gguf",
            S::Audio,
            R::SfxCheckpoint,
        ),
    ];
    for (fid, task, file, exp_sec, exp_role) in synthetic {
        let spec = spec_for(fid, "q5", file);
        let (dl_sec, dl_role) = super::download::section_and_role_for(&spec);
        assert_eq!(
            (dl_sec, dl_role),
            (exp_sec, exp_role),
            "downloader spec pin {fid}"
        );
        let desc = desc_for(fid, task);
        assert_eq!(
            sections::descriptor_typed_placement(&desc),
            Some((exp_sec, exp_role)),
            "UI descriptor placement pin {fid}"
        );
    }
}

#[test]
fn discovery_never_mixes_chat_and_media_files_two_ways_on_shared_temp_root() {
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let root: PathBuf =
        std::env::temp_dir().join(format!("tessari-t045-disc-{}-{seq}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).expect("create isolated temp root");

    let chat_gguf = root.join("strata/qwen4/model.gguf");
    let chat_st = root.join("tessari.ai/my-model/tessari-model.safetensors");
    write_fixture(&chat_gguf, b"chat-gguf");
    write_fixture(&chat_st, b"chat-st");

    let placements = [
        (
            S::Photo,
            R::DiffusionModel,
            "qwen-image-q5.gguf",
            "qwen-image-2.1",
        ),
        (S::Video, R::DiffusionModel, "wan2.1-t2v.gguf", "wan-2.1"),
        (
            S::Speech,
            R::SpeechWeights,
            "chatterbox-t3.safetensors",
            "chatterbox",
        ),
        (
            S::Audio,
            R::MusicCheckpoint,
            "ace-step-music.gguf",
            "ace-step",
        ),
        (
            S::Audio,
            R::SfxCheckpoint,
            "stable-audio-3-small-sfx.gguf",
            "stable-audio-sfx",
        ),
    ];
    for (sec, role, fname, _fid) in placements {
        let dir = media_role_dir(&root, sec, role).expect("valid section/role dir");
        write_fixture(&dir.join(fname), b"media-weights");
    }

    assert!(
        media_role_dir(&root, S::Speech, R::MusicCheckpoint).is_err(),
        "MusicCheckpoint role refused in Speech section"
    );
    assert!(media_role_dir(&root, S::Audio, R::MusicCheckpoint).is_ok());

    let photo_dir = media_role_dir(&root, S::Photo, R::DiffusionModel).expect("photo dir");
    let link_path = photo_dir.join("qwen-image-link.gguf");
    std::os::unix::fs::symlink(&chat_gguf, &link_path).expect("create symlink inside temp root");

    let chat_items = ModelDiscovery::with_only_tessari_root(root.clone()).scan();
    assert_eq!(
        chat_items.len(),
        2,
        "chat ModelDiscovery finds only 2 chat controls and excludes media/ subtree"
    );
    assert!(chat_items.iter().any(|m| m.path == chat_gguf));
    assert!(chat_items.iter().any(|m| m.path == chat_st));
    assert!(chat_items
        .iter()
        .all(|m| !m.path.starts_with(root.join("media"))));

    let media_scan =
        tessari_chat_engine::discovery::scan_media_weights_dir(&root.join("media"), 10)
            .expect("media scan on isolated temp root");
    assert_eq!(
        media_scan.len(),
        5,
        "media scanner sees only 5 regular media files (no chat paths, no symlinks)"
    );
    for (_, _, _, expected_fid) in placements {
        assert!(
            media_scan
                .iter()
                .any(|c| c.matched_family_id.as_deref() == Some(expected_fid)),
            "media scan matched family {expected_fid}"
        );
    }
    assert!(media_scan
        .iter()
        .all(|c| c.path.starts_with(root.join("media")) && c.path != link_path));

    // Exact media path sets on full unfiltered `candidate_weight_files` output (it also applies legacy
    // `models_root` stem fallback, so no filename-substring `all` predicate over mixed scopes):
    let all_media_paths: Vec<PathBuf> = placements
        .iter()
        .map(|(sec, role, fname, _)| {
            media_role_dir(&root, *sec, *role)
                .expect("valid dir")
                .join(fname)
        })
        .collect();
    for (idx, (_, _, _, fid_str)) in placements.iter().enumerate() {
        let fid = FamilyId::new(fid_str).expect("valid family id");
        let paths = super::weights::candidate_weight_files(&root, &fid);
        let Some(own_path) = all_media_paths.get(idx) else {
            panic!("own media path index {idx} present");
        };
        assert!(
            paths.contains(own_path),
            "own media file {own_path:?} must be in candidates for {fid_str}"
        );
        for (other_idx, other_path) in all_media_paths.iter().enumerate() {
            if other_idx != idx {
                assert!(
                    !paths.contains(other_path),
                    "other media file {other_path:?} must not leak into {fid_str}"
                );
            }
        }
        assert!(
            !paths.contains(&link_path),
            "candidate_weight_files must skip symlink {link_path:?} for {fid_str}"
        );
    }

    std::fs::remove_dir_all(&root).expect("cleanup isolated temp root");
}
