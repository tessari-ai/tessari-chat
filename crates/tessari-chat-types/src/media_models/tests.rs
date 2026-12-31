//! Unit tests for typed media model sections, roles and canonical paths.

use std::path::{Path, PathBuf};

use super::{
    media_models_root, media_role_dir, media_section_dir, safe_relative_model_path, MediaModelRole,
    MediaModelSection,
};

#[test]
fn sections_have_exact_slugs_labels_and_order() {
    assert_eq!(
        MediaModelSection::all(),
        [
            MediaModelSection::Photo,
            MediaModelSection::Video,
            MediaModelSection::Audio,
            MediaModelSection::Speech,
            MediaModelSection::Other,
        ]
    );
    let expected = [
        (MediaModelSection::Photo, "photo", "Photo"),
        (MediaModelSection::Video, "video", "Video"),
        (MediaModelSection::Audio, "audio", "Audio"),
        (MediaModelSection::Speech, "speech", "Speech"),
        (MediaModelSection::Other, "other", "Other"),
    ];
    for (section, slug, label) in expected {
        assert_eq!(section.dir_name(), slug);
        assert_eq!(section.label(), label);
    }
}

#[test]
fn roles_have_exact_subdirs_and_labels() {
    let expected = [
        (
            MediaModelRole::DiffusionModel,
            "diffusion_models",
            "Diffusion model",
        ),
        (MediaModelRole::TextEncoder, "text_encoders", "Text encoder"),
        (MediaModelRole::Vae, "vae", "VAE"),
        (MediaModelRole::Lora, "loras", "LoRA"),
        (MediaModelRole::MusicCheckpoint, "music", "Music model"),
        (MediaModelRole::SfxCheckpoint, "sfx", "Sound effects model"),
        (MediaModelRole::SpeechWeights, "weights", "Speech weights"),
    ];
    for (role, sub, label) in expected {
        assert_eq!(role.subdir(), sub);
        assert_eq!(role.label(), label);
    }
}

#[test]
fn canonical_directories_are_typed_and_under_media_root() {
    let root = Path::new("/data/models");
    assert_eq!(media_models_root(root), root.join("media"));
    assert_eq!(
        media_section_dir(root, MediaModelSection::Speech),
        PathBuf::from("/data/models/media/speech")
    );
    assert_eq!(
        media_role_dir(
            root,
            MediaModelSection::Photo,
            MediaModelRole::DiffusionModel
        ),
        Ok(PathBuf::from("/data/models/media/photo/diffusion_models"))
    );
    assert_eq!(
        media_role_dir(
            root,
            MediaModelSection::Audio,
            MediaModelRole::MusicCheckpoint
        ),
        Ok(PathBuf::from("/data/models/media/audio/music"))
    );
    assert_eq!(
        media_role_dir(
            root,
            MediaModelSection::Audio,
            MediaModelRole::SfxCheckpoint
        ),
        Ok(PathBuf::from("/data/models/media/audio/sfx"))
    );
}

#[test]
fn incompatible_section_role_pairs_are_refused_by_name() {
    let root = Path::new("/data/models");
    for (section, role) in [
        (MediaModelSection::Photo, MediaModelRole::MusicCheckpoint),
        (MediaModelSection::Video, MediaModelRole::SfxCheckpoint),
        (MediaModelSection::Photo, MediaModelRole::SpeechWeights),
        (MediaModelSection::Audio, MediaModelRole::Lora),
        (MediaModelSection::Audio, MediaModelRole::DiffusionModel),
        (MediaModelSection::Speech, MediaModelRole::TextEncoder),
        (MediaModelSection::Other, MediaModelRole::Vae),
    ] {
        assert!(
            !role.fits_section(section),
            "{role:?} must not fit {section:?}"
        );
        let err = media_role_dir(root, section, role);
        assert!(
            err.is_err(),
            "expected refusal for {section:?}/{role:?}, got {err:?}"
        );
    }
    assert!(MediaModelRole::DiffusionModel.fits_section(MediaModelSection::Video));
    assert!(MediaModelRole::Lora.fits_section(MediaModelSection::Photo));
}

#[test]
fn download_relative_paths_refuse_traversal_absolute_and_backslashes() {
    for good in ["model.gguf", "weights.safetensors", "sub/model.safetensors"] {
        assert_eq!(
            safe_relative_model_path(good),
            Ok(()),
            "expected ok for {good}"
        );
    }
    for bad in [
        "",
        "/abs/model.gguf",
        "../escape.gguf",
        "a/../escape.gguf",
        "./model.gguf",
        "dir/",
        "a\\b.gguf",
        "bad\nname.gguf",
    ] {
        let err = safe_relative_model_path(bad);
        assert!(err.is_err(), "expected refusal for {bad:?}, got {err:?}");
    }
}

#[test]
fn section_variants_are_five_distinct_values() {
    let unique: std::collections::HashSet<_> = MediaModelSection::all().into_iter().collect();
    assert_eq!(unique.len(), 5);
}
