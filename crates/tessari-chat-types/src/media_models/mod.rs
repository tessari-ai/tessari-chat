//! Typed media model taxonomy and canonical `<models_root>/media` folder layout.

use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};

#[cfg(test)]
mod tests;

/// Top-level media sections shown in Media Studio and used as top-level folders.
/// `Other` is an uncategorized display bucket (no typed role target directory).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MediaModelSection {
    Photo,
    Video,
    Audio,
    Speech,
    Other,
}

impl MediaModelSection {
    pub fn all() -> [Self; 5] {
        [
            Self::Photo,
            Self::Video,
            Self::Audio,
            Self::Speech,
            Self::Other,
        ]
    }

    pub fn dir_name(self) -> &'static str {
        match self {
            Self::Photo => "photo",
            Self::Video => "video",
            Self::Audio => "audio",
            Self::Speech => "speech",
            Self::Other => "other",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Photo => "Photo",
            Self::Video => "Video",
            Self::Audio => "Audio",
            Self::Speech => "Speech",
            Self::Other => "Other",
        }
    }
}

/// Role of a weight file inside a media model bundle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MediaModelRole {
    DiffusionModel,
    TextEncoder,
    Vae,
    Lora,
    MusicCheckpoint,
    SfxCheckpoint,
    SpeechWeights,
}

impl MediaModelRole {
    pub fn subdir(self) -> &'static str {
        match self {
            Self::DiffusionModel => "diffusion_models",
            Self::TextEncoder => "text_encoders",
            Self::Vae => "vae",
            Self::Lora => "loras",
            Self::MusicCheckpoint => "music",
            Self::SfxCheckpoint => "sfx",
            Self::SpeechWeights => "weights",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::DiffusionModel => "Diffusion model",
            Self::TextEncoder => "Text encoder",
            Self::Vae => "VAE",
            Self::Lora => "LoRA",
            Self::MusicCheckpoint => "Music model",
            Self::SfxCheckpoint => "Sound effects model",
            Self::SpeechWeights => "Speech weights",
        }
    }

    /// Whether `role` belongs in `section` (strict typed placement).
    pub fn fits_section(self, section: MediaModelSection) -> bool {
        match self {
            Self::MusicCheckpoint | Self::SfxCheckpoint => {
                matches!(section, MediaModelSection::Audio)
            }
            Self::SpeechWeights => matches!(section, MediaModelSection::Speech),
            Self::DiffusionModel | Self::TextEncoder | Self::Vae | Self::Lora => {
                matches!(section, MediaModelSection::Photo | MediaModelSection::Video)
            }
        }
    }
}

/// Root of all media sections (`<models_root>/media`).
pub fn media_models_root(models_root: &Path) -> PathBuf {
    models_root.join("media")
}

/// Typed section directory (`<models_root>/media/<section>`).
pub fn media_section_dir(models_root: &Path, section: MediaModelSection) -> PathBuf {
    media_models_root(models_root).join(section.dir_name())
}

/// Validates a repo-relative file path for media downloads (no traversal, no abs paths).
pub fn safe_relative_model_path(file: &str) -> Result<(), String> {
    if file.is_empty() {
        return Err("model file path is empty".to_string());
    }
    if file.contains('\\') || file.chars().any(char::is_control) {
        return Err(format!(
            "model file path contains backslash or control characters: {file:?}"
        ));
    }
    if file.starts_with('/') || file.ends_with('/') {
        return Err(format!(
            "model file path must be a relative file path, not absolute or directory: {file}"
        ));
    }
    for segment in file.split('/') {
        if segment.is_empty() || segment == "." || segment == ".." {
            return Err(format!(
                "model file path has unsafe segment '{segment}': {file}"
            ));
        }
    }
    if Path::new(file)
        .components()
        .any(|c| !matches!(c, Component::Normal(_)))
    {
        return Err(format!(
            "model file path is not a clean relative path: {file}"
        ));
    }
    Ok(())
}

/// Validates `section`/`role` pairing and returns exact destination directory.
pub fn media_role_dir(
    models_root: &Path,
    section: MediaModelSection,
    role: MediaModelRole,
) -> Result<PathBuf, String> {
    if !role.fits_section(section) {
        return Err(format!(
            "role '{}' does not belong to media section '{}'",
            role.label(),
            section.label()
        ));
    }
    Ok(media_section_dir(models_root, section).join(role.subdir()))
}
