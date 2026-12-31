//! Core domain identifiers: model families, modalities and task kinds.

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

const MAX_FAMILY_ID_BYTES: usize = 96;

/// Typed model-family identifier (e.g. `qwen-image-2.1`, `wan2.1-vace`, `chatterbox-mtl`).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct FamilyId(String);

impl FamilyId {
    /// Validate family id: ASCII lowercase letters/digits plus `-`, `_`, `.`, non-empty, <=96 bytes.
    pub fn new(raw: &str) -> Result<Self> {
        if raw.is_empty() || raw.len() > MAX_FAMILY_ID_BYTES {
            return Err(Error::validation("family id must be 1..=96 bytes"));
        }
        let ok = raw.bytes().all(|b| {
            b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'-' | b'_' | b'.')
        });
        if !ok {
            return Err(Error::validation(
                "family id allows only lowercase ascii alnum, '-', '_', '.'",
            ));
        }
        Ok(Self(raw.to_string()))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Display for FamilyId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// Studio primary modality pages (`Images`, `Videos`, `Audios`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Modality {
    Image,
    Video,
    Audio,
}

/// Closed vocabulary of generation tasks supported across modalities.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskKind {
    TextToImage,
    ImageEdit,
    ImageReference,
    ImageTransform,
    TextToVideo,
    VideoEdit,
    TextToSpeech,
    VoiceClone,
    VoiceDesign,
    TextToMusic,
    SoundEffect,
}

impl TaskKind {
    /// Owning studio modality for this task.
    pub fn modality(self) -> Modality {
        use Modality::*;
        use TaskKind::*;
        match self {
            TextToImage | ImageEdit | ImageReference | ImageTransform => Image,
            TextToVideo | VideoEdit => Video,
            TextToSpeech | VoiceClone | VoiceDesign | TextToMusic | SoundEffect => Audio,
        }
    }

    /// Stable task code string used in recipes and job routing.
    pub fn code(self) -> &'static str {
        use TaskKind::*;
        match self {
            TextToImage => "text_to_image",
            ImageEdit => "image_edit",
            ImageReference => "image_reference",
            ImageTransform => "image_transform",
            TextToVideo => "text_to_video",
            VideoEdit => "video_edit",
            TextToSpeech => "text_to_speech",
            VoiceClone => "voice_clone",
            VoiceDesign => "voice_design",
            TextToMusic => "text_to_music",
            SoundEffect => "sound_effect",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn family_id_validation_rules() {
        assert!(FamilyId::new("qwen-image-2.1").is_ok());
        assert!(FamilyId::new("chatterbox_mtl").is_ok());
        assert!(FamilyId::new("Wan2.1").is_err(), "uppercase rejected");
        assert!(FamilyId::new("").is_err());
        assert!(FamilyId::new("bad/slash").is_err());
        assert!(
            FamilyId::new("фото").is_err(),
            "non-ascii rejected for stable machine ids"
        );
        let id = FamilyId::new("wan-vace").unwrap();
        assert_eq!(id.as_str(), "wan-vace");
        assert_eq!(id.to_string(), "wan-vace");
    }

    #[test]
    fn task_modality_mapping_and_unique_codes() {
        use Modality::*;
        use TaskKind::*;
        let expected = [
            (TextToImage, Image),
            (ImageEdit, Image),
            (ImageReference, Image),
            (ImageTransform, Image),
            (TextToVideo, Video),
            (VideoEdit, Video),
            (TextToSpeech, Audio),
            (VoiceClone, Audio),
            (VoiceDesign, Audio),
            (TextToMusic, Audio),
            (SoundEffect, Audio),
        ];
        let mut codes = std::collections::BTreeSet::new();
        for (task, modality) in expected {
            assert_eq!(task.modality(), modality, "modality mismatch for {task:?}");
            assert!(!task.code().is_empty());
            assert!(
                codes.insert(task.code()),
                "duplicate task code {}",
                task.code()
            );
            assert!(task
                .code()
                .chars()
                .all(|c| c.is_ascii_lowercase() || c == '_'));
        }
    }
}
