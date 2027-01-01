//! Modality tabs and studio mode descriptors (pure).

use serde::{Deserialize, Serialize};
use tessari_chat_engine::contract::{Modality, TaskKind};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModalityTab {
    Images,
    Videos,
    Audios,
}

impl ModalityTab {
    pub const fn all() -> [Self; 3] {
        [Self::Images, Self::Videos, Self::Audios]
    }
    pub const fn label(self) -> &'static str {
        match self {
            Self::Images => "Images",
            Self::Videos => "Videos",
            Self::Audios => "Audios",
        }
    }
    pub const fn idx(self) -> usize {
        match self {
            Self::Images => 0,
            Self::Videos => 1,
            Self::Audios => 2,
        }
    }
    pub const fn engine_modality(self) -> Modality {
        match self {
            Self::Images => Modality::Image,
            Self::Videos => Modality::Video,
            Self::Audios => Modality::Audio,
        }
    }
    pub const fn default_mode(self) -> StudioMode {
        match self {
            Self::Images => StudioMode::CreateImages,
            Self::Videos => StudioMode::CreateVideo,
            Self::Audios => StudioMode::TextToSpeech,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StudioMode {
    CreateImages,
    Photoshoot,
    SceneSeries,
    Collage2x2,
    EditImage,
    BatchPhotoEdit,
    CreateVideo,
    EditVideo,
    TextToSpeech,
    Music,
    SoundEffects,
}

impl StudioMode {
    pub const fn label(self) -> &'static str {
        match self {
            Self::CreateImages => "Create images",
            Self::Photoshoot => "Photoshoot (varied shots)",
            Self::SceneSeries => "Scene series",
            Self::Collage2x2 => "2×2 collage",
            Self::EditImage => "Edit image",
            Self::BatchPhotoEdit => "Batch photo edit",
            Self::CreateVideo => "Create videos",
            Self::EditVideo => "Edit video",
            Self::TextToSpeech => "Text to speech",
            Self::Music => "Music",
            Self::SoundEffects => "Sound effects",
        }
    }
    pub const fn description(self) -> &'static str {
        match self {
            Self::CreateImages => "Generate images from a text prompt.",
            Self::Photoshoot => "Varied camera shots and compositions of one subject.",
            Self::SceneSeries => "Consistent series of editable scene boxes.",
            Self::Collage2x2 => "Four-panel collage generated in one batch.",
            Self::EditImage => "Edit up to 3 reference images by instruction.",
            Self::BatchPhotoEdit => "Apply one edit instruction to up to 50 photos.",
            Self::CreateVideo => "Text-to-video generation from a prompt.",
            Self::EditVideo => "Edit an existing clip by prompt.",
            Self::TextToSpeech => "Speech synthesis with presets or voice cloning.",
            Self::Music => "Instrumental or vocal music generation.",
            Self::SoundEffects => "Sound effects from a text description.",
        }
    }
    pub const fn icon_stem(self) -> &'static str {
        match self {
            Self::CreateImages => "image",
            Self::Photoshoot => "layers",
            Self::SceneSeries => "film",
            Self::Collage2x2 => "grid",
            Self::EditImage => "edit",
            Self::BatchPhotoEdit => "copy",
            Self::CreateVideo => "film",
            Self::EditVideo => "film",
            Self::TextToSpeech => "mic",
            Self::Music => "music",
            Self::SoundEffects => "waveform",
        }
    }
    pub const fn modality(self) -> ModalityTab {
        match self {
            Self::CreateImages
            | Self::Photoshoot
            | Self::SceneSeries
            | Self::Collage2x2
            | Self::EditImage
            | Self::BatchPhotoEdit => ModalityTab::Images,
            Self::CreateVideo | Self::EditVideo => ModalityTab::Videos,
            Self::TextToSpeech | Self::Music | Self::SoundEffects => ModalityTab::Audios,
        }
    }
    pub const fn task_kind(self) -> TaskKind {
        match self {
            Self::CreateImages | Self::Photoshoot | Self::SceneSeries | Self::Collage2x2 => {
                TaskKind::TextToImage
            }
            Self::EditImage | Self::BatchPhotoEdit => TaskKind::ImageEdit,
            Self::CreateVideo => TaskKind::TextToVideo,
            Self::EditVideo => TaskKind::VideoEdit,
            Self::TextToSpeech => TaskKind::TextToSpeech,
            Self::Music => TaskKind::TextToMusic,
            Self::SoundEffects => TaskKind::SoundEffect,
        }
    }
    pub const fn requires_source_images(self) -> bool {
        matches!(
            self,
            Self::EditImage | Self::BatchPhotoEdit | Self::EditVideo
        )
    }
    pub const fn max_source_images(self) -> usize {
        match self {
            Self::BatchPhotoEdit => 50,
            Self::EditImage => 3,
            Self::EditVideo => 1,
            _ => 0,
        }
    }
    pub fn all_for_tab(tab: ModalityTab) -> Vec<Self> {
        match tab {
            ModalityTab::Images => vec![
                Self::CreateImages,
                Self::Photoshoot,
                Self::SceneSeries,
                Self::Collage2x2,
                Self::EditImage,
                Self::BatchPhotoEdit,
            ],
            ModalityTab::Videos => vec![Self::CreateVideo, Self::EditVideo],
            ModalityTab::Audios => vec![Self::TextToSpeech, Self::Music, Self::SoundEffects],
        }
    }
}
