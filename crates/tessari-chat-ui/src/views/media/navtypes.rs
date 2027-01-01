//! Menu, navigation, fit badge and job state enums (pure).

use serde::{Deserialize, Serialize};
use tessari_chat_engine::fit::FitLevel;

use super::modes::{ModalityTab, StudioMode};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NewMediaItem {
    Photo,
    Video,
    Music,
    Voice,
    SoundEffects,
}

impl NewMediaItem {
    pub const fn all() -> [Self; 5] {
        [
            Self::Photo,
            Self::Video,
            Self::Music,
            Self::Voice,
            Self::SoundEffects,
        ]
    }
    pub const fn label(self) -> &'static str {
        match self {
            Self::Photo => "Photo",
            Self::Video => "Video",
            Self::Music => "Music",
            Self::Voice => "Voice",
            Self::SoundEffects => "Sound effects",
        }
    }
    pub const fn description(self) -> &'static str {
        match self {
            Self::Photo => "Images and photoshoots",
            Self::Video => "Text-to-video and VACE edit",
            Self::Music => "Music with lyrics and style",
            Self::Voice => "Speech and voice cloning",
            Self::SoundEffects => "Short sound effects",
        }
    }
    pub const fn icon_stem(self) -> &'static str {
        match self {
            Self::Photo => "image",
            Self::Video => "film",
            Self::Music => "music",
            Self::Voice => "mic",
            Self::SoundEffects => "waveform",
        }
    }
    pub const fn target_tab(self) -> ModalityTab {
        match self {
            Self::Photo => ModalityTab::Images,
            Self::Video => ModalityTab::Videos,
            Self::Music | Self::Voice | Self::SoundEffects => ModalityTab::Audios,
        }
    }
    pub const fn target_mode(self) -> StudioMode {
        match self {
            Self::Photo => StudioMode::CreateImages,
            Self::Video => StudioMode::CreateVideo,
            Self::Music => StudioMode::Music,
            Self::Voice => StudioMode::TextToSpeech,
            Self::SoundEffects => StudioMode::SoundEffects,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GalleryFilter {
    All,
    Pinned,
    Archived,
}

impl GalleryFilter {
    pub const fn label(self) -> &'static str {
        match self {
            Self::All => "All",
            Self::Pinned => "Pinned",
            Self::Archived => "Archived",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StudioSubView {
    Studio,
    Settings,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BuilderTab {
    LlmCompose,
    ManualTemplates,
}

impl BuilderTab {
    pub const fn label(self) -> &'static str {
        match self {
            Self::LlmCompose => "LLM compose",
            Self::ManualTemplates => "Manual templates",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpenMenu {
    NewMedia,
    Mode,
    Model,
    Aspect,
    Resolution,
    Duration,
    Voice,
    Language,
    Key,
    Memory,
    FreeMemory,
    IdleUnload,
    Accelerator,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CloseReason {
    Toggled,
    Escape,
    OutsideClick,
    ItemChosen,
    ModalityChanged,
    NavigatedAway,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DropdownKey {
    Up,
    Down,
    Enter,
    Escape,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FitBadgeKind {
    Good,
    Maybe,
    No,
}

impl FitBadgeKind {
    pub const fn from_level(level: FitLevel) -> Self {
        match level {
            FitLevel::Good => Self::Good,
            FitLevel::Maybe => Self::Maybe,
            FitLevel::No => Self::No,
        }
    }
    pub const fn label(self) -> &'static str {
        match self {
            Self::Good => "Good fit",
            Self::Maybe => "Might fit",
            Self::No => "Won't fit",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JobPhase {
    Idle,
    Running,
    Stopping,
    Completed,
    Failed,
}

impl JobPhase {
    pub const fn is_active(self) -> bool {
        matches!(self, Self::Running | Self::Stopping)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JobOutcome {
    Succeeded,
    Failed,
    Cancelled,
}
