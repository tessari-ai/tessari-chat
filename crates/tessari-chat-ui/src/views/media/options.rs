//! Seed, prompt language, memory, accelerator, disable and load option types (pure).

use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use tessari_chat_engine::memory::OffloadMode;
use tessari_chat_engine::prompt::package::GuideLang;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SeedMode {
    Random,
    Fixed(u64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PromptLang {
    En,
    Ru,
}

impl PromptLang {
    pub const fn label(self) -> &'static str {
        match self {
            Self::En => "EN",
            Self::Ru => "RU",
        }
    }
    pub const fn to_guide_lang(self) -> GuideLang {
        match self {
            Self::En => GuideLang::En,
            Self::Ru => GuideLang::Ru,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryOffloadChoice {
    Auto,
    FullGpu,
    GroupOffload,
    ModelOffload,
}

impl MemoryOffloadChoice {
    pub const fn all() -> [Self; 4] {
        [
            Self::Auto,
            Self::FullGpu,
            Self::GroupOffload,
            Self::ModelOffload,
        ]
    }
    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::FullGpu => "Full GPU",
            Self::GroupOffload => "Group offload",
            Self::ModelOffload => "Model offload",
        }
    }
    pub const fn to_engine_mode(self) -> OffloadMode {
        match self {
            Self::Auto => OffloadMode::Auto,
            Self::FullGpu => OffloadMode::None,
            Self::GroupOffload => OffloadMode::Group,
            Self::ModelOffload => OffloadMode::Model,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryFreeChoice {
    OnlyIfNeeded,
    Always,
    Never,
}

impl MemoryFreeChoice {
    pub const fn all() -> [Self; 3] {
        [Self::OnlyIfNeeded, Self::Always, Self::Never]
    }
    pub const fn label(self) -> &'static str {
        match self {
            Self::OnlyIfNeeded => "Only if needed",
            Self::Always => "Always",
            Self::Never => "Never",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IdleUnloadChoice {
    Never,
    M1,
    M5,
    M10,
    M30,
}

impl IdleUnloadChoice {
    pub const fn all() -> [Self; 5] {
        [Self::Never, Self::M1, Self::M5, Self::M10, Self::M30]
    }
    pub const fn label(self) -> &'static str {
        match self {
            Self::Never => "Never",
            Self::M1 => "1 min",
            Self::M5 => "5 min",
            Self::M10 => "10 min",
            Self::M30 => "30 min",
        }
    }
    pub const fn seconds(self) -> Option<u64> {
        match self {
            Self::Never => None,
            Self::M1 => Some(60),
            Self::M5 => Some(300),
            Self::M10 => Some(600),
            Self::M30 => Some(1800),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DisabledReason {
    NoEngine,
    NoModel,
    ModelLoading,
    NeedsVoiceRef,
    PromptEmpty,
}

impl DisabledReason {
    pub const fn code(self) -> &'static str {
        match self {
            Self::NoEngine => "engine_missing",
            Self::NoModel => "no_model",
            Self::ModelLoading => "model_loading",
            Self::NeedsVoiceRef => "voice_ref_missing",
            Self::PromptEmpty => "prompt_empty",
        }
    }
    pub const fn message(self) -> &'static str {
        match self {
            Self::NoEngine => {
                "Media host is not connected yet. Retry in a moment or open settings."
            }
            Self::NoModel => "Select or download a model for this mode to enable generation.",
            Self::ModelLoading => {
                "Model is loading into memory. Generate becomes available once loaded."
            }
            Self::NeedsVoiceRef => {
                "Choose a reference voice clip (or a preset voice) to synthesize speech."
            }
            Self::PromptEmpty => "Enter a prompt above so the model knows what to create.",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct JobPlanSummary {
    pub prompt: String,
    pub family_id: String,
    pub batch_seed: u64,
    pub total_items: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AcceleratorChoice {
    Off,
    Turbo8Step,
    CustomLora(PathBuf),
}

impl AcceleratorChoice {
    pub const fn label(&self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Turbo8Step => "ChatR Labs Turbo 8-step",
            Self::CustomLora(_) => "Custom LoRA",
        }
    }
    pub const fn recommended_steps_cfg(&self) -> (u32, f64) {
        match self {
            Self::Off => (20, 1.0),
            Self::Turbo8Step => (8, 1.0),
            Self::CustomLora(_) => (20, 1.0),
        }
    }
}
