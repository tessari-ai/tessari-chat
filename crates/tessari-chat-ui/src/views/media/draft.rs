//! Per-modality draft forms, defaults, seed helpers and Generate disable priority.

use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use tessari_chat_engine::prompt::anchor::AnchorMode;

use super::model::{
    AcceleratorChoice, DisabledReason, IdleUnloadChoice, MediaStudioModel, MemoryFreeChoice,
    MemoryOffloadChoice, ModalityTab, SeedMode,
};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DraftForm {
    pub prompt: String,
    pub negative_prompt: String,
    pub style: String,
    pub series_style: String,
    pub width: u32,
    pub height: u32,
    pub aspect_label: String,
    pub steps: u32,
    pub cfg: f64,
    pub count: u32,
    pub runs: u32,
    pub seed: SeedMode,
    pub rng_state: u64,
    pub turbo: bool,
    pub pre_turbo_steps: u32,
    pub pre_turbo_cfg: f64,
    pub source_images: Vec<PathBuf>,
    pub reference_voice: Option<PathBuf>,
    pub voice_ref_consent: bool,
    pub voice: String,
    pub style_instruct: String,
    pub lyrics: String,
    pub language: String,
    pub bpm: u32,
    pub music_key: String,
    pub duration_sec: u32,
    pub video_target_ms: u32,
    pub video_fps: u32,
    pub memory_offload: MemoryOffloadChoice,
    pub free_memory: MemoryFreeChoice,
    pub idle_unload: IdleUnloadChoice,
    pub keep_loaded: bool,
    pub composition_variety: bool,
    pub scenes: Vec<String>,
    pub anchor: AnchorMode,
    pub accelerator: AcceleratorChoice,
    pub lora_strength: f64,
}

impl Default for DraftForm {
    fn default() -> Self {
        Self::default_for_tab(ModalityTab::Images)
    }
}

impl DraftForm {
    pub fn default_for_tab(tab: ModalityTab) -> Self {
        let (width, height, aspect_label, duration_sec, video_target_ms) = match tab {
            ModalityTab::Images => (1024, 1024, "Square 1:1", 5, 5000),
            ModalityTab::Videos => (832, 480, "Widescreen 16:9", 5, 5000),
            ModalityTab::Audios => (1024, 1024, "Square 1:1", 20, 5000),
        };
        Self {
            prompt: String::new(),
            negative_prompt: String::new(),
            style: String::new(),
            series_style: String::new(),
            width,
            height,
            aspect_label: aspect_label.to_string(),
            steps: 20,
            cfg: 1.0,
            count: 1,
            runs: 1,
            seed: SeedMode::Random,
            rng_state: 0x5eed_cafe_f00d_1234,
            turbo: false,
            pre_turbo_steps: 20,
            pre_turbo_cfg: 1.0,
            source_images: Vec::new(),
            reference_voice: None,
            voice_ref_consent: false,
            voice: "Vivian".to_string(),
            style_instruct: String::new(),
            lyrics: String::new(),
            language: "ru".to_string(),
            bpm: 120,
            music_key: "Auto".to_string(),
            duration_sec,
            video_target_ms,
            video_fps: 16,
            memory_offload: MemoryOffloadChoice::Auto,
            free_memory: MemoryFreeChoice::OnlyIfNeeded,
            idle_unload: IdleUnloadChoice::M10,
            keep_loaded: false,
            composition_variety: true,
            scenes: Vec::new(),
            anchor: AnchorMode::None,
            accelerator: AcceleratorChoice::Off,
            lora_strength: 1.0,
        }
    }

    pub fn next_random_u64(&mut self) -> u64 {
        self.rng_state = self
            .rng_state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.rng_state
    }

    pub fn sanitize(mut self) -> Self {
        self.steps = self.steps.clamp(1, 200);
        self.cfg = if self.cfg.is_finite() {
            self.cfg.clamp(0.0, 20.0)
        } else {
            1.0
        };
        self.count = self.count.clamp(1, 20);
        self.runs = self.runs.clamp(1, 10);
        self.lora_strength = if self.lora_strength.is_finite() {
            self.lora_strength.clamp(0.0, 2.0)
        } else {
            1.0
        };
        self.scenes.truncate(20);
        self
    }
}

/// Pure priority-ordered Generate disable reason: NoEngine > NoModel > ModelLoading > NeedsVoiceRef > PromptEmpty.
pub fn disabled_reason(model: &MediaStudioModel) -> Option<DisabledReason> {
    if !model.runtime_connected {
        return Some(DisabledReason::NoEngine);
    }
    if model.selected_catalog_row().is_none() {
        return Some(DisabledReason::NoModel);
    }
    if model.host_loading {
        return Some(DisabledReason::ModelLoading);
    }
    if model.mode == super::model::StudioMode::TextToSpeech && model.draft().voice.trim().is_empty()
    {
        return Some(DisabledReason::NeedsVoiceRef);
    }
    if model.draft().prompt.trim().is_empty() {
        return Some(DisabledReason::PromptEmpty);
    }
    None
}
