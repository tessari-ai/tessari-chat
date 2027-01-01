//! Declarative catalog descriptor for Stable Audio 3 Small SFX.

use crate::contract::{
    ControlGroup, ControlSpec, ControlType, FamilyId, Modality, ModelDescriptor, QuantSpec,
    SlotRequirementRule, TaskKind, WeightFormat, WeightRole, WeightSlotSpec,
};
use crate::error::Result;

use super::sidecar::{SFX_ATTRIBUTION, SFX_LICENSE_NAME, SFX_LICENSE_NOTICE};

/// Canonical family identifier string for the native SFX family.
pub const SFX_FAMILY_ID: &str = "stable-audio-sfx";

const HF_REPO: &str = "audio-cpp/audio.cpp-gguf";

pub(crate) fn gguf_model_slots_and_rules(
    tasks: &[TaskKind],
) -> (Vec<WeightSlotSpec>, Vec<SlotRequirementRule>) {
    let slots = vec![WeightSlotSpec::new(
        "model",
        WeightRole::Denoiser,
        true,
        vec![WeightFormat::Gguf],
    )];
    let rules = tasks
        .iter()
        .map(|&task| SlotRequirementRule {
            task,
            required_slots: vec!["model".to_string()],
        })
        .collect();
    (slots, rules)
}

fn text_control(key: &str, label: &str, max_len: u32, multiline: bool) -> ControlSpec {
    ControlSpec {
        key: key.to_string(),
        label: label.to_string(),
        group: ControlGroup::Prompt,
        control: ControlType::Text {
            default: String::new(),
            max_len,
            multiline,
        },
    }
}

/// Builds and validates the catalog descriptor for the native SFX family.
pub fn sfx_descriptor() -> Result<ModelDescriptor> {
    let tasks = vec![TaskKind::SoundEffect];
    let (slots, rules) = gguf_model_slots_and_rules(&tasks);
    let controls = vec![
        text_control("prompt", "Prompt", 4096, true),
        text_control("negative_prompt", "Negative prompt", 2048, true),
        ControlSpec {
            key: "duration_sec".to_string(),
            label: "Duration (seconds)".to_string(),
            group: ControlGroup::Shape,
            control: ControlType::FloatRange {
                default: 5.0,
                min: 1.0,
                max: 120.0,
                step: 0.5,
            },
        },
        ControlSpec {
            key: "steps".to_string(),
            label: "Steps".to_string(),
            group: ControlGroup::Sampling,
            control: ControlType::IntRange {
                default: 8,
                min: 1,
                max: 64,
                step: 1,
            },
        },
        ControlSpec {
            key: "guidance_scale".to_string(),
            label: "Guidance scale".to_string(),
            group: ControlGroup::Sampling,
            control: ControlType::FloatRange {
                default: 1.0,
                min: 0.0,
                max: 20.0,
                step: 0.1,
            },
        },
        ControlSpec {
            key: "seed".to_string(),
            label: "Seed".to_string(),
            group: ControlGroup::Sampling,
            control: ControlType::IntRange {
                default: 42,
                min: 0,
                max: 1_000_000_000,
                step: 1,
            },
        },
    ];
    let quants = vec![
        QuantSpec {
            id: "q8_0".to_string(),
            label: "Q8_0 (recommended)".to_string(),
            size_bytes: 1_683_576_512,
            sha256: Some(
                "bfe435d2c5841868a7025433929ee250e51e491be369a279f341221539c71841".to_string(),
            ),
            download_repo: Some(HF_REPO.to_string()),
            download_file: Some(
                "Stable-Audio-3-Small-SFX-GGUF/stable-audio-3-small-sfx-q8_0.gguf".to_string(),
            ),
        },
        QuantSpec {
            id: "f16".to_string(),
            label: "F16 (higher precision)".to_string(),
            size_bytes: 2_358_472_992,
            sha256: Some(
                "0ecda5dbf3b4107eb63678535b387e6e53289b622db2164f17ff13f9d0eb19a9".to_string(),
            ),
            download_repo: Some(HF_REPO.to_string()),
            download_file: Some(
                "Stable-Audio-3-Small-SFX-GGUF/stable-audio-3-small-sfx-f16.gguf".to_string(),
            ),
        },
    ];
    let desc = ModelDescriptor {
        family_id: FamilyId::new(SFX_FAMILY_ID)?,
        model_id: "stable-audio-3-small-sfx".to_string(),
        display_name: "Stable Audio 3 Small SFX".to_string(),
        description: format!(
            "Native sound effects synthesis from text with explicit duration. {}",
            SFX_LICENSE_NOTICE
        ),
        modality: Modality::Audio,
        tasks,
        slots,
        rules,
        controls,
        quants,
        default_quant_id: Some("q8_0".to_string()),
        license: SFX_LICENSE_NAME.to_string(),
        attribution: SFX_ATTRIBUTION.to_string(),
        is_community_user_import: false,
    };
    desc.validate()?;
    Ok(desc)
}
