//! Declarative weight slots and `ControlSpec` descriptors for Chatterbox TTS.

use crate::contract::{
    ControlGroup, ControlSpec, ControlType, EnumOption, InputRole, WeightFormat, WeightRole,
    WeightSlotSpec,
};

use super::tokenizer::vocab::SUPPORTED_LANGUAGE_CODES;

pub(crate) fn chatterbox_slots() -> Vec<WeightSlotSpec> {
    vec![
        WeightSlotSpec::new(
            "t3",
            WeightRole::PlannerLm,
            true,
            vec![WeightFormat::Safetensors],
        ),
        WeightSlotSpec::new(
            "s3gen",
            WeightRole::AudioCodec,
            true,
            vec![WeightFormat::TorchPt],
        ),
        WeightSlotSpec::new("ve", WeightRole::Other, true, vec![WeightFormat::TorchPt]),
        WeightSlotSpec::new(
            "conds",
            WeightRole::Other,
            true,
            vec![WeightFormat::TorchPt],
        ),
    ]
}

/// Returns declarative controls for parameters actually applied by Chatterbox TTS (no `speed`).
pub fn chatterbox_control_specs() -> Vec<ControlSpec> {
    let lang_opts: Vec<EnumOption> = SUPPORTED_LANGUAGE_CODES
        .iter()
        .map(|code| EnumOption {
            value: (*code).to_string(),
            label: code.to_uppercase(),
        })
        .collect();
    vec![
        ControlSpec {
            key: "text".to_string(),
            label: "Speech text".to_string(),
            group: ControlGroup::Prompt,
            control: ControlType::Text {
                default: String::new(),
                max_len: 4_096,
                multiline: true,
            },
        },
        ControlSpec {
            key: "language".to_string(),
            label: "Language".to_string(),
            group: ControlGroup::Voice,
            control: ControlType::Choice {
                default: "ru".to_string(),
                options: lang_opts,
            },
        },
        ControlSpec {
            key: "exaggeration".to_string(),
            label: "Exaggeration".to_string(),
            group: ControlGroup::Voice,
            control: ControlType::FloatRange {
                default: 0.5,
                min: 0.0,
                max: 2.0,
                step: 0.05,
            },
        },
        ControlSpec {
            key: "cfg_weight".to_string(),
            label: "CFG weight".to_string(),
            group: ControlGroup::Sampling,
            control: ControlType::FloatRange {
                default: 0.5,
                min: 0.0,
                max: 1.5,
                step: 0.05,
            },
        },
        ControlSpec {
            key: "temperature".to_string(),
            label: "Temperature".to_string(),
            group: ControlGroup::Sampling,
            control: ControlType::FloatRange {
                default: 0.8,
                min: 0.05,
                max: 2.0,
                step: 0.05,
            },
        },
        ControlSpec {
            key: "ref_audio".to_string(),
            label: "Reference voice (explicit consent required)".to_string(),
            group: ControlGroup::Voice,
            control: ControlType::FileInput {
                role: InputRole::ReferenceAudio,
                min_count: 0,
                max_count: 1,
            },
        },
    ]
}
