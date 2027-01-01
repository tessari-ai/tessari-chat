//! Declarative catalog descriptors for Qwen3-TTS CustomVoice, Base and VoiceDesign.

use crate::contract::{
    ControlGroup, ControlSpec, ControlType, EnumOption, FamilyId, InputRole, Modality,
    ModelDescriptor, QuantSpec, SlotRequirementRule, TaskKind, WeightFormat, WeightRole,
    WeightSlotSpec,
};
use crate::error::Result;

use super::condition::canonical_speaker;
use super::config::{TtsModelType, SPEAKERS};

/// Canonical family identifier for Qwen3-TTS CustomVoice.
pub const QWEN3_CUSTOMVOICE_FAMILY_ID: &str = "qwen3-tts-customvoice";
/// Canonical family identifier for Qwen3-TTS Base.
pub const QWEN3_BASE_FAMILY_ID: &str = "qwen3-tts-base";
/// Canonical family identifier for Qwen3-TTS VoiceDesign.
pub const QWEN3_VD_FAMILY_ID: &str = "qwen3-tts-voicedesign";

const HF_REPO: &str = "audio-cpp/audio.cpp-gguf";

/// Normalizes a speaker label to its canonical lowercase preset name, refusing unknown voices.
pub fn normalize_speaker(raw: &str) -> Result<String> {
    canonical_speaker(raw)
}

fn speaker_pretty_label(s: &str) -> String {
    match s {
        "vivian" => "Vivian (default)".to_string(),
        "ono_anna" => "Ono Anna".to_string(),
        "uncle_fu" => "Uncle Fu".to_string(),
        other => {
            let mut chars = other.chars();
            match chars.next() {
                Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
                None => String::new(),
            }
        }
    }
}

fn speaker_control() -> ControlSpec {
    let mut options = vec![EnumOption {
        value: "vivian".to_string(),
        label: "Vivian (default)".to_string(),
    }];
    for sp in SPEAKERS {
        if sp != "vivian" {
            options.push(EnumOption {
                value: sp.to_string(),
                label: speaker_pretty_label(sp),
            });
        }
    }
    ControlSpec {
        key: "speaker".to_string(),
        label: "Speaker".to_string(),
        group: ControlGroup::Voice,
        control: ControlType::Choice {
            default: "vivian".to_string(),
            options,
        },
    }
}

fn language_control() -> ControlSpec {
    let opts = [
        ("auto", "Auto"),
        ("ru", "Russian"),
        ("en", "English"),
        ("zh", "Chinese"),
        ("ja", "Japanese"),
        ("ko", "Korean"),
        ("de", "German"),
        ("fr", "French"),
        ("es", "Spanish"),
    ]
    .into_iter()
    .map(|(v, l)| EnumOption {
        value: v.to_string(),
        label: l.to_string(),
    })
    .collect();
    ControlSpec {
        key: "language".to_string(),
        label: "Language".to_string(),
        group: ControlGroup::Voice,
        control: ControlType::Choice {
            default: "auto".to_string(),
            options: opts,
        },
    }
}

fn seed_control() -> ControlSpec {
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
    }
}

fn text_control(key: &str, label: &str, max_len: u32, group: ControlGroup) -> ControlSpec {
    ControlSpec {
        key: key.to_string(),
        label: label.to_string(),
        group,
        control: ControlType::Text {
            default: String::new(),
            max_len,
            multiline: key == "text",
        },
    }
}

fn gguf_slots_rules(tasks: &[TaskKind]) -> (Vec<WeightSlotSpec>, Vec<SlotRequirementRule>) {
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

fn quant(id: &str, label: &str, size: u64, sha: &str, file: &str) -> QuantSpec {
    QuantSpec {
        id: id.to_string(),
        label: label.to_string(),
        size_bytes: size,
        sha256: Some(sha.to_string()),
        download_repo: Some(HF_REPO.to_string()),
        download_file: Some(file.to_string()),
    }
}

fn build_qwen3_descriptor(variant: TtsModelType) -> Result<ModelDescriptor> {
    let (family_id, model_id, display_name, tasks) = match variant {
        TtsModelType::CustomVoice => (
            QWEN3_CUSTOMVOICE_FAMILY_ID,
            "qwen3-tts-12hz-1.7b-customvoice",
            "Qwen3-TTS 1.7B",
            vec![TaskKind::TextToSpeech],
        ),
        TtsModelType::Base => (
            QWEN3_BASE_FAMILY_ID,
            "qwen3-tts-12hz-1.7b-base",
            "Qwen3-TTS 1.7B Base",
            vec![TaskKind::TextToSpeech, TaskKind::VoiceClone],
        ),
        TtsModelType::VoiceDesign => (
            QWEN3_VD_FAMILY_ID,
            "qwen3-tts-12hz-1.7b-voicedesign",
            "Qwen3-TTS 1.7B VoiceDesign",
            vec![TaskKind::VoiceDesign],
        ),
    };
    let (slots, rules) = gguf_slots_rules(&tasks);
    let mut controls = vec![text_control(
        "text",
        "Text to synthesize",
        8192,
        ControlGroup::Prompt,
    )];
    if matches!(variant, TtsModelType::Base) {
        controls.push(ControlSpec {
            key: "voice_ref".to_string(),
            label: "Reference voice audio".to_string(),
            group: ControlGroup::Voice,
            control: ControlType::FileInput {
                role: InputRole::ReferenceAudio,
                min_count: 1,
                max_count: 1,
            },
        });
        controls.push(ControlSpec {
            key: "x_vector_only_mode".to_string(),
            label: "Timbre-only clone (no transcript)".to_string(),
            group: ControlGroup::Voice,
            control: ControlType::Toggle { default: true },
        });
    }
    controls.push(text_control(
        "instruct",
        "Style / voice instruction",
        1024,
        ControlGroup::Voice,
    ));
    if matches!(variant, TtsModelType::CustomVoice) {
        controls.push(speaker_control());
    }
    controls.push(language_control());
    controls.push(seed_control());

    let quants = match variant {
        TtsModelType::CustomVoice => vec![
            quant(
                "q8_0",
                "Q8_0 (recommended)",
                2_817_055_200,
                "c8ac3f94b6e73f137c0e7ecc9270bc8faec7a476ff799b87e48844d1d0987ac3",
                "Qwen3-TTS-12Hz-1.7B-CustomVoice-GGUF/qwen3-tts-12hz-1.7b-customvoice-q8_0.gguf",
            ),
            quant(
                "bf16",
                "BF16",
                4_179_155_488,
                "5be0742e196ea9cd9ce0d7d8b69b0fc4fa8181b06cb0bd0591fb1dcdfce6c5a5",
                "Qwen3-TTS-12Hz-1.7B-CustomVoice-GGUF/qwen3-tts-12hz-1.7b-customvoice-bf16.gguf",
            ),
        ],
        TtsModelType::Base => vec![
            quant(
                "q8_0",
                "Q8_0 (recommended)",
                2_695_186_240,
                "92641a8022d521efd79a5db45e952589b3f2b781680f9abfcf26f075d37b86c6",
                "Qwen3-TTS-12Hz-1.7B-Base-GGUF/qwen3-tts-12hz-1.7b-base-q8_0_v2.gguf",
            ),
            quant(
                "bf16",
                "BF16",
                4_203_169_600,
                "db237375e0f04d10fd0ac0afc2855e6844fdcb04a7d471e8a4b6c36bdb6030d7",
                "Qwen3-TTS-12Hz-1.7B-Base-GGUF/qwen3-tts-12hz-1.7b-base-bf16.gguf",
            ),
        ],
        TtsModelType::VoiceDesign => vec![
            quant(
                "q8_0",
                "Q8_0 (recommended)",
                2_817_000_064,
                "b86e03d1d2077bbaed157ab7a7fc646c3e309e69afa52c5e1c86b622b4715057",
                "Qwen3-TTS-12Hz-1.7B-VoiceDesign-GGUF/qwen3-tts-12hz-1.7b-voicedesign-q8_0.gguf",
            ),
            quant(
                "bf16",
                "BF16",
                4_179_100_352,
                "f12c79e8c492f006b04f5ba823bebe512c9d46e13a7837081f1d34803b4bac0e",
                "Qwen3-TTS-12Hz-1.7B-VoiceDesign-GGUF/qwen3-tts-12hz-1.7b-voicedesign-bf16.gguf",
            ),
        ],
    };

    let desc = ModelDescriptor {
        family_id: FamilyId::new(family_id)?,
        model_id: model_id.to_string(),
        display_name: display_name.to_string(),
        description: "Native pure-Rust Qwen3-TTS 1.7B 12 Hz speech synthesis (Apache-2.0)."
            .to_string(),
        modality: Modality::Audio,
        tasks,
        slots,
        rules,
        controls,
        quants,
        default_quant_id: Some("q8_0".to_string()),
        license: "Apache-2.0".to_string(),
        attribution: "Qwen3-TTS by Qwen (Apache-2.0)".to_string(),
        is_community_user_import: false,
    };
    desc.validate()?;
    Ok(desc)
}

/// Builds and validates the CustomVoice preset descriptor (TextToSpeech only, no reference audio).
pub fn qwen3_customvoice_descriptor() -> Result<ModelDescriptor> {
    build_qwen3_descriptor(TtsModelType::CustomVoice)
}

/// Builds and validates the Base descriptor (TextToSpeech and consent-gated VoiceClone with reference audio).
pub fn qwen3_base_descriptor() -> Result<ModelDescriptor> {
    build_qwen3_descriptor(TtsModelType::Base)
}

/// Builds and validates the VoiceDesign descriptor (instruct text synthesis without clone or preset speaker).
pub fn qwen3_voicedesign_descriptor() -> Result<ModelDescriptor> {
    build_qwen3_descriptor(TtsModelType::VoiceDesign)
}
