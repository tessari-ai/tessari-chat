//! Cluster SFX-G tests: SFX and Qwen3 catalog descriptors, quants, speaker/language controls.

use std::collections::BTreeSet;

use crate::contract::{ControlSpec, ControlType, InputRole, ModelDescriptor, QuantSpec, TaskKind};
use crate::error::Error;
use crate::families::audio::qwen3_tts::{
    normalize_speaker, qwen3_base_descriptor, qwen3_customvoice_descriptor,
    qwen3_voicedesign_descriptor, SPEAKERS,
};

use super::descriptor::{sfx_descriptor, SFX_FAMILY_ID};
use super::sidecar::SFX_LICENSE_NOTICE;

type Res<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub(crate) fn ok_val<T>(r: crate::error::Result<T>) -> Res<T> {
    assert!(
        r.is_ok(),
        "expected Ok(...) value, got error: {:?}",
        r.as_ref().err()
    );
    match r {
        Ok(v) => Ok(v),
        Err(e) => Err(Box::new(e)),
    }
}

fn has_ref_audio(d: &ModelDescriptor) -> bool {
    d.controls.iter().any(|c: &ControlSpec| {
        matches!(
            c.control,
            ControlType::FileInput {
                role: InputRole::ReferenceAudio,
                ..
            }
        )
    })
}

fn has_control_key(d: &ModelDescriptor, key: &str) -> bool {
    d.controls.iter().any(|c| c.key == key)
}

fn find_quant<'a>(d: &'a ModelDescriptor, id: &str) -> Res<&'a QuantSpec> {
    let q = d.quants.iter().find(|q| q.id == id);
    assert!(q.is_some(), "quant {id} must be present");
    q.ok_or_else(|| "quant missing".into())
}

fn assert_sha_repo(
    q: &QuantSpec,
    expected_sha: &str,
    expected_size: u64,
    expected_file: &str,
) -> Res<()> {
    assert_eq!(q.size_bytes, expected_size);
    assert!(q.size_bytes > 0);
    assert_eq!(q.sha256.as_deref(), Some(expected_sha));
    let sha = q.sha256.as_deref().ok_or("sha256 must be Some")?;
    assert_eq!(sha.len(), 64);
    assert!(sha.bytes().all(|b| b.is_ascii_hexdigit()));
    assert_eq!(q.download_repo.as_deref(), Some("audio-cpp/audio.cpp-gguf"));
    assert_eq!(q.download_file.as_deref(), Some(expected_file));
    Ok(())
}

fn assert_speaker_choice(d: &ModelDescriptor) -> Res<()> {
    let c = d
        .controls
        .iter()
        .find(|c| c.key == "speaker")
        .ok_or("speaker control missing")?;
    let ControlType::Choice { default, options } = &c.control else {
        return Err("speaker must be Choice".into());
    };
    assert_eq!(default, "vivian");
    assert_eq!(options.len(), 9);
    assert_eq!(options[0].value, "vivian");
    assert_eq!(options[0].label, "Vivian (default)");
    let vals: BTreeSet<&str> = options.iter().map(|o| o.value.as_str()).collect();
    let expected: BTreeSet<&str> = SPEAKERS.iter().copied().collect();
    assert_eq!(
        vals, expected,
        "all 9 canonical speaker values present once"
    );
    for v in &options.iter().map(|o| o.value.as_str()).collect::<Vec<_>>() {
        assert!(!v.is_empty() && v.chars().all(|ch| ch.is_ascii_lowercase() || ch == '_'));
        assert_eq!(ok_val(normalize_speaker(v))?, *v);
    }
    assert_eq!(ok_val(normalize_speaker("Vivian (default)"))?, "vivian");
    Ok(())
}

fn assert_language_and_seed(d: &ModelDescriptor) -> Res<()> {
    let lc = d
        .controls
        .iter()
        .find(|c| c.key == "language")
        .ok_or("language control missing")?;
    let ControlType::Choice { default, options } = &lc.control else {
        return Err("language must be Choice".into());
    };
    assert_eq!(default, "auto");
    assert!(options
        .iter()
        .any(|o| o.value == "ru" && o.label == "Russian"));
    assert!(options.iter().any(|o| o.value == "auto"));

    let sc = d
        .controls
        .iter()
        .find(|c| c.key == "seed")
        .ok_or("seed control missing")?;
    assert!(
        matches!(sc.control, ControlType::IntRange { default: 42, .. }),
        "seed default must be 42"
    );
    Ok(())
}

#[test]
fn sfx_descriptor_validates_quants_license_and_notice() -> Res<()> {
    let d = ok_val(sfx_descriptor())?;
    d.validate()?;
    assert_eq!(d.family_id, crate::contract::FamilyId::new(SFX_FAMILY_ID)?);
    assert_eq!(d.display_name, "Stable Audio 3 Small SFX");
    assert!(d.tasks.contains(&TaskKind::SoundEffect));
    assert!(!d.tasks.contains(&TaskKind::VoiceClone));
    assert_eq!(d.default_quant_id.as_deref(), Some("q8_0"));
    assert_eq!(d.quants.len(), 2);

    assert_sha_repo(
        find_quant(&d, "q8_0")?,
        "bfe435d2c5841868a7025433929ee250e51e491be369a279f341221539c71841",
        1_683_576_512,
        "Stable-Audio-3-Small-SFX-GGUF/stable-audio-3-small-sfx-q8_0.gguf",
    )?;
    assert_sha_repo(
        find_quant(&d, "f16")?,
        "0ecda5dbf3b4107eb63678535b387e6e53289b622db2164f17ff13f9d0eb19a9",
        2_358_472_992,
        "Stable-Audio-3-Small-SFX-GGUF/stable-audio-3-small-sfx-f16.gguf",
    )?;

    assert!(
        d.license.contains("Stability AI Community License")
            && d.license.contains("stable-audio-community"),
        "license string mismatch: {}",
        d.license
    );
    assert!(d.attribution.contains("Stability AI"));
    assert!(SFX_LICENSE_NOTICE.contains("1,000,000"));
    assert!(
        d.description.contains("1,000,000"),
        "descriptor description must carry revenue notice"
    );
    let sc = d
        .controls
        .iter()
        .find(|c| c.key == "seed")
        .ok_or("sfx seed control")?;
    assert!(matches!(
        sc.control,
        ControlType::IntRange { default: 42, .. }
    ));
    Ok(())
}

#[test]
fn qwen3_customvoice_descriptor_tasks_controls_and_quants() -> Res<()> {
    let d = ok_val(qwen3_customvoice_descriptor())?;
    d.validate()?;
    assert_eq!(d.display_name, "Qwen3-TTS 1.7B");
    assert_eq!(d.tasks, vec![TaskKind::TextToSpeech]);
    assert!(
        !has_ref_audio(&d),
        "CustomVoice must NOT have ReferenceAudio FileInput"
    );
    assert!(
        has_control_key(&d, "instruct"),
        "CustomVoice must have instruct control"
    );
    assert_speaker_choice(&d)?;
    assert_language_and_seed(&d)?;

    assert_eq!(d.default_quant_id.as_deref(), Some("q8_0"));
    assert_sha_repo(
        find_quant(&d, "q8_0")?,
        "c8ac3f94b6e73f137c0e7ecc9270bc8faec7a476ff799b87e48844d1d0987ac3",
        2_817_055_200,
        "Qwen3-TTS-12Hz-1.7B-CustomVoice-GGUF/qwen3-tts-12hz-1.7b-customvoice-q8_0.gguf",
    )?;
    assert_sha_repo(
        find_quant(&d, "bf16")?,
        "5be0742e196ea9cd9ce0d7d8b69b0fc4fa8181b06cb0bd0591fb1dcdfce6c5a5",
        4_179_155_488,
        "Qwen3-TTS-12Hz-1.7B-CustomVoice-GGUF/qwen3-tts-12hz-1.7b-customvoice-bf16.gguf",
    )?;
    assert_eq!(d.license, "Apache-2.0");
    Ok(())
}

#[test]
fn qwen3_base_descriptor_clone_controls_and_quants() -> Res<()> {
    let d = ok_val(qwen3_base_descriptor())?;
    d.validate()?;
    assert_eq!(d.display_name, "Qwen3-TTS 1.7B Base");
    assert!(d.tasks.contains(&TaskKind::VoiceClone));
    assert!(has_ref_audio(&d), "Base must have ReferenceAudio FileInput");
    assert!(
        d.controls.iter().any(|c| c.key == "x_vector_only_mode"
            && matches!(c.control, ControlType::Toggle { default: true })),
        "Base must have x_vector_only_mode Toggle default true"
    );
    assert!(has_control_key(&d, "instruct"));

    assert_eq!(d.default_quant_id.as_deref(), Some("q8_0"));
    assert_sha_repo(
        find_quant(&d, "q8_0")?,
        "92641a8022d521efd79a5db45e952589b3f2b781680f9abfcf26f075d37b86c6",
        2_695_186_240,
        "Qwen3-TTS-12Hz-1.7B-Base-GGUF/qwen3-tts-12hz-1.7b-base-q8_0_v2.gguf",
    )?;
    assert_sha_repo(
        find_quant(&d, "bf16")?,
        "db237375e0f04d10fd0ac0afc2855e6844fdcb04a7d471e8a4b6c36bdb6030d7",
        4_203_169_600,
        "Qwen3-TTS-12Hz-1.7B-Base-GGUF/qwen3-tts-12hz-1.7b-base-bf16.gguf",
    )?;
    Ok(())
}

#[test]
fn qwen3_voicedesign_descriptor_instruct_no_clone_and_quants() -> Res<()> {
    let d = ok_val(qwen3_voicedesign_descriptor())?;
    d.validate()?;
    assert_eq!(d.display_name, "Qwen3-TTS 1.7B VoiceDesign");
    assert!(!has_ref_audio(&d));
    assert!(has_control_key(&d, "instruct"));
    assert!(!d.tasks.contains(&TaskKind::VoiceClone));

    assert_eq!(d.default_quant_id.as_deref(), Some("q8_0"));
    assert_sha_repo(
        find_quant(&d, "q8_0")?,
        "b86e03d1d2077bbaed157ab7a7fc646c3e309e69afa52c5e1c86b622b4715057",
        2_817_000_064,
        "Qwen3-TTS-12Hz-1.7B-VoiceDesign-GGUF/qwen3-tts-12hz-1.7b-voicedesign-q8_0.gguf",
    )?;
    assert_sha_repo(
        find_quant(&d, "bf16")?,
        "f12c79e8c492f006b04f5ba823bebe512c9d46e13a7837081f1d34803b4bac0e",
        4_179_100_352,
        "Qwen3-TTS-12Hz-1.7B-VoiceDesign-GGUF/qwen3-tts-12hz-1.7b-voicedesign-bf16.gguf",
    )?;

    let facts: serde_json::Value = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../.bgv/projects/tessari-chat/reports/goal-021-evidence/w008_voice_design_quant_facts.json"
    )))?;
    for id in ["q8_0", "bf16"] {
        let q = find_quant(&d, id)?;
        assert_eq!(
            serde_json::Value::String(q.sha256.clone().ok_or("sha")?),
            facts[id]["sha256"]
        );
        assert_eq!(serde_json::json!(q.size_bytes), facts[id]["size_bytes"]);
    }
    Ok(())
}

#[test]
fn speaker_normalize_and_shared_control_values() -> Res<()> {
    assert_eq!(ok_val(normalize_speaker("vivian"))?, "vivian");
    assert_eq!(ok_val(normalize_speaker("Vivian (default)"))?, "vivian");
    assert_eq!(ok_val(normalize_speaker("Ryan"))?, "ryan");
    for sp in SPEAKERS {
        assert_eq!(ok_val(normalize_speaker(sp))?, sp);
    }
    assert!(matches!(
        normalize_speaker("not_a_speaker"),
        Err(Error::Validation { .. })
    ));
    Ok(())
}
