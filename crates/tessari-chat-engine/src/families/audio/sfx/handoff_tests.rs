//! W008 Handoff contract test (`descriptors_serialize_catalog`).

use crate::contract::{ControlType, FamilyId, InputRole, ModelDescriptor, TaskKind};
use crate::families::audio::chatterbox::TtsBackend;
use crate::families::audio::qwen3_tts::{
    qwen3_base_descriptor, qwen3_customvoice_descriptor, qwen3_voicedesign_descriptor,
    Qwen3TtsEngine, QWEN3_BASE_FAMILY_ID, QWEN3_CUSTOMVOICE_FAMILY_ID, QWEN3_VD_FAMILY_ID,
};
use crate::families::audio::sfx::{sfx_descriptor, SfxBackend, SfxEngine, SFX_FAMILY_ID};

#[derive(serde::Serialize)]
struct CatalogFile<'a> {
    wave: &'static str,
    descriptors: &'a [ModelDescriptor],
}

fn assert_tts<T: TtsBackend>() {}
fn assert_sfx<T: SfxBackend>() {}

#[test]
fn descriptors_serialize_catalog() -> std::result::Result<(), Box<dyn std::error::Error>> {
    fn assert_ser<T: serde::Serialize + serde::de::DeserializeOwned>() {}
    assert_tts::<Qwen3TtsEngine>();
    assert_sfx::<SfxEngine>();
    assert_ser::<ModelDescriptor>();

    let d_cv = qwen3_customvoice_descriptor()?;
    let d_base = qwen3_base_descriptor()?;
    let d_vd = qwen3_voicedesign_descriptor()?;
    let d_sfx = sfx_descriptor()?;
    let all = vec![d_cv.clone(), d_base.clone(), d_vd.clone(), d_sfx.clone()];

    for d in &all {
        d.validate()?;
        let json = serde_json::to_string(d)?;
        let back: ModelDescriptor = serde_json::from_str(&json)?;
        assert_eq!(&back, d, "descriptor JSON roundtrip must be lossless");
        assert!(!d.license.trim().is_empty() && !d.attribution.trim().is_empty());
        for q in &d.quants {
            let sha = q.sha256.as_deref().ok_or("quant sha missing")?;
            assert_eq!(sha.len(), 64);
            assert!(
                sha.bytes()
                    .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()),
                "sha256 must be lowercase hex"
            );
            assert!(q.size_bytes > 0);
            assert_eq!(q.download_repo.as_deref(), Some("audio-cpp/audio.cpp-gguf"));
            assert!(q
                .download_file
                .as_deref()
                .is_some_and(|f| !f.trim().is_empty()));
        }
    }

    assert_eq!(d_cv.family_id, FamilyId::new(QWEN3_CUSTOMVOICE_FAMILY_ID)?);
    assert_eq!(d_base.family_id, FamilyId::new(QWEN3_BASE_FAMILY_ID)?);
    assert_eq!(d_vd.family_id, FamilyId::new(QWEN3_VD_FAMILY_ID)?);
    assert_eq!(d_sfx.family_id, FamilyId::new(SFX_FAMILY_ID)?);
    assert_eq!(d_sfx, SfxEngine::model_descriptor()?);

    let clone_flags: Vec<bool> = all
        .iter()
        .map(|d| d.tasks.contains(&TaskKind::VoiceClone))
        .collect();
    assert_eq!(
        clone_flags,
        vec![false, true, false, false],
        "supports_voice_clone flags exact"
    );
    let ref_flags: Vec<bool> = all
        .iter()
        .map(|d| {
            d.controls.iter().any(|c| {
                matches!(
                    c.control,
                    ControlType::FileInput {
                        role: InputRole::ReferenceAudio,
                        ..
                    }
                )
            })
        })
        .collect();
    assert_eq!(
        ref_flags, clone_flags,
        "ReferenceAudio control presence matches VoiceClone capability"
    );

    let mut reg = crate::registry::FamilyRegistry::new();
    let n = crate::families::register_builtin(&mut reg)?;
    assert_eq!(n, crate::families::builtin_plugins().len());
    assert_eq!(reg.len(), n);
    for d in &all {
        assert!(
            reg.get(&d.family_id).is_some(),
            "registered plugin missing for family id {:?}",
            d.family_id
        );
    }

    let file = CatalogFile {
        wave: "W008",
        descriptors: &all,
    };
    if let Ok(out) = std::env::var("W008_HANDOFF_OUT") {
        std::fs::write(out, serde_json::to_string_pretty(&file)? + "\n")?;
    }
    Ok(())
}
