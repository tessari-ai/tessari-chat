//! Cluster SFX-G built-in registry and slot validation tests.

use std::path::PathBuf;

use crate::contract::{FamilyId, ModelFileSpec};
use crate::error::Error;
use crate::registry::FamilyPlugin;

use super::descriptor::SFX_FAMILY_ID;
use super::glue_tests::ok_val;
use super::plugin::SfxFamilyPlugin;
use crate::families::audio::qwen3_tts::Qwen3FamilyPlugin;

type Res<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn valid_gguf_file() -> ModelFileSpec {
    ModelFileSpec {
        slot_key: "model".to_string(),
        path: PathBuf::from("/nonexistent/dummy/model_q8_0.gguf"),
        expected_sha256: Some("a".repeat(64)),
        expected_bytes: Some(1_683_576_512),
    }
}

#[test]
fn builtin_plugins_registers_all_new_and_existing_ids() -> Res<()> {
    let plugins = crate::families::builtin_plugins();
    let mut reg = crate::registry::FamilyRegistry::new();
    let n = crate::families::register_builtin(&mut reg)?;
    assert_eq!(n, plugins.len());
    assert_eq!(reg.len(), n);
    assert!(
        n >= 6,
        "expected at least 2 existing + 4 new built-ins, got {n}"
    );

    for id_str in [
        "qwen3-tts-customvoice",
        "qwen3-tts-base",
        "qwen3-tts-voicedesign",
        "stable-audio-sfx",
        "chatterbox-mtl",
    ] {
        let id = FamilyId::new(id_str)?;
        assert!(reg.get(&id).is_some(), "registry must contain {id_str}");
    }
    let qw21 = ok_val(crate::families::image::photo::Qwen21FamilyPlugin::new())?;
    let qw21_id = qw21.descriptor().family_id.clone();
    assert!(
        reg.get(&qw21_id).is_some(),
        "Qwen21 existing family must stay registered"
    );
    Ok(())
}

#[test]
fn sfx_plugin_model_paths_slot_validation() -> Res<()> {
    let plugin = ok_val(SfxFamilyPlugin::new())?;
    plugin.descriptor().validate()?;
    assert_eq!(plugin.descriptor().family_id, FamilyId::new(SFX_FAMILY_ID)?);

    assert!(matches!(
        plugin.model_paths_from_files(&[]),
        Err(Error::Validation { .. })
    ));
    let st = ModelFileSpec {
        slot_key: "model".to_string(),
        path: PathBuf::from("/nonexistent/dummy/weights.safetensors"),
        expected_sha256: None,
        expected_bytes: None,
    };
    assert!(matches!(
        plugin.model_paths_from_files(&[st]),
        Err(Error::Validation { .. })
    ));

    let vf = valid_gguf_file();
    let paths = ok_val(plugin.model_paths_from_files(&[vf]))?;
    assert_eq!(
        paths,
        vec![PathBuf::from("/nonexistent/dummy/model_q8_0.gguf")]
    );
    Ok(())
}

#[test]
fn qwen3_plugins_model_paths_slot_validation() -> Res<()> {
    let cv = ok_val(Qwen3FamilyPlugin::custom_voice())?;
    let base = ok_val(Qwen3FamilyPlugin::base())?;
    let vd = ok_val(Qwen3FamilyPlugin::voice_design())?;
    for p in [&cv, &base, &vd] {
        p.descriptor().validate()?;
        assert!(matches!(
            p.model_paths_from_files(&[]),
            Err(Error::Validation { .. })
        ));
        let st = ModelFileSpec {
            slot_key: "model".to_string(),
            path: PathBuf::from("/nonexistent/q.safetensors"),
            expected_sha256: None,
            expected_bytes: None,
        };
        assert!(matches!(
            p.model_paths_from_files(&[st]),
            Err(Error::Validation { .. })
        ));
        let paths = ok_val(p.model_paths_from_files(&[valid_gguf_file()]))?;
        assert_eq!(
            paths,
            vec![PathBuf::from("/nonexistent/dummy/model_q8_0.gguf")]
        );
    }

    Ok(())
}
