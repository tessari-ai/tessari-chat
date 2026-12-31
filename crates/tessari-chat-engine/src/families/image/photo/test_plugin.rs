//! FamilyPlugin / ModelInstance / FamilyRegistry integration tests for Qwen-Image-2.1.

use std::sync::Arc;

use candle_core::Device;

use crate::compute::PrecisionPolicy;
use crate::contract::{
    FamilyId, ImageParams, JobPayload, JobRequest, Modality, ModelDescriptor, ModelFileSpec,
    TaskKind, VideoParams,
};
use crate::error::{Error, Result};
use crate::job::{JobId, SeedSpec};
use crate::registry::{FamilyPlugin, FamilyRegistry, LoadContext};
use crate::CancelToken;

use super::catalog::QWEN21_FAMILY_ID;
use super::plugin::{model_paths_from_files, Qwen21FamilyPlugin};
use super::test_support::TempDir;

struct StubAudioPlugin {
    desc: ModelDescriptor,
}

impl FamilyPlugin for StubAudioPlugin {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.desc
    }

    fn load(
        &self,
        _files: &[ModelFileSpec],
        _ctx: &LoadContext,
    ) -> Result<Box<dyn crate::registry::ModelInstance>> {
        Err(Error::Unsupported {
            feature: "test stub audio plugin".to_string(),
        })
    }
}

fn audio_plugin() -> Result<Arc<dyn FamilyPlugin>> {
    let fid = FamilyId::new("stub-audio-tts")?;
    let mut d =
        ModelDescriptor::minimal_for_test(fid, Modality::Audio, vec![TaskKind::TextToSpeech]);
    d.model_id = "stub-audio-model".to_string();
    Ok(Arc::new(StubAudioPlugin { desc: d }))
}

fn load_ctx() -> LoadContext {
    LoadContext {
        device: Device::Cpu,
        precision: PrecisionPolicy::f32(),
        budget: None,
    }
}

#[test]
fn builtin_plugins_contains_qwen21_and_registers_without_duplicates() -> Result<()> {
    let plugins = crate::families::builtin_plugins();
    assert!(!plugins.is_empty(), "builtin_plugins must be non-empty");
    assert!(
        plugins
            .iter()
            .any(|p| p.descriptor().family_id.as_str() == QWEN21_FAMILY_ID),
        "builtin_plugins must contain {QWEN21_FAMILY_ID}"
    );

    let mut reg = FamilyRegistry::new();
    let n = crate::families::register_builtin(&mut reg)?;
    assert_eq!(n, plugins.len());
    assert_eq!(reg.len(), n);
    assert!(!reg.is_empty());
    let qid = FamilyId::new(QWEN21_FAMILY_ID)?;
    assert!(reg.get(&qid).is_some());
    assert!(reg.get(&FamilyId::new("nonexistent-family")?).is_none());

    let dup = reg.register(Arc::new(Qwen21FamilyPlugin::new()?));
    assert!(dup.is_err(), "duplicate registration must be refused");
    assert_eq!(reg.len(), n);
    Ok(())
}

#[test]
fn plugin_maps_model_file_roles_to_paths_and_multi_family_registry_deterministic() -> Result<()> {
    let tmp = TempDir::new()?;
    let dit_p = tmp.path.join("arbitrary-name-v2-Q4_K_M.gguf");
    let te_p = tmp.path.join("encoder-custom.safetensors");
    let vae_p = tmp.path.join("decoder-custom.safetensors");
    for p in [&dit_p, &te_p, &vae_p] {
        std::fs::write(p, b"placeholder-local-file")?;
    }
    let files = vec![
        ModelFileSpec::new("dit", &dit_p),
        ModelFileSpec::new("text_encoder", &te_p),
        ModelFileSpec::new("vae", &vae_p),
    ];

    let paths = model_paths_from_files(&files)?;
    assert_eq!(paths.dit_gguf, dit_p);
    assert_eq!(paths.te_safetensors, te_p);
    assert_eq!(paths.vae_safetensors, vae_p);

    let plugin = Arc::new(Qwen21FamilyPlugin::new()?);
    let mut reg = FamilyRegistry::new();
    reg.register(audio_plugin()?)?;
    reg.register(plugin.clone())?;
    assert_eq!(reg.len(), 2);
    let listed: Vec<String> = reg
        .list_descriptors()
        .iter()
        .map(|d| d.family_id.as_str().to_string())
        .collect();
    assert_eq!(
        listed,
        vec![QWEN21_FAMILY_ID.to_string(), "stub-audio-tts".to_string()]
    );
    assert_eq!(reg.for_modality(Modality::Image).len(), 1);
    assert_eq!(reg.for_modality(Modality::Audio).len(), 1);

    let inst = plugin.load(&files, &load_ctx())?;
    assert_eq!(inst.family_id().as_str(), QWEN21_FAMILY_ID);
    assert_eq!(
        inst.capabilities().available_tasks,
        vec![
            TaskKind::TextToImage,
            TaskKind::ImageEdit,
            TaskKind::ImageReference
        ]
    );
    Ok(())
}

#[test]
fn model_instance_validate_runtime_request_refuses_wrong_family_and_modality() -> Result<()> {
    let tmp = TempDir::new()?;
    let dit_p = tmp.path.join("m.gguf");
    let te_p = tmp.path.join("te.safetensors");
    let vae_p = tmp.path.join("vae.safetensors");
    for p in [&dit_p, &te_p, &vae_p] {
        std::fs::write(p, b"placeholder-local-file")?;
    }
    let files = vec![
        ModelFileSpec::new("dit", &dit_p),
        ModelFileSpec::new("text_encoder", &te_p),
        ModelFileSpec::new("vae", &vae_p),
    ];
    let plugin = Qwen21FamilyPlugin::new()?;
    let mut inst = plugin.load(&files, &load_ctx())?;
    let before_resident = inst.resident_bytes();

    let good = JobRequest {
        job_id: JobId::new(),
        family_id: FamilyId::new(QWEN21_FAMILY_ID)?,
        task: TaskKind::TextToImage,
        files: Vec::new(),
        payload: JobPayload::Image(ImageParams {
            prompt: "sunset over harbor".to_string(),
            negative_prompt: None,
            width: 1024,
            height: 1024,
            steps: 8,
            cfg: 1.0,
            seed: SeedSpec::Fixed(7),
            variations: 1,
        }),
    };
    assert!(
        inst.validate_runtime_request(&good).is_ok(),
        "valid image request must pass pre-flight"
    );

    let mut wrong_family = good.clone();
    wrong_family.family_id = FamilyId::new("wan2.1-vace")?;
    match inst.validate_runtime_request(&wrong_family) {
        Err(e) => assert_eq!(e.code(), "validation"),
        Ok(()) => return Err(Error::conflict("wrong family passed pre-flight")),
    }
    let mut sink = |_s: crate::progress::ProgressSnapshot| {};
    let run_fam_err = inst
        .run(&wrong_family, &CancelToken::new(), &mut sink)
        .err();
    assert_eq!(
        run_fam_err.map(|e| e.code()),
        Some("validation"),
        "run must also refuse wrong family with validation"
    );

    let mut wrong_modality = good.clone();
    wrong_modality.payload = JobPayload::Video(VideoParams {
        prompt: "moving waves".to_string(),
        negative_prompt: None,
        width: 1024,
        height: 1024,
        frames: 9,
        fps: 16,
        steps: 10,
        cfg: 3.0,
        seed: SeedSpec::Fixed(1),
    });
    assert!(inst.validate_runtime_request(&wrong_modality).is_err());
    assert!(inst
        .run(&wrong_modality, &CancelToken::new(), &mut sink)
        .is_err());

    let mut audio_task = good.clone();
    audio_task.task = TaskKind::TextToSpeech;
    assert!(inst.validate_runtime_request(&audio_task).is_err());
    assert_eq!(
        inst.resident_bytes(),
        before_resident,
        "refusals must not touch weights"
    );
    Ok(())
}
