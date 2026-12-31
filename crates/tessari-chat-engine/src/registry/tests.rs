use std::sync::Arc;

use super::*;
use crate::compute::PrecisionPolicy;
use crate::contract::*;
use crate::error::Error;

struct FakePlugin {
    desc: ModelDescriptor,
    runtime_tasks: Vec<TaskKind>,
}

impl FamilyPlugin for FakePlugin {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.desc
    }

    fn load(
        &self,
        _files: &[ModelFileSpec],
        _ctx: &LoadContext,
    ) -> crate::error::Result<Box<dyn ModelInstance>> {
        Ok(Box::new(FakeInstance {
            id: self.desc.family_id.clone(),
            caps: RuntimeCapabilities {
                available_tasks: self.runtime_tasks.clone(),
                max_batch: 1,
                supports_cancel: true,
            },
        }))
    }
}

struct FakeInstance {
    id: FamilyId,
    caps: RuntimeCapabilities,
}

impl ModelInstance for FakeInstance {
    fn family_id(&self) -> &FamilyId {
        &self.id
    }
    fn capabilities(&self) -> &RuntimeCapabilities {
        &self.caps
    }
    fn resident_bytes(&self) -> u64 {
        128
    }
    fn run(
        &mut self,
        _request: &JobRequest,
        _cancel: &crate::CancelToken,
        _progress: &mut dyn crate::progress::ProgressSink,
    ) -> crate::error::Result<RunOutcome> {
        Ok(RunOutcome::Completed { artifacts: vec![] })
    }
}

fn make_plugin(
    id: &str,
    modality: Modality,
    tasks: Vec<TaskKind>,
    runtime_tasks: Vec<TaskKind>,
) -> Arc<dyn FamilyPlugin> {
    let mut d = ModelDescriptor::minimal_for_test(FamilyId::new(id).unwrap(), modality, tasks);
    d.model_id = format!("{id}-model");
    Arc::new(FakePlugin {
        desc: d,
        runtime_tasks,
    })
}

fn full_plugin(id: &str, modality: Modality, tasks: Vec<TaskKind>) -> Arc<dyn FamilyPlugin> {
    make_plugin(id, modality, tasks.clone(), tasks)
}

#[test]
fn registry_rejects_duplicate_and_invalid_descriptors() {
    let mut reg = FamilyRegistry::new();
    assert!(reg.is_empty());
    reg.register(full_plugin(
        "zeta-img",
        Modality::Image,
        vec![TaskKind::TextToImage],
    ))
    .unwrap();
    assert_eq!(reg.len(), 1);
    assert!(!reg.is_empty());

    let dup = reg.register(full_plugin(
        "zeta-img",
        Modality::Image,
        vec![TaskKind::TextToImage],
    ));
    assert!(
        matches!(dup, Err(Error::Conflict { .. })),
        "duplicate family id must return Error::Conflict"
    );

    let invalid = ModelDescriptor::minimal_for_test(
        FamilyId::new("bad-tasks").unwrap(),
        Modality::Audio,
        vec![TaskKind::TextToImage],
    );
    assert!(
        reg.register(Arc::new(FakePlugin {
            desc: invalid,
            runtime_tasks: vec![],
        }))
        .is_err(),
        "descriptor validate runs on register"
    );
    assert_eq!(reg.len(), 1);
}

#[test]
fn registry_listing_sorted_by_family_id_and_filtered_by_modality_and_task() {
    let mut reg = FamilyRegistry::new();
    reg.register(full_plugin(
        "zeta-img",
        Modality::Image,
        vec![TaskKind::TextToImage],
    ))
    .unwrap();
    reg.register(full_plugin(
        "alpha-vid",
        Modality::Video,
        vec![TaskKind::TextToVideo],
    ))
    .unwrap();
    reg.register(full_plugin(
        "mid-img",
        Modality::Image,
        vec![TaskKind::TextToImage, TaskKind::ImageEdit],
    ))
    .unwrap();

    let ids: Vec<String> = reg
        .list_descriptors()
        .into_iter()
        .map(|d| d.family_id.as_str().to_string())
        .collect();
    assert_eq!(ids, vec!["alpha-vid", "mid-img", "zeta-img"]);
    assert_eq!(reg.for_modality(Modality::Image).len(), 2);
    assert_eq!(reg.supporting_task(TaskKind::ImageEdit).len(), 1);
    assert_eq!(
        reg.supporting_task(TaskKind::ImageEdit)[0]
            .family_id
            .as_str(),
        "mid-img"
    );
    assert!(reg.get(&FamilyId::new("alpha-vid").unwrap()).is_some());
    assert!(reg.get(&FamilyId::new("missing").unwrap()).is_none());
}

#[test]
fn runtime_validation_rejects_task_missing_after_optional_component_drop() {
    let p = make_plugin(
        "rt-img",
        Modality::Image,
        vec![TaskKind::TextToImage, TaskKind::ImageEdit],
        vec![TaskKind::TextToImage],
    );
    let ctx = LoadContext {
        device: candle_core::Device::Cpu,
        precision: PrecisionPolicy::f32(),
        budget: None,
    };
    let inst = p.load(&[], &ctx).unwrap();
    assert_eq!(inst.family_id().as_str(), "rt-img");
    assert_eq!(inst.resident_bytes(), 128);
    assert_eq!(
        inst.capabilities().available_tasks,
        vec![TaskKind::TextToImage]
    );

    let job = |task: TaskKind| JobRequest {
        job_id: crate::job::JobId::new(),
        family_id: FamilyId::new("rt-img").unwrap(),
        task,
        files: vec![],
        payload: image_payload(),
    };
    let bad_family = JobRequest {
        family_id: FamilyId::new("other").unwrap(),
        ..job(TaskKind::TextToImage)
    };
    assert!(inst.validate_runtime_request(&bad_family).is_err());

    let unavailable = job(TaskKind::ImageEdit);
    assert!(matches!(
        inst.validate_runtime_request(&unavailable),
        Err(Error::Unsupported { .. })
    ));

    let wrong_modality = job(TaskKind::TextToMusic);
    assert!(inst.validate_runtime_request(&wrong_modality).is_err());
    assert!(inst
        .validate_runtime_request(&job(TaskKind::TextToImage))
        .is_ok());
}

fn image_payload() -> JobPayload {
    JobPayload::Image(ImageParams {
        prompt: "sunset".into(),
        negative_prompt: None,
        width: 512,
        height: 512,
        steps: 8,
        cfg: 1.0,
        seed: crate::job::SeedSpec::Fixed(7),
        variations: 1,
    })
}
