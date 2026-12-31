// Shared temporary-directory guards and file-count helpers plus plugin guard test.

use candle_core::Device;
use std::fs;
use std::path::{Path, PathBuf};

use super::plugin::{chatterbox_control_specs, ChatterboxFamilyPlugin, CHATTERBOX_FAMILY_ID};
use super::request::TtsRequest;
use crate::cancel::CancelToken;
use crate::contract::{FamilyId, JobPayload, JobRequest, Modality, TaskKind};
use crate::error::Error;
use crate::job::JobId;
use crate::progress::ProgressSnapshot;
use crate::registry::FamilyPlugin;

pub(super) struct TempDirGuard(PathBuf);

impl TempDirGuard {
    pub(super) fn new(label: &str) -> Self {
        let p =
            std::env::temp_dir().join(format!("tch_s5_{label}_{}", uuid::Uuid::new_v4().simple()));
        fs::create_dir_all(&p).expect("create temp dir");
        Self(p)
    }

    pub(super) fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub(super) fn count_ext_files(dir: &Path, ext: &str) -> usize {
    if !dir.exists() {
        return 0;
    }
    fs::read_dir(dir)
        .expect("read dir")
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().is_some_and(|x| x == ext))
        .count()
}

pub(super) fn total_files(dir: &Path) -> usize {
    if !dir.exists() {
        return 0;
    }
    fs::read_dir(dir).expect("read dir").count()
}

#[test]
fn chatterbox_tts_req_plugin_registration_and_instance_guards() {
    let plugin = ChatterboxFamilyPlugin::new().expect("plugin new ok");
    let desc = plugin.descriptor();
    desc.validate().expect("descriptor self-consistent");
    assert_eq!(desc.modality, Modality::Audio);
    assert!(desc.tasks.contains(&TaskKind::TextToSpeech));

    let controls = chatterbox_control_specs();
    assert!(
        controls.len() >= 6,
        "expected >= 6 controls, got {}",
        controls.len()
    );
    let keys: std::collections::BTreeSet<&str> = controls.iter().map(|c| c.key.as_str()).collect();
    for want in [
        "text",
        "language",
        "exaggeration",
        "cfg_weight",
        "temperature",
    ] {
        assert!(keys.contains(want), "control key {want} present");
    }
    assert!(
        !keys.contains("speed"),
        "speed is NOT implemented so must not be listed"
    );
    assert!(!keys.contains("style_instruct"));
    for c in &controls {
        c.validate().expect("control spec valid");
    }

    let mut reg = crate::registry::FamilyRegistry::new();
    let n = crate::families::register_builtin(&mut reg).expect("register builtin ok");
    assert_eq!(n, crate::families::builtin_plugins().len());
    assert_eq!(reg.len(), n);
    assert!(
        reg.get(&FamilyId::new(CHATTERBOX_FAMILY_ID).expect("fid"))
            .is_some(),
        "Chatterbox registered in builtin registry"
    );
    #[cfg(feature = "image")]
    assert!(
        reg.list_descriptors()
            .iter()
            .any(|d| d.modality == Modality::Image),
        "Image family still present when image feature enabled"
    );

    let files = vec![
        crate::contract::ModelFileSpec::new("t3", PathBuf::from("/tmp/t3_mtl23ls_v2.safetensors")),
        crate::contract::ModelFileSpec::new("s3gen", PathBuf::from("/tmp/s3gen.pt")),
        crate::contract::ModelFileSpec::new("ve", PathBuf::from("/tmp/ve.pt")),
        crate::contract::ModelFileSpec::new("conds", PathBuf::from("/tmp/conds.pt")),
    ];
    let ctx = crate::registry::LoadContext {
        device: Device::Cpu,
        precision: crate::compute::PrecisionPolicy::f32(),
        budget: None,
    };
    let mut inst = plugin.load(&files, &ctx).expect("lazy instance load ok");
    assert_eq!(inst.resident_bytes(), 0);

    let sp = TtsRequest::default_voice("Привет", "ru").speech;
    let wrong_family_req = JobRequest {
        job_id: JobId::new(),
        family_id: FamilyId::new("qwen-image-2.1").expect("fid"),
        task: TaskKind::TextToSpeech,
        files: vec![],
        payload: JobPayload::Speech(sp.clone()),
    };
    let e_wrong_fam = inst
        .validate_runtime_request(&wrong_family_req)
        .expect_err("wrong family refused");
    assert!(matches!(e_wrong_fam, Error::Validation { .. }));

    let wrong_task_req = JobRequest {
        job_id: JobId::new(),
        family_id: FamilyId::new(CHATTERBOX_FAMILY_ID).expect("fid"),
        task: TaskKind::TextToImage,
        files: vec![],
        payload: JobPayload::Speech(sp),
    };
    let e_wrong_task = inst
        .validate_runtime_request(&wrong_task_req)
        .expect_err("TextToImage refused on Chatterbox");
    assert!(matches!(
        e_wrong_task,
        Error::Unsupported { .. } | Error::Validation { .. }
    ));
    let mut sink2 = |_s: ProgressSnapshot| {};
    assert!(inst
        .run(&wrong_task_req, &CancelToken::new(), &mut sink2)
        .is_err());
    assert_eq!(
        inst.resident_bytes(),
        0,
        "wrong request never loads weights"
    );
}
