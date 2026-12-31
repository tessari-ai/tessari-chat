//! Handoff integration tests: JobRequest mapper, RunOutcome mapper, engine load and cancel-before-weights.

use candle_core::quantized::GgmlDType;
use candle_core::Device;

use super::plugin::{
    photo_plan_from_job_request, series_outcome_to_run_outcome, Qwen21FamilyPlugin,
};
use super::test_support::{qwen_dit_tensors, write_test_gguf, TempDir};
use super::testkit::{base_plan, write_rgb_png};
use super::{PhotoPlanMode, Qwen21EngineConfig, Qwen21PhotoEngine, SeriesOutcome, SeriesStatus};
use crate::compute::PrecisionPolicy;
use crate::contract::{
    FamilyId, ImageParams, ItemFailure, JobPayload, JobRequest, MediaMeta, RunOutcome, TaskKind,
};
use crate::job::{JobId, SeedSpec};
use crate::progress::ProgressSnapshot;
use crate::registry::{FamilyPlugin, LoadContext};
use crate::{CancelToken, Error, Result};

fn tiny_img_params() -> ImageParams {
    ImageParams {
        prompt: "photo prompt".to_string(),
        negative_prompt: Some("neg".to_string()),
        width: 512,
        height: 768,
        steps: 12,
        cfg: 2.5,
        seed: SeedSpec::Fixed(99),
        variations: 3,
    }
}

#[test]
fn job_request_maps_to_photo_plan_exact() -> Result<()> {
    let tmp = TempDir::new()?;
    let req = JobRequest {
        job_id: JobId::new(),
        family_id: FamilyId::new("qwen-image-2.1")?,
        task: TaskKind::TextToImage,
        files: Vec::new(),
        payload: JobPayload::Image(tiny_img_params()),
    };
    let p = photo_plan_from_job_request(&req, &tmp.path)?;
    assert_eq!(p.mode, PhotoPlanMode::Series);
    assert_eq!(p.base_prompt, "photo prompt");
    assert_eq!(p.negative_text, "neg");
    assert_eq!((p.width, p.height), (512, 768));
    assert_eq!(p.steps, 12);
    assert!((p.cfg - 2.5).abs() < 1e-12);
    assert_eq!(p.count, 3);
    assert_eq!(p.batch_seed, SeedSpec::Fixed(99));
    assert_eq!(p.output_dir, tmp.path);
    assert!(p.refs.is_empty());
    Ok(())
}

#[test]
fn series_outcome_maps_to_run_outcome_variants_and_artifact_meta() -> Result<()> {
    let tmp = TempDir::new()?;
    let p0 = tmp.path.join("f0.png");
    write_rgb_png(&p0, 32, 16, [1, 2, 3])?;
    let item = super::request::GeneratedImageMeta {
        id: "id-0".to_string(),
        job_id: "job-0".to_string(),
        path: p0.clone(),
        thumb_path: None,
        width: 32,
        height: 16,
        index_in_batch: 0,
        batch_seed: 100,
        seed: 100,
        duration_ms: 5,
    };
    let part = SeriesOutcome {
        status: SeriesStatus::Partial,
        items: vec![item.clone()],
        failures: vec![ItemFailure {
            item_index: 1,
            code: "validation".to_string(),
            message: "m".to_string(),
        }],
    };
    match series_outcome_to_run_outcome(&part)? {
        RunOutcome::Partial {
            artifacts,
            failures,
        } => {
            assert_eq!(artifacts.len(), 1);
            assert_eq!(failures.len(), 1);
            let a = &artifacts[0];
            assert_eq!(a.batch_seed, 100);
            assert_eq!(a.item_seed, 100);
            assert_eq!(a.recipe_path, p0.with_extension("json"));
            assert_eq!(
                a.meta,
                MediaMeta::Image {
                    width: 32,
                    height: 16
                }
            );
            assert_eq!(a.sha256.len(), 64);
            assert_eq!(a.id, "id-0");
        }
        other => {
            return Err(Error::conflict(format!(
                "expected RunOutcome::Partial, got {other:?}"
            )))
        }
    }

    let canc = SeriesOutcome {
        status: SeriesStatus::Cancelled,
        items: vec![item],
        failures: Vec::new(),
    };
    match series_outcome_to_run_outcome(&canc)? {
        RunOutcome::Cancelled { completed } => assert_eq!(completed.len(), 1),
        other => {
            return Err(Error::conflict(format!(
                "expected RunOutcome::Cancelled, got {other:?}"
            )))
        }
    }
    Ok(())
}

#[test]
fn engine_load_validates_paths_and_precancelled_render_series_writes_zero() -> Result<()> {
    let tmp = TempDir::new()?;
    let missing = super::paths::Qwen21ModelPaths::from_explicit(
        tmp.path.join("missing.gguf"),
        tmp.path.join("missing_te.safetensors"),
        tmp.path.join("missing_vae.safetensors"),
        tmp.path.join("missing_tok.json"),
    );
    let load_missing = Qwen21PhotoEngine::load(&missing, Qwen21EngineConfig::default());
    assert!(
        load_missing.is_err(),
        "engine load must refuse missing component paths"
    );

    let gguf = tmp.path.join("mini-q5.gguf");
    write_test_gguf(&gguf, &qwen_dit_tensors(GgmlDType::Q5K))?;
    let te = tmp.path.join("te.safetensors");
    let vae = tmp.path.join("vae.safetensors");
    let tok = tmp.path.join("tok.json");
    for p in [&te, &vae, &tok] {
        std::fs::write(p, b"placeholder")?;
    }
    let paths = super::paths::Qwen21ModelPaths::from_explicit(gguf, te, vae, tok);
    let mut eng = Qwen21PhotoEngine::load(
        &paths,
        Qwen21EngineConfig {
            device: Some(Device::Cpu),
            ..Qwen21EngineConfig::default()
        },
    )?;
    let out_dir = tmp.path.join("precancel-out");
    let mut plan = base_plan(PhotoPlanMode::Series, &out_dir);
    plan.count = 2;
    let cancel = CancelToken::new();
    cancel.cancel();
    let mut sink = |_s: ProgressSnapshot| {};
    let out = eng.render_series(plan, &cancel, &mut sink)?;
    assert_eq!(out.status, SeriesStatus::Cancelled);
    assert!(out.items.is_empty());
    assert_eq!(
        eng.resident_bytes(),
        0,
        "pre-cancelled render must not materialize weights"
    );
    if out_dir.is_dir() {
        assert_eq!(
            std::fs::read_dir(&out_dir)?.count(),
            0,
            "cancelled run must write 0 files"
        );
    }

    // ModelInstance wrong-family run must refuse before creating engine pipeline.
    let dit = tmp.path.join("d.gguf");
    let et = tmp.path.join("t.safetensors");
    let vv = tmp.path.join("v.safetensors");
    for p in [&dit, &et, &vv] {
        std::fs::write(p, b"x")?;
    }
    let files = vec![
        crate::contract::ModelFileSpec::new("dit", &dit),
        crate::contract::ModelFileSpec::new("text_encoder", &et),
        crate::contract::ModelFileSpec::new("vae", &vv),
    ];
    let plugin = Qwen21FamilyPlugin::new()?;
    let ctx = LoadContext {
        device: Device::Cpu,
        precision: PrecisionPolicy::f32(),
        budget: None,
    };
    let mut inst = plugin.load(&files, &ctx)?;
    let bad_req = JobRequest {
        job_id: JobId::new(),
        family_id: FamilyId::new("wan-other")?,
        task: TaskKind::TextToImage,
        files: Vec::new(),
        payload: JobPayload::Image(tiny_img_params()),
    };
    let mut sink2 = |_s: ProgressSnapshot| {};
    let r_res = inst.run(&bad_req, &CancelToken::new(), &mut sink2);
    assert!(
        r_res.is_err(),
        "ModelInstance::run must refuse wrong family"
    );
    assert_eq!(inst.resident_bytes(), 0);
    Ok(())
}

#[test]
fn job_request_mapper_refuses_edit_and_reference_without_reference_images() -> Result<()> {
    let tmp = TempDir::new()?;
    for task in [TaskKind::ImageEdit, TaskKind::ImageReference] {
        let req = JobRequest {
            job_id: JobId::new(),
            family_id: FamilyId::new("qwen-image-2.1")?,
            task,
            files: Vec::new(),
            payload: JobPayload::Image(tiny_img_params()),
        };
        let mapped = photo_plan_from_job_request(&req, &tmp.path);
        assert!(
            mapped.is_err(),
            "job_map must not silently build empty-refs plan without reference image inputs"
        );
        let msg = mapped
            .as_ref()
            .err()
            .map(|e| e.to_string())
            .ok_or_else(|| Error::validation("expected mapper refusal"))?;
        assert!(
            msg.contains("reference image"),
            "refusal must name reference image inputs, got: {msg}"
        );
    }
    Ok(())
}
