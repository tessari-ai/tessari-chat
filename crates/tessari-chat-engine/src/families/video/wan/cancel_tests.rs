//! Cancellation, partial-output cleanup, request validation and license fixture tests.

use std::fs;

use candle_core::Device;

use super::pipeline::{
    planned_t2v_phases, t2v_planned_paths, validate_t2v_request, write_partials_then_commit,
    PipelinePhase, WanVideoFormat,
};
use super::spec::seeded_latent_noise;
use super::support::{make_temp_dir, max_abs_diff};
use super::WanT2VRequest;
use crate::cancel::CancelToken;
use crate::error::{Error, ErrorCategory, Result};

#[test]
fn wan_pipeline_cancellation_and_partial_cleanup_leave_zero_files() -> Result<()> {
    let dir = make_temp_dir()?;
    let cancel = CancelToken::new();
    let partials = vec![dir.0.join("a.partial.mp4"), dir.0.join("b.partial.json")];
    let finals = vec![dir.0.join("a.mp4"), dir.0.join("b.json")];

    // Success arm: partials written then renamed to finals, zero partials left.
    write_partials_then_commit(&cancel, &partials, &finals, |ps| {
        for p in ps {
            fs::write(p, b"payload")?;
        }
        Ok(())
    })?;
    assert!(finals.iter().all(|p| p.is_file()));
    assert!(partials.iter().all(|p| !p.exists()));

    // Cancel arm on fresh dir: partials written, token cancelled inside writer -> Error::Cancelled + 0 files.
    let dir_c = make_temp_dir()?;
    let cancel_c = CancelToken::new();
    let parts_c = vec![dir_c.0.join("x.partial.mp4"), dir_c.0.join("y.partial.png")];
    let fin_c = vec![dir_c.0.join("x.mp4"), dir_c.0.join("y.png")];
    let err = write_partials_then_commit(&cancel_c, &parts_c, &fin_c, |ps| {
        fs::write(&ps[0], b"partial bytes")?;
        cancel_c.cancel();
        Ok(())
    })
    .expect_err("cancelled commit must fail");
    assert!(
        matches!(err, Error::Cancelled),
        "expected Error::Cancelled, got {err:?}"
    );
    assert_eq!(err.category(), ErrorCategory::Conflict);
    assert_eq!(
        fs::read_dir(&dir_c.0)?.count(),
        0,
        "cancelled run left files in output dir"
    );

    // Failure arm: writer fails after writing partials -> helper removes partials.
    let dir_e = make_temp_dir()?;
    let parts_e = vec![dir_e.0.join("z.partial.mp4")];
    let fin_e = vec![dir_e.0.join("z.mp4")];
    assert!(
        write_partials_then_commit(&CancelToken::new(), &parts_e, &fin_e, |ps| {
            fs::write(&ps[0], b"partial")?;
            Err(Error::validation("simulated ffmpeg failure"))
        })
        .is_err()
    );
    assert_eq!(
        fs::read_dir(&dir_e.0)?.count(),
        0,
        "failed writer left partial files"
    );
    Ok(())
}

#[test]
fn wan_pipeline_validation_phase_order_and_seeded_noise() -> Result<()> {
    let tmp = make_temp_dir()?;
    let roots = vec![tmp.0.clone()];
    let req =
        WanT2VRequest::for_output("a red fox running in snow", tmp.0.clone(), "smoke_1", roots);
    assert_eq!(
        (req.fps, req.frames, req.width, req.height),
        (16, 33, 512, 512)
    );
    assert!((req.shift - 8.0).abs() < 1e-12 && (req.cfg - 1.0).abs() < 1e-12);
    validate_t2v_request(&req)?;

    let mut bad_stem = req.clone();
    bad_stem.file_stem = "../escape".to_string();
    assert!(
        validate_t2v_request(&bad_stem).is_err(),
        "path traversal stem must be refused"
    );
    let mut bad_frames = req.clone();
    bad_frames.frames = 34;
    assert!(
        validate_t2v_request(&bad_frames).is_err(),
        "non-4k+1 frames must be refused"
    );
    let mut bad_steps = req;
    bad_steps.steps = 0;
    assert!(
        validate_t2v_request(&bad_steps).is_err(),
        "0 steps must be refused"
    );

    let phases = planned_t2v_phases();
    assert_eq!(
        phases,
        vec![
            PipelinePhase::Umt5Encode,
            PipelinePhase::Umt5Dropped,
            PipelinePhase::Denoise,
            PipelinePhase::VaeDecode,
            PipelinePhase::EncodeVideo,
        ]
    );

    let n1 = seeded_latent_noise(2, 4, 4, 16, 12345, &Device::Cpu)?;
    let n2 = seeded_latent_noise(2, 4, 4, 16, 12345, &Device::Cpu)?;
    let n3 = seeded_latent_noise(2, 4, 4, 16, 54321, &Device::Cpu)?;
    assert_eq!(n1.dims(), &[1, 16, 2, 4, 4]);
    assert!(
        max_abs_diff(&n1, &n2)? == 0.0,
        "same seed must give identical noise"
    );
    assert!(
        max_abs_diff(&n1, &n3)? > 0.1,
        "different seed must give different noise"
    );

    Ok(())
}

#[test]
fn wan_license_attribution_fixture_complete_for_sidecar() -> Result<()> {
    let v: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/license_attribution.json"))
            .map_err(|e| Error::validation(format!("license fixture parse: {e}")))?;
    let attr = v["model_attribution"].as_str().unwrap_or("");
    assert!(
        attr.contains("Apache-2.0") || attr.contains("apache-2.0"),
        "model attribution must carry license id: {attr}"
    );
    let lm = &v["local_filename_matches"];
    for fname in [
        "wan2.1-t2v-14b-Q4_K_M.gguf",
        "Wan2.1_14B_VACE-Q4_K_M.gguf",
        "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
        "wan_2.1_vae.safetensors",
        "FastWan_T2V_14B_480p_lora_rank_64_bf16.safetensors",
    ] {
        let entry = &lm[fname];
        assert!(
            entry["license"].is_string() || entry["repo"].is_string(),
            "license entry missing for {fname}"
        );
    }
    Ok(())
}

#[test]
fn wan_sidecar_records_video_sha256_and_encoder() -> Result<()> {
    let dir = make_temp_dir()?;
    let mut req =
        WanT2VRequest::for_output("a red fox", dir.0.clone(), "sidecar_t", vec![dir.0.clone()]);
    req.seed = 77;
    req.steps = 8;
    let bytes = super::spec::build_sidecar_json(
        &req,
        "wan2.1-t2v-14b-Q4_K_M.gguf",
        None,
        123,
        "abc123deadbeef",
        "libx264",
    )?;
    let v: serde_json::Value =
        serde_json::from_slice(&bytes).map_err(|e| Error::validation(format!("json: {e}")))?;
    assert_eq!(v["video_sha256"], serde_json::json!("abc123deadbeef"));
    assert_eq!(v["encoder"], serde_json::json!("libx264"));
    assert_eq!(v["seed"], serde_json::json!(77));
    assert_eq!(v["steps"], serde_json::json!(8));
    assert_eq!(v["prompt"], serde_json::json!("a red fox"));
    Ok(())
}

#[test]
fn wan_t2v_partial_paths_keep_mp4_webm_png_json_extensions() -> Result<()> {
    let dir = make_temp_dir()?;
    for (fmt, v_ext) in [(WanVideoFormat::Mp4, "mp4"), (WanVideoFormat::Webm, "webm")] {
        let (finals, partials) = t2v_planned_paths(&dir.0, "clip_x", fmt);
        assert_eq!(finals.len(), 4);
        assert_eq!(partials.len(), 4);
        let exts: Vec<&str> = partials
            .iter()
            .map(|p| p.extension().and_then(|e| e.to_str()).unwrap_or(""))
            .collect();
        assert_eq!(
            exts,
            vec![v_ext, "png", "png", "json"],
            "partial extensions must match encoder writers"
        );
        assert!(partials.iter().zip(finals.iter()).all(|(p, f)| p != f));
        let cancel = CancelToken::new();
        write_partials_then_commit(&cancel, &partials, &finals, |ps| {
            for p in ps {
                fs::write(p, b"ok")?;
            }
            Ok(())
        })?;
        assert!(finals.iter().all(|f| f.is_file()));
        assert!(partials.iter().all(|p| !p.exists()));
        for f in &finals {
            fs::remove_file(f)?;
        }
    }
    Ok(())
}
