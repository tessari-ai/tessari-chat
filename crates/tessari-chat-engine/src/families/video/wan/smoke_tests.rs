//! Explicit `#[ignore]` real-weight Wan 2.1 T2V smoke runs (`T-026` mechanical 2-step and FastWan 8-step).

use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use candle_core::Device;
use serde_json::{json, Value};

use super::clip_tests::{
    check_probe_dims_frames_fps, frame_diff_stats, run_ffprobe_json, SMOKE_PROMPT, SMOKE_ROOT,
};
use super::pipeline::{PipelinePhase, WanT2VPipeline, WanT2VRequest, WanVideoFormat};
use crate::cancel::CancelToken;
use crate::error::{Error, Result};
use crate::media_io::container::{
    decode_video_rgb, probe_video, rgb_frame_from_bytes, VideoEncoder,
};
use crate::media_io::{decode_image_bounded, sha256_file_hex};
use crate::sampler::StepProgress;

fn run_t2v_smoke(steps: usize, label: &str) -> Result<()> {
    let out_dir = PathBuf::from(SMOKE_ROOT).join(label);
    fs::create_dir_all(&out_dir)?;
    let allowed = vec![out_dir.clone()];
    let stem = label;
    let ext_name = "mp4";
    let expected_video = out_dir.join(format!("{stem}.{ext_name}"));
    let expected_sidecar = out_dir.join(format!("{stem}.json"));
    if expected_video.exists() || expected_sidecar.exists() {
        return Err(Error::conflict(format!(
            "refusing to overwrite prior smoke outputs in {}",
            out_dir.display()
        )));
    }

    let dev = Device::new_metal(0)?;
    let mut pipeline = WanT2VPipeline::local_defaults(dev);
    let mut req = WanT2VRequest::for_output(SMOKE_PROMPT, out_dir.clone(), stem, allowed.clone());
    req.negative_prompt = String::new();
    req.width = 512;
    req.height = 512;
    req.frames = 33;
    req.fps = 16;
    req.steps = steps;
    req.cfg = 1.0;
    req.shift = 8.0;
    req.lora_strength = 1.0;
    req.seed = 42;
    req.format = WanVideoFormat::Mp4;

    let cancel = CancelToken::new();
    let t_total0 = Instant::now();
    let mut last_t = t_total0;
    let mut step_walls: Vec<f64> = Vec::new();
    let mut progress = |p: StepProgress| {
        let now = Instant::now();
        let dt = now.duration_since(last_t).as_secs_f64();
        last_t = now;
        println!(
            "WAN_SMOKE_STEP step={} total={} step_wall_sec={dt:.3}",
            p.step, p.total_steps
        );
        step_walls.push(dt);
    };
    let art = pipeline.generate(&req, &cancel, &mut progress)?;
    let total_gen_wall = t_total0.elapsed().as_secs_f64();

    assert_eq!(art.phases.len(), 5);
    assert_eq!(
        art.phases,
        vec![
            PipelinePhase::Umt5Encode,
            PipelinePhase::Umt5Dropped,
            PipelinePhase::Denoise,
            PipelinePhase::VaeDecode,
            PipelinePhase::EncodeVideo,
        ]
    );
    assert_eq!(
        step_walls.len(),
        steps,
        "sampler emitted {steps} step progress reports"
    );

    // External verifier runs strictly after generate() returned (inference phase complete).
    let (mp4_probe_raw, mp4_probe_v) = run_ffprobe_json(&art.video_path)?;
    check_probe_dims_frames_fps(&mp4_probe_v, 512, 512, 33)?;
    fs::write(out_dir.join(format!("{stem}_ffprobe.json")), &mp4_probe_raw)?;

    let probe_struct = probe_video(&art.video_path, &allowed)?;
    assert_eq!(
        (
            probe_struct.width,
            probe_struct.height,
            probe_struct.nb_read_frames
        ),
        (512, 512, 33)
    );
    assert!((probe_struct.fps - 16.0).abs() < 1e-9);

    let dec = decode_video_rgb(&art.video_path, 512, 512, 33, &allowed, &cancel)?;
    let (diff_rgb, diff_grey) = frame_diff_stats(&dec.data, 512, 512)?;
    assert!(
        diff_rgb > 1.0 && diff_grey > 1.0,
        "interframe diff too low: rgb={diff_rgb} grey={diff_grey}"
    );

    // WebM vp9 side-artifact encoded from the decoded frames of this clip and verified by ffprobe.
    let webm_path = out_dir.join(format!("{stem}.webm"));
    let enc = VideoEncoder::new(512, 512, 16)?;
    enc.encode_webm(&dec.data, 33, &webm_path, &allowed, &cancel)?;
    let (webm_probe_raw, webm_probe_v) = run_ffprobe_json(&webm_path)?;
    check_probe_dims_frames_fps(&webm_probe_v, 512, 512, 33)?;
    fs::write(
        out_dir.join(format!("{stem}_webm_ffprobe.json")),
        &webm_probe_raw,
    )?;

    let sidecar_bytes = fs::read(&art.sidecar_path)?;
    let sidecar_v: Value = serde_json::from_slice(&sidecar_bytes)
        .map_err(|e| Error::validation(format!("sidecar parse failed: {e}")))?;
    for k in [
        "prompt",
        "width",
        "height",
        "frames",
        "fps",
        "steps",
        "cfg",
        "seed",
        "model",
        "encoder",
        "video_sha256",
    ] {
        assert!(sidecar_v.get(k).is_some(), "sidecar missing key {k}");
    }
    let actual_sha = sha256_file_hex(&art.video_path)?;
    assert_eq!(sidecar_v["video_sha256"], Value::String(actual_sha.clone()));
    assert_eq!(sidecar_v["steps"].as_u64(), Some(steps as u64));
    assert_eq!(sidecar_v["seed"].as_u64(), Some(42));

    let poster_img = decode_image_bounded(&art.poster_path)?;
    assert_eq!((poster_img.width(), poster_img.height()), (512, 512));
    assert!(art.thumb_path.is_file() && fs::metadata(&art.thumb_path)?.len() > 0);
    let _ = rgb_frame_from_bytes(&dec.data[..512 * 512 * 3], 512, 512)?;

    for f in [
        &art.video_path,
        &webm_path,
        &art.poster_path,
        &art.thumb_path,
        &art.sidecar_path,
    ] {
        assert!(
            f.is_file() && fs::metadata(f)?.len() > 0,
            "artifact missing/empty: {}",
            f.display()
        );
    }

    let metrics = json!({
        "label": label,
        "profile": "FastWan (lora_strength=1.0)",
        "steps": steps,
        "cfg": 1.0,
        "shift": 8.0,
        "lora_strength": 1.0,
        "seed": 42,
        "prompt": SMOKE_PROMPT,
        "width": 512,
        "height": 512,
        "frames": 33,
        "fps": 16,
        "avg_frame_rate": mp4_probe_v["streams"][0]["avg_frame_rate"],
        "nb_read_frames": 33,
        "wall_total_pipeline_sec": total_gen_wall,
        "step_walls_sec": step_walls,
        "frame0_last_mean_abs_rgb_diff": diff_rgb,
        "frame0_last_mean_abs_grey_diff": diff_grey,
        "video_sha256": actual_sha,
        "sidecar_sha256_matches_video": true,
        "encoder": sidecar_v["encoder"],
        "video_path": art.video_path,
        "webm_path": webm_path,
        "poster_path": art.poster_path,
        "thumb_path": art.thumb_path,
        "sidecar_path": art.sidecar_path,
        "mp4_ffprobe": mp4_probe_v,
        "webm_ffprobe": webm_probe_v,
    });
    let mpath = out_dir.join(format!("{label}_metrics.json"));
    let metrics_bytes = serde_json::to_vec_pretty(&metrics)
        .map_err(|e| Error::validation(format!("metrics serialize failed: {e}")))?;
    fs::write(mpath, metrics_bytes)?;
    println!("WAN_SMOKE_OK label={label} wall_pipeline_sec={total_gen_wall:.2} diff_rgb={diff_rgb:.4} diff_grey={diff_grey:.4} sha256={actual_sha}", total_gen_wall = total_gen_wall);
    Ok(())
}

#[test]
#[ignore = "R-016 real-weight T2V smoke, owner=user, tracking=GOAL-021/W007 T-026 mechanical 2 steps"]
fn wan_smoke_t2v_mechanical_2steps() -> Result<()> {
    run_t2v_smoke(2, "mechanical_2steps")
}

#[test]
#[ignore = "R-016 real-weight T2V smoke, owner=user, tracking=GOAL-021/W007 T-026 FastWan 8 steps"]
fn wan_smoke_t2v_fastwan_8steps() -> Result<()> {
    run_t2v_smoke(8, "fastwan_8steps")
}
