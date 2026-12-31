//! Explicit `#[ignore]` live real-weight Wan VACE edit smokes (`T-027` C07 with and without reference image).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use candle_core::Device;
use serde_json::{json, Value};

use super::pipeline::WanVacePipeline;
use super::spec::{validate_vace_request, VaceArtifact, VideoRequest};
use crate::cancel::CancelToken;
use crate::error::{Error, Result};
use crate::media_io::container::{
    decode_video_rgb, extract_frame, probe_video, write_rgb_png, FFPROBE_BIN,
};
use crate::media_io::{decode_image_bounded, sha256_file_hex};
use crate::sampler::StepProgress;

const VACE_SMOKE_ROOT: &str = "/opt/work/code/tessari-ai/.bgv/projects/tessari-chat/reports/goal-021-evidence/smokes/wan_vace";
const C06_SOURCE_MP4: &str = "/opt/work/code/tessari-ai/.bgv/projects/tessari-chat/reports/goal-021-evidence/smokes/wan/fastwan_8steps/fastwan_8steps.mp4";
const VACE_SMOKE_PROMPT: &str = "Transform the scene into a vivid ink-and-watercolor painting while keeping the subject motion natural";

fn ffprobe_external(path: &Path, with_protocol: bool) -> Result<(String, Value)> {
    let mut args: Vec<&str> = vec!["-v", "error"];
    if with_protocol {
        args.push("-protocol_whitelist");
        args.push("file");
    }
    args.extend([
        "-count_frames",
        "-show_entries",
        "stream=width,height,avg_frame_rate,nb_read_frames",
        "-of",
        "json",
    ]);
    let out = Command::new(FFPROBE_BIN)
        .args(&args)
        .arg(path)
        .output()
        .map_err(|e| Error::validation(format!("ffprobe spawn failed: {e}")))?;
    if !out.status.success() {
        return Err(Error::validation(format!(
            "ffprobe nonzero: {}",
            String::from_utf8_lossy(&out.stderr)
        )));
    }
    let text = String::from_utf8(out.stdout)
        .map_err(|e| Error::validation(format!("ffprobe utf8: {e}")))?;
    let v: Value =
        serde_json::from_str(&text).map_err(|e| Error::validation(format!("ffprobe json: {e}")))?;
    Ok((text, v))
}

fn verify_probe_json(v: &Value, w: u64, h: u64, frames: u64) -> Result<String> {
    let s0 = v
        .get("streams")
        .and_then(|s| s.get(0))
        .ok_or_else(|| Error::validation("ffprobe streams[0] missing"))?;
    let gw = s0.get("width").and_then(Value::as_u64).unwrap_or(0);
    let gh = s0.get("height").and_then(Value::as_u64).unwrap_or(0);
    let nb: u64 = s0
        .get("nb_read_frames")
        .and_then(Value::as_str)
        .and_then(|x| x.parse().ok())
        .unwrap_or(0);
    assert_eq!(
        (gw, gh, nb),
        (w, h, frames),
        "ffprobe dims/nb_read_frames mismatch"
    );
    let rate = s0
        .get("avg_frame_rate")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let (ns, ds) = rate
        .split_once('/')
        .ok_or_else(|| Error::validation("fps not rational"))?;
    let num: u64 = ns.parse().map_err(|_| Error::validation("fps num parse"))?;
    let den: u64 = ds.parse().map_err(|_| Error::validation("fps den parse"))?;
    assert_eq!(
        num,
        den.checked_mul(16)
            .ok_or_else(|| Error::validation("fps mul overflow"))?,
        "fps {rate} != 16"
    );
    Ok(rate)
}

fn stddev_and_diff(out_rgb: &[u8], src_rgb: &[u8]) -> (f64, f64) {
    let n = out_rgb.len().min(src_rgb.len()) as f64;
    let mut sum = 0.0f64;
    let mut diff = 0.0f64;
    for (&a, &b) in out_rgb.iter().zip(src_rgb.iter()) {
        let x = f64::from(a);
        sum += x;
        diff += (f64::from(a) - f64::from(b)).abs();
    }
    let mean = sum / n;
    let mut var = 0.0f64;
    for &a in out_rgb.iter().take(out_rgb.len().min(src_rgb.len())) {
        let d = f64::from(a) - mean;
        var += d * d;
    }
    let stddev = (var / n).sqrt();
    (stddev, diff / n)
}

fn run_vace_smoke(with_ref: bool, label: &str) -> Result<()> {
    let base_dir = PathBuf::from(VACE_SMOKE_ROOT).join(label);
    fs::create_dir_all(&base_dir)?;
    // Create subdir with spaces and non-ASCII to prove real argv path safety for source and reference files.
    let work_dir = base_dir.join("io inputs 视频 测试");
    fs::create_dir_all(&work_dir)?;
    let src_copy = work_dir.join("source clip 测试.mp4");
    fs::copy(C06_SOURCE_MP4, &src_copy)?;

    let mut reference_png: Option<PathBuf> = None;
    let cancel = CancelToken::new();
    let allowed_base = vec![base_dir.clone()];
    if with_ref {
        let frame0 = extract_frame(&src_copy, 0, 512, 512, &allowed_base)?;
        let rp = work_dir.join("ref input 参考 图片.png");
        write_rgb_png(&frame0, &rp, &allowed_base)?;
        reference_png = Some(rp);
    }

    let out_dir = base_dir.join("out");
    fs::create_dir_all(&out_dir)?;
    let stem = label;
    for f in [
        out_dir.join(format!("{stem}.mp4")),
        out_dir.join(format!("{stem}.json")),
    ] {
        if f.exists() {
            return Err(Error::conflict(format!(
                "refusing to overwrite {}",
                f.display()
            )));
        }
    }

    let req = VideoRequest {
        prompt: VACE_SMOKE_PROMPT.to_string(),
        negative_prompt: "blurry, distorted, static".to_string(),
        width: 512,
        height: 512,
        frames: 33,
        fps: 16,
        steps: 4,
        cfg: 4.0,
        shift: 3.0,
        strength: 1.0,
        vace_strength: 1.0,
        seed: 1234,
        source_video: src_copy.clone(),
        reference_image: reference_png.clone(),
        output_dir: out_dir.clone(),
        file_stem: stem.to_string(),
        allowed_roots: vec![out_dir.clone(), base_dir.clone()],
        ..VideoRequest::default()
    };
    validate_vace_request(&req)?;

    let src_sha_rust = sha256_file_hex(&src_copy)?;
    let ref_sha_rust = match &reference_png {
        Some(p) => Some(sha256_file_hex(p)?),
        None => None,
    };

    let dev = Device::new_metal(0)?;
    let mut pipeline = WanVacePipeline::local_defaults(dev);
    let t0 = Instant::now();
    let mut step_walls: Vec<f64> = Vec::new();
    let mut last_t = t0;
    let mut progress = |p: StepProgress| {
        let now = Instant::now();
        let dt = now.duration_since(last_t).as_secs_f64();
        last_t = now;
        println!(
            "VACE_SMOKE_STEP step={} total={} wall_sec={dt:.3}",
            p.step, p.total_steps
        );
        step_walls.push(dt);
    };
    let art: VaceArtifact = pipeline.generate(&req, &cancel, &mut progress)?;
    let gen_wall = t0.elapsed().as_secs_f64();
    assert_eq!(step_walls.len(), req.steps);

    let mp4_p = art.mp4_path.clone();
    let (probe_txt, probe_json) = ffprobe_external(&mp4_p, true)?;
    let fps_str = verify_probe_json(&probe_json, 512, 512, 33)?;
    let (_plain_txt, plain_json) = ffprobe_external(&mp4_p, false)?;
    verify_probe_json(&plain_json, 512, 512, 33)?;
    fs::write(out_dir.join(format!("{stem}_probe.json")), &probe_txt)?;

    let pr = probe_video(&mp4_p, &req.allowed_roots)?;
    assert_eq!((pr.width, pr.height, pr.nb_read_frames), (512, 512, 33));

    let out_dec = decode_video_rgb(&mp4_p, 512, 512, 33, &req.allowed_roots, &cancel)?;
    let src_dec = decode_video_rgb(&src_copy, 512, 512, 33, &req.allowed_roots, &cancel)?;
    let (stddev, diff_src) = stddev_and_diff(&out_dec.data, &src_dec.data);
    println!("VACE_SMOKE_STD_DIFF label={label} stddev={stddev:.4} src_diff={diff_src:.4}");
    assert!(stddev > 10.0, "non-blank stddev {stddev} must be >10");
    assert!(
        diff_src > 1.0,
        "mean abs diff from source {diff_src} must be >1.0"
    );

    let poster_img = decode_image_bounded(&art.poster_path)?;
    assert_eq!((poster_img.width(), poster_img.height()), (512, 512));
    assert!(art.thumb_path.is_file() && fs::metadata(&art.thumb_path)?.len() > 0);

    let sidecar_v: Value = serde_json::from_slice(&fs::read(&art.sidecar_path)?)
        .map_err(|e| Error::validation(format!("sidecar parse: {e}")))?;
    assert_eq!(
        sidecar_v["source_video_sha256"],
        Value::String(src_sha_rust.clone())
    );
    match &reference_png {
        Some(_) => assert_eq!(
            sidecar_v["ref_image_sha256"],
            Value::String(ref_sha_rust.clone().unwrap_or_default())
        ),
        None => assert!(
            sidecar_v["ref_image_sha256"].is_null(),
            "no-ref sidecar ref_image_sha256 must be null"
        ),
    }
    assert_eq!(sidecar_v["steps"].as_u64(), Some(4));
    assert_eq!(sidecar_v["width"].as_u64(), Some(512));

    // External shasum cross-check on source and sidecar source sha.
    let sh = Command::new("/usr/bin/shasum")
        .args(["-a", "256"])
        .arg(&src_copy)
        .output()
        .map_err(|e| Error::validation(format!("shasum spawn: {e}")))?;
    let sh_hex = String::from_utf8(sh.stdout)
        .map_err(|e| Error::validation(format!("shasum utf8: {e}")))?
        .split_whitespace()
        .next()
        .unwrap_or("")
        .to_string();
    assert_eq!(sh_hex, src_sha_rust);
    assert_eq!(
        sh_hex,
        sidecar_v["source_video_sha256"].as_str().unwrap_or("")
    );
    assert_eq!(
        sidecar_v["video_sha256"].as_str().unwrap_or(""),
        sha256_file_hex(&mp4_p)?
    );

    let metrics = json!({
        "label": label,
        "with_reference_image": with_ref,
        "steps": req.steps,
        "cfg": req.cfg,
        "shift": req.shift,
        "seed": req.seed,
        "prompt": req.prompt,
        "width": 512, "height": 512, "frames": 33, "fps": 16,
        "avg_frame_rate": fps_str,
        "source_video_path": src_copy,
        "reference_image_path": reference_png,
        "source_video_sha256": src_sha_rust,
        "ref_image_sha256": ref_sha_rust,
        "wall_pipeline_sec": gen_wall,
        "step_walls_sec": step_walls,
        "stddev": stddev,
        "mean_abs_diff_from_source": diff_src,
        "mp4_path": mp4_p,
        "poster_path": art.poster_path,
        "thumb_path": art.thumb_path,
        "sidecar_path": art.sidecar_path,
        "ffprobe_json": probe_json,
    });
    fs::write(
        out_dir.join(format!("{label}_metrics.json")),
        serde_json::to_vec_pretty(&metrics)
            .map_err(|e| Error::validation(format!("metrics ser: {e}")))?,
    )?;
    println!("VACE_SMOKE_OK label={label} wall_pipeline={gen_wall:.2}s stddev={stddev:.2} src_diff={diff_src:.2}", gen_wall = gen_wall);
    Ok(())
}

#[test]
#[ignore = "R-016 real-weight VACE smoke with reference image, owner=user, tracking=GOAL-021/W007 T-027 C07"]
fn vace_smoke_edit_with_reference_image() -> Result<()> {
    run_vace_smoke(true, "with_ref")
}

#[test]
#[ignore = "R-016 real-weight VACE smoke without reference image, owner=user, tracking=GOAL-021/W007 T-027 C07"]
fn vace_smoke_edit_without_reference_image() -> Result<()> {
    run_vace_smoke(false, "without_ref")
}
