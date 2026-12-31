//! Live `ffmpeg`/`ffprobe`, Drop guard, cancellation and PNG tests in isolated temp dirs.

use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use super::argv::FFMPEG_BIN;
use super::decode::{decode_video_rgb, extract_frame};
use super::encode::{probe_encoders, VideoEncoder};
use super::png::{
    rgb_frame_from_bytes, save_poster_and_thumb, write_poster_and_thumb_from_frame, write_rgb_png,
};
use super::probe::probe_video;
use super::runner::{ffmpeg_command, spawn_managed};
use super::tests::{mean_abs_diff, procedural_rgb, TempDir};
use crate::cancel::CancelToken;
use crate::error::{Error, ErrorCategory, Result};

fn encode_tiny_clip(dir: &Path, name: &str, frames: u32) -> Result<PathBuf> {
    let roots = vec![fs::canonicalize(dir)?];
    let enc = VideoEncoder::new(64, 64, 16)?;
    let rgb = procedural_rgb(64, 64, frames);
    enc.encode_mp4(&rgb, frames, &dir.join(name), &roots, &CancelToken::new())
}

fn partial_files_in(dir: &Path) -> Vec<PathBuf> {
    fs::read_dir(dir)
        .map(|it| {
            it.flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.file_name()
                        .is_some_and(|n| n.to_string_lossy().contains(".partial-"))
                })
                .collect()
        })
        .unwrap_or_default()
}

#[test]
fn video_io_real_16_frame_clip_encode_decode_probe_roundtrip() -> Result<()> {
    assert!(
        Path::new(FFMPEG_BIN).exists(),
        "local ffmpeg binary must exist"
    );
    let real = probe_encoders()?;
    assert!(
        real.libx264 || real.mpeg4,
        "at least one mp4 encoder must be present"
    );

    let tmp = TempDir::new()?;
    let (_canon, roots) = tmp.allowed()?;
    let mp4 = encode_tiny_clip(&tmp.path, "tiny clip.mp4", 16)?;
    assert!(mp4.is_file() && fs::metadata(&mp4)?.len() > 0);
    let probe = probe_video(&mp4, &roots)?;
    assert_eq!(
        (probe.width, probe.height, probe.nb_read_frames),
        (64, 64, 16)
    );
    assert!(
        (probe.fps - 16.0).abs() < 1e-6,
        "fps must be 16: {}",
        probe.fps
    );
    let f0 = extract_frame(&mp4, 0, 64, 64, &roots)?;
    let f15 = extract_frame(&mp4, 15, 64, 64, &roots)?;
    assert_eq!((f0.width(), f0.height()), (64, 64));
    assert!(
        mean_abs_diff(f0.as_raw(), f15.as_raw()) > 1.0,
        "frame 0 vs 15 must differ"
    );

    let clip17 = encode_tiny_clip(&tmp.path, "clip17.mp4", 17)?;
    let dec = decode_video_rgb(&clip17, 64, 64, 17, &roots, &CancelToken::new())?;
    assert_eq!(dec.frames, 17);
    assert_eq!(dec.data.len(), 64 * 64 * 3 * 17);
    assert!(mean_abs_diff(&dec.data[..64 * 64 * 3], &dec.data[16 * 64 * 64 * 3..]) > 1.0);
    assert_eq!(
        decode_video_rgb(&clip17, 64, 64, 21, &roots, &CancelToken::new())
            .unwrap_err()
            .category(),
        ErrorCategory::Validation
    );
    assert_eq!(
        decode_video_rgb(&clip17, 64, 64, 16, &roots, &CancelToken::new())
            .unwrap_err()
            .category(),
        ErrorCategory::Validation
    );
    assert!(
        partial_files_in(&tmp.path).is_empty(),
        "no partial files left after encode"
    );
    Ok(())
}

#[test]
fn video_io_webm_encode_probe_and_decoder_availability_branch() -> Result<()> {
    let tmp = TempDir::new()?;
    let (_canon, roots) = tmp.allowed()?;
    let avail = probe_encoders()?;
    let enc = VideoEncoder::new(64, 64, 16)?;
    let webm = tmp.path.join("clip webm.webm");
    let rgb = procedural_rgb(64, 64, 17);
    if avail.libvpx_vp9 {
        let out = enc.encode_webm(&rgb, 17, &webm, &roots, &CancelToken::new())?;
        let p = probe_video(&out, &roots)?;
        assert_eq!((p.width, p.height, p.nb_read_frames), (64, 64, 17));
        assert!((p.fps - 16.0).abs() < 1e-6);
    } else {
        assert!(
            matches!(enc.encode_webm(&rgb, 17, &webm, &roots, &CancelToken::new()), Err(ref e) if e.category() == ErrorCategory::Unavailable)
        );
    }
    Ok(())
}

#[test]
fn video_io_child_drop_guard_kills_reaps_and_removes_partial_file() -> Result<()> {
    let tmp = TempDir::new()?;
    let partial = tmp.path.join("long.partial.mp4");
    let mut cmd = ffmpeg_command();
    cmd.args([
        OsString::from("-y"),
        OsString::from("-nostdin"),
        OsString::from("-v"),
        OsString::from("error"),
        OsString::from("-f"),
        OsString::from("lavfi"),
        OsString::from("-i"),
        OsString::from("testsrc=duration=600:size=320x240:rate=30"),
        OsString::from("-c:v"),
        OsString::from("libx264"),
        OsString::from("-preset"),
        OsString::from("ultrafast"),
        partial.as_os_str().to_os_string(),
    ]);
    let mut guard = spawn_managed(cmd, Stdio::null(), Some(partial.clone()))?;
    let pid = guard.child_mut()?.id();
    let deadline = Instant::now() + Duration::from_secs(3);
    while !partial.exists() && Instant::now() < deadline {
        std::thread::park_timeout(Duration::from_millis(20));
    }
    assert!(
        partial.exists(),
        "child must create partial output before drop"
    );
    drop(guard);
    let pid_s = pid.to_string();
    let ps = Command::new("/bin/ps").arg("-p").arg(&pid_s).output()?;
    let alive = String::from_utf8_lossy(&ps.stdout)
        .lines()
        .any(|l| l.split_whitespace().next() == Some(pid_s.as_str()));
    assert!(
        !alive,
        "orphan child pid {pid} still present after guard drop"
    );
    assert!(
        !partial.exists(),
        "partial file still present after guard drop"
    );
    Ok(())
}

#[test]
fn video_io_cancelled_encode_returns_cancelled_and_cleans_staging() -> Result<()> {
    let tmp = TempDir::new()?;
    let (_canon, roots) = tmp.allowed()?;
    let enc = VideoEncoder::new(64, 64, 16)?;
    let out = tmp.path.join("cancelled.mp4");
    let token = CancelToken::new();
    token.cancel();
    let res = enc.encode_mp4(&procedural_rgb(64, 64, 17), 17, &out, &roots, &token);
    assert!(
        matches!(res, Err(Error::Cancelled)),
        "cancelled token must yield Error::Cancelled"
    );
    assert!(!out.exists() && partial_files_in(&tmp.path).is_empty());
    Ok(())
}

#[test]
fn video_io_poster_and_thumbnail_png_written_and_decodable() -> Result<()> {
    let tmp = TempDir::new()?;
    let (_canon, roots) = tmp.allowed()?;
    let clip = encode_tiny_clip(&tmp.path, "poster src.mp4", 17)?;
    let poster = tmp.path.join("poster.png");
    let thumb = tmp.path.join("thumb.png");
    let (p, t) = save_poster_and_thumb(&clip, &poster, &thumb, 64, 64, &roots)?;
    assert!(p.is_file() && t.is_file());
    let pi = image::open(&p).unwrap().to_rgb8();
    let ti = image::open(&t).unwrap().to_rgb8();
    assert_eq!(pi.dimensions(), (64, 64));
    assert!(ti.width() > 0 && ti.width() <= 256 && ti.height() > 0);
    assert_eq!(
        rgb_frame_from_bytes(&[1, 2, 3], 64, 64)
            .unwrap_err()
            .category(),
        ErrorCategory::Validation
    );

    let p2 = tmp.path.join("from_frame_poster.png");
    let t2 = tmp.path.join("from_frame_thumb.png");
    write_poster_and_thumb_from_frame(&pi, &p2, &t2, &roots)?;
    assert!(p2.is_file() && t2.is_file());
    assert_eq!(
        write_rgb_png(&pi, &clip, &roots).unwrap_err().category(),
        ErrorCategory::Validation
    );
    Ok(())
}

#[test]
fn video_io_extract_frame_scale_dims_and_bounds() -> Result<()> {
    let tmp = TempDir::new()?;
    let (_canon, roots) = tmp.allowed()?;
    let clip = encode_tiny_clip(&tmp.path, "scale src.mp4", 17)?;
    let small = extract_frame(&clip, 4, 32, 16, &roots)?;
    assert_eq!(small.dimensions(), (32, 16));
    assert_eq!(
        extract_frame(&clip, 9999, 32, 32, &roots)
            .unwrap_err()
            .category(),
        ErrorCategory::Validation
    );
    Ok(())
}
