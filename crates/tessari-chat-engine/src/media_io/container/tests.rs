//! Pure argv builder, budget, JSON parser and encoder parser tests (no child spawn).

use std::ffi::{OsStr, OsString};
use std::fs;
use std::path::{Path, PathBuf};

use super::argv::{
    build_ffmpeg_decode_argv, build_ffmpeg_encode_mp4_argv, build_ffmpeg_encode_webm_argv,
    build_ffmpeg_extract_frame_argv, build_ffprobe_argv, Mp4Codec, DEFAULT_MAX_RAW_BYTES,
};
use super::encode::EncoderAvailability;
use super::encode::{choose_mp4_codec, parse_encoders_output, VideoEncoder};
use super::probe::{parse_frame_rate, parse_probe_json};
use super::validate::{checked_raw_budget, checked_raw_frame_bytes, validate_lattice_frames};
use crate::error::{ErrorCategory, Result};

pub(crate) struct TempDir {
    pub(crate) path: PathBuf,
}

impl TempDir {
    pub(crate) fn new() -> Result<Self> {
        let name = format!("tessari-w007-container-{}", uuid::Uuid::new_v4());
        let path = std::env::temp_dir().join(name);
        fs::create_dir_all(&path)?;
        Ok(Self { path })
    }

    pub(crate) fn allowed(&self) -> Result<(PathBuf, Vec<PathBuf>)> {
        let root = fs::canonicalize(&self.path)?;
        Ok((root.clone(), vec![root]))
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

pub(crate) fn procedural_rgb(w: u32, h: u32, frames: u32) -> Vec<u8> {
    let wu = usize::try_from(w).unwrap_or(1);
    let hu = usize::try_from(h).unwrap_or(1);
    let fu = usize::try_from(frames).unwrap_or(1);
    let mut out = Vec::with_capacity(wu * hu * fu * 3);
    for f in 0..frames {
        let shift = (f * 3) % w.saturating_sub(8).max(1);
        for y in 0..h {
            for x in 0..w {
                let inside = x >= shift && x < shift.saturating_add(8).min(w) && y < h / 2;
                let base = if inside { 250u32 } else { 20 + (y % 16) };
                let v = u8::try_from(base).unwrap_or(0);
                out.extend_from_slice(&[v, v / 2, u8::MAX.saturating_sub(v)]);
            }
        }
    }
    out
}

pub(crate) fn mean_abs_diff(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len());
    let sum: u64 = a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| u64::from(x.abs_diff(*y)))
        .sum();
    sum as f64 / a.len().max(1) as f64
}

#[test]
fn video_io_exact_probe_argv_golden_and_no_shell_tokens() -> Result<()> {
    let p = Path::new("/tmp/clip.mp4");
    let got = build_ffprobe_argv(p)?;
    let want: Vec<OsString> = [
        "-v",
        "error",
        "-protocol_whitelist",
        "file",
        "-count_frames",
        "-show_entries",
        "stream=width,height,avg_frame_rate,nb_read_frames,r_frame_rate",
        "-of",
        "json",
    ]
    .into_iter()
    .map(OsString::from)
    .chain(std::iter::once(p.as_os_str().to_os_string()))
    .collect();
    assert_eq!(got, want);

    let o_mp4 = Path::new("/tmp/o.mp4");
    let mp4 = build_ffmpeg_encode_mp4_argv(o_mp4, 64, 64, 16, 17, Mp4Codec::Libx264)?;
    let webm = build_ffmpeg_encode_webm_argv(Path::new("/tmp/o.webm"), 64, 64, 16, 17)?;
    assert!(mp4.windows(2).any(|w| w[0] == "-c:v" && w[1] == "libx264"));
    assert!(mp4
        .windows(2)
        .any(|w| w[0] == "-protocol_whitelist" && w[1] == "file,pipe"));
    assert!(webm
        .windows(2)
        .any(|w| w[0] == "-c:v" && w[1] == "libvpx-vp9"));
    for args in [&mp4, &webm] {
        assert!(!args.iter().any(|a| matches!(
            a.to_str(),
            Some("-c" | "sh" | "bash" | "cmd" | ";" | "|" | "&")
        )));
    }
    Ok(())
}

#[test]
fn video_io_budget_checked_mul_cap_and_lattice_validation() -> Result<()> {
    assert_eq!(checked_raw_frame_bytes(64, 64)?, 64 * 64 * 3);
    assert_eq!(
        checked_raw_budget(64, 64, 33, DEFAULT_MAX_RAW_BYTES)?,
        64 * 64 * 3 * 33
    );
    for bad in [
        checked_raw_budget(100_000, 100_000, 1, DEFAULT_MAX_RAW_BYTES),
        checked_raw_budget(u32::MAX, u32::MAX, u32::MAX, DEFAULT_MAX_RAW_BYTES),
        checked_raw_frame_bytes(0, 64),
    ] {
        assert_eq!(bad.unwrap_err().category(), ErrorCategory::Validation);
    }
    for ok in [1, 5, 33, 49, 81] {
        assert_eq!(validate_lattice_frames(ok)?, ok);
    }
    for bad in [0, 2, 4, 16, 32, 34] {
        let e = validate_lattice_frames(bad).unwrap_err();
        assert_eq!(
            e.category(),
            ErrorCategory::Validation,
            "frame {bad} must fail 4k+1"
        );
    }
    Ok(())
}

#[test]
fn video_io_probe_json_rational_parse_and_negative_cases() -> Result<()> {
    let j = r#"{"streams":[{"width":64,"height":48,"r_frame_rate":"16/1","avg_frame_rate":"16/1","nb_read_frames":"33"}]}"#;
    let p = parse_probe_json(j)?;
    assert_eq!((p.width, p.height, p.nb_read_frames), (64, 48, 33));
    assert!((p.fps - 16.0).abs() < 1e-9);
    assert!((parse_frame_rate("30000/1001")? - 29.97002997).abs() < 1e-5);
    for bad in ["16/0", "0/0", "abc", "16", "-16/1"] {
        assert_eq!(
            parse_frame_rate(bad).unwrap_err().category(),
            ErrorCategory::Validation
        );
    }
    assert_eq!(
        parse_probe_json(r#"{"streams":[]}"#)
            .unwrap_err()
            .category(),
        ErrorCategory::Validation
    );
    assert_eq!(
        parse_probe_json("not json").unwrap_err().category(),
        ErrorCategory::Validation
    );
    Ok(())
}

#[test]
fn video_io_encoder_availability_parse_and_fallback_choice() -> Result<()> {
    let txt = " V..... libx264 libx264 H.264\n V..... mpeg4 MPEG-4\n V....S libvpx-vp9 VP9\n";
    let avail = parse_encoders_output(txt);
    assert_eq!(
        avail,
        EncoderAvailability {
            libx264: true,
            mpeg4: true,
            libvpx_vp9: true
        }
    );
    let only_mp4 = parse_encoders_output(" V..... mpeg4 x\n");
    assert_eq!(choose_mp4_codec(&only_mp4)?, Mp4Codec::Mpeg4);
    assert_eq!(choose_mp4_codec(&avail)?, Mp4Codec::Libx264);
    let none = EncoderAvailability {
        libx264: false,
        mpeg4: false,
        libvpx_vp9: false,
    };
    assert!(choose_mp4_codec(&none).is_err());
    assert!(!parse_encoders_output(" V..... libx264_missing only\n").libx264);
    Ok(())
}

#[test]
fn video_io_encoder_constructor_rejects_bad_dims_and_fps() -> Result<()> {
    assert!(VideoEncoder::new(0, 64, 16).is_err());
    assert!(VideoEncoder::new(63, 64, 16).is_err());
    assert!(VideoEncoder::new(64, 64, 0).is_err());
    assert_eq!(
        VideoEncoder::new(64, 64, 999).unwrap_err().category(),
        ErrorCategory::Validation
    );
    Ok(())
}

#[test]
fn video_io_build_ffmpeg_decode_and_extract_argv_control_arm() -> Result<()> {
    let p = Path::new("/tmp/in.mp4");
    let dec = build_ffmpeg_decode_argv(p, 32, 32, 33)?;
    assert!(dec
        .windows(2)
        .any(|w| w[0] == "-vf" && w[1] == "scale=32:32:flags=bilinear"));
    assert!(dec.windows(2).any(|w| w[0] == "-frames:v" && w[1] == "33"));
    assert!(dec
        .windows(2)
        .any(|w| w[0] == "-protocol_whitelist" && w[1] == "file"));
    let ex = build_ffmpeg_extract_frame_argv(p, 32, 32, 5)?;
    let filter = ex
        .iter()
        .filter_map(|a| a.to_str())
        .find(|s| s.starts_with("select="))
        .unwrap_or("");
    assert!(
        filter.contains("eq(n\\,5)"),
        "select filter missing index: {filter}"
    );
    assert_eq!(
        build_ffmpeg_decode_argv(p, 32, 32, 16)
            .unwrap_err()
            .category(),
        ErrorCategory::Validation
    );
    Ok(())
}

#[test]
fn video_io_unicode_argv_elements_and_command_args_match() -> Result<()> {
    let clip = Path::new("/tmp/папка видео/клип ü.mp4");
    let dec = build_ffmpeg_decode_argv(clip, 64, 64, 33)?;
    assert!(dec
        .windows(2)
        .any(|w| w[0] == OsStr::new("-i") && w[1] == clip.as_os_str()));
    assert_eq!(
        dec.iter()
            .filter(|a| a.as_os_str() == clip.as_os_str())
            .count(),
        1
    );
    assert!(!dec.iter().any(|a| a.to_string_lossy().starts_with('"')));
    let mut cmd = super::runner::ffmpeg_command();
    cmd.args(&dec);
    let from_cmd: Vec<OsString> = cmd.get_args().map(|s| s.to_os_string()).collect();
    assert_eq!(from_cmd, dec);
    Ok(())
}
