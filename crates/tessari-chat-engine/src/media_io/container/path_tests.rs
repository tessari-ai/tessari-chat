//! Path root confinement, symlink, protocol and SSRF tests (validation before any spawn).

use std::fs;
use std::path::{Path, PathBuf};

use super::argv::build_ffprobe_argv;
use super::decode::{decode_video_rgb, extract_frame};
use super::probe::probe_video;
use super::tests::TempDir;
use super::validate::{validate_local_input_path, validate_local_output_path};
use crate::cancel::CancelToken;
use crate::error::{ErrorCategory, Result};

#[test]
fn video_io_protocol_schemes_rejected_with_zero_spawns() -> Result<()> {
    let tmp = TempDir::new()?;
    let (_, roots) = tmp.allowed()?;
    for bad in [
        "http://127.0.0.1:8188/x",
        "https://h/x",
        "rtsp://h/x",
        "ftp://h/x",
        "custom://x",
        "file:///etc/hosts",
        "pipe:0",
        "concat:a|b",
    ] {
        let p = Path::new(bad);
        let mut spawn_calls = 0usize;
        let r: Result<PathBuf> = (|| {
            let ok = validate_local_input_path(p, &roots)?;
            spawn_calls += 1;
            Ok(ok)
        })();
        assert_eq!(
            r.unwrap_err().category(),
            ErrorCategory::Validation,
            "must reject {bad}"
        );
        assert_eq!(spawn_calls, 0, "spawn closure ran for {bad}");
        assert_eq!(
            build_ffprobe_argv(p).unwrap_err().category(),
            ErrorCategory::Validation
        );
    }
    Ok(())
}

#[test]
fn video_io_ssrf_strings_refused_by_public_apis_before_network() -> Result<()> {
    let tmp = TempDir::new()?;
    let (_, roots) = tmp.allowed()?;
    let t0 = std::time::Instant::now();
    let e1 = probe_video(Path::new("http://127.0.0.1:8188/prompt"), &roots).unwrap_err();
    assert_eq!(e1.category(), ErrorCategory::Validation);
    assert!(
        matches!(decode_video_rgb(Path::new("https://127.0.0.1/a"), 32, 32, 5, &roots, &CancelToken::new()), Err(ref e) if e.category() == ErrorCategory::Validation)
    );
    assert!(
        matches!(extract_frame(Path::new("rtsp://127.0.0.1/s"), 0, 32, 32, &roots), Err(ref e) if e.category() == ErrorCategory::Validation)
    );
    assert!(t0.elapsed() < std::time::Duration::from_secs(2));
    Ok(())
}

#[test]
fn video_io_traversal_outside_roots_and_non_regular_rejected() -> Result<()> {
    let tmp = TempDir::new()?;
    let root_a = tmp.path.join("inside");
    let root_b = tmp.path.join("outside");
    fs::create_dir_all(&root_a)?;
    fs::create_dir_all(&root_b)?;
    let outside_file = root_b.join("secret.mp4");
    fs::write(&outside_file, b"data")?;
    let allowed = vec![fs::canonicalize(&root_a)?];
    assert_eq!(
        validate_local_input_path(&root_a.join("../outside/secret.mp4"), &allowed)
            .unwrap_err()
            .category(),
        ErrorCategory::Validation
    );
    assert_eq!(
        validate_local_input_path(&outside_file, &allowed)
            .unwrap_err()
            .category(),
        ErrorCategory::Validation
    );
    assert_eq!(
        validate_local_input_path(&root_a, &allowed)
            .unwrap_err()
            .category(),
        ErrorCategory::Validation
    );
    assert_eq!(
        validate_local_input_path(&outside_file, &[])
            .unwrap_err()
            .category(),
        ErrorCategory::Validation
    );
    assert!(validate_local_input_path(&outside_file, &[fs::canonicalize(&root_b)?]).is_ok());
    Ok(())
}

#[test]
fn video_io_symlink_escape_and_output_collision_refused() -> Result<()> {
    let tmp = TempDir::new()?;
    let dir_a = tmp.path.join("a");
    let dir_b = tmp.path.join("b");
    fs::create_dir_all(&dir_a)?;
    fs::create_dir_all(&dir_b)?;
    let outside_file = dir_b.join("real.mp4");
    fs::write(&outside_file, b"x")?;
    let link = dir_a.join("link.mp4");
    std::os::unix::fs::symlink(&outside_file, &link)?;
    let roots_a = vec![fs::canonicalize(&dir_a)?];
    assert_eq!(
        validate_local_input_path(&link, &roots_a)
            .unwrap_err()
            .category(),
        ErrorCategory::Validation
    );
    let out_collide = dir_a.join("same.mp4");
    fs::write(&out_collide, b"y")?;
    assert_eq!(
        validate_local_output_path(&out_collide, Some(&out_collide), &roots_a)
            .unwrap_err()
            .category(),
        ErrorCategory::Validation
    );
    assert_eq!(
        validate_local_output_path(&dir_a.join("../b/esc.mp4"), None, &roots_a)
            .unwrap_err()
            .category(),
        ErrorCategory::Validation
    );
    assert_eq!(
        validate_local_output_path(&link, None, &roots_a)
            .unwrap_err()
            .category(),
        ErrorCategory::Validation
    );
    Ok(())
}

#[test]
fn video_io_unicode_canonical_input_path_roundtrip() -> Result<()> {
    let tmp = TempDir::new()?;
    let dir = tmp.path.join("папка видео");
    fs::create_dir_all(&dir)?;
    let clip = dir.join("клип ü.mp4");
    fs::write(&clip, b"bytes")?;
    let roots = tmp.allowed()?.1;
    let got = validate_local_input_path(&clip, &roots)?;
    assert_eq!(got, fs::canonicalize(&clip)?);
    Ok(())
}

#[test]
fn video_io_extract_frame_budget_and_decode_lattice_pre_spawn_errors() -> Result<()> {
    let tmp = TempDir::new()?;
    let (_, roots) = tmp.allowed()?;
    assert_eq!(
        extract_frame(Path::new("x.mp4"), 0, 100_000, 100_000, &roots)
            .unwrap_err()
            .category(),
        ErrorCategory::Validation
    );
    assert_eq!(
        decode_video_rgb(
            Path::new("x.mp4"),
            5000,
            5000,
            33,
            &roots,
            &CancelToken::new()
        )
        .unwrap_err()
        .category(),
        ErrorCategory::Validation
    );
    assert_eq!(
        decode_video_rgb(Path::new("x.mp4"), 32, 32, 16, &roots, &CancelToken::new())
            .unwrap_err()
            .category(),
        ErrorCategory::Validation
    );
    Ok(())
}
