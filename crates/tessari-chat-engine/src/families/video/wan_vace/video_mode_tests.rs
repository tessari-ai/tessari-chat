//! VideoRequest defaults, validation and negative composition suffix tests.

use std::fs;

use super::cond::compose_vace_negative;
use super::spec::{validate_vace_request, VideoMode, VideoRequest};
use super::tests::{make_temp_dir, make_valid_request};
use crate::error::Result;

#[test]
fn vace_request_defaults_and_video_edit_sizes_divisible_by_32() -> Result<()> {
    let req = VideoRequest::default();
    assert_eq!(req.mode, VideoMode::EditVideo);
    assert_eq!(
        (req.width, req.height, req.frames, req.fps),
        (512, 512, 33, 16)
    );
    assert_eq!(req.steps, 16, "user default VACE steps must be 16");
    assert!(
        (req.cfg - 4.0).abs() < 1e-12,
        "user default VACE cfg must be 4.0"
    );
    assert!((req.shift - 3.0).abs() < 1e-12);
    assert!((req.strength - 1.0).abs() < 1e-12 && (req.vace_strength - 1.0).abs() < 1e-12);
    assert!(req.composition_variety);
    for (label, w, h) in crate::prompt::presets::VIDEO_EDIT_SIZES {
        assert_eq!(
            (w % 32, h % 32),
            (0, 0),
            "preset {label} dims {w}x{h} must be divisible by 32"
        );
    }
    Ok(())
}

#[test]
fn vace_validate_request_lattice_32_and_ref_path_rules() -> Result<()> {
    let dir = make_temp_dir("valid")?;
    let valid = make_valid_request(&dir.0)?;
    validate_vace_request(&valid)?;

    let mut bad_w = valid.clone();
    bad_w.width = 500;
    assert!(
        validate_vace_request(&bad_w).is_err(),
        "width 500 not div by 32 must fail"
    );
    let mut bad_h = valid.clone();
    bad_h.height = 500;
    assert!(validate_vace_request(&bad_h).is_err());
    let mut bad_f = valid.clone();
    bad_f.frames = 34;
    assert!(
        validate_vace_request(&bad_f).is_err(),
        "34 not 4k+1 must fail"
    );
    let mut bad_steps = valid.clone();
    bad_steps.steps = 0;
    assert!(validate_vace_request(&bad_steps).is_err());
    let mut bad_cfg = valid.clone();
    bad_cfg.cfg = 0.5;
    assert!(validate_vace_request(&bad_cfg).is_err());

    let mut ref_ok = valid.clone();
    let ref_p = dir.0.join("ref image 图片.png");
    fs::write(&ref_p, b"fake-ref-bytes")?;
    ref_ok.reference_image = Some(ref_p);
    validate_vace_request(&ref_ok)?;

    let mut ref_missing = valid.clone();
    ref_missing.reference_image = Some(dir.0.join("nonexistent_ref.png"));
    assert!(
        validate_vace_request(&ref_missing).is_err(),
        "missing ref image must fail"
    );

    let outside = make_temp_dir("outside")?;
    let mut bad_root = valid.clone();
    bad_root.allowed_roots = vec![outside.0.clone()];
    assert!(
        validate_vace_request(&bad_root).is_err(),
        "output outside allowed_roots must fail"
    );
    Ok(())
}

#[test]
fn vace_negative_suffix_rule_exact_strings() -> Result<()> {
    let suffix = crate::prompt::centered_negative_suffix(true);
    assert_eq!(suffix, "centered subject, symmetrical centered composition");
    let s1 = compose_vace_negative("", true, 4.0);
    assert_eq!(s1, suffix);
    let s2 = compose_vace_negative("blurry", true, 4.0);
    assert_eq!(s2, format!("blurry, {suffix}"));
    assert_eq!(
        s2.matches(suffix).count(),
        1,
        "suffix appended exactly once"
    );
    assert_eq!(compose_vace_negative("blurry", true, 1.0), "blurry");
    assert_eq!(compose_vace_negative("blurry", false, 4.0), "blurry");
    assert_eq!(compose_vace_negative("", false, 4.0), "");
    Ok(())
}
