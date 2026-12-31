//! Keymap unit tests and shared test directory/request helpers for Wan VACE.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::error::{Error, Result};
use crate::families::video::wan::WanDitConfig;
use crate::weights::gguf::GgufSource;

use super::keymap::{
    expected_vace_block_keys, expected_vace_gguf_shapes, validate_vace_gguf_keymap,
};
use super::spec::VideoRequest;

pub(crate) const REAL_VACE_GGUF: &str =
    "/Users/boogvar/.tessari.ai/tessari-chat/models/media/video/diffusion_models/Wan2.1_14B_VACE-Q4_K_M.gguf";

pub(crate) struct TempDirGuard(pub PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub(crate) fn make_temp_dir(tag: &str) -> Result<TempDirGuard> {
    let ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|e| Error::validation(format!("clock: {e}")))?
        .as_nanos();
    let p = std::env::temp_dir().join(format!("vace_ut_{tag}_{}_{ns}", std::process::id()));
    fs::create_dir_all(&p)?;
    Ok(TempDirGuard(p))
}

pub(crate) fn make_valid_request(dir: &Path) -> Result<VideoRequest> {
    let src = dir.join("src clip 测试.mp4");
    fs::write(&src, b"dummy-source-video-bytes")?;
    Ok(VideoRequest {
        prompt: "make the fox move faster".to_string(),
        negative_prompt: "blurry".to_string(),
        source_video: src,
        output_dir: dir.to_path_buf(),
        allowed_roots: vec![dir.to_path_buf()],
        file_stem: "edit_out".to_string(),
        ..VideoRequest::default()
    })
}

#[test]
fn vace_keymap_1331_real_header_and_shapes_strict() -> Result<()> {
    let cfg = WanDitConfig::wan_2_1_14b();
    let shapes = expected_vace_gguf_shapes(&cfg);
    assert_eq!(shapes.len(), 1331, "expected exact 1331 VACE GGUF keys");
    let src = GgufSource::open(REAL_VACE_GGUF)?;
    let keys = src.keys();
    assert_eq!(keys.len(), 1331);
    let (exp, src_set) = validate_vace_gguf_keymap(&keys, &cfg)?;
    assert_eq!(exp.len(), 1331);
    assert_eq!(src_set.len(), 1331);
    for (k, want) in &shapes {
        let got = src.directory().tensor_info(k)?.shape.clone();
        assert_eq!(&got, want, "logical GGUF shape mismatch at {k}");
    }
    Ok(())
}

#[test]
fn vace_keymap_per_block_31_and_29_exact() -> Result<()> {
    for j in 0..8usize {
        let keys = expected_vace_block_keys(j)?;
        let want = if j == 0 { 31 } else { 29 };
        assert_eq!(keys.len(), want, "vace_blocks.{j} key count");
        let p = format!("vace_blocks.{j}");
        assert!(keys.contains(&format!("{p}.after_proj.weight")));
        assert!(keys.contains(&format!("{p}.after_proj.bias")));
        let has_before = keys.contains(&format!("{p}.before_proj.weight"))
            && keys.contains(&format!("{p}.before_proj.bias"));
        assert_eq!(has_before, j == 0, "before_proj only on vace_blocks.0");
    }
    assert!(expected_vace_block_keys(8).is_err());
    Ok(())
}

#[test]
fn vace_keymap_strict_preflight_rejects_missing_and_extra() -> Result<()> {
    let cfg = WanDitConfig::wan_2_1_14b();
    let keys: Vec<String> = expected_vace_gguf_shapes(&cfg).keys().cloned().collect();
    assert_eq!(keys.len(), 1331);
    let (e, s) = validate_vace_gguf_keymap(&keys, &cfg)?;
    assert_eq!((e.len(), s.len()), (1331, 1331));
    let mut missing = keys.clone();
    missing.pop();
    assert!(
        validate_vace_gguf_keymap(&missing, &cfg).is_err(),
        "1330 keys missing must fail"
    );
    let mut extra = keys.clone();
    extra.push("vace_blocks.0.bogus_extra".to_string());
    assert!(
        validate_vace_gguf_keymap(&extra, &cfg).is_err(),
        "extra key must fail"
    );
    Ok(())
}
