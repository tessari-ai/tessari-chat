//! Sidecar schema and sha256 consistency tests.

use std::fs;
use std::path::Path;

use super::cond::compose_vace_negative;
use super::spec::build_vace_sidecar_json;
use super::tests::{make_temp_dir, make_valid_request, REAL_VACE_GGUF};
use crate::error::{Error, Result};
use crate::media_io::sha256_file_hex;

#[test]
fn vace_sidecar_schema_fields_shas_and_elapsed_consistency() -> Result<()> {
    let dir = make_temp_dir("sidecar")?;
    let mut req = make_valid_request(&dir.0)?;
    let neg_eff = compose_vace_negative(&req.negative_prompt, req.composition_variety, req.cfg);
    let ref_file = dir.0.join("ref_input 图.png");
    fs::write(&ref_file, b"reference-image-bytes-123")?;
    req.reference_image = Some(ref_file.clone());
    let model_p = Path::new(REAL_VACE_GGUF);
    let vsha = "deadbeef00112233";

    let bytes = build_vace_sidecar_json(&req, model_p, &neg_eff, "libx264", vsha, 12345, 12345)?;
    let v: serde_json::Value = serde_json::from_slice(&bytes)
        .map_err(|e| Error::validation(format!("sidecar json: {e}")))?;
    let src_sha = sha256_file_hex(&req.source_video)?;
    let ref_sha = sha256_file_hex(&ref_file)?;
    assert_eq!(v["source_video_sha256"], serde_json::json!(src_sha));
    assert_eq!(v["ref_image_sha256"], serde_json::json!(ref_sha));
    assert_eq!(v["prompt"], serde_json::json!(req.prompt));
    assert_eq!(v["negative_prompt"], serde_json::json!(neg_eff));
    assert_eq!(v["negative_prompt_raw"], serde_json::json!("blurry"));
    assert_eq!(v["video_sha256"], serde_json::json!(vsha));
    assert_eq!(v["encoder"], serde_json::json!("libx264"));
    assert_eq!(v["steps"], serde_json::json!(16));
    assert_eq!(v["seed"], serde_json::json!(42));
    assert_eq!(v["scheduler"], serde_json::json!("normal"));
    assert_eq!(v["sampler"], serde_json::json!("uni_pc"));
    for k in [
        "width",
        "height",
        "frames",
        "fps",
        "cfg",
        "shift",
        "strength",
        "model",
        "licence",
        "model_attribution",
    ] {
        assert!(
            v.get(k)
                .and_then(|x| if x.is_null() { None } else { Some(()) })
                .is_some(),
            "sidecar missing non-null {k}"
        );
    }
    assert_eq!(v["elapsed_ms"], v["duration_ms"]);
    let el = v["elapsed"].as_f64().unwrap_or(0.0);
    assert!((el * 1000.0 - 12345.0).abs() <= 1.0);

    req.reference_image = None;
    let b2 = build_vace_sidecar_json(
        &req,
        model_p,
        &req.negative_prompt,
        "libx264",
        vsha,
        500,
        500,
    )?;
    let v2: serde_json::Value =
        serde_json::from_slice(&b2).map_err(|e| Error::validation(format!("json: {e}")))?;
    assert!(
        v2.get("ref_image_sha256").is_some(),
        "ref_image_sha256 key must be present"
    );
    assert!(
        v2["ref_image_sha256"].is_null(),
        "ref_image_sha256 must be JSON null when absent"
    );
    assert_eq!(v2["negative_composition_applied"], serde_json::json!(false));
    Ok(())
}
