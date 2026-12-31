//! Explicit offline real-weight parity goldens against pre-registered reference blobs.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use candle_core::DType;
use serde_json::{json, Value};

use super::condition::encode_condition_embeddings;
use super::keymap::{bucket_tracker_from_source, AioBucket};
use super::planner::{AudioCodePlanner, PlannerGenParams};
use super::sample::planner_cfg_logits;
use crate::error::{Error, Result};
use crate::nn::{qwen3_06b_config, qwen3_2b_config, Qwen3Model};
use crate::weights::SafetensorsSource;

const EVIDENCE_DIR: &str =
    "/opt/work/code/tessari-ai/.bgv/projects/tessari-chat/reports/goal-021-evidence";
const AIO_PATH: &str = "/Users/boogvar/.tessari.ai/tessari-chat/models/media/audio/music/ace_step_1.5_turbo_aio.safetensors";

fn read_blob(dir: &Path, name: &str) -> Result<Vec<f32>> {
    let bytes = std::fs::read(dir.join(name)).map_err(|e| Error::WeightsNotFound {
        name: format!("{name}: {e}"),
    })?;
    if bytes.len() % 4 != 0 {
        return Err(Error::validation(
            "golden blob byte length not divisible by 4",
        ));
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn cosine_and_rel_l2(a: &[f32], b: &[f32]) -> Result<(f64, f64)> {
    if a.len() != b.len() || a.is_empty() {
        return Err(Error::validation("golden vectors length mismatch"));
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut nd = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
        let d = xf - yf;
        nd += d * d;
    }
    if na <= 1e-30 || nb <= 1e-30 {
        return Err(Error::validation("golden vector zero norm"));
    }
    Ok((dot / (na.sqrt() * nb.sqrt()), nd.sqrt() / nb.sqrt()))
}

fn top5_indices(xs: &[f32]) -> BTreeSet<usize> {
    let mut idx: Vec<usize> = (0..xs.len()).collect();
    idx.sort_by(|&i, &j| xs[j].total_cmp(&xs[i]).then(i.cmp(&j)));
    idx.into_iter().take(5).collect()
}

fn top5_overlap(a: &[f32], b: &[f32]) -> usize {
    let sa = top5_indices(a);
    top5_indices(b).intersection(&sa).count()
}

fn json_usize_array(v: &Value) -> Result<Vec<usize>> {
    v.as_array()
        .ok_or_else(|| Error::validation("expected JSON array"))?
        .iter()
        .map(|x| {
            x.as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| Error::validation("expected u64 array item"))
        })
        .collect()
}

fn load_manifest_and_spec() -> Result<(Value, Value)> {
    let mtxt =
        std::fs::read_to_string(Path::new(EVIDENCE_DIR).join("w006_golden_blobs/manifest.json"))
            .map_err(|e| Error::validation(format!("read golden manifest: {e}")))?;
    let stxt = std::fs::read_to_string(Path::new(EVIDENCE_DIR).join("ace_step_spec.json"))
        .map_err(|e| Error::validation(format!("read ace_step_spec: {e}")))?;
    let man: Value = serde_json::from_str(&mtxt)
        .map_err(|e| Error::validation(format!("parse golden manifest: {e}")))?;
    let spec: Value = serde_json::from_str(&stxt)
        .map_err(|e| Error::validation(format!("parse ace_step_spec: {e}")))?;
    Ok((man, spec))
}

#[test]
#[ignore = "offline real-weight golden parity for condition encoder and planner"]
fn ace_step_golden_condition_and_planner() -> Result<()> {
    let (man, spec) = load_manifest_and_spec()?;
    let blob_dir = PathBuf::from(EVIDENCE_DIR).join("w006_golden_blobs");
    let g1 = &man["g1_condition_text"];
    let g2 = &man["g2_planner_step0"];
    let tests_arr = spec["goldens_and_thresholds"]["explicit_golden_tests"]
        .as_array()
        .ok_or_else(|| Error::validation("explicit_golden_tests missing"))?;
    let entry = tests_arr
        .iter()
        .find(|t| t["test_name"].as_str() == Some("ace_step_golden_condition_and_planner"))
        .ok_or_else(|| Error::validation("condition_and_planner spec entry missing"))?;
    let th = &entry["thresholds"];

    let dev = crate::metal_device(0)?;
    let source = SafetensorsSource::open(Path::new(AIO_PATH))?;
    let mut metrics = serde_json::Map::new();

    let ids06: Vec<u32> = g1["token_ids_qwen06"]
        .as_array()
        .ok_or_else(|| Error::validation("token_ids_qwen06 missing"))?
        .iter()
        .filter_map(|v| v.as_u64())
        .map(|v| u32::try_from(v).map_err(|_| Error::validation("token id u32 overflow")))
        .collect::<Result<Vec<_>>>()?;
    let ids_lyr: Vec<u32> = g1["token_ids_lyrics"]
        .as_array()
        .ok_or_else(|| Error::validation("token_ids_lyrics missing"))?
        .iter()
        .filter_map(|v| v.as_u64())
        .map(|v| u32::try_from(v).map_err(|_| Error::validation("token id u32 overflow")))
        .collect::<Result<Vec<_>>>()?;

    {
        let mut trk = bucket_tracker_from_source(&source, AioBucket::Qwen06b)?;
        let m06 = Qwen3Model::load_from_source(
            &source,
            &mut trk,
            "text_encoders.qwen3_06b.",
            qwen3_06b_config(),
            &dev,
        )?;
        trk.finish(&[])?;
        let (base_out, lyric_emb) = encode_condition_embeddings(&m06, &ids06, &ids_lyr)?;
        for (key, tens, blob_name) in [
            ("qwen06_base_out", &base_out, "qwen06_base_out.bin"),
            ("qwen06_lyric_hidden", &lyric_emb, "qwen06_lyric_hidden.bin"),
        ] {
            let exp_shape = json_usize_array(&th[key]["shape_exact"])?;
            if tens.dims() != exp_shape.as_slice() {
                return Err(Error::conflict(format!(
                    "{key} shape {:?} != {exp_shape:?}",
                    tens.dims()
                )));
            }
            let flat = tens.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let ref_v = read_blob(&blob_dir, blob_name)?;
            let (cos, rel) = cosine_and_rel_l2(&flat, &ref_v)?;
            let cos_min = th[key]["cosine_min"]
                .as_f64()
                .ok_or_else(|| Error::validation("cosine_min missing"))?;
            let rel_max = th[key]["rel_l2_max"]
                .as_f64()
                .ok_or_else(|| Error::validation("rel_l2_max missing"))?;
            if !(cos >= cos_min && rel <= rel_max) {
                return Err(Error::conflict(format!(
                    "{key} threshold failed: cos={cos} (min {cos_min}), rel_l2={rel} (max {rel_max})"
                )));
            }
            metrics.insert(
                key.to_string(),
                json!({"cosine": cos, "rel_l2": rel, "numel": flat.len()}),
            );
        }
    }

    let pos_ids: Vec<u32> = g2["lm_prompt_token_ids"]
        .as_array()
        .ok_or_else(|| Error::validation("lm_prompt_token_ids missing"))?
        .iter()
        .filter_map(|v| v.as_u64())
        .map(|v| u32::try_from(v).map_err(|_| Error::validation("token id u32 overflow")))
        .collect::<Result<Vec<_>>>()?;
    let neg_ids: Vec<u32> = g2["lm_prompt_negative_token_ids"]
        .as_array()
        .ok_or_else(|| Error::validation("lm_prompt_negative_token_ids missing"))?
        .iter()
        .filter_map(|v| v.as_u64())
        .map(|v| u32::try_from(v).map_err(|_| Error::validation("token id u32 overflow")))
        .collect::<Result<Vec<_>>>()?;
    let cfg_scale = g2["cfg_scale"]
        .as_f64()
        .ok_or_else(|| Error::validation("cfg_scale missing"))?;

    {
        let mut trk = bucket_tracker_from_source(&source, AioBucket::Qwen2b)?;
        let m2 = Qwen3Model::load_from_source(
            &source,
            &mut trk,
            "text_encoders.qwen3_2b.",
            qwen3_2b_config(),
            &dev,
        )?;
        trk.finish(&[])?;
        let planner = AudioCodePlanner::new(m2);
        let params = PlannerGenParams {
            cfg_scale,
            temperature: 0.85,
            top_p: 0.9,
            top_k: 50,
            min_p: 0.0,
            min_tokens: 50,
            max_tokens: 50,
            seed: 42,
        };
        let (cond, uncond_opt) = planner.prefill_audio_logits(&pos_ids, &neg_ids, &params)?;
        let uncond = uncond_opt.ok_or_else(|| Error::validation("uncond logits expected"))?;
        let cfg = planner_cfg_logits(&cond, Some(&uncond), cfg_scale)?;
        for (key, got, blob_name) in [
            (
                "qwen2_cond_audio_logits",
                &cond,
                "qwen2_cond_audio_logits.bin",
            ),
            (
                "qwen2_uncond_audio_logits",
                &uncond,
                "qwen2_uncond_audio_logits.bin",
            ),
            ("qwen2_cfg_1p5_logits", &cfg, "qwen2_cfg_1p5_logits.bin"),
        ] {
            let ref_v = read_blob(&blob_dir, blob_name)?;
            let (cos, _rel) = cosine_and_rel_l2(got, &ref_v)?;
            let ov = top5_overlap(got, &ref_v);
            let cos_min = th[key]["cosine_min"]
                .as_f64()
                .ok_or_else(|| Error::validation("logit cosine_min missing"))?;
            let ov_min = th[key]["top5_overlap_min"]
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| Error::validation("top5_overlap_min missing"))?;
            if !(cos >= cos_min && ov >= ov_min) {
                return Err(Error::conflict(format!(
                    "{key} threshold failed: cos={cos} (min {cos_min}), top5_overlap={ov} (min {ov_min})"
                )));
            }
            metrics.insert(
                key.to_string(),
                json!({"cosine": cos, "top5_overlap": ov, "got_top5": top5_indices(got), "ref_top5": top5_indices(&ref_v)}),
            );
        }
    }

    metrics.insert("all_thresholds_met".to_string(), json!(true));
    let out_path = Path::new(EVIDENCE_DIR).join("w006_golden_metrics_condition_planner.json");
    let s = serde_json::to_string_pretty(&Value::Object(metrics))
        .map_err(|e| Error::validation(format!("serialize metrics: {e}")))?;
    std::fs::write(&out_path, format!("{s}\n"))
        .map_err(|e| Error::validation(format!("write golden metrics: {e}")))?;
    Ok(())
}
