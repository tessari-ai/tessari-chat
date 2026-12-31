//! Explicit DiT step golden parity against pre-registered reference blobs plus tiny DiT decoder shape test.

use std::path::{Path, PathBuf};

use candle_core::{DType, Device, Tensor};
use serde_json::{json, Value};

use super::blocks::{AceAttnWeights, DiTLayer, DiTLayerWeights};
use super::decoder::{DitDecoderCore, LinearBias};
use super::dit::AceStepConditionModel;
use super::keymap::{multi_bucket_tracker, AioBucket};
use crate::error::{Error, Result};
use crate::weights::SafetensorsSource;

const EVIDENCE_DIR: &str =
    "/opt/work/code/tessari-ai/.bgv/projects/tessari-chat/reports/goal-021-evidence";
const AIO_PATH: &str = "/Users/boogvar/.tessari.ai/tessari-chat/models/media/audio/music/ace_step_1.5_turbo_aio.safetensors";

fn read_blob(dir: &Path, name: &str) -> Result<Vec<f32>> {
    let bytes = std::fs::read(dir.join(name)).map_err(|e| Error::WeightsNotFound {
        name: format!("{name}: {e}"),
    })?;
    if bytes.len() % 4 != 0 {
        return Err(Error::validation("golden blob length not multiple of 4"));
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn cosine_rel(a: &[f32], b: &[f32]) -> (f64, f64) {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut nd = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let (xf, yf) = (f64::from(x), f64::from(y));
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
        nd += (xf - yf) * (xf - yf);
    }
    (dot / (na.sqrt() * nb.sqrt()), nd.sqrt() / nb.sqrt())
}

#[test]
#[ignore = "offline real-weight DiT step golden parity"]
fn ace_step_golden_dit_step() -> Result<()> {
    let blob_dir = PathBuf::from(EVIDENCE_DIR).join("w006_golden_blobs");
    let mtxt =
        std::fs::read_to_string(Path::new(EVIDENCE_DIR).join("w006_golden_blobs/manifest.json"))
            .map_err(|e| Error::validation(format!("manifest read: {e}")))?;
    let stxt = std::fs::read_to_string(Path::new(EVIDENCE_DIR).join("ace_step_spec.json"))
        .map_err(|e| Error::validation(format!("spec read: {e}")))?;
    let man: Value = serde_json::from_str(&mtxt)
        .map_err(|e| Error::validation(format!("manifest json: {e}")))?;
    let spec: Value =
        serde_json::from_str(&stxt).map_err(|e| Error::validation(format!("spec json: {e}")))?;
    let g3 = &man["g3_dit_step"];
    let tests_arr = spec["goldens_and_thresholds"]["explicit_golden_tests"]
        .as_array()
        .ok_or_else(|| Error::validation("explicit_golden_tests missing"))?;
    let entry = tests_arr
        .iter()
        .find(|t| t["test_name"].as_str() == Some("ace_step_golden_dit_step"))
        .ok_or_else(|| Error::validation("dit spec entry missing"))?;
    let th = &entry["thresholds"];

    let dev = crate::metal_device(0)?;
    let source = SafetensorsSource::open(Path::new(AIO_PATH))?;
    let buckets = [
        AioBucket::DitDecoder,
        AioBucket::DitConditionEncoder,
        AioBucket::DitAudioTokenizer,
        AioBucket::DitAudioDetokenizer,
        AioBucket::DitNullCondition,
    ];
    let mut trk = multi_bucket_tracker(&source, &buckets)?;
    let model = AceStepConditionModel::load_from_source(&source, &mut trk, &dev)?;
    trk.finish(&[])?;

    let l = g3["length_latent"]
        .as_u64()
        .and_then(|v| usize::try_from(v).ok())
        .ok_or_else(|| Error::validation("length_latent missing"))?;
    let ctx = Tensor::from_vec(
        read_blob(&blob_dir, "qwen06_base_out.bin")?,
        (1, 68, 1024),
        &dev,
    )?;
    let lyr = Tensor::from_vec(
        read_blob(&blob_dir, "qwen06_lyric_hidden.bin")?,
        (1, 32, 1024),
        &dev,
    )?;
    let x = Tensor::from_vec(read_blob(&blob_dir, "dit_in_x.bin")?, (1, 64, l), &dev)?;
    let refer = Tensor::from_vec(read_blob(&blob_dir, "dit_in_refer.bin")?, (1, 64, l), &dev)?;
    let t_val: f32 = num_traits::ToPrimitive::to_f32(
        &g3["timestep_sigma0"]
            .as_f64()
            .ok_or_else(|| Error::validation("timestep_sigma0 missing"))?,
    )
    .ok_or_else(|| Error::validation("timestep f32 conversion"))?;

    let mut metrics = serde_json::Map::new();
    for (codes_field, out_key, blob_fallback) in [
        ("codes_a", "dit_out_a", "dit_out_a.bin"),
        ("codes_b", "dit_out_b", "dit_out_b.bin"),
    ] {
        let codes: Vec<u32> = g3[codes_field]
            .as_array()
            .ok_or_else(|| Error::validation("codes array missing"))?
            .iter()
            .filter_map(|v| v.as_u64())
            .map(|v| u32::try_from(v).map_err(|_| Error::validation("code u32")))
            .collect::<Result<Vec<_>>>()?;
        let t_c = codes.len();
        let codes_t = Tensor::from_vec(codes, (1, t_c), &dev)?;
        let out = model.forward_velocity(&super::dit::DitStepInput {
            x: &x,
            timestep: t_val,
            context: &ctx,
            lyric_embed: &lyr,
            refer_audio: &refer,
            audio_codes: &codes_t,
            replace_with_null: false,
        })?;
        let exp_shape = [1usize, 64, l];
        if out.dims() != exp_shape {
            return Err(Error::conflict(format!(
                "{out_key} shape {:?} != {exp_shape:?}",
                out.dims()
            )));
        }
        let flat = out.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let ref_v = read_blob(&blob_dir, blob_fallback)?;
        let (cos, rel) = cosine_rel(&flat, &ref_v);
        let cos_min = th[out_key]["cosine_min"].as_f64().unwrap_or(0.99);
        let rel_max = th[out_key]["rel_l2_max"].as_f64().unwrap_or(0.05);
        if !(cos >= cos_min && rel <= rel_max) {
            return Err(Error::conflict(format!(
                "{out_key} parity failed: cos={cos} (min {cos_min}), rel_l2={rel} (max {rel_max})"
            )));
        }
        metrics.insert(
            out_key.to_string(),
            json!({"cosine": cos, "rel_l2": rel, "numel": flat.len()}),
        );
    }
    metrics.insert("all_thresholds_met".to_string(), json!(true));
    let out_path = Path::new(EVIDENCE_DIR).join("w006_golden_metrics_dit.json");
    let s = serde_json::to_string_pretty(&Value::Object(metrics))
        .map_err(|e| Error::validation(format!("ser metrics: {e}")))?;
    std::fs::write(&out_path, format!("{s}\n"))
        .map_err(|e| Error::validation(format!("write metrics: {e}")))?;
    Ok(())
}

fn det_t(shape: (usize, usize), seed: u32, dev: &Device) -> Tensor {
    let n = shape.0 * shape.1;
    let vals: Vec<f32> = (0..n)
        .map(|k| {
            let iu = u32::try_from(k).unwrap_or(0);
            (iu.wrapping_mul(37).wrapping_add(seed * 13) % 101) as f32 / 200.0 - 0.25
        })
        .collect();
    Tensor::from_vec(vals, shape, dev).unwrap()
}

#[test]
fn ace_step_step4_tiny_dit_decoder_parts_odd_length() {
    let dev = Device::Cpu;

    let make_lb = |o: usize, i: usize, s: u32| -> LinearBias {
        LinearBias {
            w: det_t((o, i), s, &dev),
            b: Tensor::zeros(o, DType::F32, &dev).unwrap(),
        }
    };
    let mk_attn = |s: u32| -> AceAttnWeights {
        AceAttnWeights {
            q_w: det_t((32, 32), s, &dev),
            k_w: det_t((16, 32), s + 1, &dev),
            v_w: det_t((16, 32), s + 2, &dev),
            o_w: det_t((32, 32), s + 3, &dev),
            q_norm: Tensor::ones(8, DType::F32, &dev).unwrap(),
            k_norm: Tensor::ones(8, DType::F32, &dev).unwrap(),
        }
    };
    let mut layers = Vec::new();
    for i in 0..4usize {
        let s = 10 + u32::try_from(i).unwrap_or(0) * 20;
        let w = DiTLayerWeights {
            scale_shift_table: Tensor::zeros((1, 6, 32), DType::F32, &dev).unwrap(),
            self_norm: Tensor::ones(32, DType::F32, &dev).unwrap(),
            cross_norm: Tensor::ones(32, DType::F32, &dev).unwrap(),
            mlp_norm: Tensor::ones(32, DType::F32, &dev).unwrap(),
            self_attn: mk_attn(s),
            cross_attn: mk_attn(s + 10),
            gate_w: det_t((48, 32), s + 2, &dev),
            up_w: det_t((48, 32), s + 3, &dev),
            down_w: det_t((32, 48), s + 4, &dev),
        };
        layers.push(
            DiTLayer::from_weights(w, 4, 2, if i % 2 == 0 { Some(2) } else { None }).unwrap(),
        );
    }
    let core = DitDecoderCore {
        layers,
        cond: make_lb(32, 32, 201),
        norm_out_w: Tensor::ones(32, DType::F32, &dev).unwrap(),
        proj_in: LinearBias {
            w: Tensor::from_vec(vec![0.05f32; 32 * 192 * 2], (32, 192, 2), &dev).unwrap(),
            b: Tensor::zeros(32, DType::F32, &dev).unwrap(),
        },
        proj_out: LinearBias {
            w: Tensor::from_vec(vec![0.03f32; 32 * 64 * 2], (32, 64, 2), &dev).unwrap(),
            b: Tensor::zeros(64, DType::F32, &dev).unwrap(),
        },
        final_sst: Tensor::zeros((1, 2, 32), DType::F32, &dev).unwrap(),
        time_l1: make_lb(32, 256, 301),
        time_l2: make_lb(32, 32, 302),
        time_proj: make_lb(192, 32, 303),
        timer_l1: make_lb(32, 256, 304),
        timer_l2: make_lb(32, 32, 305),
        timer_proj: make_lb(192, 32, 306),
    };
    let x = Tensor::from_vec(vec![0.2f32; 64 * 5], (1, 64, 5), &dev).unwrap();
    let ctx_lat = Tensor::from_vec(vec![0.1f32; 128 * 5], (1, 5, 128), &dev).unwrap();
    let enc = Tensor::from_vec(vec![0.05f32; 7 * 32], (1, 7, 32), &dev).unwrap();
    let out = core
        .forward_velocity_parts(&x, 0.75, &ctx_lat, &enc)
        .unwrap();
    assert_eq!(out.dims(), &[1, 64, 5]);
    let vals = out.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    assert!(vals.iter().all(|v| v.is_finite()));
}
