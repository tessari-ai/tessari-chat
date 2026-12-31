//! VAE decoder full-stack unit shape test and explicit offline G4 golden parity test.

use std::path::{Path, PathBuf};

use candle_core::{DType, Device, Tensor};
use serde_json::{json, Value};

use super::vae::{
    vae_decode_audio_normalize, ResidualUnit, ResidualUnitWeights, VaeBlockWeights, VaeDecoder,
};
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
        return Err(Error::validation("blob byte length not divisible by 4"));
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn pearson_rel(a: &[f32], b: &[f32]) -> Result<(f64, f64)> {
    if a.len() != b.len() || a.is_empty() {
        return Err(Error::validation("pearson vectors length mismatch"));
    }
    let n = a.len() as f64;
    let ma = a.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let mb = b.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let mut cov = 0.0f64;
    let mut va = 0.0f64;
    let mut vb = 0.0f64;
    let mut nd = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let (xf, yf) = (f64::from(x), f64::from(y));
        cov += (xf - ma) * (yf - mb);
        va += (xf - ma) * (xf - ma);
        vb += (yf - mb) * (yf - mb);
        nd += (xf - yf) * (xf - yf);
    }
    if va <= 1e-30 || vb <= 1e-30 {
        return Err(Error::validation("pearson zero variance input"));
    }
    Ok((cov / (va.sqrt() * vb.sqrt()), nd.sqrt() / vb.sqrt()))
}

#[test]
fn ace_step_step4_tiny_vae_decoder_stack_shape() {
    let dev = Device::Cpu;
    let unit = |c: usize, seed: u32| -> ResidualUnit {
        let fill = |n: usize, s: u32| {
            (0..n)
                .map(|k| ((k as u32 + s) % 17) as f32 * 0.02 - 0.15)
                .collect::<Vec<_>>()
        };
        let rw = ResidualUnitWeights {
            snake1_alpha: Tensor::from_vec(vec![0.1; c], c, &dev).unwrap(),
            snake1_beta: Tensor::from_vec(vec![0.1; c], c, &dev).unwrap(),
            conv1_w: Tensor::from_vec(fill(c * c * 7, seed), (c, c, 7), &dev).unwrap(),
            conv1_b: Tensor::zeros(c, DType::F32, &dev).unwrap(),
            snake2_alpha: Tensor::from_vec(vec![0.1; c], c, &dev).unwrap(),
            snake2_beta: Tensor::from_vec(vec![0.1; c], c, &dev).unwrap(),
            conv2_w: Tensor::from_vec(fill(c * c, seed + 1), (c, c, 1), &dev).unwrap(),
            conv2_b: Tensor::zeros(c, DType::F32, &dev).unwrap(),
        };
        ResidualUnit::from_weights(rw, 1).unwrap()
    };
    let c0 = 16usize;
    let block = |cin: usize, cout: usize, stride: usize, seed: u32| -> VaeBlockWeights {
        let wn_t_w = (0..cin * cout * stride * 2)
            .map(|k| ((k as u32 + seed) % 13) as f32 * 0.01 - 0.06)
            .collect::<Vec<_>>();
        VaeBlockWeights {
            snake0_a: Tensor::from_vec(vec![0.1; cin], cin, &dev).unwrap(),
            snake0_b: Tensor::from_vec(vec![0.1; cin], cin, &dev).unwrap(),
            conv_t_w: Tensor::from_vec(wn_t_w, (cin, cout, stride * 2), &dev).unwrap(),
            conv_t_b: Tensor::zeros(cout, DType::F32, &dev).unwrap(),
            stride,
            pad: stride.div_ceil(2),
            units: vec![unit(cout, seed + 5), unit(cout, seed + 6)],
        }
    };
    let conv0_w = Tensor::from_vec(vec![0.02f32; c0 * 64 * 7], (c0, 64, 7), &dev).unwrap();
    let conv7_w = Tensor::from_vec(vec![0.02f32; 2 * c0 * 7], (2, c0, 7), &dev).unwrap();
    let dec = VaeDecoder {
        device: dev.clone(),
        conv0_w,
        conv0_b: Tensor::zeros(c0, DType::F32, &dev).unwrap(),
        blocks: vec![
            block(c0, c0, 4, 11),
            block(c0, c0, 6, 23),
            block(c0, c0, 2, 31),
        ],
        snake6_a: Tensor::from_vec(vec![0.1; c0], c0, &dev).unwrap(),
        snake6_b: Tensor::from_vec(vec![0.1; c0], c0, &dev).unwrap(),
        conv7_w,
    };
    let lat = Tensor::from_vec(vec![0.3f32; 64 * 7], (1, 64, 7), &dev).unwrap();
    let raw = dec.decode_raw(&lat).unwrap();
    let expect_t = 7 * 4 * 6 * 2;
    assert_eq!(raw.dims(), &[1, 2, expect_t]);
    let w = dec.decode_waveform(&lat).unwrap();
    assert_eq!(w.dims(), &[1, 2, expect_t]);
    let norm_direct = vae_decode_audio_normalize(&raw).unwrap();
    let a = w.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    let b = norm_direct.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    assert!(a.iter().zip(b.iter()).all(|(x, y)| (x - y).abs() < 1e-6));
    assert!(a.iter().all(|v| v.is_finite()));
}

#[test]
#[ignore = "offline real-weight VAE decoder slice golden parity"]
fn ace_step_golden_vae_decode_slice() -> Result<()> {
    let blob_dir = PathBuf::from(EVIDENCE_DIR).join("w006_golden_blobs");
    let stxt = std::fs::read_to_string(Path::new(EVIDENCE_DIR).join("ace_step_spec.json"))
        .map_err(|e| Error::validation(format!("spec read: {e}")))?;
    let spec: Value =
        serde_json::from_str(&stxt).map_err(|e| Error::validation(format!("spec json: {e}")))?;
    let tests_arr = spec["goldens_and_thresholds"]["explicit_golden_tests"]
        .as_array()
        .ok_or_else(|| Error::validation("explicit_golden_tests missing"))?;
    let entry = tests_arr
        .iter()
        .find(|t| t["test_name"].as_str() == Some("ace_step_golden_vae_decode_slice"))
        .ok_or_else(|| Error::validation("vae spec entry missing"))?;
    let th = &entry["thresholds"];

    let dev = crate::metal_device(0)?;
    let source = SafetensorsSource::open(Path::new(AIO_PATH))?;
    let keys: std::collections::BTreeSet<String> = source
        .keys()
        .into_iter()
        .filter(|k| k.starts_with("vae.decoder."))
        .collect();
    if keys.len() != 182 {
        return Err(Error::WeightsInvalid {
            detail: format!("expected 182 vae.decoder keys, found {}", keys.len()),
        });
    }
    let mut trk = crate::weights::StrictLoadTracker::new(keys.clone(), keys);
    let vae = VaeDecoder::load_from_source(&source, &mut trk, &dev)?;
    trk.finish(&[])?;

    let lat_vals = read_blob(&blob_dir, "vae_in_latent.bin")?;
    if lat_vals.len() != 64 * 32 {
        return Err(Error::validation("vae_in_latent numel mismatch"));
    }
    let lat = Tensor::from_vec(lat_vals, (1, 64, 32), &dev)?;
    let raw = vae.decode_raw(&lat)?;
    let audio = vae.decode_waveform(&lat)?;

    let mut metrics = serde_json::Map::new();
    for (key, tens, blob_name) in [
        ("vae_raw_out", &raw, "vae_raw_out.bin"),
        ("vae_audio_wave", &audio, "vae_audio_wave.bin"),
    ] {
        let exp_shape = [1usize, 2, 61440];
        if tens.dims() != exp_shape {
            return Err(Error::conflict(format!(
                "{key} shape {:?} != {exp_shape:?}",
                tens.dims()
            )));
        }
        let flat = tens.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let ref_v = read_blob(&blob_dir, blob_name)?;
        let (p, rel) = pearson_rel(&flat, &ref_v)?;
        let p_min = th[key]["pearson_min"].as_f64().unwrap_or(0.98);
        let rel_max = th[key]["rel_l2_max"].as_f64().unwrap_or(0.05);
        if !(p >= p_min && rel <= rel_max) {
            return Err(Error::conflict(format!(
                "{key} parity failed: pearson={p} (min {p_min}), rel_l2={rel} (max {rel_max})"
            )));
        }
        metrics.insert(
            key.to_string(),
            json!({"pearson": p, "rel_l2": rel, "numel": flat.len()}),
        );
    }
    metrics.insert("all_thresholds_met".to_string(), json!(true));
    let out_path = Path::new(EVIDENCE_DIR).join("w006_golden_metrics_vae.json");
    let s = serde_json::to_string_pretty(&Value::Object(metrics))
        .map_err(|e| Error::validation(format!("ser metrics: {e}")))?;
    std::fs::write(&out_path, format!("{s}\n"))
        .map_err(|e| Error::validation(format!("write metrics: {e}")))?;
    Ok(())
}
