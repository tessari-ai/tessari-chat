//! Local-weight ignored golden tests for S3Gen estimator, Euler flow and HiFT vocoder.

use std::path::PathBuf;

use candle_core::{Device, Tensor};
use serde::Deserialize;

use super::super::conds::DefaultConditionals;
use super::super::vocoder::HiftVocoder;
use super::FlowModel;
use crate::cancel::CancelToken;

#[derive(Deserialize)]
struct Manifest {
    t_span_values: Vec<f32>,
    inference_cfg_rate: f32,
}

fn blobs_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(3)
        .expect("repo root")
        .join(".bgv/projects/tessari-chat/reports/goal-021-evidence/w005_golden_blobs")
}

fn snapshot_dir() -> PathBuf {
    let s = std::env::var("TCH_CHATTERBOX_SNAPSHOT").unwrap_or_else(|_| {
        "/Users/boogvar/.cache/huggingface/hub/models--ResembleAI--chatterbox/snapshots/5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18".to_string()
    });
    PathBuf::from(s)
}

fn manifest() -> Manifest {
    serde_json::from_str(include_str!(
        "../fixtures/flow_vocoder_golden_manifest.json"
    ))
    .expect("manifest json")
}

fn f32_vec(name: &str) -> Vec<f32> {
    let b = std::fs::read(blobs_dir().join(name)).expect("read blob");
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut d, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        d += f64::from(x) * f64::from(y);
        na += f64::from(x) * f64::from(x);
        nb += f64::from(y) * f64::from(y);
    }
    d / (na * nb).sqrt().max(1e-30)
}

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let (mut dd, mut nn) = (0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        dd += f64::from(x - y) * f64::from(x - y);
        nn += f64::from(y) * f64::from(y);
    }
    dd.sqrt() / nn.sqrt().max(1e-30)
}

fn tensor3(
    data: Vec<f32>,
    dims: (usize, usize, usize),
    dev: &Device,
) -> candle_core::Result<Tensor> {
    Tensor::from_vec(data, dims, dev)
}

#[test]
#[ignore = "requires local s3gen.pt and exported golden blobs (CPU F32)"]
fn chatterbox_s3gen_flow_and_vocoder_golden_tests() -> crate::error::Result<()> {
    let m = manifest();
    let dev = Device::Cpu;
    let flow = FlowModel::load_from_s3gen_pt(snapshot_dir().join("s3gen.pt"), &dev)?;
    assert_eq!(flow.loaded_flow_count(), 1121, "strict flow loaded count");

    let x = tensor3(f32_vec("flow_x_init.bin"), (1, 80, 274), &dev)?;
    let mu = tensor3(f32_vec("flow_mu.bin"), (1, 80, 274), &dev)?;
    let cond = tensor3(f32_vec("flow_cond.bin"), (1, 80, 274), &dev)?;
    let mask = Tensor::from_vec(f32_vec("flow_mask_f32.bin"), (1, 1, 274), &dev)?;
    let spks = Tensor::from_vec(f32_vec("flow_spks.bin"), (1, 80), &dev)?;
    let cancel = CancelToken::new();
    let mut sink = |_s: crate::progress::ProgressSnapshot| {};
    let out = flow.solve_euler_with(
        &x,
        &m.t_span_values,
        &mu,
        &mask,
        &spks,
        &cond,
        m.inference_cfg_rate,
        &cancel,
        &mut sink,
    )?;
    let got: Vec<f32> = out.flatten_all()?.to_vec1::<f32>()?;
    let exp = f32_vec("flow_x_out.bin");
    let fcos = cosine(&got, &exp);
    let frel = rel_l2(&got, &exp);
    println!("S3GEN_FLOW_COS={fcos:.8} S3GEN_FLOW_REL_L2={frel:.8}");
    assert!(
        fcos >= 0.99 && frel < 0.05,
        "flow golden cos={fcos} rel_l2={frel}"
    );

    let voc = HiftVocoder::load_from_s3gen_pt(snapshot_dir().join("s3gen.pt"), &dev)?;
    let vx = tensor3(f32_vec("voc_x.bin"), (1, 80, 39), &dev)?;
    let vs = Tensor::from_vec(f32_vec("voc_s.bin"), (1, 1, 18_720), &dev)?;
    let wav = voc.decode(&vx, &vs)?;
    let vexp = f32_vec("voc_out.bin");
    assert_eq!(wav.len(), vexp.len(), "vocoder sample count == 18720");
    assert!(wav.iter().all(|s| s.is_finite()));
    let vcorr = cosine(&wav, &vexp);
    println!("S3GEN_VOC_CORR={vcorr:.8} S3GEN_VOC_N={}", wav.len());
    assert!(vcorr >= 0.95, "vocoder correlation {vcorr} < 0.95");
    Ok(())
}

#[test]
#[ignore = "requires local s3gen.pt and exported estimator single-step golden"]
fn chatterbox_s3gen_estimator_step_golden() -> crate::error::Result<()> {
    let dev = Device::Cpu;
    let flow = FlowModel::load_from_s3gen_pt(snapshot_dir().join("s3gen.pt"), &dev)?;
    let x = tensor3(f32_vec("est1_x.bin"), (2, 80, 274), &dev)?;
    let mu = tensor3(f32_vec("est1_mu.bin"), (2, 80, 274), &dev)?;
    let cond = tensor3(f32_vec("est1_cond.bin"), (2, 80, 274), &dev)?;
    let m1 = Tensor::from_vec(f32_vec("flow_mask_f32.bin"), (1, 1, 274), &dev)?;
    let mask_in = Tensor::cat(&[m1.clone(), m1], 0)?;
    let t = Tensor::from_vec(f32_vec("est1_t.bin"), 2, &dev)?;
    let spks = Tensor::from_vec(f32_vec("est1_spks.bin"), (2, 80), &dev)?;
    let dx = flow.estimator_forward(&x, &mask_in, &mu, &t, &spks, &cond)?;
    let got = dx.flatten_all()?.to_vec1::<f32>()?;
    let exp = f32_vec("est1_dxdt.bin");
    let cos = cosine(&got, &exp);
    let mut max_abs = 0.0f32;
    for (&a, &b) in got.iter().zip(exp.iter()) {
        max_abs = max_abs.max((a - b).abs());
    }
    println!("S3GEN_EST1_COS={cos:.8} S3GEN_EST1_MAX_ABS={max_abs:.8}");
    assert!(cos >= 0.995, "estimator golden cos {cos} < 0.995");
    assert!(max_abs < 0.02, "estimator max abs error {max_abs} >= 0.02");
    Ok(())
}

#[test]
#[ignore = "requires local s3gen.pt and conds.pt for flow encoder mu/mask golden"]
fn chatterbox_s3gen_flow_encoder_golden() -> crate::error::Result<()> {
    let dev = Device::Cpu;
    let flow = FlowModel::load_from_s3gen_pt(snapshot_dir().join("s3gen.pt"), &dev)?;
    let dc = DefaultConditionals::load_from_pt(snapshot_dir().join("conds.pt"), &dev)?;
    let meta = flow_test_ids();
    let (mu, mask, l1, l2) = flow.encode_mu(&meta, meta.len(), &dc.gen, true)?;
    assert_eq!(l1, dc.gen.prompt_feat.dims()[1]);
    assert_eq!(mu.dims()[0], 1);
    assert_eq!(mu.dims()[1], 80);
    assert_eq!(l2, mu.dims()[2] - l1);
    let got_mu = mu.flatten_all()?.to_vec1::<f32>()?;
    let exp_mu = f32_vec("flow_enc_mu.bin");
    assert_eq!(got_mu.len(), exp_mu.len(), "mu length mismatch");
    let cos = cosine(&got_mu, &exp_mu);
    let mut max_abs = 0.0f32;
    for (&a, &b) in got_mu.iter().zip(exp_mu.iter()) {
        max_abs = max_abs.max((a - b).abs());
    }
    println!("S3GEN_ENC_MU_COS={cos:.8} S3GEN_ENC_MU_MAX={max_abs:.8}");
    assert!(cos >= 0.999, "flow encoder mu cos {cos} < 0.999");
    assert!(max_abs < 0.05, "flow encoder mu max abs {max_abs} >= 0.05");

    let got_m = mask.flatten_all()?.to_vec1::<f32>()?;
    let exp_m = f32_vec("flow_enc_mask.bin");
    let m_diff = got_m
        .iter()
        .zip(exp_m.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(m_diff < 1e-6, "flow encoder mask diff {m_diff}");
    Ok(())
}

fn flow_test_ids() -> Vec<i64> {
    serde_json::from_str::<serde_json::Value>(include_str!(
        "../fixtures/flow_vocoder_golden_manifest.json"
    ))
    .expect("manifest v")
    .get("tok_test_ids")
    .expect("tok_test_ids")
    .as_array()
    .expect("array")
    .iter()
    .filter_map(|v| v.as_i64())
    .collect()
}
