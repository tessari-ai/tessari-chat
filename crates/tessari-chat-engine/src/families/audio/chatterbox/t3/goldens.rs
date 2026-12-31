//! Local-weight golden tests for T3 conditioning encoder, prefill logits and real KV cache equivalence.

use std::path::PathBuf;

use candle_core::{Device, Tensor};
use serde::Deserialize;

use super::T3Talker;
use crate::error::Result;

#[derive(Deserialize)]
struct T3Meta {
    text_ids: Vec<i64>,
    len_cond: usize,
    seq0: usize,
    top5_indices: Vec<usize>,
    cond_enc_len: usize,
    cond_enc_dim: usize,
}

fn meta() -> T3Meta {
    serde_json::from_str(include_str!("../fixtures/t3_golden_meta.json"))
        .expect("t3 golden meta parses")
}

fn blobs_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(3)
        .expect("repository root three ancestors above crate")
        .join(".bgv/projects/tessari-chat/reports/goal-021-evidence/w005_golden_blobs")
}

fn snapshot_dir() -> PathBuf {
    let s = std::env::var("TCH_CHATTERBOX_SNAPSHOT").unwrap_or_else(|_| {
        "/Users/boogvar/.cache/huggingface/hub/models--ResembleAI--chatterbox/snapshots/5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18".to_string()
    });
    PathBuf::from(s)
}

fn f32_vec_from_le(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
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

fn load_golden_cond() -> crate::families::audio::chatterbox::conds::T3Conditionals {
    let cp = snapshot_dir().join("conds.pt");
    let dc = crate::families::audio::chatterbox::conds::DefaultConditionals::load_from_pt(
        &cp,
        &Device::Cpu,
    )
    .expect("default conds load on cpu");
    dc.with_exaggeration(0.5).expect("with exaggeration 0.5").t3
}

#[test]
#[ignore = "requires local t3.safetensors and conds.pt read-only"]
fn chatterbox_t3_cond_enc_golden() -> Result<()> {
    let m = meta();
    let t3_path = snapshot_dir().join("t3_mtl23ls_v2.safetensors");
    assert!(t3_path.is_file(), "t3 safetensors missing");
    let t3 = T3Talker::load_from_safetensors(&t3_path, &Device::Cpu)?;
    assert_eq!(t3.loaded_count(), 292, "strict 292 loaded count");

    let cond = load_golden_cond();
    let ce = t3.prepare_conditioning(&cond)?;
    assert_eq!(
        ce.dims(),
        &[1, m.cond_enc_len, m.cond_enc_dim],
        "cond_enc shape [1,34,1024]"
    );
    let got = ce
        .reshape(m.cond_enc_len * m.cond_enc_dim)?
        .to_vec1::<f32>()?;
    let exp = f32_vec_from_le(&std::fs::read(blobs_dir().join("cond_enc_out.bin"))?);
    assert_eq!(got.len(), exp.len());
    let cos = cosine(&got, &exp);
    let max_d = got
        .iter()
        .zip(exp.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("T3_COND_ENC cos={cos:.8} max_abs_err={max_d:.8}");
    assert!(
        cos >= 0.999 && max_d < 1e-3,
        "cond_enc golden cos={cos} max_err={max_d}"
    );
    Ok(())
}

fn top5_indices(vec: &[f32]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..vec.len()).collect();
    idx.sort_by(|&a, &b| {
        vec[b]
            .partial_cmp(&vec[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    idx.truncate(5);
    idx
}

#[test]
#[ignore = "requires local t3.safetensors and conds.pt read-only"]
fn chatterbox_t3_golden_first_step_logits() -> Result<()> {
    let m = meta();
    assert_eq!(
        m.text_ids.len(),
        47,
        "47 text tokens with SOT/EOT for C03 ru text"
    );
    let t3_path = snapshot_dir().join("t3_mtl23ls_v2.safetensors");
    let t3 = T3Talker::load_from_safetensors(&t3_path, &Device::Cpu)?;
    assert_eq!(t3.loaded_count(), 292);
    let cond = load_golden_cond();

    let (inputs_embeds, len_cond) = t3.build_prefill_embeds(&cond, &m.text_ids, 0.5)?;
    assert_eq!(len_cond, m.len_cond, "len_cond == 34");
    assert_eq!(
        inputs_embeds.dims(),
        &[2, m.seq0, 1024],
        "prefill inputs_embeds [2,83,1024]"
    );

    let step = t3.forward_embeds(&inputs_embeds, None, true)?;
    assert_eq!(step.logits_last.len(), 2);
    assert_eq!(step.logits_last[0].len(), 8194);
    assert_eq!(step.cache.layers.len(), 30);
    assert_eq!(
        step.tracked_mats.len(),
        3,
        "3 alignment attention matrices captured"
    );

    let expected_logits =
        f32_vec_from_le(&std::fs::read(blobs_dir().join("t3_prefill_logits_2.bin"))?);
    assert_eq!(expected_logits.len(), 2 * 8194);
    let got_flat: Vec<f32> = step.logits_last.iter().flatten().copied().collect();
    let max_logit_err = got_flat
        .iter()
        .zip(expected_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);

    let cfg = super::sampling::combine_cfg_logits(&step.logits_last[0], &step.logits_last[1], 0.5)?;
    let top5 = top5_indices(&cfg);
    println!(
        "T3_TOP5_INDICES={top5:?} expected={:?} max_logit_err={max_logit_err:.6}",
        m.top5_indices
    );
    assert_eq!(top5, m.top5_indices, "top-5 must match 5/5");
    assert!(
        max_logit_err < 0.05,
        "full [2,8194] max logit error {max_logit_err} >= 0.05"
    );

    // Also measure Metal prefill parity (informational metrics plus assertion on top-5 >=4 and err < 0.2):
    let dev_m = crate::metal_device(0)?;
    let tm = T3Talker::load_from_safetensors(&t3_path, &dev_m)?;
    let embeds_m = inputs_embeds.to_device(&dev_m)?;
    let sm = tm.forward_embeds(&embeds_m, None, true)?;
    let cfg_m = super::sampling::combine_cfg_logits(&sm.logits_last[0], &sm.logits_last[1], 0.5)?;
    let top5_m = top5_indices(&cfg_m);
    let err_m = sm
        .logits_last
        .iter()
        .flatten()
        .zip(expected_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("T3_METAL_TOP5={top5_m:?} T3_METAL_MAX_ERR={err_m:.6}");
    assert_eq!(top5_m, m.top5_indices, "Metal top-5 must also match 5/5");
    assert!(err_m < 0.05, "Metal full max logit error {err_m} >= 0.05");
    Ok(())
}

#[test]
#[ignore = "requires local t3.safetensors and conds.pt read-only"]
fn chatterbox_t3_real_kv_cache_equivalence() -> Result<()> {
    let m = meta();
    let t3_path = snapshot_dir().join("t3_mtl23ls_v2.safetensors");
    let t3 = T3Talker::load_from_safetensors(&t3_path, &Device::Cpu)?;
    let cond = load_golden_cond();
    let (full_embeds, _) = t3.build_prefill_embeds(&cond, &m.text_ids, 0.5)?;

    let prefix_len = 36usize;
    let pre_emb = full_embeds.narrow(1, 0, prefix_len)?;
    let mut step = t3.forward_embeds(&pre_emb, None, false)?;
    let mut past = step.cache;

    let teacher_tokens = [4326i64, 4299, 4218, 2139];
    let mut extra_embeds: Vec<Tensor> = Vec::new();
    for (i, &tok) in teacher_tokens.iter().enumerate() {
        let e = t3.speech_token_embeddings_at(tok, i + 1, 2)?;
        extra_embeds.push(e.clone());
        step = t3.forward_embeds(&e, Some(&past), false)?;
        past = step.cache;
    }

    let refs: Vec<&Tensor> = extra_embeds.iter().collect();
    let extra_cat = Tensor::cat(&refs, 1)?;
    let full_seq = Tensor::cat(&[&pre_emb, &extra_cat], 1)?;
    let full_uncached = t3.forward_embeds(&full_seq, None, false)?;

    let kv_max_diff = super::cache::kv_cache_max_abs_diff(&past, &full_uncached.cache)?;
    let mut logit_max_diff = 0.0f32;
    for (a, b) in step
        .logits_last
        .iter()
        .zip(full_uncached.logits_last.iter())
    {
        for (&x, &y) in a.iter().zip(b.iter()) {
            logit_max_diff = logit_max_diff.max((x - y).abs());
        }
    }
    println!("T3_REAL_KV_MAX_DIFF={kv_max_diff:.8} T3_KV_LOGIT_DIFF={logit_max_diff:.8}");
    assert!(
        kv_max_diff < 1e-4,
        "real T3 KV cache max diff {kv_max_diff} >= 1e-4"
    );
    assert!(
        logit_max_diff < 1e-3,
        "real T3 KV last logits max diff {logit_max_diff} >= 1e-3"
    );
    Ok(())
}
