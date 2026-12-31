//! Local-weight golden parity tests for S3 speech tokenizer on reference clip and T3 prompt slice.

use std::path::PathBuf;

use candle_core::Device;
use serde::Deserialize;

use super::S3TokenizerModel;

#[derive(Deserialize)]
struct S3GoldMeta {
    s3tok: S3Section,
    t3_prompt: T3Section,
}

#[derive(Deserialize)]
struct S3Section {
    log_mel_shape: Vec<usize>,
    input_wav16_len: usize,
    expected_raw_tokens: Vec<i64>,
    expected_prompt_tokens: Vec<i64>,
    code_len_ref: usize,
}

#[derive(Deserialize)]
struct T3Section {
    expected_tokens: Vec<i64>,
    expected_lens: Vec<usize>,
    input_wav16_len: usize,
}

fn meta() -> S3GoldMeta {
    serde_json::from_str(include_str!("../fixtures/s3tok_golden_fixture.json"))
        .expect("s3tok golden metadata parses")
}

fn blobs_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(3)
        .expect("repository root three ancestors above crate")
        .join(".bgv/projects/tessari-chat/reports/goal-021-evidence/w005_golden_blobs")
}

fn snapshot_s3gen_pt() -> PathBuf {
    let snap = std::env::var("TCH_CHATTERBOX_SNAPSHOT").unwrap_or_else(|_| {
        "/Users/boogvar/.cache/huggingface/hub/models--ResembleAI--chatterbox/snapshots/5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18".to_string()
    });
    PathBuf::from(snap).join("s3gen.pt")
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

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let (mut dd, mut nn) = (0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        dd += f64::from(x - y) * f64::from(x - y);
        nn += f64::from(y) * f64::from(y);
    }
    dd.sqrt() / nn.sqrt().max(1e-30)
}

#[test]
#[ignore = "requires local s3gen.pt and reference voice golden blobs"]
fn chatterbox_s3tok_prompt_tokens_parity() {
    let m = meta();
    let bdir = blobs_dir();
    assert!(bdir.is_dir(), "blobs dir missing: {}", bdir.display());
    let s3gen_pt = snapshot_s3gen_pt();
    assert!(
        s3gen_pt.is_file(),
        "s3gen.pt missing: {}",
        s3gen_pt.display()
    );

    let model_r = S3TokenizerModel::load_from_s3gen_pt(&s3gen_pt, &Device::Cpu);
    assert!(
        model_r.is_ok(),
        "S3TokenizerModel strict load failed: {model_r:?}"
    );
    let model = model_r.expect("model loaded");

    let wav16 = f32_vec_from_le(
        &std::fs::read(bdir.join("s3tok_input_wav16.bin")).expect("read s3tok wav16"),
    );
    assert_eq!(wav16.len(), m.s3tok.input_wav16_len);
    let lm_expected =
        f32_vec_from_le(&std::fs::read(bdir.join("s3tok_log_mel.bin")).expect("read s3tok logmel"));

    let lm = model.log_mel(&wav16).expect("model log_mel");
    let rows_t = m.s3tok.log_mel_shape[1];
    assert_eq!(lm.len(), 128);
    assert!(lm.iter().all(|r| r.len() == rows_t));
    let lm_flat: Vec<f32> = lm.iter().flat_map(|r| r.iter().copied()).collect();
    assert_eq!(lm_flat.len(), lm_expected.len());
    let lm_cos = cosine(&lm_flat, &lm_expected);
    let lm_rel = rel_l2(&lm_flat, &lm_expected);
    println!("S3TOK_LOG_MEL cos={lm_cos:.8} rel_l2={lm_rel:.8}");
    assert!(
        lm_cos > 0.999 && lm_rel < 0.01,
        "log-mel parity cos={lm_cos} rel={lm_rel}"
    );

    let out_wav = model.encode_wav(&wav16, None).expect("encode_wav");
    assert_eq!(
        out_wav.code_len, m.s3tok.code_len_ref,
        "raw code_len mismatch"
    );
    let matches = out_wav
        .tokens
        .iter()
        .zip(m.s3tok.expected_raw_tokens.iter())
        .filter(|(a, b)| a == b)
        .count();
    println!(
        "S3TOK_RAW_TOKEN_MATCH {matches}/{}",
        m.s3tok.expected_raw_tokens.len()
    );
    assert_eq!(
        out_wav.tokens,
        m.s3tok.expected_raw_tokens,
        "raw S3Tokenizer tokens must match 100% (matched {matches}/{})",
        m.s3tok.expected_raw_tokens.len()
    );
    assert!(out_wav.tokens.iter().all(|&t| (0..6561).contains(&t)));

    let out_lm = model.encode_log_mel(&lm, rows_t).expect("encode_log_mel");
    assert_eq!(
        out_lm.tokens, m.s3tok.expected_raw_tokens,
        "tokens from golden log-mel exact"
    );

    let hidden_ref = f32_vec_from_le(
        &std::fs::read(bdir.join("s3tok_encoder_hidden.bin")).expect("read hidden"),
    );
    let hidden_got = model
        .hidden_from_log_mel(&lm, rows_t)
        .expect("hidden_from_log_mel");
    assert_eq!(hidden_got.len(), hidden_ref.len(), "hidden flat length");
    let h_cos = cosine(&hidden_got, &hidden_ref);
    let h_rel = rel_l2(&hidden_got, &hidden_ref);
    println!("S3TOK_HIDDEN cos={h_cos:.8} rel_l2={h_rel:.8}");
    assert!(
        h_cos >= 0.999 && h_rel < 0.01,
        "hidden parity cos={h_cos} rel_l2={h_rel}"
    );

    // prompt_feat length of this clip is 235 -> embed_ref crops 118 raw tokens to 117:
    let (sliced, sliced_len) =
        crate::families::audio::chatterbox::conds::slice_embed_ref_prompt_tokens(
            &out_wav.tokens,
            m.s3tok.expected_prompt_tokens.len() * 2 + 1,
        );
    assert_eq!(sliced, m.s3tok.expected_prompt_tokens);
    assert_eq!(sliced_len, 117);

    let twav = f32_vec_from_le(
        &std::fs::read(bdir.join("t3_prompt_ref_wav16.bin")).expect("read t3 prompt wav"),
    );
    assert_eq!(twav.len(), m.t3_prompt.input_wav16_len);
    let t_out = model
        .encode_wav(&twav, Some(150))
        .expect("t3 prompt encode");
    assert_eq!(
        t_out.tokens, m.t3_prompt.expected_tokens,
        "t3 prompt tokens exact"
    );
    assert_eq!(t_out.code_len, m.t3_prompt.expected_lens[0]);
    let t_out100 = model
        .encode_wav(&twav, Some(100))
        .expect("t3 prompt encode 100");
    assert_eq!(
        t_out100.tokens.len(),
        100,
        "max_len=100 must truncate to 100 tokens via 4*100 mel frames"
    );
}
