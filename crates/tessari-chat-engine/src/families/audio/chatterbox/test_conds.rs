//! Unit and `.pt` parity tests for talker and flow conditionals.

use std::path::Path;

use candle_core::{DType, Device, Tensor};
use serde::Deserialize;
use sha2::{Digest, Sha256};

use super::conds::{DefaultConditionals, GenConditionals, T3Conditionals};
use crate::error::ErrorCategory;
use crate::weights::PtCheckpoint;

#[derive(Deserialize)]
struct PtShaDoc {
    snapshot_dir: String,
    ve_tensors: Vec<TensorSha>,
    conds_t3: Vec<CondSha>,
    conds_gen: Vec<CondSha>,
}

#[derive(Deserialize)]
struct TensorSha {
    name: String,
    shape: Vec<usize>,
    sha256_le: String,
}

#[derive(Deserialize)]
struct CondSha {
    name: String,
    kind: String,
    shape: Option<Vec<usize>>,
    sha256_le: Option<String>,
}

fn sha_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn dummy_conditionals(dev: &Device) -> crate::error::Result<DefaultConditionals> {
    let spk: Vec<f32> = (0..256).map(|i| (i as f32) * 0.001).collect();
    Ok(DefaultConditionals {
        t3: T3Conditionals {
            speaker_emb: Tensor::from_vec(spk, (1, 256), dev)?,
            clap_emb: None,
            cond_prompt_speech_tokens: Tensor::from_vec(vec![10i64; 150], (1, 150), dev)?,
            cond_prompt_speech_emb: None,
            emotion_adv: Tensor::full(0.5f32, (1, 1, 1), dev)?,
        },
        gen: GenConditionals {
            prompt_token: Tensor::from_vec(vec![7i64; 157], (1, 157), dev)?,
            prompt_token_len: Tensor::from_vec(vec![157i64], (1,), dev)?,
            prompt_feat: Tensor::zeros((1, 314, 80), DType::F32, dev)?,
            prompt_feat_len: None,
            embedding: Tensor::full(0.01f32, (1, 192), dev)?,
        },
    })
}

#[test]
fn chatterbox_conditionals_exaggeration_rebuild_preserves_speaker_and_gen() {
    let dev = Device::Cpu;
    let base = dummy_conditionals(&dev).expect("dummy conditionals");
    let before_spk = base.t3.speaker_emb.to_vec2::<f32>().expect("speaker vec");
    let before_tok = base
        .gen
        .prompt_token
        .to_vec2::<i64>()
        .expect("prompt tokens");

    let rebuilt = base.with_exaggeration(0.75);
    assert!(rebuilt.is_ok(), "with_exaggeration failed: {rebuilt:?}");
    let r = rebuilt.unwrap_or(base.clone());
    let adv =
        r.t3.emotion_adv
            .flatten_all()
            .and_then(|t| t.to_vec1::<f32>())
            .expect("emotion tensor vec");
    assert_eq!(adv.len(), 1);
    assert!(
        (adv[0] - 0.75).abs() < 1e-6,
        "emotion_adv must equal 0.75, got {}",
        adv[0]
    );
    assert_eq!(r.t3.emotion_adv.dims(), &[1, 1, 1]);
    assert_eq!(
        r.t3.speaker_emb.to_vec2::<f32>().expect("spk after"),
        before_spk
    );
    assert_eq!(
        r.gen.prompt_token.to_vec2::<i64>().expect("tok after"),
        before_tok
    );
    let orig_adv = base
        .t3
        .emotion_adv
        .flatten_all()
        .and_then(|t| t.to_vec1::<f32>())
        .expect("orig adv");
    assert!(
        (orig_adv[0] - 0.5).abs() < 1e-6,
        "original conditionals not mutated in place"
    );
}

#[test]
fn chatterbox_conditionals_exaggeration_rejects_non_finite() {
    let base = dummy_conditionals(&Device::Cpu).expect("dummy conditionals");
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let r = base.with_exaggeration(bad);
        assert!(r.is_err(), "non-finite exaggeration {bad} must be refused");
        assert_eq!(r.unwrap_err().category(), ErrorCategory::Validation);
    }
}

#[test]
#[ignore = "requires local HF snapshot conds.pt and ve.pt read-only"]
fn chatterbox_pt_local_raw_bytes_parity() -> crate::error::Result<()> {
    let doc: PtShaDoc = serde_json::from_str(include_str!("fixtures/pt_sha_fixtures.json"))
        .expect("pt sha fixture json parses");
    let snapshot = std::env::var("TCH_CHATTERBOX_SNAPSHOT").unwrap_or(doc.snapshot_dir);
    let snap_path = Path::new(&snapshot);
    assert!(snap_path.is_dir(), "local snapshot dir missing: {snapshot}");

    let ve_path = snap_path.join("ve.pt");
    let conds_path = snap_path.join("conds.pt");
    assert!(ve_path.is_file() && conds_path.is_file());

    let ve_pt = PtCheckpoint::open(&ve_path)?;
    let ve_paths = ve_pt.tensor_paths();
    assert_eq!(doc.ve_tensors.len(), 16);
    let mut checked = 0usize;
    for t in &doc.ve_tensors {
        assert!(
            ve_paths.contains(&t.name),
            "ve.pt missing tensor {}",
            t.name
        );
        let raw = ve_pt.raw_tensor_bytes(&t.name)?;
        assert_eq!(
            sha_hex(&raw),
            t.sha256_le,
            "ve.pt sha mismatch on {}",
            t.name
        );
        let on_cpu = ve_pt.tensor(&t.name, &Device::Cpu)?;
        assert_eq!(
            on_cpu.dims(),
            &t.shape[..],
            "ve.pt shape mismatch {}",
            t.name
        );
        checked += 1;
    }

    let conds_pt = PtCheckpoint::open(&conds_path)?;
    let cond_paths = conds_pt.tensor_paths();
    for (group_name, entries) in [("t3", &doc.conds_t3), ("gen", &doc.conds_gen)] {
        assert_eq!(entries.len(), 5);
        for entry in entries {
            let dotted = format!("{group_name}.{}", entry.name);
            if entry.kind == "tensor" {
                assert!(cond_paths.contains(&dotted), "conds.pt missing {dotted}");
                let raw = conds_pt.raw_tensor_bytes(&dotted)?;
                assert_eq!(
                    sha_hex(&raw),
                    entry.sha256_le.clone().unwrap_or_default(),
                    "sha mismatch {dotted}"
                );
                if let Some(shape) = &entry.shape {
                    assert_eq!(
                        conds_pt.tensor_spec(&dotted)?.shape,
                        *shape,
                        "shape mismatch {dotted}"
                    );
                }
                checked += 1;
            } else {
                assert_eq!(entry.kind, "none");
                assert!(
                    !cond_paths.contains(&dotted),
                    "expected None field {dotted} present as tensor"
                );
            }
        }
    }
    assert_eq!(checked, 23, "must verify all 16 ve + 7 conds tensors");

    // Metal materialization of cuda:0-tagged storages and typed loader.
    let dev = crate::metal_device(0)?;
    let loaded = DefaultConditionals::load_from_pt(&conds_path, &dev);
    assert!(
        loaded.is_ok(),
        "DefaultConditionals::load_from_pt on Metal failed: {loaded:?}"
    );
    let lc = loaded?;
    assert_eq!(lc.t3.speaker_emb.dims(), &[1, 256]);
    assert_eq!(lc.t3.cond_prompt_speech_tokens.dims(), &[1, 150]);
    assert_eq!(lc.t3.emotion_adv.dims(), &[1, 1, 1]);
    assert!(lc.t3.clap_emb.is_none() && lc.t3.cond_prompt_speech_emb.is_none());
    assert_eq!(lc.gen.prompt_token.dims(), &[1, 157]);
    assert_eq!(lc.gen.prompt_token_len.dims(), &[1]);
    assert_eq!(lc.gen.prompt_feat.dims(), &[1, 314, 80]);
    assert!(lc.gen.prompt_feat_len.is_none());
    assert_eq!(lc.gen.embedding.dims(), &[1, 192]);
    assert!(lc.with_exaggeration(0.75).is_ok());
    println!("PT_LOCAL_RAW_BYTES_PARITY verified_tensors={checked} metal_conds=ok");
    Ok(())
}

#[test]
fn chatterbox_s3tok_embed_ref_prompt_slice_and_condition_prefixes() {
    let raw118: Vec<i64> = (0..118).map(|i| i + 1000).collect();
    let (cut, cut_len) = super::conds::slice_embed_ref_prompt_tokens(&raw118, 235);
    assert_eq!(cut.len(), 117, "235 mel frames crop 118 tokens to 117");
    assert_eq!(cut_len, 117);
    assert_eq!(cut, raw118[..117].to_vec());

    let raw157: Vec<i64> = (0..157).map(|i| i + 500).collect();
    let (keep, keep_len) = super::conds::slice_embed_ref_prompt_tokens(&raw157, 314);
    assert_eq!(keep, raw157);
    assert_eq!(keep_len, 157);

    let big: Vec<f32> = (0..300_000).map(|i| (i % 7) as f32).collect();
    let dec_p = super::conds::dec_cond_prefix(&big);
    assert_eq!(dec_p.len(), super::conds::DEC_COND_LEN);
    assert_eq!(dec_p.len(), 240_000);
    assert_eq!(dec_p[100], big[100]);
    let short: Vec<f32> = vec![0.5; 75_435];
    assert_eq!(super::conds::dec_cond_prefix(&short).len(), 75_435);

    let big16: Vec<f32> = (0..120_000).map(|i| (i % 5) as f32).collect();
    let enc_p = super::conds::enc_cond_prefix(&big16);
    assert_eq!(enc_p.len(), super::conds::ENC_COND_LEN);
    assert_eq!(enc_p.len(), 96_000);
}
