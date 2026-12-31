//! Local-weight golden tests for speaker encoder embeddings on reference mel and raw PCM.

use std::path::PathBuf;

use candle_core::Device;

use super::VoiceEncoder;
use crate::error::Result;

fn blobs_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(3)
        .expect("repository root three ancestors above crate")
        .join(".bgv/projects/tessari-chat/reports/goal-021-evidence/w005_golden_blobs")
}

fn snapshot_ve_pt() -> PathBuf {
    let snap = std::env::var("TCH_CHATTERBOX_SNAPSHOT").unwrap_or_else(|_| {
        "/Users/boogvar/.cache/huggingface/hub/models--ResembleAI--chatterbox/snapshots/5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18".to_string()
    });
    PathBuf::from(snap).join("ve.pt")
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

fn band_major_to_time_major(rows: &[Vec<f32>]) -> Vec<f32> {
    if rows.is_empty() {
        return Vec::new();
    }
    let t = rows[0].len();
    let mut out = vec![0.0f32; t * rows.len()];
    for (b, row) in rows.iter().enumerate() {
        for (t_idx, &v) in row.iter().enumerate() {
            out[t_idx * rows.len() + b] = v;
        }
    }
    out
}

fn embed_raw16(ve: &VoiceEncoder, wav16: &[f32]) -> Result<Vec<f32>> {
    let (s, e) = crate::families::audio::mel::trim_indices_top_db(wav16, 20.0);
    assert!(e > s, "trim produced non-empty segment");
    let mel = crate::families::audio::mel::ve_mel(&wav16[s..e])?;
    assert_eq!(mel.len(), 40);
    let t = mel[0].len();
    let tm = band_major_to_time_major(&mel);
    ve.embed_mel_time_major(&tm, t)
}

#[test]
#[ignore = "requires local ve.pt and reference voice golden blobs"]
fn chatterbox_ve_golden_embedding() -> Result<()> {
    let bdir = blobs_dir();
    assert!(bdir.is_dir(), "blobs dir missing: {}", bdir.display());
    let ve_pt = snapshot_ve_pt();
    assert!(ve_pt.is_file(), "ve.pt missing: {}", ve_pt.display());

    let ve_r = VoiceEncoder::load_from_pt(&ve_pt, &Device::Cpu);
    assert!(ve_r.is_ok(), "VoiceEncoder::load_from_pt failed: {ve_r:?}");
    let ve = ve_r?;

    let ref_emb = f32_vec_from_le(&std::fs::read(bdir.join("ve_t3_speaker_emb.bin"))?);
    assert_eq!(ref_emb.len(), 256);

    // (a) Python reference mel directly into LSTM (isolates LSTM/proj math from mel/resample).
    let py_mel_tm = f32_vec_from_le(&std::fs::read(bdir.join("ve_mel_on_trimmed_pcm.bin"))?);
    assert_eq!(py_mel_tm.len(), 426 * 40);
    let emb_mel = ve.embed_mel_time_major(&py_mel_tm, 426)?;
    assert_eq!(emb_mel.len(), 256);
    let cos_mel = cosine(&emb_mel, &ref_emb);
    let rel_mel = rel_l2(&emb_mel, &ref_emb);
    println!("VE_COS_REF_MEL={cos_mel:.8} VE_REL_REF_MEL={rel_mel:.8}");
    assert!(
        cos_mel >= 0.99 && rel_mel < 0.02,
        "mel-input golden cosine={cos_mel} rel={rel_mel}"
    );

    // (b1) Raw PCM 16k via Rust trim + Rust mel + Rust VE:
    let pcm16 = f32_vec_from_le(&std::fs::read(bdir.join("ref16_pcm.bin"))?);
    let emb_16 = embed_raw16(&ve, &pcm16)?;
    let cos_16 = cosine(&emb_16, &ref_emb);
    println!("VE_COS_PCM16_RAW={cos_16:.8}");
    assert!(cos_16 >= 0.99, "raw 16k PCM VE cosine {cos_16} < 0.99");

    // (b2) Raw PCM 24k via Rust linear resample + trim + Rust mel + Rust VE (pre-registered >=0.98):
    let pcm24 = f32_vec_from_le(&std::fs::read(bdir.join("ref24_pcm.bin"))?);
    let r16 = crate::families::audio::resample::resample_linear(&pcm24, 24_000, 16_000)?;
    let emb_raw24 = embed_raw16(&ve, &r16)?;
    let cos_raw = cosine(&emb_raw24, &ref_emb);
    println!("VE_COS_RAW_WAVE={cos_raw:.8} (resample=linear)");
    assert!(cos_raw >= 0.98, "raw waveform VE cosine {cos_raw} < 0.98");

    // (c) Metal execution parity on CPU reference mel:
    let dev_m = crate::metal_device(0)?;
    let ve_m = VoiceEncoder::load_from_pt(&ve_pt, &dev_m)?;
    let emb_m = ve_m.embed_mel_time_major(&py_mel_tm, 426)?;
    let cos_metal = cosine(&emb_m, &ref_emb);
    println!("VE_COS_METAL={cos_metal:.8}");
    assert!(cos_metal >= 0.99, "Metal VE cosine {cos_metal} < 0.99");

    Ok(())
}
