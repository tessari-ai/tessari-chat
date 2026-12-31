//! Local-weight ignored golden tests for CAMPPlus x-vector network and fbank pipeline.

use std::path::PathBuf;

use candle_core::{Device, Tensor};

use super::CampPlus;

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

#[test]
#[ignore = "requires local s3gen.pt and exported CAMPPlus golden blobs"]
fn chatterbox_camp_xvector_golden() -> crate::error::Result<()> {
    let dev = Device::Cpu;
    let camp = CampPlus::load_from_s3gen_pt(snapshot_dir().join("s3gen.pt"), &dev)?;
    let x_vec = f32_vec("camp_input_x.bin");
    assert_eq!(x_vec.len(), 80 * 469);
    let x = Tensor::from_vec(x_vec, (1, 80, 469), &dev)?;
    let out = camp.forward_x(&x)?;
    assert_eq!(out.dims(), &[1, 192]);
    let got = out.flatten_all()?.to_vec1::<f32>()?;
    let exp = f32_vec("camp_out.bin");
    let cos = cosine(&got, &exp);
    let max_d = got
        .iter()
        .zip(exp.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("CAMP_X_COS={cos:.8} CAMP_X_MAX_ABS={max_d:.8}");
    assert!(cos >= 0.999, "CAMPPlus forward_x cos {cos} < 0.999");
    assert!(
        max_d < 1e-3,
        "CAMPPlus forward_x max abs err {max_d} >= 1e-3"
    );

    let pcm16 = f32_vec("ref16_pcm.bin");
    let emb16 = camp.embed_16k(&pcm16)?;
    let exp_ref = f32_vec("camp_embed_ref_xvec.bin");
    assert_eq!(emb16.len(), 192);
    assert_eq!(exp_ref.len(), 192);
    let cos16 = cosine(&emb16, &exp_ref);
    println!("CAMP_E2E_COS={cos16:.8}");
    assert!(cos16 >= 0.99, "CAMPPlus embed_16k cosine {cos16} < 0.99");
    Ok(())
}
