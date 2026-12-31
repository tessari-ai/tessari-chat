//! Cluster SFX-D unit tests: hermetic tokenizer and T5Gemma pure/block/encoder contracts.

use std::collections::HashMap;

use candle_core::{Device, Tensor};
use tokenizers::models::bpe::BPE;
use tokenizers::Tokenizer as RawTokenizer;

use crate::error::Error;

use super::t5gemma::{
    gemma_rms_norm, key_padding_mask_2d, scaled_token_embedding, softcap_logits, tanh_gelu_tensor,
    tanh_gelu_value,
};
use super::tokenize::SfxTokenizer;

type Res<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn close64(a: f32, b: f64, tol: f64) -> bool {
    (f64::from(a) - b).abs() <= tol
}

fn close_vec64(a: &[f32], expected: &[f64], tol: f64) -> bool {
    a.len() == expected.len() && a.iter().zip(expected).all(|(&x, &e)| close64(x, e, tol))
}

fn is_val<T: std::fmt::Debug>(r: crate::error::Result<T>) -> bool {
    matches!(r, Err(Error::Validation { .. }))
}

fn is_winv<T: std::fmt::Debug>(r: crate::error::Result<T>) -> bool {
    matches!(r, Err(Error::WeightsInvalid { .. }))
}

fn tiny_bpe_bytes() -> Res<Vec<u8>> {
    let mut vocab = HashMap::new();
    for (tok, id) in [
        ("<unk>", 0),
        ("<pad>", 1),
        ("<eos>", 2),
        ("<bos>", 3),
        ("a", 4),
        ("b", 5),
        ("c", 6),
        ("ab", 7),
        ("bc", 8),
        ("abc", 9),
    ] {
        vocab.insert(tok.to_string(), id);
    }
    let vjson = serde_json::to_string(&vocab)?;
    let dir = std::env::temp_dir().join(format!("sfx-bpe-{}", uuid::Uuid::new_v4().simple()));
    std::fs::create_dir_all(&dir)?;
    let vp = dir.join("vocab.json");
    let mp = dir.join("merges.txt");
    std::fs::write(&vp, vjson)?;
    std::fs::write(&mp, "a b\nb c\nab c\n")?;
    let vs = vp.to_string_lossy().to_string();
    let ms = mp.to_string_lossy().to_string();
    let built = BPE::from_file(&vs, &ms).build();
    let _ = std::fs::remove_dir_all(&dir);
    let model = built.map_err(|e| format!("tiny BPE build failed: {e}"))?;
    let tok = RawTokenizer::new(model);
    let s = tok
        .to_string(false)
        .map_err(|e| format!("tiny tokenizer serialize failed: {e}"))?;
    Ok(s.into_bytes())
}

fn t1(vals: &[f32], dev: &Device) -> Res<Tensor> {
    Ok(Tensor::from_vec(vals.to_vec(), (vals.len(),), dev)?)
}

#[test]
fn tokenize_synthetic_bpe_encode_ids_and_token_lookup() -> Res<()> {
    let bytes = tiny_bpe_bytes()?;
    let tok = SfxTokenizer::from_bytes(&bytes, 1, 10)?;
    assert_eq!(tok.pad_token_id(), 1);
    assert_eq!(tok.vocab_size(), 10);
    assert_eq!(tok.token_to_id("<pad>"), Some(1));
    assert_eq!(tok.token_to_id("<missing>"), None);
    let a = tok.encode("a")?;
    assert_eq!(a, vec![4]);
    let ab = tok.encode("ab")?;
    assert_eq!(ab, vec![7]);
    let dec = tok.decode(&ab)?;
    assert!(
        dec.contains("ab"),
        "decode of ab token should contain ab: {dec}"
    );
    Ok(())
}

#[test]
fn tokenize_pad_truncate_masks_and_configured_pad_id() -> Res<()> {
    let bytes = tiny_bpe_bytes()?;
    let tok = SfxTokenizer::from_bytes(&bytes, 3, 10)?;
    let p = tok.pad_or_truncate(&[4, 7, 5], 6)?;
    assert_eq!(p.input_ids, vec![4, 7, 5, 3, 3, 3]);
    assert_eq!(p.attention_mask, vec![1, 1, 1, 0, 0, 0]);
    assert_eq!(p.valid_len, 3);

    let tr = tok.pad_or_truncate(&[4, 7, 5, 6, 9], 3)?;
    assert_eq!(tr.input_ids, vec![4, 7, 5]);
    assert_eq!(tr.attention_mask, vec![1, 1, 1]);
    assert_eq!(tr.valid_len, 3);
    assert!(is_val(tok.pad_or_truncate(&[4], 0)));
    Ok(())
}

#[test]
fn tokenize_refusals_invalid_json_vocab_and_token_range() -> Res<()> {
    assert!(is_winv(SfxTokenizer::from_bytes(b"{broken json", 1, 10)));
    let bytes = tiny_bpe_bytes()?;
    assert!(is_val(SfxTokenizer::from_bytes(&bytes, 1, 0)));
    let small = SfxTokenizer::from_bytes(&bytes, 1, 5)?;
    assert!(is_val(small.encode("ab")));
    assert!(is_val(small.pad_or_truncate(&[42], 4)));
    Ok(())
}

#[test]
fn t5_gemma_rms_norm_uses_one_plus_weight() -> Res<()> {
    let dev = Device::Cpu;
    let x = t1(&[3.0, 4.0], &dev)?;
    let w = t1(&[1.0, 2.0], &dev)?;
    let y = gemma_rms_norm(&x, &w, 1e-6)?;
    let yv = y.to_vec1::<f32>()?;
    assert_eq!(yv.len(), 2);
    assert!(close_vec64(
        &yv,
        &[1.6970562069654673, 3.3941124139309347],
        1e-6
    ));
    let w0 = t1(&[0.0, 0.0], &dev)?;
    let y0 = gemma_rms_norm(&x, &w0, 1e-6)?.to_vec1::<f32>()?;
    assert!(close_vec64(
        &y0,
        &[0.8485281034827337, 1.1313708046436449],
        1e-6
    ));
    Ok(())
}

#[test]
fn t5_softcap_and_tanh_gelu_python_literals() -> Res<()> {
    let dev = Device::Cpu;
    let s = t1(&[2.0, -2.0, 4.0, 0.0], &dev)?;
    let sc = softcap_logits(&s, 2.0)?.to_vec1::<f32>()?;
    assert_eq!(sc.len(), 4);
    assert!(close_vec64(
        &sc,
        &[
            1.5231883119115297,
            -1.5231883119115297,
            1.9280551601516338,
            0.0
        ],
        1e-5
    ));
    let off = softcap_logits(&s, 0.0)?.to_vec1::<f32>()?;
    assert!(close_vec64(&off, &[2.0, -2.0, 4.0, 0.0], 1e-7));
    assert!(is_val(softcap_logits(&s, -1.0)));

    let gx = t1(&[0.5, -0.5, 1.0, 0.0], &dev)?;
    let gy = tanh_gelu_tensor(&gx)?.to_vec1::<f32>()?;
    assert_eq!(gy.len(), 4);
    assert!(close_vec64(
        &gy,
        &[
            0.34571400982514394,
            -0.15428599017485606,
            0.8411919906082768,
            0.0
        ],
        1e-6
    ));
    assert!(close64(tanh_gelu_value(1.0), 0.8411919906082768, 1e-6));
    Ok(())
}

#[test]
fn t5_scaled_embedding_and_key_padding_mask() -> Res<()> {
    let dev = Device::Cpu;
    let table = Tensor::from_vec(
        vec![
            1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0, 4.0, 4.0, 4.0, 4.0,
        ],
        (4, 4),
        &dev,
    )?;
    let emb = scaled_token_embedding(&table, &[1, 2])?;
    assert_eq!(emb.dims(), &[2, 4]);
    let flat = emb.flatten_all()?.to_vec1::<f32>()?;
    let expected = vec![4.0, 4.0, 4.0, 4.0, 6.0, 6.0, 6.0, 6.0];
    assert_eq!(flat, expected);
    assert!(is_val(scaled_token_embedding(&table, &[4])));

    let m = key_padding_mask_2d(4, 2, &dev)?;
    assert_eq!(m.dims(), &[4, 4]);
    let mv = m.to_vec2::<f32>()?;
    assert_eq!(mv[0][0], 0.0);
    assert_eq!(mv[0][1], 0.0);
    assert_eq!(mv[0][2], -f32::MAX);
    assert_eq!(mv[3][3], -f32::MAX);
    assert!(is_val(key_padding_mask_2d(4, 5, &dev)));
    Ok(())
}
