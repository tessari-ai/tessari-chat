//! Hermetic unit tests for Qwen3Tokenizer on tiny synthetic GPT-2 byte-level BPE fixtures.

use std::collections::BTreeMap;

use serde_json::{json, Value};

use crate::error::Error;

use super::Qwen3Tokenizer;

type Res<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn byte_pos(byte: u8) -> u32 {
    let b = u32::from(byte);
    if (33..=126).contains(&b) {
        b - 33
    } else if (161..=172).contains(&b) {
        94 + (b - 161)
    } else if (174..=255).contains(&b) {
        106 + (b - 174)
    } else {
        188 + b
    }
}

fn byte_to_char(byte: u8) -> char {
    let b = u32::from(byte);
    let cp = if (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b) {
        b
    } else {
        256 + byte_pos(byte) - 188
    };
    char::from_u32(cp).unwrap_or('?')
}

fn synth_parts() -> (String, String, String) {
    let mut vocab = BTreeMap::<String, u32>::new();
    for b in 0..=255u8 {
        vocab.insert(byte_to_char(b).to_string(), byte_pos(b));
    }
    let pairs = [
        ("h", "e"),
        ("he", "l"),
        ("hel", "l"),
        ("hell", "o"),
        ("Ġ", "w"),
        ("Ġw", "o"),
        ("Ġwo", "r"),
        ("Ġwor", "l"),
        ("Ġworl", "d"),
        ("'", "s"),
    ];
    let mut merge_lines = vec!["#version: 0.2".to_string()];
    for (next_id, (a, b)) in (256u32..).zip(pairs) {
        vocab.insert(format!("{a}{b}"), next_id);
        merge_lines.push(format!("{a} {b}"));
    }
    let vocab_val: BTreeMap<String, Value> = vocab
        .into_iter()
        .map(|(k, v)| (k, Value::from(v)))
        .collect();
    let vocab_str = serde_json::to_string(&vocab_val).unwrap_or_default();
    let merges_str = merge_lines.join("\n") + "\n";

    let tc = json!({
        "added_tokens_decoder": {
            "151643": {"content": "<|endoftext|>", "special": true, "lstrip": false, "rstrip": false, "single_word": false, "normalized": false},
            "151644": {"content": "<|im_start|>", "special": true, "lstrip": false, "rstrip": false, "single_word": false, "normalized": false},
            "151645": {"content": "<|im_end|>", "special": true, "lstrip": false, "rstrip": false, "single_word": false, "normalized": false},
            "151671": {"content": "<tts_pad>", "special": false, "lstrip": false, "rstrip": false, "single_word": false, "normalized": false}
        },
        "split_special_tokens": false
    });
    (vocab_str, merges_str, tc.to_string())
}

fn make_tok() -> Res<Qwen3Tokenizer> {
    let (v, m, tc) = synth_parts();
    Ok(Qwen3Tokenizer::from_sidecars(
        v.as_bytes(),
        m.as_bytes(),
        tc.as_bytes(),
        151_644,
        151_645,
    )?)
}

#[test]
fn bpe_hello_world_and_single_byte_golden_ids() -> Res<()> {
    assert_eq!(byte_pos(b'z'), 89);
    assert_eq!(byte_pos(b'i'), 72);
    assert_eq!(byte_pos(b't'), 83);
    assert_eq!(byte_pos(b'\n'), 198);
    assert_eq!(byte_pos(b' '), 220);

    let tok = make_tok()?;
    assert_eq!(tok.encode("hello world")?, vec![259, 264]);
    assert_eq!(tok.encode("z")?, vec![89]);
    assert_eq!(tok.encode("the")?, vec![83, 256]);
    assert_eq!(tok.encode("")?, Vec::<u32>::new());
    Ok(())
}

#[test]
fn bpe_special_tokens_split_whole_and_token_id_lookup() -> Res<()> {
    let tok = make_tok()?;
    assert_eq!(tok.im_start_id(), 151_644);
    assert_eq!(tok.im_end_id(), 151_645);
    assert_eq!(tok.token_id("<tts_pad>"), Some(151_671));
    assert_eq!(tok.token_id("<|im_start|>"), Some(151_644));
    assert_eq!(
        tok.encode("<|im_start|>hello<|im_end|>")?,
        vec![151_644, 259, 151_645]
    );
    Ok(())
}

#[test]
fn bpe_contraction_isolated_and_space_rules() -> Res<()> {
    let tok = make_tok()?;
    assert_eq!(tok.encode("it's")?, vec![72, 83, 265]);
    assert_eq!(tok.encode(" world")?, vec![264]);
    assert_eq!(
        tok.encode("world")?,
        vec![
            byte_pos(b'w'),
            byte_pos(b'o'),
            byte_pos(b'r'),
            byte_pos(b'l'),
            byte_pos(b'd')
        ]
    );
    Ok(())
}

#[test]
fn bpe_refuses_bad_vocab_merges_and_special_id_mismatch() -> Res<()> {
    let (v, m, tc) = synth_parts();
    type BadCase = (Vec<u8>, Vec<u8>, Vec<u8>, u32, u32);
    let bad: Vec<BadCase> = vec![
        (
            b"[]".to_vec(),
            m.clone().into_bytes(),
            tc.clone().into_bytes(),
            151_644,
            151_645,
        ),
        (
            br#"{"a":"not_u32"}"#.to_vec(),
            m.clone().into_bytes(),
            tc.clone().into_bytes(),
            151_644,
            151_645,
        ),
        (
            v.clone().into_bytes(),
            b"".to_vec(),
            tc.clone().into_bytes(),
            151_644,
            151_645,
        ),
        (
            v.clone().into_bytes(),
            b"a b c\n".to_vec(),
            tc.clone().into_bytes(),
            151_644,
            151_645,
        ),
        (
            v.clone().into_bytes(),
            m.clone().into_bytes(),
            tc.clone().into_bytes(),
            999_999,
            151_645,
        ),
        (v.into_bytes(), m.into_bytes(), tc.into_bytes(), 151_644, 1),
    ];
    for (i, (vb, mb, tcb, is_id, ie_id)) in bad.into_iter().enumerate() {
        let res = Qwen3Tokenizer::from_sidecars(&vb, &mb, &tcb, is_id, ie_id);
        assert!(
            matches!(res, Err(Error::WeightsInvalid { .. })),
            "case {i} must return WeightsInvalid, got {res:?}"
        );
    }
    Ok(())
}

#[test]
fn bpe_refuses_non_utf8_merges_and_bad_tokenizer_config() -> Res<()> {
    let (v, m, tc) = synth_parts();
    let cases = [
        (
            v.clone().into_bytes(),
            b"\xff\xfe".to_vec(),
            tc.clone().into_bytes(),
        ),
        (v.into_bytes(), m.into_bytes(), b"{broken".to_vec()),
    ];
    for (i, (vb, mb, tcb)) in cases.into_iter().enumerate() {
        let res = Qwen3Tokenizer::from_sidecars(&vb, &mb, &tcb, 151_644, 151_645);
        assert!(
            matches!(res, Err(Error::WeightsInvalid { .. })),
            "utf8/json case {i} must return WeightsInvalid"
        );
    }
    Ok(())
}
