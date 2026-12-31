//! Explicitly ignored real-GGUF embedded T5 tokenizer golden-ids check.

use std::path::PathBuf;

use serde_json::json;

use crate::weights::gguf::PackedGguf;

use super::tokenize::{SfxTokenizer, T5_TOKENIZER_SIDECAR};

type TestRes<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[test]
#[ignore = "reads embedded 34MB T5 tokenizer from real SFX GGUF (GOAL-021 C08)"]
fn smoke_t5_tokenizer_golden_ids() -> TestRes<()> {
    let ev = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../.bgv/projects/tessari-chat/reports/goal-021-evidence");
    let gguf = ev.join("models_cache/stable-audio-3-small-sfx-q8_0.gguf");
    let packed = PackedGguf::open(&gguf)?;
    let tbytes = packed.sidecar(T5_TOKENIZER_SIDECAR)?;
    let tok = SfxTokenizer::from_bytes(tbytes, 0, 256_000)?;

    let pad = tok.token_to_id("<pad>");
    let eos = tok.token_to_id("<eos>");
    let bos = tok.token_to_id("<bos>");
    assert_eq!(pad, Some(0));
    assert_eq!(eos, Some(1));
    assert_eq!(bos, Some(2));

    let chime = "A soft electronic chime, bright and spacious";
    let hello = "hello world";
    let c1 = tok.encode(chime)?;
    let c2 = tok.encode(chime)?;
    let h1 = tok.encode(hello)?;
    assert_eq!(c1, c2, "tokenization must be deterministic");
    assert!(!c1.is_empty() && !h1.is_empty());
    assert!(c1.len() <= 256 && h1.len() <= 256);
    assert!(c1.iter().all(|&id| id < 256_000 && id != 0));
    assert!(h1.iter().all(|&id| id < 256_000 && id != 0));

    let cp = tok.encode_prompt(chime, 256)?;
    assert_eq!(cp.valid_len, c1.len());
    assert_eq!(&cp.input_ids[..cp.valid_len], &c1[..]);
    assert!(cp.input_ids[cp.valid_len..].iter().all(|&id| id == 0));
    let mask_ones = cp.attention_mask.iter().filter(|&&m| m != 0).count();
    assert_eq!(mask_ones, cp.valid_len);

    let decoded = tok.decode(&c1)?;
    assert!(
        !decoded.trim().is_empty(),
        "decoded chime text must be non-empty"
    );
    let lp = tok.encode_prompt(hello, 256)?;
    assert_eq!(lp.valid_len, h1.len());

    let out = json!({
        "provenance": "first verified load of embedded t5gemma-b-b-ul2/tokenizer.json from real SFX GGUF via tokenizers BPE encode(text, false); cross-checked by decode non-empty, mask non-zero count == valid_len, two-encode determinism and <pad>/<eos>/<bos> ids",
        "special_ids": { "pad": pad, "eos": eos, "bos": bos },
        "pad_token_id": tok.pad_token_id(),
        "vocab_size": tok.vocab_size(),
        "chime_prompt": chime,
        "chime_ids": c1,
        "hello_prompt": hello,
        "hello_ids": h1,
        "chime_valid_len": cp.valid_len,
        "decode_chime": decoded,
        "verified_cross_checks": true,
    });
    let golden_path = ev.join("w008_sfx_token_ids_golden.json");
    if golden_path.is_file() {
        let prior: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&golden_path)?)?;
        assert_eq!(
            prior["chime_ids"], out["chime_ids"],
            "prior golden chime IDs mismatch"
        );
        assert_eq!(
            prior["hello_ids"], out["hello_ids"],
            "prior golden hello IDs mismatch"
        );
        assert_eq!(prior["verified_cross_checks"], json!(true));
    }
    std::fs::write(&golden_path, serde_json::to_string_pretty(&out)? + "\n")?;
    let read_back: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&golden_path)?)?;
    assert_eq!(read_back["chime_ids"], out["chime_ids"]);

    let again = tok.encode(chime)?;
    assert_eq!(again, c1, "subsequent tokenization must equal pinned IDs");
    println!("T5_GOLDEN_JSON {}", golden_path.display());
    println!("CHIME_IDS {:?}", c1);
    println!("HELLO_IDS {:?}", h1);
    Ok(())
}
