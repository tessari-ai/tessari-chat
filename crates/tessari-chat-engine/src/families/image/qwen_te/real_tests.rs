//! Real HuggingFace `tokenizer.json` parity against frozen processor/tokenizer goldens (ignored by default).

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use serde::Deserialize;
use sha2::{Digest, Sha256};

use super::config::IMAGE_TOKEN_ID;
use super::preprocess::TE_MERGE_SIZE;
use super::{build_tokenized_prompt, TeTokenizer};
use crate::error::{Error, Result};

const HF_TOKENIZER_JSON: &str = "/Users/boogvar/.cache/huggingface/hub/models--Qwen--Qwen-Image-2.1/snapshots/d26bb61231c349cf6b7896fa83353113880e1ba3/processor/tokenizer.json";

#[derive(Debug, Deserialize)]
struct TokCase {
    text: String,
    expected_ids: Vec<u32>,
    len: usize,
}

#[derive(Debug, Deserialize)]
struct TokFixtures {
    tokenizer_json_sha256: String,
    cases: Vec<TokCase>,
    chat_template_system_str: String,
    chat_template_system_ids: Vec<u32>,
    drop_idx: usize,
}

#[derive(Debug, Deserialize)]
struct ProcCase {
    prompt: String,
    formatted_text: String,
    expanded_text: String,
    image_grid_thw: Vec<Vec<u32>>,
    input_ids: Vec<u32>,
    image_pad_count: usize,
}

#[derive(Debug, Deserialize)]
struct ProcFixtures {
    cases: Vec<ProcCase>,
    drop_idx: usize,
}

fn sha256_hex(bytes: &[u8]) -> Result<String> {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(digest.len() * 2);
    for b in digest {
        write!(&mut out, "{b:02x}").map_err(|_| Error::validation("hex format write failed"))?;
    }
    Ok(out)
}

fn grids_of(raw: &[Vec<u32>]) -> Result<Vec<[u32; 3]>> {
    raw.iter()
        .map(|g| {
            g.clone()
                .try_into()
                .map_err(|_| Error::validation("grid_thw entry must have 3 elements"))
        })
        .collect()
}

#[test]
#[ignore = "reads real HF tokenizer.json on disk verified 8/8 vs processor/tokenizer goldens"]
fn real_te_tokenizer_and_processor_ids_parity() -> Result<()> {
    let tok_path = PathBuf::from(HF_TOKENIZER_JSON);
    assert!(
        Path::new(&tok_path).is_file(),
        "missing HF tokenizer.json at {}",
        tok_path.display()
    );
    let raw_bytes = std::fs::read(&tok_path).map_err(|e| Error::WeightsInvalid {
        detail: format!("read tokenizer.json failed: {e}"),
    })?;
    let tok_fx: TokFixtures =
        serde_json::from_str(include_str!("fixtures/tokenizer_fixtures.json"))
            .map_err(|e| Error::validation(format!("parse tokenizer fixture: {e}")))?;
    let proc_fx: ProcFixtures =
        serde_json::from_str(include_str!("fixtures/processor_fixtures.json"))
            .map_err(|e| Error::validation(format!("parse processor fixture: {e}")))?;

    let got_sha = sha256_hex(&raw_bytes)?;
    assert_eq!(
        got_sha, tok_fx.tokenizer_json_sha256,
        "real tokenizer.json sha256 differs from golden tokenizer"
    );
    assert_eq!(tok_fx.cases.len(), 8);
    assert_eq!(proc_fx.cases.len(), 8);

    let tok = TeTokenizer::from_file(&tok_path)?;
    for (idx, c) in tok_fx.cases.iter().enumerate() {
        assert_eq!(c.len, c.expected_ids.len(), "fixture len field case {idx}");
        let got = tok.encode_ids(&c.text)?;
        assert_eq!(got, c.expected_ids, "tokenizer IDs mismatch case {idx}");
    }

    let sys_ids = tok.encode_ids(&tok_fx.chat_template_system_str)?;
    assert_eq!(sys_ids, tok_fx.chat_template_system_ids);
    assert_eq!(tok.drop_idx(), tok_fx.drop_idx);
    assert_eq!(tok_fx.drop_idx, 14);
    assert_eq!(proc_fx.drop_idx, tok_fx.drop_idx);

    let merge = usize::try_from(TE_MERGE_SIZE).map_err(|_| Error::validation("merge usize"))?;
    for (idx, c) in proc_fx.cases.iter().enumerate() {
        let grids = grids_of(&c.image_grid_thw)?;
        let tp = build_tokenized_prompt(&tok, &c.prompt, &grids, merge)?;
        assert_eq!(tp.formatted_text, c.formatted_text, "formatted case {idx}");
        assert_eq!(tp.expanded_text, c.expanded_text, "expanded case {idx}");
        assert_eq!(tp.input_ids, c.input_ids, "processor input_ids case {idx}");
        assert_eq!(
            tok.encode_ids(&c.expanded_text)?,
            c.input_ids,
            "direct expanded encode input_ids case {idx}"
        );
        let pad_count = tp
            .input_ids
            .iter()
            .filter(|&&id| id == IMAGE_TOKEN_ID)
            .count();
        assert_eq!(pad_count, c.image_pad_count, "image pad count case {idx}");
        assert_eq!(
            tp.image_pad_mask.iter().filter(|&&m| m).count(),
            c.image_pad_count,
            "image_pad_mask true count case {idx}"
        );
    }

    // Control arm 1: perturbing input text changes encoded IDs (tokenizer is not returning a constant).
    let c0 = &proc_fx.cases[0];
    let perturbed_in = format!("{} + extra suffix token", c0.prompt);
    assert_ne!(tok.encode_ids(&perturbed_in)?, c0.input_ids);

    // Control arm 2: a single changed token in expected IDs is caught by exact equality.
    let mut perturbed_expected = c0.input_ids.clone();
    let last = perturbed_expected
        .last_mut()
        .ok_or_else(|| Error::validation("empty golden input_ids"))?;
    *last = last.wrapping_add(1);
    assert_ne!(tok.encode_ids(&c0.expanded_text)?, perturbed_expected);

    println!(
        "TE_REAL_TOKENIZER_PARITY ok token_cases={} proc_cases={} drop_idx={} sha256={got_sha}",
        tok_fx.cases.len(),
        proc_fx.cases.len(),
        tok.drop_idx()
    );
    Ok(())
}
