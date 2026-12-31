//! Golden and validation tests for the multilingual grapheme tokenizer.

use serde::Deserialize;

use super::tokenizer::vocab::SUPPORTED_LANGUAGE_CODES;
use super::tokenizer::MtlTokenizer;
use crate::error::ErrorCategory;

#[derive(Deserialize)]
struct TokDoc {
    cases: Vec<TokCase>,
    count: usize,
}

#[derive(Deserialize)]
struct TokCase {
    language_id: String,
    input_text: String,
    preprocessed_text: String,
    token_ids: Vec<i64>,
}

fn tok_doc() -> TokDoc {
    serde_json::from_str(include_str!("fixtures/tokenizer_cases.json"))
        .expect("tokenizer fixture parses")
}

fn tokenizer() -> MtlTokenizer {
    MtlTokenizer::from_bytes(include_bytes!(
        "fixtures/grapheme_mtl_merged_expanded_v1.json"
    ))
    .expect("tokenizer loads bundled vocabulary JSON")
}

fn assert_token_cases_match(tok: &MtlTokenizer, cases: &[TokCase]) {
    let mut failures = Vec::new();
    for c in cases {
        match tok.text_to_tokens(&c.input_text, Some(&c.language_id)) {
            Ok(ids) if ids == c.token_ids => {}
            Ok(ids) => failures.push(format!(
                "lang={} input={:?} got {} ids (head {:?}) expected {} ids (head {:?})",
                c.language_id,
                c.input_text,
                ids.len(),
                &ids[..ids.len().min(6)],
                c.token_ids.len(),
                &c.token_ids[..c.token_ids.len().min(6)]
            )),
            Err(e) => failures.push(format!("lang={} encode error: {e}", c.language_id)),
        }
    }
    assert!(
        failures.is_empty(),
        "tokenizer mismatches:\n{}",
        failures.join("\n")
    );
}

#[test]
fn chatterbox_tokenizer_golden_ids_ru_exact() {
    let d = tok_doc();
    assert_eq!(d.count, 16);
    let cases: Vec<TokCase> = d
        .cases
        .into_iter()
        .filter(|c| c.language_id == "ru")
        .collect();
    assert_eq!(cases.len(), 5);
    let tok = tokenizer();
    assert_token_cases_match(&tok, &cases);
    for c in &cases {
        let ids = tok.encode(&c.input_text, Some("ru")).unwrap_or_default();
        assert_eq!(
            ids.first().copied(),
            Some(716),
            "ru language token id first"
        );
    }
}

#[test]
fn chatterbox_tokenizer_golden_ids_en_exact() {
    let d = tok_doc();
    let cases: Vec<TokCase> = d
        .cases
        .into_iter()
        .filter(|c| c.language_id == "en")
        .collect();
    assert_eq!(cases.len(), 4);
    let tok = tokenizer();
    assert_token_cases_match(&tok, &cases);
    for c in &cases {
        let first = tok
            .encode(&c.input_text, Some("en"))
            .unwrap_or_default()
            .first()
            .copied();
        assert_eq!(first, Some(708));
    }
}

#[test]
fn chatterbox_tokenizer_golden_ids_other_latin_exact() {
    let d = tok_doc();
    let cases: Vec<TokCase> = d
        .cases
        .into_iter()
        .filter(|c| c.language_id != "ru" && c.language_id != "en")
        .collect();
    assert_eq!(cases.len(), 7);
    assert_token_cases_match(&tokenizer(), &cases);
}

#[test]
fn chatterbox_tokenizer_preprocess_lowercase_then_nfkd_order() {
    let tok = tokenizer();
    let d = tok_doc();
    let mut bad = Vec::new();
    for c in &d.cases {
        let got = tok.preprocess_text(&c.input_text, true, true);
        if got != c.preprocessed_text {
            bad.push(format!("got {got:?} expected {:?}", c.preprocessed_text));
        }
    }
    assert!(
        bad.is_empty(),
        "preprocess_text mismatches:\n{}",
        bad.join("\n")
    );
    assert_eq!(tok.preprocess_text("Élan", true, false), "élan");
    assert_eq!(tok.preprocess_text("Élan", true, true), "e\u{301}lan");
    assert_eq!(tok.preprocess_text("Élan", false, true), "E\u{301}lan");
}

#[test]
fn chatterbox_tokenizer_language_token_placement_and_space_literal() {
    let tok = tokenizer();
    let d = tok_doc();
    let c = &d.cases[1];
    assert_eq!(c.token_ids.first().copied(), Some(716));
    assert!(
        c.token_ids.contains(&2),
        "golden tokens contain [SPACE] id 2"
    );
    let ids = tok.encode(&c.input_text, Some("ru")).unwrap_or_default();
    assert_eq!(ids, c.token_ids, "multi-word ru tokens exact with [SPACE]");
    assert_ne!(
        ids.first().copied(),
        Some(255),
        "encode must not prepend SOT token"
    );
}

#[test]
fn chatterbox_tokenizer_invalid_language_refused_and_case_insensitive_ru() {
    let tok = tokenizer();
    for bad_lang in ["xx", "zz", "english"] {
        let r = tok.encode("hello", Some(bad_lang));
        assert!(
            r.is_err(),
            "unsupported language {bad_lang} must be refused"
        );
        assert_eq!(r.unwrap_err().category(), ErrorCategory::Validation);
    }
    assert_eq!(SUPPORTED_LANGUAGE_CODES.len(), 23);
    let upper_ru = tok.encode("Привет", Some("RU")).unwrap_or_default();
    assert_eq!(
        upper_ru,
        vec![716, 1136, 1137, 1130, 1124, 1127, 1139],
        "uppercase RU maps to [ru] token"
    );
}

#[test]
fn chatterbox_tokenizer_special_scripts_ko_exact_and_zh_ja_explicitly_unsupported() {
    let tok = tokenizer();
    assert_eq!(
        tok.encode("가나다", Some("ko")).unwrap_or_default(),
        vec![724, 1783, 1880, 1785, 1880, 1786, 1880]
    );
    assert_eq!(
        tok.encode("한국어", Some("ko")).unwrap_or_default(),
        vec![724, 1801, 1880, 1954, 1783, 1893, 1951, 1794, 1884]
    );
    for lang in ["zh", "ja"] {
        let r = tok.encode("テスト", Some(lang));
        assert!(r.is_err(), "script {lang} must not fake-tokenize");
        let err = r.unwrap_err();
        assert_eq!(err.category(), ErrorCategory::Unavailable);
        assert_eq!(err.code(), "unsupported");
    }
}

#[test]
fn chatterbox_tokenizer_from_file_matches_from_bytes() {
    let dir = std::env::temp_dir().join(format!("tch_tok_{}", uuid::Uuid::new_v4().simple()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let file_path = dir.join("vocab.json");
    std::fs::write(
        &file_path,
        include_bytes!("fixtures/grapheme_mtl_merged_expanded_v1.json"),
    )
    .expect("write temp vocab");
    let from_file = MtlTokenizer::from_file(&file_path);
    assert!(
        from_file.is_ok(),
        "from_file must load vocab: {from_file:?}"
    );
    let c = &tok_doc().cases[0];
    let got = from_file.map(|t| t.text_to_tokens(&c.input_text, Some(&c.language_id)));
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(
        got.expect("from_file loaded").expect("encode ok"),
        c.token_ids
    );
}
