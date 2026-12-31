//! Golden and Unicode boundary tests for punctuation normalization.

use serde::Deserialize;

use super::punc::punc_norm;

#[derive(Deserialize)]
struct PuncDoc {
    cases: Vec<PuncCase>,
    count: usize,
}

#[derive(Deserialize)]
struct PuncCase {
    input: String,
    expected: String,
}

fn assert_cases_match(cases: &[PuncCase]) {
    let mut failures = Vec::new();
    for c in cases {
        let got = punc_norm(&c.input);
        if got != c.expected {
            failures.push(format!(
                "input={:?} got={:?} expected={:?}",
                c.input, got, c.expected
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "punc_norm mismatches:\n{}",
        failures.join("\n")
    );
}

#[test]
fn chatterbox_punc_norm_golden_first_half_exact() {
    let d: PuncDoc = serde_json::from_str(include_str!("../fixtures/punc_cases.json"))
        .expect("punc fixture parses");
    assert_eq!(d.count, 24);
    assert_eq!(d.cases.len(), 24);
    assert_cases_match(&d.cases[..12]);
}

#[test]
fn chatterbox_punc_norm_golden_second_half_exact() {
    let d: PuncDoc = serde_json::from_str(include_str!("../fixtures/punc_cases.json"))
        .expect("punc fixture parses");
    assert_cases_match(&d.cases[12..]);
}

#[test]
fn chatterbox_punc_norm_unicode_and_fallback_exact() {
    let extra = [
        ("", "You need to add some text for me to talk."),
        ("ßeta", "SSeta."),
        ("😀 hello", "😀 hello."),
        ("ёжик в тумане", "Ёжик в тумане."),
        ("  привет   мир  ", "привет мир."),
        ("hello\t\nworld", "Hello world."),
        (
            "привет ... мир — тест: 5; ok",
            "Привет,  мир - тест, 5,  ok.",
        ),
    ];
    let mut bad = Vec::new();
    for (input, expected) in extra {
        let got = punc_norm(input);
        if got != expected {
            bad.push(format!("{input:?} -> {got:?}, expected {expected:?}"));
        }
    }
    assert!(
        bad.is_empty(),
        "unicode/fallback mismatches:\n{}",
        bad.join("\n")
    );
}
