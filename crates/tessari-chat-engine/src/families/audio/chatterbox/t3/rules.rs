//! Non-ignored tests for seeded repeatability, token cleanup, T3 key sets, params and cancel taxonomy.

use std::collections::BTreeSet;

use rand::SeedableRng;

use super::sampling::{sample_next_token, SamplingParams};
use super::{
    check_cancel, drop_invalid_speech_tokens, expected_t3_keys, validate_t3_key_set, T3TalkerParams,
};
use crate::cancel::CancelToken;
use crate::error::{Error, ErrorCategory};

#[test]
fn chatterbox_t3_seeded_rng_sampling_repeat_and_control() {
    let logits = vec![0.5f32; 256]; // uniform base logits so seed controls draw order
    let params = SamplingParams {
        temperature: 1.0,
        repetition_penalty: 1.0,
        min_p: 0.0,
        top_p: 1.0,
    };
    let ids: Vec<i64> = Vec::new();

    let mut r1 = rand::rngs::StdRng::seed_from_u64(42);
    let seq1: Vec<usize> = (0..32)
        .map(|_| sample_next_token(&logits, &ids, &params, &mut r1).expect("sample ok"))
        .collect();
    let mut r2 = rand::rngs::StdRng::seed_from_u64(42);
    let seq2: Vec<usize> = (0..32)
        .map(|_| sample_next_token(&logits, &ids, &params, &mut r2).expect("sample ok"))
        .collect();
    let mut r3 = rand::rngs::StdRng::seed_from_u64(777);
    let seq3: Vec<usize> = (0..32)
        .map(|_| sample_next_token(&logits, &ids, &params, &mut r3).expect("sample ok"))
        .collect();

    assert_eq!(
        seq1, seq2,
        "same seed must yield identical sampled sequence"
    );
    assert_ne!(
        seq1, seq3,
        "different seed must yield different sequence (control arm)"
    );
    assert!(
        seq1.iter().any(|&x| x != seq1[0]),
        "uniform sampling sequence not constant all-one index"
    );
}

#[test]
fn chatterbox_t3_drop_invalid_tokens_sos_eos_slices() {
    assert_eq!(
        drop_invalid_speech_tokens(&[6561, 10, 20, 6562, 30]).unwrap(),
        vec![10, 20]
    );
    assert_eq!(drop_invalid_speech_tokens(&[10, 20]).unwrap(), vec![10, 20]);
    assert_eq!(
        drop_invalid_speech_tokens(&[6561, 10, 6562]).unwrap(),
        vec![10]
    );
    assert_eq!(
        drop_invalid_speech_tokens(&[10, 6562, 20, 6561]).unwrap(),
        Vec::<i64>::new(),
        "end < start slice empty"
    );
    assert_eq!(
        drop_invalid_speech_tokens(&[6562]).unwrap(),
        Vec::<i64>::new()
    );
    assert_eq!(
        drop_invalid_speech_tokens(&[6561, 6561, 7, 6562]).unwrap(),
        vec![6561, 7],
        "starts after FIRST SoS"
    );
}

#[test]
fn chatterbox_t3_expected_keys_292_and_strict_validation() {
    let keys = expected_t3_keys();
    assert_eq!(keys.len(), 292);
    assert!(validate_t3_key_set(&keys).is_ok());
    let mut missing = keys.clone();
    missing.remove("tfmr.layers.29.mlp.down_proj.weight");
    let rm = validate_t3_key_set(&missing);
    assert!(rm.is_err(), "missing T3 key must fail validate_t3_key_set");
    let mut extra = keys.clone();
    extra.insert("tfmr.layers.30.self_attn.q_proj.weight".to_string());
    assert!(
        validate_t3_key_set(&extra).is_err(),
        "extra T3 key must fail validate_t3_key_set"
    );
    let _unused: BTreeSet<String> = BTreeSet::new();
}

#[test]
fn chatterbox_t3_generation_validation_and_cancel_taxonomy() {
    let valid_params = T3TalkerParams {
        sampling: SamplingParams::defaults_multilingual(),
        cfg_weight: 0.5,
        max_new_tokens: 1000,
        seed: 42,
    };
    assert!(valid_params.validate(&[255, 716, 0]).is_ok());
    assert!(
        valid_params.validate(&[]).is_err(),
        "empty text tokens refused"
    );
    assert_eq!(
        valid_params.validate(&[]).unwrap_err().category(),
        ErrorCategory::Validation
    );

    let mut bad_p = valid_params;
    bad_p.sampling.temperature = 0.0;
    assert!(
        bad_p.validate(&[255, 716, 0]).is_err(),
        "zero temperature refused by T3TalkerParams"
    );

    let mut bad_cfg = valid_params;
    bad_cfg.cfg_weight = f32::NAN;
    assert!(
        bad_cfg.validate(&[255, 716, 0]).is_err(),
        "NaN cfg_weight refused"
    );

    let tok = CancelToken::new();
    assert!(
        check_cancel(&tok).is_ok(),
        "non-cancelled token passes check_cancel"
    );
    tok.cancel();
    let e: Error = check_cancel(&tok).expect_err("cancelled token must return Err");
    assert!(
        matches!(e, Error::Cancelled),
        "expected Error::Cancelled variant"
    );
    assert_eq!(e.code(), "cancelled");
    assert_eq!(
        e.category(),
        ErrorCategory::Conflict,
        "Error::Cancelled maps to Conflict category per crate taxonomy"
    );
}
