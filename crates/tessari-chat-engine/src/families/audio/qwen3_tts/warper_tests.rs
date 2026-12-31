//! Exact unit tests for Qwen3-TTS logits processors (temperature, top-k, top-p, penalties).

use crate::error::Error;

use super::{
    apply_main_talker_processors, apply_repetition_penalty, apply_temperature, apply_top_k,
    apply_top_p, argmax, SamplingParams,
};

pub(super) type Res<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub(super) fn sp(do_sample: bool, temperature: f32, top_k: usize, top_p: f32) -> SamplingParams {
    SamplingParams {
        do_sample,
        temperature,
        top_k,
        top_p,
        repetition_penalty: 1.0,
    }
}

pub(super) fn is_val_err<T: std::fmt::Debug>(r: crate::error::Result<T>) -> bool {
    matches!(r, Err(Error::Validation { .. }))
}

#[test]
fn warper_argmax_first_tie_values() -> Res<()> {
    assert_eq!(argmax(&[1.0, 3.0, 3.0, 2.0])?, 1);
    assert_eq!(argmax(&[-5.0, -5.0])?, 0);
    assert_eq!(argmax(&[7.0])?, 0);
    assert_eq!(argmax(&[f32::NEG_INFINITY, 2.0])?, 1);
    Ok(())
}

#[test]
fn warper_refuses_empty_argmax_and_bad_top_p() {
    assert!(is_val_err(argmax(&[])));
    let mut s = [1.0f32, 2.0];
    assert!(is_val_err(apply_top_p(&mut s, -0.1)));
}

#[test]
fn warper_refuses_bad_temperature_and_bad_penalty() {
    for bad_t in [0.0f32, -1.0, f32::NAN, f32::INFINITY] {
        let mut s = [1.0f32, 2.0];
        assert!(
            is_val_err(apply_temperature(&mut s, bad_t)),
            "temperature {bad_t} refused"
        );
    }
    for bad_p in [0.0f32, -2.0, f32::NAN] {
        let mut s = [1.0f32, 2.0];
        assert!(
            is_val_err(apply_repetition_penalty(&mut s, &[0], bad_p)),
            "penalty {bad_p} refused"
        );
    }
}

#[test]
fn warper_temperature_and_repetition_penalty_exact_math() -> Res<()> {
    let mut s = [2.0f32, -4.0];
    apply_temperature(&mut s, 2.0)?;
    assert_eq!(s, [1.0, -2.0]);

    let mut r = [4.0f32, -6.0, 8.0];
    apply_repetition_penalty(&mut r, &[0, 0, 1, 99], 2.0)?;
    assert_eq!(
        r,
        [2.0, -12.0, 8.0],
        "history penalized once, negative multiplied, out-of-range skipped"
    );

    let mut r2 = [2.0f32, -4.0];
    apply_repetition_penalty(&mut r2, &[0, 1], 0.5)?;
    assert_eq!(
        r2,
        [4.0, -2.0],
        "positive divided by 0.5, negative multiplied by 0.5"
    );

    let mut r3 = [3.0f32, 5.0];
    apply_repetition_penalty(&mut r3, &[], 0.0)?;
    assert_eq!(
        r3,
        [3.0, 5.0],
        "empty history returns before penalty check like HF"
    );
    Ok(())
}

#[test]
fn warper_top_k_ties_threshold_and_noop_bounds() -> Res<()> {
    let mut a = [10.0f32, 8.0, 8.0, 8.0, 1.0];
    apply_top_k(&mut a, 2)?;
    assert_eq!(
        &a[..4],
        &[10.0, 8.0, 8.0, 8.0],
        "all ties at threshold 8.0 kept"
    );
    assert_eq!(a[4], f32::NEG_INFINITY);

    let mut b = [5.0f32, 5.0, 1.0];
    apply_top_k(&mut b, 1)?;
    assert_eq!(b, [5.0, 5.0, f32::NEG_INFINITY]);

    let orig = [3.0f32, 1.0, 2.0];
    for k in [0usize, 3, 10] {
        let mut c = orig;
        apply_top_k(&mut c, k)?;
        assert_eq!(c, orig, "top_k={k} is no-op");
    }
    let mut d = [1.0f32, 3.0, 2.0];
    apply_top_k(&mut d, 2)?;
    assert_eq!(d, [f32::NEG_INFINITY, 3.0, 2.0]);
    Ok(())
}

#[test]
fn warper_top_p_cumulative_cutoff_and_min_keep() -> Res<()> {
    let mut a = [0.0f32, 0.0, 0.0];
    apply_top_p(&mut a, 0.5)?;
    assert_eq!(
        a,
        [f32::NEG_INFINITY, 0.0, 0.0],
        "top_p=0.5 removes only first"
    );

    let mut b = [0.0f32, 0.0, 0.0];
    apply_top_p(&mut b, 0.3)?;
    assert_eq!(
        b,
        [f32::NEG_INFINITY, f32::NEG_INFINITY, 0.0],
        "top_p=0.3 removes 0 and 1"
    );

    let mut tiny = [0.0f32, 0.0, 0.0];
    apply_top_p(&mut tiny, 0.001)?;
    assert_eq!(
        tiny,
        [f32::NEG_INFINITY, f32::NEG_INFINITY, 0.0],
        "min_keep=1 protects last token"
    );

    let mut c = [f32::NEG_INFINITY, 0.0, 0.0];
    apply_top_p(&mut c, 0.5)?;
    assert_eq!(
        c,
        [f32::NEG_INFINITY, f32::NEG_INFINITY, 0.0],
        "cum == remove_mass (0.5<=0.5) removed"
    );

    let mut d = [1.0f32, 2.0, 3.0];
    apply_top_p(&mut d, 1.0)?;
    assert_eq!(d, [1.0, 2.0, 3.0], "top_p=1.0 disabled");
    Ok(())
}

#[test]
fn warper_main_talker_eos_suppression_and_vocab1100_edges() -> Res<()> {
    let mut l1 = vec![1.0f32; 1100];
    l1[75] = 2.0;
    l1[76] = 3.0;
    l1[1076] = 7.0;
    l1[1075] = 5.0;
    apply_main_talker_processors(&mut l1, 1100, 1076, 2, 1.0, &[])?;
    assert_eq!(l1[75], 2.0, "vocab-1024 boundary: token 75 NOT suppressed");
    assert_eq!(
        l1[76],
        f32::NEG_INFINITY,
        "vocab-1024 boundary: token 76 IS suppressed"
    );
    assert_eq!(l1[1075], f32::NEG_INFINITY);
    assert_eq!(l1[1076], 7.0, "codec_eos inside tail exempt at step>=2");

    for (step, expect_inf) in [(0usize, true), (1, true), (2, false)] {
        let mut l = vec![1.0f32; 1100];
        l[50] = 9.0;
        apply_main_talker_processors(&mut l, 1100, 50, step, 1.0, &[])?;
        if expect_inf {
            assert_eq!(l[50], f32::NEG_INFINITY, "EOS forced -inf at step {step}");
        } else {
            assert_eq!(l[50], 9.0, "EOS allowed at step {step}");
        }
    }

    let mut l5 = vec![4.0f32; 1100];
    apply_main_talker_processors(&mut l5, 1100, 2, 5, 2.0, &[10, 10])?;
    assert_eq!(
        l5[10], 2.0,
        "main talker repetition penalty applied once outside tail"
    );

    let mut small = vec![3.0f32; 10];
    apply_main_talker_processors(&mut small, 10, 4, 2, 1.0, &[])?;
    for (i, v) in small.iter().enumerate() {
        if i == 4 {
            assert_eq!(*v, 3.0);
        } else {
            assert_eq!(*v, f32::NEG_INFINITY);
        }
    }
    Ok(())
}
