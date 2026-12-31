//! Tests for seeded sampling draws and the cancellable code-step loop seam.

use rand::rngs::StdRng;
use rand::SeedableRng;

use crate::error::Error;

use super::warper_tests::{is_val_err, sp, Res};
use super::{apply_main_talker_processors, run_cancellable_code_loop, sample_or_argmax};

#[test]
fn warper_sample_greedy_seeded_reproducibility_and_finite_support() -> Res<()> {
    let logits = [-1.0f32, 3.0, 2.0];
    for _ in 0..10 {
        let mut rng = StdRng::seed_from_u64(1);
        assert_eq!(
            sample_or_argmax(&logits, &sp(false, 0.0, 0, 1.0), &mut rng)?,
            1
        );
    }

    let smp = sp(true, 0.9, 10, 0.95);
    let many = [0.0f32; 32];
    let mut draws_a = Vec::new();
    let mut rng_a = StdRng::seed_from_u64(12345);
    for _ in 0..16 {
        draws_a.push(sample_or_argmax(&many, &smp, &mut rng_a)?);
    }
    for _ in 0..10 {
        let mut fresh = StdRng::seed_from_u64(12345);
        assert_eq!(sample_or_argmax(&many, &smp, &mut fresh)?, draws_a[0]);
    }
    let mut rng_b = StdRng::seed_from_u64(12345);
    let mut draws_b = Vec::new();
    for _ in 0..16 {
        draws_b.push(sample_or_argmax(&many, &smp, &mut rng_b)?);
    }
    assert_eq!(draws_a, draws_b, "same seed reproduces sequence");

    let mut rng_c = StdRng::seed_from_u64(999);
    let mut draws_c = Vec::new();
    for _ in 0..16 {
        draws_c.push(sample_or_argmax(&many, &smp, &mut rng_c)?);
    }
    assert_ne!(draws_a, draws_c, "different seeds give distinct sequences");

    let mut sup = [0.0f32; 10];
    sup[3] = f32::NEG_INFINITY;
    let plain = sp(true, 1.0, 0, 1.0);
    let mut rng_s = StdRng::seed_from_u64(7);
    for _ in 0..50 {
        assert_ne!(
            sample_or_argmax(&sup, &plain, &mut rng_s)?,
            3,
            "-inf never drawn"
        );
    }

    let mut rng_k = StdRng::seed_from_u64(42);
    let four = [5.0f32, 4.0, 1.0, 0.0];
    for _ in 0..30 {
        let idx = sample_or_argmax(&four, &sp(true, 1.0, 2, 1.0), &mut rng_k)?;
        assert!(
            idx == 0 || idx == 1,
            "top_k=2 samples only tokens 0 or 1, got {idx}"
        );
    }
    Ok(())
}

#[test]
fn warper_sample_refuses_bad_sampling_temperature_and_size_mismatch() {
    for bad_t in [0.0f32, -0.5, f32::NAN] {
        let mut rng = StdRng::seed_from_u64(1);
        assert!(
            is_val_err(sample_or_argmax(
                &[1.0, 2.0],
                &sp(true, bad_t, 0, 1.0),
                &mut rng
            )),
            "temp {bad_t} refused when sampling"
        );
    }
    let mut rng2 = StdRng::seed_from_u64(1);
    assert!(is_val_err(sample_or_argmax(
        &[],
        &sp(false, 1.0, 0, 1.0),
        &mut rng2
    )));
    let mut small = [1.0f32; 10];
    assert!(is_val_err(apply_main_talker_processors(
        &mut small,
        11,
        0,
        0,
        1.0,
        &[]
    )));
}

#[test]
fn warper_cancellable_code_loop_cancel_eos_and_zero_budget() {
    assert!(is_val_err(run_cancellable_code_loop(
        0,
        || Ok(()),
        |_s, _h| Ok(Some(1))
    )));

    let mut calls = 0usize;
    let mut checks = 0usize;
    let res = run_cancellable_code_loop(
        10,
        || {
            let stop_now = checks >= 3;
            checks += 1;
            if stop_now {
                Err(Error::Cancelled)
            } else {
                Ok(())
            }
        },
        |_step, _hist| {
            calls += 1;
            Ok(Some(100 + u32::try_from(calls).unwrap_or(0)))
        },
    );
    assert!(
        matches!(res, Err(Error::Cancelled)),
        "expected Cancelled, got {res:?}"
    );
    assert_eq!(calls, 3, "no extra step runs after cancellation");

    let ok = run_cancellable_code_loop(
        10,
        || Ok(()),
        |step, _hist| {
            if step == 2 {
                Ok(None)
            } else {
                Ok(Some(7 + u32::try_from(step).unwrap_or(0)))
            }
        },
    );
    assert_eq!(
        ok.ok(),
        Some(vec![7, 8]),
        "EOS None stops without appending and without extra steps"
    );
}
