//! Unit tests for streaming alignment analyzer heuristics (suppression, repetition and continuity).

use super::analyzer::AlignmentStreamAnalyzer;

fn make_attn_for_target(
    s: usize,
    target_col: usize,
    q_len: usize,
    kv_len: usize,
    slice_i: usize,
) -> Vec<f32> {
    let mut m = vec![0.01f32; q_len * kv_len];
    let active_rows: Vec<usize> = if q_len > 1 {
        (q_len - 2..q_len).collect()
    } else {
        vec![0]
    };
    for &r in &active_rows {
        for c in 0..kv_len {
            m[r * kv_len + c] = 0.02;
        }
        let abs_col = slice_i + target_col.min(s.saturating_sub(1));
        if abs_col < kv_len {
            m[r * kv_len + abs_col] = 0.85;
        }
    }
    m
}

fn logits_test() -> Vec<f32> {
    vec![1.0f32; 8194]
}

#[test]
fn chatterbox_t3_analyzer_early_eos_suppression_and_row_growth() {
    let s = 10usize;
    let len_cond = 4usize;
    let slice_j = len_cond + s;
    let eos = 6562usize;
    let mut az = AlignmentStreamAnalyzer::new(s, len_cond, eos);
    let logits = logits_test();

    let m0 = make_attn_for_target(s, 0, slice_j + 2, slice_j + 2, len_cond);
    let mats = vec![m0.clone(), m0.clone(), m0];
    let (l0, info0) = az
        .step(&logits, Some(6561), &mats, slice_j + 2, slice_j + 2)
        .expect("step 0 ok");
    assert_eq!(l0.len(), 8194);
    assert_eq!(az.accumulated_rows(), 2);
    assert!(info0.suppressed_eos);
    assert_eq!(l0[eos], -32768.0);
    assert!(!info0.forced_eos);

    for t in 1..3 {
        let m = make_attn_for_target(s, t, 1, slice_j + 2 + t, len_cond);
        let mats1 = vec![m.clone(), m.clone(), m];
        let (lt, it) = az
            .step(&logits, Some(7000 + t as i64), &mats1, 1, slice_j + 2 + t)
            .expect("step ok");
        assert_eq!(lt.len(), 8194);
        assert_eq!(az.accumulated_rows(), 2 + t);
        assert!(it.suppressed_eos);
    }
}

#[test]
fn chatterbox_t3_analyzer_token_repetition_forces_eos_and_control() {
    let s = 8usize;
    let len_cond = 2usize;
    let q_pre = len_cond + s + 2;
    let mut az = AlignmentStreamAnalyzer::new(s, len_cond, 6562);
    let m = vec![0.05f32; q_pre * q_pre];
    let logits = logits_test();

    let (_l0, i0) = az
        .step(
            &logits,
            Some(100),
            &[m.clone(), m.clone(), m.clone()],
            q_pre,
            q_pre,
        )
        .expect("s0");
    assert!(!i0.forced_eos && !i0.token_repetition);
    let m1 = vec![0.05f32; q_pre + 1];
    let (_l1, i1) = az
        .step(
            &logits,
            Some(42),
            &[m1.clone(), m1.clone(), m1],
            1,
            q_pre + 1,
        )
        .expect("s1");
    assert!(!i1.forced_eos);
    let m2 = vec![0.05f32; q_pre + 2];
    let (l2, i2) = az
        .step(
            &logits,
            Some(42),
            &[m2.clone(), m2.clone(), m2],
            1,
            q_pre + 2,
        )
        .expect("s2");
    assert!(i2.token_repetition);
    assert!(i2.forced_eos);
    assert_eq!(l2[6562], 32768.0);
    assert_eq!(l2[0], -32768.0);

    let mut az2 = AlignmentStreamAnalyzer::new(s, len_cond, 6562);
    let mut last_forced = false;
    for (idx, tok) in [101i64, 202, 303].into_iter().enumerate() {
        let ql = if idx == 0 { q_pre } else { 1 };
        let kvl = q_pre + idx;
        let mc = vec![0.05f32; ql * kvl];
        let (_, inf) = az2
            .step(&logits, Some(tok), &[mc.clone(), mc.clone(), mc], ql, kvl)
            .expect("control step");
        last_forced = inf.forced_eos;
    }
    assert!(
        !last_forced,
        "distinct tokens must NOT trigger forced EOS (control arm)"
    );
}

#[test]
fn chatterbox_t3_analyzer_discontinuity_keeps_text_position() {
    let s = 20usize;
    let len_cond = 2usize;
    let slice_j = len_cond + s;
    let q_pre = slice_j + 2;
    let mut az = AlignmentStreamAnalyzer::new(s, len_cond, 6562);
    // Build attention with high peak at slice column `tc` and small background elsewhere.
    let build = |tc: usize, ql: usize, kvl: usize| -> Vec<f32> {
        let mut m = vec![0.002f32; ql * kvl];
        let rows: Vec<usize> = if ql > 1 {
            (slice_j..ql).collect()
        } else {
            vec![0]
        };
        for r in rows {
            m[r * kvl + (len_cond + tc.min(s - 1))] = 0.95;
        }
        m
    };

    let m0 = build(0, q_pre, q_pre);
    let (_, i0) = az
        .step(&logits_test(), None, &[m0], q_pre, q_pre)
        .expect("s0");
    assert_eq!(i0.text_position, 0);

    // Steady 14 steps with peak held at text position 0 -> text_position stays 0 and curr_frame_pos reaches 14.
    let mut last_info = i0;
    for t in 1..=14usize {
        let m = build(0, 1, q_pre + t);
        let (_, inf) = az
            .step(&logits_test(), Some(10 + t as i64), &[m], 1, q_pre + t)
            .expect("steady step");
        assert!(!inf.discontinuity);
        assert_eq!(inf.text_position, 0);
        last_info = inf;
    }
    assert_eq!(last_info.text_position, 0);

    // Now curr_frame_pos is 14 (cols 0..=14 unmasked): jump peak to column 12 (unmasked, diff 12 >= 7 -> discontinuity).
    let m_jump = build(12, 1, q_pre + 15);
    let (_, ij) = az
        .step(&logits_test(), Some(50), &[m_jump], 1, q_pre + 15)
        .expect("jump step");
    assert!(ij.discontinuity, "large jump must set discontinuity=true");
    assert_eq!(
        ij.text_position, 0,
        "discontinuity must NOT update text_position"
    );
}
