//! C26 UI tests: meter label/% consistency and honest estimated flag on fallbacks.

use crate::app::{AppState, Message};

#[test]
fn context_meter_label_percent_matches_rounded_tokens_at_680k_and_over_100() {
    let st = AppState {
        context_window: Some(1_048_576),
        last_usage: Some((680_000, 500)),
        ..Default::default()
    };
    let (label, bar_pct) = st.context_meter_view().expect("meter view exists");
    assert_eq!(
        label, "Context: 680K / 1.05M (65%)",
        "screenshot label Context: 680K / 1.05M (64%) must become consistent rounded 65%"
    );
    assert_eq!(bar_pct, 65);

    for used in 679_500u64..=680_499 {
        let st = AppState {
            context_window: Some(1_048_576),
            last_usage: Some((used, 100)),
            ..Default::default()
        };
        let (l, bp) = st
            .context_meter_view()
            .unwrap_or_else(|| panic!("label for {used}"));
        assert_eq!(
            l, "Context: 680K / 1.05M (65%)",
            "every used formatting as 680K at window 1,048,576 rounds to 65% (got {l})"
        );
        assert_eq!(bp, 65);
    }

    // Above window: label shows real percent (>100, never fake clamped 100%), bar fill capped at 100.
    let over = AppState {
        context_window: Some(1_000_000),
        last_usage: Some((1_250_000, 10)),
        ..Default::default()
    };
    let (olabel, obar) = over.context_meter_view().expect("over meter view");
    assert!(
        olabel.contains("(125%)"),
        "label shows truthful percent above 100: {olabel}"
    );
    assert_eq!(obar, 100, "bar fill fraction capped at 100");
}

#[test]
fn context_meter_zero_usage_streaming_fallback_marked_estimated_with_tilde() {
    let mut st = AppState {
        context_window: Some(1_048_576),
        last_usage: Some((700_000, 100)),
        session_tokens: (700_000, 100),
        ..Default::default()
    };
    st.update(Message::ReplyStarted);
    assert!(
        st.streaming.is_some(),
        "ReplyStarted opens streaming buffer"
    );
    let (used, estimated) = st.context_occupancy().unwrap_or((0, false));
    assert!(used > 0);
    assert!(
        estimated,
        "streaming fallback without fresh report of current turn must be marked estimated=true (got exact flag false -> {used})"
    );
    let (label, _) = st.context_meter_view().expect("label");
    assert!(
        label.contains('~'),
        "estimate fallback label carries ~ prefix: {label}"
    );
}
