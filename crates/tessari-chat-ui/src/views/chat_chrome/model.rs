//! Pure view-model helpers for global top bar technical info and truthful live tok/s.

use crate::app::AppState;

pub(crate) const TPS_IDLE_CUTOFF_MS: i64 = 1500;

/// Instantaneous displayed tok/s: falls to exact 0.0 after inactivity cutoff with no new tokens.
pub(crate) fn live_tok_per_second(
    tokens: u64,
    active_ms: i64,
    last_activity_ms: i64,
    now_ms: i64,
) -> f64 {
    if tokens == 0 || now_ms.saturating_sub(last_activity_ms) >= TPS_IDLE_CUTOFF_MS {
        return 0.0;
    }
    let ms = active_ms.clamp(100, 3_600_000);
    let tok_u32 = u32::try_from(tokens).unwrap_or(u32::MAX);
    let ms_u32 = u32::try_from(ms).unwrap_or(u32::MAX);
    f64::from(tok_u32) / (f64::from(ms_u32) / 1000.0)
}

/// Text rendered in the top bar throughput label (`0.0 tok/s` when idle, never stale last-turn rate).
pub(crate) fn top_bar_tps_label(state: &AppState, now_ms: i64) -> String {
    let v = state
        .streaming
        .as_ref()
        .map(|r| r.display_tokens_per_second(now_ms))
        .unwrap_or(0.0);
    format!("{v:.1} tok/s")
}

/// Milliseconds until the current non-zero tok/s first reaches the idle cutoff (`None` once already 0).
pub(crate) fn ms_until_tps_idle_refresh(last_activity_ms: i64, now_ms: i64) -> Option<u64> {
    let elapsed = now_ms.saturating_sub(last_activity_ms);
    if elapsed >= TPS_IDLE_CUTOFF_MS {
        return None;
    }
    let rem_ms = TPS_IDLE_CUTOFF_MS.saturating_sub(elapsed).max(1);
    u64::try_from(rem_ms).ok().map(|v| v.max(1))
}

/// Technical/app info for the global top bar (never receives or includes chat title).
pub(crate) fn global_top_bar_tech_text(working_dir: Option<&str>) -> String {
    let dir = working_dir
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("no working folder");
    format!("Tessari Chat v{} \u{b7} {dir}", env!("CARGO_PKG_VERSION"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_tok_per_second_positive_while_flowing_and_exact_zero_on_silence() {
        let flowing = live_tok_per_second(20, 1_000, 1_050, 1_100);
        assert!(
            (flowing - 20.0).abs() < 1e-6,
            "flowing rate 20 tok/s got {flowing}"
        );
        assert_eq!(
            live_tok_per_second(20, 1_000, 1_050, 2_550),
            0.0,
            "exact cutoff -> 0.0"
        );
        assert_eq!(
            live_tok_per_second(20, 1_000, 1_050, 9_000),
            0.0,
            "long silence -> 0.0"
        );
        assert_eq!(
            live_tok_per_second(0, 1_000, 1_000, 1_010),
            0.0,
            "zero tokens -> 0.0"
        );
    }

    #[test]
    fn top_bar_tps_label_never_shows_stale_last_turn_average_when_idle() {
        let mut state = AppState::default();
        state.update(crate::app::Message::ReplyStarted);
        state.update(crate::app::Message::ReplyToken { delta: "hi".into() });
        state.update(crate::app::Message::ReplyFinished);
        state.last_tok_per_second = Some(37.5);
        assert_eq!(
            top_bar_tps_label(&state, 99_999),
            "0.0 tok/s",
            "idle after finish shows 0.0 tok/s"
        );
        state.update(crate::app::Message::ReplyStarted);
        state.update(crate::app::Message::ReplyToken {
            delta: "hello".into(),
        });
        assert!(
            !top_bar_tps_label(&state, 0).is_empty(),
            "active label non-empty"
        );
        assert!(top_bar_tps_label(&state, 0).ends_with(" tok/s"));
    }

    #[test]
    fn streaming_reply_display_tps_drops_to_zero_after_idle_cutoff() {
        let mut state = AppState::default();
        state.update(crate::app::Message::ReplyStarted);
        state.update(crate::app::Message::ReplyToken {
            delta: "hello world".into(),
        });
        let Some(r) = state.streaming.as_mut() else {
            panic!("streaming reply expected");
        };
        r.tokens = 30;
        r.started_millis = 1_000;
        r.last_token_millis = 1_500;
        r.first_token_millis = Some(1_000);
        assert!(
            r.display_tokens_per_second(1_600) > 0.0,
            "recent activity positive rate"
        );
        assert_eq!(
            r.display_tokens_per_second(5_000),
            0.0,
            "after silence must display exact 0"
        );
    }

    #[test]
    fn ms_until_tps_idle_refresh_schedules_once_to_cutoff_then_none() {
        assert_eq!(ms_until_tps_idle_refresh(1_000, 1_000), Some(1_500));
        assert_eq!(ms_until_tps_idle_refresh(1_000, 2_000), Some(500));
        assert_eq!(ms_until_tps_idle_refresh(1_000, 2_499), Some(1));
        assert_eq!(ms_until_tps_idle_refresh(1_000, 2_500), None);
        assert_eq!(ms_until_tps_idle_refresh(1_000, 5_000), None);
    }

    #[test]
    fn global_top_bar_tech_text_shows_app_and_folder_never_chat_title() {
        let s = global_top_bar_tech_text(Some("/work/project"));
        assert!(s.contains("Tessari Chat"), "app info present: {s}");
        assert!(s.contains("/work/project"), "working dir present: {s}");
        assert!(
            !s.contains("New conversation"),
            "not a placeholder chat label: {s}"
        );
        let none_s = global_top_bar_tech_text(None);
        assert!(none_s.contains("Tessari Chat") && !none_s.trim().is_empty());
    }
}
