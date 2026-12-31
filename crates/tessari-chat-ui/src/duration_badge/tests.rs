//! Pure C19 tests: exact formatter table, fake-clock start/tick/freeze without sleeps, timer lifecycle, thinking key.

use super::{
    format_duration_secs, thinking_track_key, tool_track_key, DurationTracker, TimerLifecycle,
};

#[test]
fn duration_badge_formatter_exact_boundary_table() {
    for (secs, expected) in [
        (0u64, "0s"),
        (1, "1s"),
        (59, "59s"),
        (60, "1m 0s"),
        (65, "1m 5s"),
        (3599, "59m 59s"),
        (3600, "1h 0m 0s"),
        (3665, "1h 1m 5s"),
    ] {
        assert_eq!(
            format_duration_secs(secs),
            expected,
            "exact duration format at {secs}s"
        );
    }
}

#[test]
fn duration_badge_fake_clock_start_tick_freeze_rerender_and_timer_active() {
    let t0 = 1_000u64;
    // Cover bash, write and uniform default other tool names.
    for prefix in ["bash", "write", "custom_other_tool"] {
        let mut tracker = DurationTracker::new();
        let k = tool_track_key(&format!("{prefix}-call-1"));
        tracker.observe_items(&[(k.clone(), true)], t0);
        assert_eq!(
            tracker.badge_text(&k, t0).as_deref(),
            Some("(0s)"),
            "starts at (0s)"
        );
        assert!(
            tracker.timer_active(),
            "timer active while >=1 running item"
        );

        // Re-render observation at t0+20s must NOT reset start.
        tracker.observe_items(&[(k.clone(), true)], t0 + 20_000);
        tracker.observe_items(&[(k.clone(), true)], t0 + 30_000);
        assert_eq!(
            tracker.badge_text(&k, t0 + 65_000).as_deref(),
            Some("(1m 5s)"),
            "t0+65s shows 1m 5s (start preserved across re-renders)"
        );

        // Finish at t0+70s, then advance fake clock +100s: stays frozen at 1m 10s, timer inactive.
        tracker.observe_items(&[(k.clone(), false)], t0 + 70_000);
        assert_eq!(
            tracker.badge_text(&k, t0 + 70_000).as_deref(),
            Some("(1m 10s)"),
            "completion freezes at final duration"
        );
        assert!(
            !tracker.timer_active(),
            "timer inactive after all items finished"
        );
        assert_eq!(
            tracker.badge_text(&k, t0 + 170_000).as_deref(),
            Some("(1m 10s)"),
            "+100s clock advance leaves frozen finish unchanged"
        );
    }
}

#[test]
fn duration_badge_historical_missing_start_thinking_and_timer_lifecycle_gen() {
    let mut tracker = DurationTracker::new();
    let k_hist = tool_track_key("historical-done");
    tracker.observe_items(&[(k_hist.clone(), false)], 5_000);
    assert_eq!(
        tracker.badge_text(&k_hist, 5_000),
        None,
        "historical item without start omits badge"
    );
    assert_eq!(
        tracker.badge_text(&tool_track_key("never-seen"), 5_000),
        None
    );
    assert!(
        !tracker.timer_active(),
        "no running items -> timer inactive"
    );

    let mid = tessari_chat_types::MessageId::new();
    let tk = thinking_track_key(mid);
    tracker.observe_items(&[(tk.clone(), true)], 2_000);
    assert_eq!(tracker.badge_text(&tk, 2_000).as_deref(), Some("(0s)"));
    assert_eq!(tracker.badge_text(&tk, 67_000).as_deref(), Some("(1m 5s)"));
    tracker.observe_items(&[], 72_000);
    assert_eq!(
        tracker.badge_text(&tk, 72_000).as_deref(),
        Some("(1m 10s)"),
        "thinking finish latched via empty observation"
    );
    assert!(
        !tracker.timer_active(),
        "thinking finished -> timer inactive"
    );

    // Timer lifecycle generation guard: never restart while running, invalidate stale gen on stop.
    let mut lc = TimerLifecycle::new();
    lc.sync(true);
    assert!(
        lc.should_continue_tick(lc.generation),
        "active task continues ticking"
    );
    let gen1 = lc.generation;
    lc.sync(true);
    assert_eq!(
        lc.generation, gen1,
        "re-render while running keeps single timer task generation"
    );
    lc.sync(false);
    assert!(
        !lc.should_continue_tick(gen1),
        "after all items finish old timer task must stop"
    );
    lc.sync(true);
    assert_ne!(
        lc.generation, gen1,
        "new run starts with fresh generation guard"
    );
    assert!(!lc.should_continue_tick(gen1), "stale generation rejected");
    assert!(
        lc.should_continue_tick(lc.generation),
        "current generation ticks"
    );
}
