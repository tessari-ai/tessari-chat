//! GPUI window tests for live `Thinking` pulse lifecycle and reduced-motion behavior.

use gpui::TestAppContext;

use super::super::test_store;
use super::window_tests::{draw_now, mount_chat};
use crate::app::Message;

#[gpui::test]
fn w3_active_thinking_pulse_indicator_follows_only_live_thinking(cx: &mut TestAppContext) {
    let chat = test_store::sample_chat(1);
    let (view, vtc, _store) = mount_chat(cx, chat, None);

    view.update(vtc, |v, cx| {
        v.dispatch(Message::ReplyStarted, cx);
        v.dispatch(
            Message::ReplyReasoning {
                delta: "thinking hard".into(),
            },
            cx,
        );
    });
    draw_now(vtc);
    assert!(
        vtc.debug_bounds("thinking-live-pulse").is_some(),
        "currently streaming Thinking block renders live pulse indicator"
    );

    view.update(vtc, |v, cx| {
        v.dispatch(
            Message::ReplyToken {
                delta: "now answer".into(),
            },
            cx,
        );
    });
    draw_now(vtc);
    assert!(
        vtc.debug_bounds("thinking-live-pulse").is_none(),
        "thinking stops pulsing once model switches to answer text"
    );

    view.update(vtc, |v, cx| {
        v.dispatch(
            Message::ReplyReasoning {
                delta: "round 2 thought".into(),
            },
            cx,
        );
    });
    draw_now(vtc);
    assert!(
        vtc.debug_bounds("thinking-live-pulse").is_some(),
        "new round thinking pulses again"
    );

    view.update(vtc, |v, cx| v.dispatch(Message::ReplyFinished, cx));
    draw_now(vtc);
    assert!(
        vtc.debug_bounds("thinking-live-pulse").is_none(),
        "no thinking pulse after reply finishes"
    );
}

#[gpui::test]
fn w3_thinking_pulse_stops_animating_under_reduced_motion(cx: &mut TestAppContext) {
    let chat = test_store::sample_chat(1);
    let (view, vtc, _store) = mount_chat(cx, chat, None);
    view.update(vtc, |v, cx| {
        v.dispatch(Message::ReplyStarted, cx);
        v.dispatch(
            Message::ReplyReasoning {
                delta: "reduced motion thought".into(),
            },
            cx,
        );
    });
    draw_now(vtc);
    assert!(
        vtc.debug_bounds("thinking-live-pulse").is_some(),
        "control arm animated by default"
    );

    vtc.cx.update(|app| app.set_reduce_motion(true));
    draw_now(vtc);
    assert!(
        vtc.debug_bounds("thinking-live-pulse").is_none(),
        "reduced-motion renders static thinking label without repeating animation"
    );

    vtc.cx.update(|app| app.set_reduce_motion(false));
    draw_now(vtc);
    assert!(
        vtc.debug_bounds("thinking-live-pulse").is_some(),
        "restoring motion setting re-enables active pulse on still-active thinking"
    );
    view.update(vtc, |v, cx| v.dispatch(Message::ReplyFinished, cx));
}
