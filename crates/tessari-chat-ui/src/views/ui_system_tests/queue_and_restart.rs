//! Window and pure tests for P1-C user directives: queue Pause/Resume toggle, no queue cards in chat stream, clean logo & clear rail.

use std::path::PathBuf;
use std::sync::Arc;

use crate::app::{Message, NavSection};
use crate::send_queue::DrainMode;
use crate::theme::glass::{alpha_over, wcag_contrast};
use crate::theme::{AccentPreset, CodeFontPreset, FontFamilyPreset, Theme, ThemePalette};
use crate::views::test_store::{self, FakeStore};
use crate::views::{ChatStore, RootView};
use gpui::{Modifiers, TestAppContext, VisualTestContext};

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

fn leak(s: &str) -> &'static str {
    Box::leak(s.to_string().into_boxed_str())
}

fn mount_chat(
    cx: &mut TestAppContext,
) -> (
    gpui::Entity<RootView>,
    &mut VisualTestContext,
    tessari_chat_types::ChatId,
) {
    let chat = test_store::sample_chat(3);
    let cid = chat.id();
    let store = Arc::new(FakeStore::with_chat_and_skills(chat, Vec::new()));
    cx.update(gpui_component::init);
    let dyn_store: Arc<dyn ChatStore> = store;
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(dyn_store, window, cx));
    vtc.run_until_parked();
    vtc_sim_resize(vtc);
    view.update(vtc, |v, cx| {
        v.state.current = Some(cid);
        v.state.nav = NavSection::Chats;
        cx.notify();
    });
    vtc.run_until_parked();
    draw_now(vtc);
    (view, vtc, cid)
}

fn vtc_sim_resize(vtc: &mut VisualTestContext) {
    vtc.simulate_resize(gpui::size(gpui::px(1280.0), gpui::px(900.0)));
}

#[test]
fn p1c_queue_pause_resume_toggle_visible_and_toggles_via_real_clicks() {
    let mut cx = TestAppContext::single();
    let (view, vtc, cid) = mount_chat(&mut cx);
    view.update(vtc, |v, cx| {
        v.send_queue
            .enqueue(cid, "queued item one".to_string(), Vec::new(), None);
        v.send_queue.enqueue(
            cid,
            "queued item two stays queued".to_string(),
            Vec::new(),
            None,
        );
        v.dispatch(Message::ReplyStarted, cx);
        v.send_queue.pause_for_stop(cid);
        cx.notify();
    });
    for _ in 0..3 {
        vtc.run_until_parked();
        draw_now(vtc);
    }

    let b0 = vtc
        .debug_bounds("queue-pause-toggle")
        .expect("queue-pause-toggle button visible on queue pill/card");
    let collapsed_before = view.read_with(vtc, |v, _| v.send_queue.collapsed());
    assert_eq!(
        view.read_with(vtc, |v, _| v.send_queue.mode(cid)),
        DrainMode::Paused,
        "precondition: queue starts paused"
    );

    // Click 1 -> Resume (queue leaves Paused) and must NOT toggle queue collapse.
    vtc.simulate_click(b0.center(), Modifiers::default());
    for _ in 0..4 {
        vtc.run_until_parked();
        draw_now(vtc);
    }
    assert_ne!(
        view.read_with(vtc, |v, _| v.send_queue.mode(cid)),
        DrainMode::Paused,
        "clicking Resume on queue must switch mode from Paused to running/Auto"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.send_queue.collapsed()),
        collapsed_before,
        "clicking Pause/Resume toggle must NOT toggle queue popover collapse"
    );

    // Click 2 -> Pause again.
    draw_now(vtc);
    let b1 = vtc
        .debug_bounds("queue-pause-toggle")
        .expect("queue-pause-toggle still rendered after first click");
    vtc.simulate_click(b1.center(), Modifiers::default());
    for _ in 0..4 {
        vtc.run_until_parked();
        draw_now(vtc);
    }
    assert_eq!(
        view.read_with(vtc, |v, _| v.send_queue.mode(cid)),
        DrainMode::Paused,
        "clicking Pause on running queue must return mode to Paused"
    );
}

#[test]
fn p1c_queued_items_never_render_as_in_queue_cards_inside_chat_feed() {
    let mut cx = TestAppContext::single();
    let (view, vtc, cid) = mount_chat(&mut cx);
    view.update(vtc, |v, cx| {
        v.dispatch(Message::ReplyStarted, cx);
        v.enqueue_or_begin(
            Some(cid),
            "queued command that must live in queue bar only".to_string(),
            Vec::new(),
            None,
            cx,
        );
        cx.notify();
    });
    for _ in 0..5 {
        vtc.run_until_parked();
    }
    draw_now(vtc);

    let qid = view.read_with(vtc, |v, _| v.send_queue.items(cid).first().map(|i| i.id));
    let qid = qid.expect("message stays queued while busy");
    assert!(
        vtc.debug_bounds(leak(&format!("queued-user-bubble-{qid}"))).is_none(),
        "queued items must NOT render as giant In queue cards in the chat message stream (user: never want to see this in chat)"
    );
    assert!(
        vtc.debug_bounds("send-queue-pill").is_some()
            || vtc.debug_bounds("send-queue-popover").is_some(),
        "compact queue bar/pill remains visible so queued item is still accessible and visible"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.send_queue.items(cid).len()),
        1,
        "removing in-chat bubble card never loses the queued message itself"
    );
}

#[test]
fn p1c_clean_brand_logo_svg_and_more_translucent_rail_tokens() {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let clean_svg = manifest.join("assets/logo-mark-clean.svg");
    assert!(
        clean_svg.exists(),
        "clean monochrome brand glyph asset assets/logo-mark-clean.svg must exist"
    );
    let svg = std::fs::read_to_string(&clean_svg).unwrap_or_default();
    assert!(!svg.contains("opacity="), "logo glyph must not carry semi-transparent web lines that flatten into a blob in monochrome SVG");
    assert!(
        svg.contains("viewBox=\"0 0 128 128\""),
        "logo glyph uses 128x128 brand viewBox"
    );

    let shell_src = include_str!("../sidebar/shell.rs");
    assert!(
        shell_src.contains("logo-mark-white.svg") && shell_src.contains("logo-mark-black.svg"),
        "brand_logo_badge selects theme white/black transparent logo variants"
    );

    let mut alphas = Vec::new();
    for p in [25u8, 50, 78, 100] {
        let t = Theme::from_appearance(
            ThemePalette::GlassDark,
            AccentPreset::LiquidBlue,
            p,
            FontFamilyPreset::SystemDefault,
            100,
            CodeFontPreset::Menlo,
        );
        let a: gpui::Rgba = t.glass.rail.into();
        alphas.push(a.a);
        if p == 78 {
            assert!(a.a < 0.50, "glass rail at 78% must be visibly translucent (alpha < 0.50, currently 0.64), got {}", a.a);
        }
        // WCAG AA over scrim on both white and black wallpapers (same oracle as transparency_tests).
        for wall in [
            gpui::Rgba {
                r: 1.0,
                g: 1.0,
                b: 1.0,
                a: 1.0,
            }
            .into(),
            gpui::Rgba {
                r: 0.0,
                g: 0.0,
                b: 0.0,
                a: 1.0,
            }
            .into(),
        ] {
            let under = alpha_over(t.glass.scrim, wall);
            let surf = alpha_over(t.glass.rail, under);
            assert!(
                wcag_contrast(t.colors.text_primary, surf) >= 4.5,
                "rail primary contrast >=4.5 at p={p}"
            );
            assert!(
                wcag_contrast(t.colors.text_secondary, surf) >= 4.5,
                "rail secondary contrast >=4.5 at p={p}"
            );
        }
    }
    for pair in alphas.windows(2) {
        assert!(
            pair[1] >= pair[0] - 1e-4,
            "rail alpha non-decreasing with opacity percent: {alphas:?}"
        );
    }
}
