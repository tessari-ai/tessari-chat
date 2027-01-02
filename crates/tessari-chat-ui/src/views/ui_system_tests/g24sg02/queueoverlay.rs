//! C11 queue wider floating translucent glass overlay without shifting messages.

use super::{click_selector, draw_now, leak, mount_root};
use crate::send_queue::{rect_intersection_area, RectPx};
use crate::theme::{Theme, ThemePalette};
use crate::views::chat_chrome::surface::popup_glass_bg;
use gpui::{px, TestAppContext};

#[test]
fn queue_overlay_width_clamps_to_window_with_margin() {
    let w = crate::views::send_queue_popover::queue_overlay_card_width(1280.0);
    assert!(
        w >= 520.0,
        "queue overlay width at 1280px viewport must be >= 520px, got {w}"
    );
    assert!(
        w <= 700.0,
        "queue overlay width must stay bounded <= 700px, got {w}"
    );
    let narrow = crate::views::send_queue_popover::queue_overlay_card_width(300.0);
    assert!(
        narrow > 0.0 && narrow <= 268.0,
        "narrow viewport width {narrow} must fit inside 300px viewport minus 32px margin"
    );
    let nan_w = crate::views::send_queue_popover::queue_overlay_card_width(f32::NAN);
    assert!(
        nan_w.is_finite() && nan_w > 0.0,
        "non-finite viewport fallback must be finite positive, got {nan_w}"
    );
}

#[gpui::test]
fn queue_popup_is_wide_overlay_and_does_not_shift_messages_and_uses_glass_surface(
    cx: &mut TestAppContext,
) {
    let (view, vtc) = mount_root(cx, ThemePalette::ClassicDark);
    let cid = view.read_with(vtc, |v, _| v.state.current.expect("active chat id set"));
    let last_mid = view.read_with(vtc, |v, _| {
        v.state.chats[0]
            .messages()
            .last()
            .map(|m| m.id())
            .expect("sample chat has messages")
    });
    view.update(vtc, |v, cx| {
        for i in 0..4 {
            v.send_queue
                .enqueue(cid, format!("queued item number {i}"), Vec::new(), None);
        }
        cx.notify();
    });

    for &tasks_n in &[0usize, 2usize] {
        view.update(vtc, |v, cx| {
            v.state.chat_tasks = (0..tasks_n)
                .map(|i| crate::TaskItem {
                    content: format!("task {i}"),
                    done: false,
                })
                .collect();
            v.send_queue.set_collapsed(true);
            cx.notify();
        });
        for _ in 0..3 {
            vtc.run_until_parked();
        }
        draw_now(vtc);

        assert!(
            view.read_with(vtc, |v, _| v.send_queue.collapsed()),
            "queue starts collapsed in scenario tasks_n={tasks_n}"
        );
        assert!(
            vtc.debug_bounds("send-queue-popover").is_none(),
            "collapsed queue must not render popover card"
        );
        let ms0 = vtc
            .debug_bounds("messages-scroll")
            .expect("messages-scroll container must exist before expanding queue");
        let pill0 = vtc
            .debug_bounds("send-queue-pill")
            .expect("collapsed queue pill must exist before expand");
        let bub0 = vtc.debug_bounds(leak(&format!("msg-bubble-{last_mid}")));
        let pill_r0 = pill0.origin.x + pill0.size.width;

        click_selector(vtc, "queue-expand-toggle");

        assert!(
            !view.read_with(vtc, |v, _| v.send_queue.collapsed()),
            "clicking queue-expand-toggle must expand queue in scenario tasks_n={tasks_n}"
        );
        let card_opt = vtc.debug_bounds("send-queue-popover");
        assert!(
            card_opt.is_some(),
            "expanded queue must render floating overlay card send-queue-popover (scenario tasks_n={tasks_n})"
        );
        let card = card_opt.unwrap_or_else(|| panic!("unreachable: card checked above"));
        let ms1 = vtc
            .debug_bounds("messages-scroll")
            .expect("messages-scroll container must exist after expanding queue");
        let bub1 = vtc.debug_bounds(leak(&format!("msg-bubble-{last_mid}")));

        let cw = f32::from(card.size.width);
        let ch = f32::from(card.size.height);
        let cx0 = f32::from(card.origin.x);
        let cy0 = f32::from(card.origin.y);
        assert!(
            cw >= 520.0 && cw <= 700.0,
            "queue popup must be wide (>=520px) at 1280px window, got width {cw}"
        );
        assert!(
            cx0 >= 0.0 && cy0 >= 0.0 && cx0 + cw <= 1280.0 && cy0 + ch <= 900.0,
            "queue overlay must stay inside 1280x900 viewport: origin=({cx0},{cy0}) size=({cw},{ch})"
        );

        let dy_ms = f32::from(ms1.origin.y) - f32::from(ms0.origin.y);
        let dh_ms = f32::from(ms1.size.height) - f32::from(ms0.size.height);
        assert!(
            dy_ms.abs() < 1e-3 && dh_ms.abs() < 1e-3,
            "C11: opening queue must not shift or resize message area (delta_y={dy_ms}, delta_h={dh_ms}) in scenario tasks_n={tasks_n}"
        );
        if let (Some(b0), Some(b1)) = (bub0, bub1) {
            let dy_bub = f32::from(b1.origin.y) - f32::from(b0.origin.y);
            assert!(
                dy_bub.abs() < 1e-3,
                "C11: message bubble position delta_y must be 0, got {dy_bub} in scenario tasks_n={tasks_n}"
            );
        }

        let pill1 = vtc.debug_bounds("send-queue-pill");
        assert!(
            pill1.is_some(),
            "invariant flow pill anchor remains mounted when queue expanded in scenario tasks_n={tasks_n}"
        );
        if let Some(p1) = pill1 {
            let pr1 = f32::from(p1.origin.x + p1.size.width);
            let cr = f32::from(card.origin.x + card.size.width);
            assert!(
                (cr - pr1).abs() <= 2.0,
                "expanded card right edge {cr} must match pill right edge {pr1}"
            );
        }

        let pop_r = RectPx::from_bounds(card);
        let input_b = vtc
            .debug_bounds("composer-input")
            .expect("composer-input must exist");
        let composer_card = vtc
            .debug_bounds("composer-card")
            .expect("composer-card must exist");
        let area_input = rect_intersection_area(pop_r, RectPx::from_bounds(input_b));
        assert_eq!(
            area_input, 0.0,
            "floating queue card must not overlap composer input"
        );
        assert!(
            card.origin.y + card.size.height <= composer_card.origin.y + px(1.0),
            "floating queue card must sit above composer card"
        );
    }

    let gd = popup_glass_bg(&Theme::dark());
    assert!(
        gd.a < 1.0 && gd.a >= 0.80,
        "queue glass token on dark theme must be translucent with frosted floor [0.80,1.0), got alpha {}",
        gd.a
    );
    let gl = popup_glass_bg(&Theme::light());
    assert!(
        gl.a < 1.0 && gl.a >= 0.80,
        "queue glass token on light theme must be translucent with frosted floor [0.80,1.0), got alpha {}",
        gl.a
    );
    let pop_src = include_str!("../../send_queue_popover.rs");
    assert!(
        pop_src.contains("popup_glass_bg(theme)"),
        "send_queue_popover card must use shared popup_glass_bg(theme) token"
    );
    let rv_src = include_str!("../../root/render/root_view.rs");
    assert!(
        rv_src.contains("render_send_queue_overlay("),
        "root_view message wrapper must mount render_send_queue_overlay"
    );
}
