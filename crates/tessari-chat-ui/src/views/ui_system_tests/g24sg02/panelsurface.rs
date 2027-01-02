//! C12 search and tasklist windows use translucent frosted glass surface with WCAG AA contrast.

use super::{apply_palette, draw_now, mount_root, theme_for};
use crate::theme::glass::{alpha_over, wcag_contrast};
use crate::theme::ThemePalette;
use crate::views::chat_chrome::surface::popup_glass_bg;
use gpui::TestAppContext;

#[gpui::test]
fn search_and_tasklist_windows_use_translucent_glass_surface_in_all_themes(
    cx: &mut TestAppContext,
) {
    let mut min_primary = f32::MAX;
    let mut min_secondary = f32::MAX;
    let mut min_alpha = f32::MAX;
    let mut max_alpha = 0.0f32;
    for palette in ThemePalette::all() {
        let t = theme_for(palette);
        let bg = popup_glass_bg(&t);
        min_alpha = min_alpha.min(bg.a);
        max_alpha = max_alpha.max(bg.a);
        for wall in [
            t.colors.surface_base,
            t.colors.surface_raised,
            t.colors.surface_hover,
        ] {
            let eff = alpha_over(bg, wall);
            min_primary = min_primary.min(wcag_contrast(t.colors.text_primary, eff));
            min_secondary = min_secondary.min(wcag_contrast(t.colors.text_secondary, eff));
        }
    }
    assert!(
        max_alpha < 1.0 - 1e-4,
        "C12 glass popup background must be translucent (alpha < 1.0) on all 4 palettes, max alpha was {max_alpha}"
    );
    assert!(
        min_alpha >= 0.80,
        "C12 glass popup background must keep frosted opacity floor >= 0.80 on all 4 palettes, min alpha was {min_alpha}"
    );
    assert!(
        min_primary >= 4.5 && min_secondary >= 4.5,
        "C12 glass text contrast must meet WCAG AA >=4.5:1 over walls: min_primary={min_primary}, min_secondary={min_secondary}"
    );

    let tasks_src = include_str!("../../compaction/tasks.rs");
    assert!(
        tasks_src.contains("popup_glass_bg(theme)") && !tasks_src.contains("popup_panel_bg(theme)"),
        "tasks-popover-panel must bind popup_glass_bg(theme) instead of opaque popup_panel_bg"
    );
    let search_src = include_str!("../../chat_msg_search/overlay.rs");
    assert!(
        search_src.contains("popup_glass_bg(theme)") && search_src.contains("glass_popup_surface"),
        "chat-msg-search-panel must bind popup_glass_bg(theme) and glass_popup_surface"
    );

    let (view, vtc) = mount_root(cx, ThemePalette::ClassicDark);
    let cid = view.read_with(vtc, |v, _| v.state.current.expect("active chat id set"));
    view.update(vtc, |v, cx| {
        v.state.chat_tasks = vec![
            crate::TaskItem {
                content: "First todo item".to_string(),
                done: false,
            },
            crate::TaskItem {
                content: "Second todo item".to_string(),
                done: true,
            },
        ];
        v.send_queue
            .enqueue(cid, "queued glass preview".to_string(), Vec::new(), None);
        v.send_queue.set_collapsed(false);
        cx.notify();
    });

    for palette in ThemePalette::all() {
        apply_palette(&view, vtc, palette);

        view.update(vtc, |v, cx| {
            v.state.tasks_popover_open = true;
            v.chat_msg_search_open = false;
            cx.notify();
        });
        for _ in 0..3 {
            vtc.run_until_parked();
        }
        draw_now(vtc);
        let tasks_b = vtc.debug_bounds("tasks-popover-panel");
        assert!(
            tasks_b.is_some(),
            "tasks-popover-panel must render in palette {}",
            palette.label()
        );
        if let Some(tb) = tasks_b {
            assert!(
                f32::from(tb.origin.x) >= 0.0
                    && f32::from(tb.origin.y) >= 0.0
                    && f32::from(tb.origin.x + tb.size.width) <= 1280.0
                    && f32::from(tb.origin.y + tb.size.height) <= 900.0,
                "tasks-popover-panel stays inside viewport in {}",
                palette.label()
            );
        }

        view.update(vtc, |v, cx| {
            v.state.tasks_popover_open = false;
            v.chat_msg_search_open = true;
            cx.notify();
        });
        for _ in 0..3 {
            vtc.run_until_parked();
        }
        draw_now(vtc);
        let search_b = vtc.debug_bounds("chat-msg-search-panel");
        assert!(
            search_b.is_some(),
            "chat-msg-search-panel must render in palette {}",
            palette.label()
        );

        view.update(vtc, |v, cx| {
            v.chat_msg_search_open = false;
            cx.notify();
        });
        for _ in 0..3 {
            vtc.run_until_parked();
        }
        draw_now(vtc);
        assert!(
            vtc.debug_bounds("send-queue-popover").is_some(),
            "expanded glass queue overlay renders in palette {}",
            palette.label()
        );
    }
}
