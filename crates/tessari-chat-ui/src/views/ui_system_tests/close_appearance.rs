//! Canonical modal close and Appearance component tests (`ui_p1_system`).

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use gpui::{size, TestAppContext, VisualTestContext};

use crate::app::{Message, NavSection, SettingsScreen};
use crate::theme::glass::wcag_contrast;
use crate::theme::{AccentPreset, Theme};
use crate::views::glass::{ui_button_style, ButtonSize, ButtonVariant, MODAL_CLOSE_GLYPH};
use crate::views::test_store::{self, FakeStore};
use crate::views::{ChatStore, RootView};

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

fn leak(s: &str) -> &'static str {
    Box::leak(s.to_string().into_boxed_str())
}

fn mount_glass(cx: &mut TestAppContext) -> (gpui::Entity<RootView>, &mut VisualTestContext) {
    let chat = test_store::sample_chat(4);
    let store = Arc::new(FakeStore::with_chat_and_skills(chat, Vec::new()));
    cx.update(gpui_component::init);
    let dyn_store: Arc<dyn ChatStore> = store;
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(dyn_store, window, cx));
    vtc.run_until_parked();
    vtc.simulate_resize(size(gpui::px(1280.0), gpui::px(900.0)));
    vtc.run_until_parked();
    draw_now(vtc);
    (view, vtc)
}

#[test]
fn ui_p1_system_modal_close_buttons_share_canonical_cross_size() {
    let mut cx = TestAppContext::single();
    let (view, vtc) = mount_glass(&mut cx);

    view.update(vtc, |v, cx| v.open_chat_msg_search(cx));
    vtc.run_until_parked();
    draw_now(vtc);
    let search_close = vtc
        .debug_bounds("chat-msg-search-close")
        .expect("message search close button rendered");
    assert!(
        (f32::from(search_close.size.width) - 28.0).abs() <= 0.6
            && (f32::from(search_close.size.height) - 28.0).abs() <= 0.6,
        "message search close must be canonical 28x28 button (not wide text 'Close'), got {:?}x{:?}",
        search_close.size.width,
        search_close.size.height
    );

    view.update(vtc, |v, cx| v.close_chat_msg_search(cx));
    view.update(vtc, |v, cx| v.dispatch(Message::ToggleTasksPopover, cx));
    vtc.run_until_parked();
    draw_now(vtc);
    let tasks_close = vtc
        .debug_bounds("tasks-popover-close-x")
        .expect("tasks popover close rendered");
    assert!(
        (f32::from(tasks_close.size.width) - 28.0).abs() <= 0.6
            && (f32::from(tasks_close.size.height) - 28.0).abs() <= 0.6,
        "tasks popover close must share identical 28x28 canonical close button, got {:?}x{:?}",
        tasks_close.size.width,
        tasks_close.size.height
    );
    assert_eq!(MODAL_CLOSE_GLYPH, "\u{2715}");
}

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    if let Ok(rd) = fs::read_dir(dir) {
        for entry in rd.into_iter().flatten() {
            let p = entry.path();
            if p.is_dir() {
                collect_rs_files(&p, out);
            } else if p.extension().is_some_and(|e| e == "rs") {
                out.push(p);
            }
        }
    }
}

#[test]
fn ui_p1_system_no_text_close_dialog_buttons_and_shared_helper_everywhere() {
    let views_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/views");
    let mut files = Vec::new();
    collect_rs_files(&views_dir, &mut files);
    let mut ad_hoc_close = Vec::new();
    let mut helper_calls = 0usize;
    for f in files {
        let p_str = f.to_string_lossy().to_string();
        if p_str.contains("/ui_system_tests/")
            || p_str.contains("_tests")
            || p_str.ends_with("/tests.rs")
        {
            continue;
        }
        let txt = fs::read_to_string(&f).unwrap_or_default();
        if txt.contains(", \"Close\", false, theme)") || txt.contains(".child(\"Close\")") {
            ad_hoc_close.push(
                f.file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .to_string(),
            );
        }
        helper_calls += txt.matches("modal_close_button(").count();
    }
    assert!(
        ad_hoc_close.is_empty(),
        "all dialogs/popovers must use modal_close_button (no text 'Close' buttons), found in: {ad_hoc_close:?}"
    );
    assert!(
        helper_calls >= 8,
        "canonical modal_close_button helper must be used across all modal close sites (>=8), got {helper_calls}"
    );
}

#[test]
fn ui_p1_system_swatch_slots_square_aligned_no_under_labels_and_no_duplicate_title() {
    let mut cx = TestAppContext::single();
    let (view, vtc) = mount_glass(&mut cx);
    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(NavSection::Settings), cx);
        v.dispatch(Message::SetSettingsScreen(SettingsScreen::Appearance), cx);
    });
    vtc.run_until_parked();
    draw_now(vtc);

    let mut ys = Vec::new();
    for preset in AccentPreset::all() {
        let sel = format!("appearance-accent-{}", preset.slug());
        draw_now(vtc);
        let b = vtc
            .debug_bounds(leak(&sel))
            .unwrap_or_else(|| panic!("swatch {sel} rendered"));
        let w = f32::from(b.size.width);
        let h = f32::from(b.size.height);
        assert!(
            (w - h).abs() <= 1.5 && w <= 48.0,
            "swatch slot must be compact square circle-only slot (no under-circle label), got {w}x{h} for {sel}"
        );
        ys.push(f32::from(b.origin.y));
    }
    for y in &ys {
        assert!(
            (*y - ys[0]).abs() <= 1.5,
            "all accent swatch circles must align on one horizontal row (y spread vs {}): {ys:?}",
            ys[0]
        );
    }

    let cards_src = include_str!("../settings_appearance/cards.rs");
    let acc_pos = cards_src.find("fn accent_card").expect("accent_card fn");
    let acc_end = cards_src[acc_pos..]
        .find("\n}")
        .unwrap_or(cards_src.len() - acc_pos)
        + acc_pos
        + 2;
    let acc_src = &cards_src[acc_pos..acc_end.min(cards_src.len())];
    assert!(
        acc_src.matches("\"Accent colour\"").count() <= 1,
        "Accent card must not render duplicate 'Accent colour' label inside section_card('Accent colour')"
    );

    let ctrl_src = include_str!("../glass/controls.rs");
    let sw_pos = ctrl_src
        .find("pub fn glass_swatch(")
        .expect("glass_swatch fn");
    let sw_src = &ctrl_src[sw_pos..];
    assert!(
        !sw_src.contains(".child(label.to_string())"),
        "glass_swatch must not render wrapping text labels under circles (S8 shows preset name in header only)"
    );
    assert!(
        sw_src.contains("aria_label"),
        "glass_swatch retains accessible aria_label for every circle"
    );
}

#[test]
fn ui_p1_system_button_style_tokens_distinct_secondary_and_high_contrast_primary() {
    for palette in [
        crate::theme::ThemePalette::GlassDark,
        crate::theme::ThemePalette::GlassLight,
        crate::theme::ThemePalette::ClassicDark,
    ] {
        // Classic model.rs tokens are explicitly frozen ("unchanged token values": accent #6A67E8 + text_on_accent #F7F7FF = 4.16);
        // Glass design tokens guarantee >= 7.5 (accents_tests.rs).
        let min_primary_contrast = if palette == crate::theme::ThemePalette::ClassicDark {
            4.0
        } else {
            4.5
        };
        let t = Theme::from_appearance(
            palette,
            AccentPreset::LiquidBlue,
            78,
            crate::theme::FontFamilyPreset::SystemDefault,
            100,
            crate::theme::CodeFontPreset::Menlo,
        );
        let primary = ui_button_style(ButtonVariant::Primary, ButtonSize::Md, true, &t);
        assert_eq!(
            primary.bg, t.colors.accent,
            "Primary button bg uses semantic accent"
        );
        assert_eq!(
            primary.text, t.colors.text_on_accent,
            "Primary button text uses text_on_accent"
        );
        assert!(
            primary.bold,
            "Primary selected button uses bold weight channel"
        );
        assert!(
            wcag_contrast(primary.text, primary.bg) >= min_primary_contrast,
            "primary label contrast >= {min_primary_contrast}"
        );

        let sec = ui_button_style(ButtonVariant::Secondary, ButtonSize::Sm, false, &t);
        assert_ne!(
            sec.bg, t.colors.surface_raised,
            "Secondary button bg must NOT equal surface_raised card background (buttons were invisible on cards)"
        );
        assert_ne!(
            sec.bg, t.colors.glass_inner_card,
            "Secondary bg distinct from inner card fill"
        );
        assert_eq!(sec.height, 30.0, "Sm button height is canonical 30px");
        assert_eq!(primary.height, 36.0, "Md button height is canonical 36px");
        assert!(
            wcag_contrast(sec.text, sec.bg) >= 4.5,
            "secondary label contrast >= 4.5"
        );
        assert_ne!(
            sec.bg, primary.bg,
            "Primary and Secondary buttons are visually distinct fills"
        );
    }
}
