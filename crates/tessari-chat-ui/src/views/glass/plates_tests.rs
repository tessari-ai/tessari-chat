//! C10 `glass_composer_model_backing` pure plate token and window placement tests.

use std::sync::Arc;

use gpui::{Modifiers, TestAppContext, VisualTestContext};
use tessari_chat_types::ChatId;

use super::super::test_store::{self, FakeStore};
use super::{composer_plate_style, model_plate_style};
use crate::app::NavSection;
use crate::theme::glass::{alpha_over, wcag_contrast};
use crate::theme::{AccentPreset, CodeFontPreset, FontFamilyPreset, Theme, ThemePalette};
use crate::views::{ChatStore, RootView};

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

fn sel(s: &str) -> &'static str {
    Box::leak(s.to_string().into_boxed_str())
}

fn alpha_of(c: gpui::Hsla) -> f32 {
    let r: gpui::Rgba = c.into();
    r.a
}

fn overlap_area(a: gpui::Bounds<gpui::Pixels>, b: gpui::Bounds<gpui::Pixels>) -> f32 {
    let ax0 = f32::from(a.origin.x);
    let ay0 = f32::from(a.origin.y);
    let ax1 = ax0 + f32::from(a.size.width);
    let ay1 = ay0 + f32::from(a.size.height);
    let bx0 = f32::from(b.origin.x);
    let by0 = f32::from(b.origin.y);
    let bx1 = bx0 + f32::from(b.size.width);
    let by1 = by0 + f32::from(b.size.height);
    let w = (ax1.min(bx1) - ax0.max(bx0)).max(0.0);
    let h = (ay1.min(by1) - ay0.max(by0)).max(0.0);
    w * h
}

fn mount_chat(cx: &mut TestAppContext) -> (gpui::Entity<RootView>, &mut VisualTestContext, ChatId) {
    let chat = test_store::sample_chat(5);
    let cid = chat.id();
    let store = Arc::new(FakeStore::with_chat_and_skills(chat, Vec::new()));
    cx.update(gpui_component::init);
    let dyn_store: Arc<dyn ChatStore> = store.clone();
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(dyn_store, window, cx));
    vtc.run_until_parked();
    vtc.simulate_resize(gpui::size(gpui::px(1280.0), gpui::px(900.0)));
    view.update(vtc, |v, cx| {
        v.state.current = Some(cid);
        v.state.nav = NavSection::Chats;
        cx.notify();
    });
    for _ in 0..3 {
        vtc.run_until_parked();
        draw_now(vtc);
    }
    (view, vtc, cid)
}

#[test]
fn glass_composer_model_backing_pure_plate_alpha_monotonic_and_radii() {
    for palette in [ThemePalette::GlassDark, ThemePalette::GlassLight] {
        let mut prev_comp = -1.0f32;
        let mut prev_model = -1.0f32;
        for p in [25u8, 50, 78, 100] {
            let t = Theme::from_appearance(
                palette,
                AccentPreset::LiquidBlue,
                p,
                FontFamilyPreset::SystemDefault,
                100,
                CodeFontPreset::Menlo,
            );
            let cp = composer_plate_style(&t, false);
            let mp = model_plate_style(&t);
            let ca = alpha_of(cp.bg);
            let ma = alpha_of(mp.bg);
            assert!(
                ca.is_finite() && ca > 0.05 && ca < 1.0,
                "composer plate bg alpha must be translucent glass in (0.05,1), got {ca}"
            );
            assert!(
                ma.is_finite() && ma > 0.05 && ma < 1.0,
                "model plate bg alpha must be translucent glass in (0.05,1), got {ma}"
            );
            assert!(ca > prev_comp, "composer plate bg alpha must increase monotonically with glass opacity ({prev_comp} -> {ca} at {p}%)");
            assert!(ma > prev_model, "model plate bg alpha must increase monotonically with glass opacity ({prev_model} -> {ma} at {p}%)");
            prev_comp = ca;
            prev_model = ma;

            assert!(
                (18.0..=22.0).contains(&cp.radius),
                "composer backing radius ~20px band (18..22), got {}",
                cp.radius
            );
            assert!(
                (14.0..=16.0).contains(&mp.radius),
                "model backing radius ~15px band (14..16), got {}",
                mp.radius
            );
            assert!(
                cp.shadow_alpha > 0.05 && cp.shadow_alpha <= 1.0,
                "composer plate carries soft elevation shadow_alpha, got {}",
                cp.shadow_alpha
            );
            assert!(
                mp.shadow_alpha > 0.05 && mp.shadow_alpha <= 1.0,
                "model plate carries soft elevation shadow_alpha"
            );
        }
    }
}

#[test]
fn glass_composer_model_backing_pure_focus_rim_brightens_and_text_contrast_floor() {
    let white: gpui::Hsla = gpui::Rgba {
        r: 1.0,
        g: 1.0,
        b: 1.0,
        a: 1.0,
    }
    .into();
    let black: gpui::Hsla = gpui::Rgba {
        r: 0.0,
        g: 0.0,
        b: 0.0,
        a: 1.0,
    }
    .into();
    for palette in [ThemePalette::GlassDark, ThemePalette::GlassLight] {
        for p in [25u8, 78, 100] {
            let t = Theme::from_appearance(
                palette,
                AccentPreset::LiquidBlue,
                p,
                FontFamilyPreset::SystemDefault,
                100,
                CodeFontPreset::Menlo,
            );
            let rest = composer_plate_style(&t, false);
            let foc = composer_plate_style(&t, true);
            assert!(alpha_of(foc.rim) > alpha_of(rest.rim), "focus must brighten composer backing rim alpha ({palette:?} p={p}: rest {} -> focus {})", alpha_of(rest.rim), alpha_of(foc.rim));
            assert!(
                alpha_of(model_plate_style(&t).rim) > 0.05,
                "model plate hairline rim visible"
            );

            for (wname, wall) in [("white", white), ("black", black)] {
                let under = alpha_over(t.glass.scrim, wall);
                let surface = alpha_over(composer_plate_style(&t, false).bg, under);
                let ratio = wcag_contrast(t.colors.text_primary, surface);
                assert!(ratio >= 4.5, "composer backing text contrast must stay WCAG AA >=4.5 over {wname} wallpaper at opacity {p}%, got {ratio:.2}");
            }
        }
    }
}

#[test]
fn glass_composer_model_backing_window_both_backings_present_with_debug_bounds() {
    let mut cx = TestAppContext::single();
    let (_view, vtc, _cid) = mount_chat(&mut cx);
    draw_now(vtc);

    for s in [
        "composer-glass-backing",
        "composer-input",
        "composer-card",
        "active-model-glass-backing",
        "loaded-model-block",
    ] {
        assert!(
            vtc.debug_bounds(sel(s)).is_some(),
            "expected selector {s} rendered"
        );
    }
    draw_now(vtc);
    let cb = vtc
        .debug_bounds("composer-glass-backing")
        .expect("composer backing bounds");
    assert!(
        f32::from(cb.size.width) >= 100.0 && f32::from(cb.size.height) >= 20.0,
        "composer glass backing has sensible positive bounds"
    );

    let mb = vtc
        .debug_bounds("active-model-glass-backing")
        .expect("model backing bounds");
    let inner = vtc
        .debug_bounds("loaded-model-block")
        .expect("loaded model block bounds");
    assert!(
        f32::from(mb.size.width) > 40.0
            && f32::from(mb.size.height) >= f32::from(inner.size.height),
        "model backing wraps active model block"
    );
    assert!(
        f32::from(mb.origin.y) <= f32::from(inner.origin.y) + 0.5
            && f32::from(mb.origin.y) + f32::from(mb.size.height)
                >= f32::from(inner.origin.y) + f32::from(inner.size.height) - 0.5,
        "loaded-model-block sits inside active-model-glass-backing plate"
    );
}

#[test]
fn glass_composer_model_backing_window_no_overlap_with_popover_and_send_button() {
    let mut cx = TestAppContext::single();
    let (_view, vtc, _cid) = mount_chat(&mut cx);

    // Open composer strategy popover via real trigger click.
    draw_now(vtc);
    let trig = vtc
        .debug_bounds("composer-strategy-chip")
        .expect("composer-strategy-chip bounds");
    vtc.simulate_click(trig.center(), Modifiers::default());
    for _ in 0..3 {
        vtc.run_until_parked();
        draw_now(vtc);
    }
    assert!(
        vtc.debug_bounds("strategy-menu").is_some(),
        "strategy-menu popover opened by real trigger click"
    );

    draw_now(vtc);
    let backing = vtc
        .debug_bounds("composer-glass-backing")
        .expect("composer-glass-backing rendered");
    let input = vtc
        .debug_bounds("composer-input")
        .expect("composer-input rendered");
    let send = vtc
        .debug_bounds("send-conversation")
        .expect("send-conversation rendered");
    let menu = vtc
        .debug_bounds("strategy-menu")
        .expect("strategy-menu rendered");

    assert!(
        overlap_area(backing, backing) > 0.0,
        "positive control arm: backing overlaps itself > 0"
    );
    assert_eq!(
        overlap_area(backing, send),
        0.0,
        "composer glass backing must not overlap send button"
    );
    assert_eq!(
        overlap_area(backing, menu),
        0.0,
        "composer glass backing must not overlap strategy-menu popover"
    );
    assert_eq!(
        overlap_area(backing, trig),
        0.0,
        "composer glass backing must not overlap popover trigger chip"
    );
    assert!(
        f32::from(backing.origin.x) >= f32::from(input.origin.x) - 0.5
            && f32::from(backing.origin.x) + f32::from(backing.size.width)
                <= f32::from(input.origin.x) + f32::from(input.size.width) + 0.5,
        "composer glass backing wraps inside composer-input box bounds"
    );
}

#[test]
fn glass_composer_model_backing_window_model_backing_preserves_active_model_click() {
    let mut cx = TestAppContext::single();
    let (view, vtc, _cid) = mount_chat(&mut cx);
    assert_ne!(
        view.read_with(vtc, |v, _| v.state.nav),
        NavSection::ActiveModel,
        "starts outside ActiveModel section"
    );
    assert!(
        vtc.debug_bounds("active-model-glass-backing").is_some(),
        "active-model-glass-backing present before click"
    );

    draw_now(vtc);
    let inner = vtc
        .debug_bounds("loaded-model-block")
        .expect("loaded-model-block bounds");
    vtc.simulate_click(inner.center(), Modifiers::default());
    for _ in 0..3 {
        vtc.run_until_parked();
        draw_now(vtc);
    }
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.nav),
        NavSection::ActiveModel,
        "clicking model block inside glass backing still navigates to ActiveModel"
    );
    assert!(
        vtc.debug_bounds("active-model-glass-backing").is_some(),
        "model glass backing remains rendered on ActiveModel page"
    );
}
