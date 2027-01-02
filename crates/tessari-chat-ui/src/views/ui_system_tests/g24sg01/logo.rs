//! SG-01 theme logo variant and outer size test.

use super::{draw_now, mount_root, theme_for};
use crate::theme::ThemePalette;
use crate::views::test_store::{self};
use gpui::TestAppContext;

#[test]
fn sidebar_logo_theme_variant_and_outer_size_match_across_dark_and_light() {
    let white_svg = include_bytes!("../../../../assets/logo-mark-white.svg");
    let black_svg = include_bytes!("../../../../assets/logo-mark-black.svg");

    for pal in [ThemePalette::ClassicDark, ThemePalette::GlassDark] {
        let t = theme_for(pal);
        assert!(t.palette.is_dark(), "dark palette variant reports dark");
        assert_eq!(
            crate::views::sidebar::shell::brand_logo_svg_bytes(&t),
            &white_svg[..],
            "dark theme selects white-on-transparent SVG variant ({pal:?})"
        );
    }
    for pal in [ThemePalette::ClassicLight, ThemePalette::GlassLight] {
        let t = theme_for(pal);
        assert!(!t.palette.is_dark(), "light palette variant reports light");
        assert_eq!(
            crate::views::sidebar::shell::brand_logo_svg_bytes(&t),
            &black_svg[..],
            "light theme selects black-on-transparent SVG variant ({pal:?})"
        );
    }

    let mut cx = TestAppContext::single();
    let (view, vtc) = mount_root(
        &mut cx,
        vec![test_store::sample_chat(2)],
        Vec::new(),
        ThemePalette::ClassicDark,
    );
    let b_dark = vtc
        .debug_bounds("sidebar-brand-logo")
        .expect("dark logo bounds");
    assert!(
        (f32::from(b_dark.size.width) - 36.0).abs() < 0.5
            && (f32::from(b_dark.size.height) - 36.0).abs() < 0.5,
        "outer logo keeps current 36x36 size in dark theme"
    );
    view.update(vtc, |v, cx| {
        v.state.app_settings.appearance.theme_palette = ThemePalette::ClassicLight;
        cx.notify();
    });
    vtc.run_until_parked();
    draw_now(vtc);
    let b_light = vtc
        .debug_bounds("sidebar-brand-logo")
        .expect("light logo bounds");
    assert!(
        (f32::from(b_light.size.width) - f32::from(b_dark.size.width)).abs() < 0.5
            && (f32::from(b_light.size.height) - f32::from(b_dark.size.height)).abs() < 0.5,
        "dark and light logo outer sizes identical"
    );
}
