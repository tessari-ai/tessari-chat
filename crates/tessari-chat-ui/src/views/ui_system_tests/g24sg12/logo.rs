//! C21 visible logo tint and painted mark regression test.

use super::{mount_with_wd, theme_for};
use crate::theme::ThemePalette;
use crate::views::sidebar::shell;
use gpui::TestAppContext;

fn strip_comments(src: &str) -> String {
    src.lines()
        .map(|l| l.split("//").next().unwrap_or(""))
        .collect::<Vec<_>>()
        .join("\n")
}

fn fn_body_span<'a>(src: &'a str, sig: &str) -> &'a str {
    let start = src.find(sig).expect("function signature present");
    let open_rel = src[start..].find('{').expect("fn body open brace");
    let open = start + open_rel;
    let mut depth = 0usize;
    for (off, ch) in src[open..].char_indices() {
        match ch {
            '{' => depth = depth.saturating_add(1),
            '}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return &src[start..open + off + 1];
                }
            }
            _ => {}
        }
    }
    &src[start..]
}

fn assert_logo_tint_and_chain() {
    for pal in [ThemePalette::ClassicDark, ThemePalette::GlassDark] {
        let t = theme_for(pal);
        assert_eq!(
            shell::brand_logo_mark_color(&t),
            gpui::rgb(0xFFFFFF),
            "dark theme logo mark tint must be pure white ({pal:?})"
        );
    }
    for pal in [ThemePalette::ClassicLight, ThemePalette::GlassLight] {
        let t = theme_for(pal);
        assert_eq!(
            shell::brand_logo_mark_color(&t),
            gpui::rgb(0x000000),
            "light theme logo mark tint must be pure black ({pal:?})"
        );
    }

    let body_clean = strip_comments(fn_body_span(
        include_str!("../../sidebar/shell.rs"),
        "fn brand_logo_badge",
    ));
    let svg_pos = body_clean
        .find("gpui::svg()")
        .expect("brand_logo_badge uses gpui::svg()");
    let chain = &body_clean[svg_pos..];
    assert!(
        chain.contains(".text_color(brand_logo_mark_color(theme))"),
        "brand_logo_badge gpui::svg() chain must apply explicit .text_color(brand_logo_mark_color(theme)) (GPUI Svg::paint skips painting when style.text.color is None)"
    );
}

#[gpui::test]
fn sidebar_logo_renders_non_empty_tinted_mark_on_dark_and_light_themes(cx: &mut TestAppContext) {
    assert_logo_tint_and_chain();

    let (_s1, _v1, vtc1) = mount_with_wd(cx, None, ThemePalette::ClassicDark);
    vtc1.run_until_parked();
    super::draw_now(vtc1);
    let b_dark = vtc1
        .debug_bounds("sidebar-brand-logo")
        .expect("dark logo bounds");
    assert!(
        (f32::from(b_dark.size.width) - 36.0).abs() < 0.5
            && (f32::from(b_dark.size.height) - 36.0).abs() < 0.5,
        "dark sidebar logo must keep 36x36 outer size"
    );

    let (_s2, _v2, vtc2) = mount_with_wd(cx, None, ThemePalette::ClassicLight);
    vtc2.run_until_parked();
    super::draw_now(vtc2);
    let b_light = vtc2
        .debug_bounds("sidebar-brand-logo")
        .expect("light logo bounds");
    assert!(
        (f32::from(b_light.size.width) - 36.0).abs() < 0.5
            && (f32::from(b_light.size.height) - 36.0).abs() < 0.5,
        "light sidebar logo must keep 36x36 outer size"
    );

    let white_svg = shell::brand_logo_svg_bytes(&theme_for(ThemePalette::ClassicDark));
    let black_svg = shell::brand_logo_svg_bytes(&theme_for(ThemePalette::ClassicLight));
    assert!(
        String::from_utf8_lossy(white_svg).contains("viewBox=")
            && String::from_utf8_lossy(white_svg).matches("<path").count() >= 2,
        "dark white logo SVG must contain viewBox and ring+T paths"
    );
    assert!(
        String::from_utf8_lossy(black_svg).contains("viewBox=")
            && String::from_utf8_lossy(black_svg).matches("<path").count() >= 2,
        "light black logo SVG must contain viewBox and ring+T paths"
    );
}
