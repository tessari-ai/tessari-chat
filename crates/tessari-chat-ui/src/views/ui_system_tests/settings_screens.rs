//! Stage 2 window and grammar guards: remaining Settings pages share the praised
//! inset-grouped glass grammar (section cards, field rims, unified action buttons, >=13px captions).

use std::sync::Arc;

use gpui::{px, size, TestAppContext, VisualTestContext};

use crate::app::{Message, NavSection, SettingsScreen};
use crate::theme::ThemePalette;
use crate::views::test_store::FakeStore;
use crate::views::{ChatStore, RootView};

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

fn mount_on_palette(
    cx: &mut TestAppContext,
    palette: ThemePalette,
) -> (gpui::Entity<RootView>, &mut VisualTestContext) {
    cx.update(gpui_component::init);
    cx.update(crate::composer_keymap::init);
    let store: Arc<dyn ChatStore> = Arc::new(FakeStore::default());
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(store, window, cx));
    vtc.run_until_parked();
    vtc.simulate_resize(size(px(1400.0), px(1600.0)));
    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(NavSection::Settings), cx);
        let mut s = v.state.app_settings.clone();
        s.appearance.theme_palette = palette;
        s.appearance.glass_opacity_pct = 25;
        s.appearance.main_bg_opacity_pct = 30;
        v.dispatch(Message::AppSettingsChanged(s), cx);
    });
    vtc.run_until_parked();
    draw_now(vtc);
    (view, vtc)
}

fn prod_source(src: &str) -> &str {
    match src.find("#[cfg(test)]") {
        Some(ix) => &src[..ix],
        None => src,
    }
}

#[gpui::test]
fn stage2_remaining_settings_use_unified_glass_and_row_grammar(cx: &mut TestAppContext) {
    for palette in [ThemePalette::GlassDark, ThemePalette::GlassLight] {
        let (view, vtc) = mount_on_palette(cx, palette);
        let cases: &[(SettingsScreen, &[&str])] = &[
            (
                SettingsScreen::Models,
                &[
                    "models-dir-current",
                    "models-dir-input",
                    "models-dir-save",
                    "models-dir-choose",
                    "models-dir-reset",
                ],
            ),
            (
                SettingsScreen::Downloads,
                &[
                    "settings-downloads-page",
                    "settings-downloads-history",
                    "settings-downloads-active",
                ],
            ),
            (SettingsScreen::Mcp, &["mcp-tab-Servers", "mcp-tab-Market"]),
            (
                SettingsScreen::Lsp,
                &[
                    "lsp-diagnostics-toggle",
                    "lsp-diagnostics-status",
                    "lsp-trusted-add",
                    "lsp-install-folder",
                    "lsp-install-rust",
                ],
            ),
            (SettingsScreen::Ssh, &["ssh-add-host-btn"]),
            (SettingsScreen::Plugins, &["plugins-hooks-master-toggle"]),
        ];
        for (screen, selectors) in cases {
            view.update(vtc, |v, cx| {
                v.dispatch(Message::SetSettingsScreen(*screen), cx);
            });
            vtc.run_until_parked();
            draw_now(vtc);
            let scroll = vtc
                .debug_bounds("settings-scroll")
                .unwrap_or_else(|| panic!("{palette:?} {screen:?}: settings-scroll must render"));
            for sel in *selectors {
                let b = vtc
                    .debug_bounds(Box::leak(sel.to_string().into_boxed_str()))
                    .unwrap_or_else(|| {
                        panic!("{palette:?} {screen:?}: selector {sel} must render")
                    });
                assert!(
                    f32::from(b.size.width) > 0.0 && f32::from(b.size.height) > 0.0,
                    "{palette:?} {screen:?}: {sel} non-zero bounds"
                );
                assert!(
                    f32::from(b.origin.x) >= f32::from(scroll.origin.x) - 1.0
                        && f32::from(b.right()) <= f32::from(scroll.right()) + 1.0,
                    "{palette:?} {screen:?}: {sel} must stay inside right settings pane horizontally (b.x={:?}..{:?}, pane {:?}..{:?})",
                    b.origin.x, b.right(), scroll.origin.x, scroll.right()
                );
            }
        }

        // Narrow viewport check: Models action row must not overflow right pane.
        vtc.simulate_resize(size(px(900.0), px(1000.0)));
        view.update(vtc, |v, cx| {
            v.dispatch(Message::SetSettingsScreen(SettingsScreen::Models), cx);
        });
        vtc.run_until_parked();
        draw_now(vtc);
        let scroll = vtc.debug_bounds("settings-scroll").expect("scroll");
        for sel in ["models-dir-save", "models-dir-reset", "models-dir-input"] {
            let b = vtc
                .debug_bounds(Box::leak(sel.to_string().into_boxed_str()))
                .unwrap_or_else(|| panic!("narrow: {sel} must render"));
            assert!(
                f32::from(b.right()) <= f32::from(scroll.right()) + 1.0,
                "narrow 900px: {sel} overflows right settings pane"
            );
        }
    }

    // Shared grammar contract on production render code of the target screens.
    let models_src = prod_source(include_str!("../settings_models_dir.rs"));
    assert!(
        models_src.contains("section_card(")
            && models_src.contains("settings_action_button(")
            && !models_src.contains(".text_xs()")
            && !models_src.contains("surface_raised"),
        "Models screen must use section_card + settings_action_button + >=13px captions without flat surface_raised card"
    );
    let downloads_src = prod_source(include_str!("../settings_downloads.rs"));
    assert!(
        downloads_src.contains("settings_action_button(") && !downloads_src.contains(".text_xs()"),
        "Downloads screen must use settings_action_button and >=13px captions"
    );
    let mcp_src = prod_source(include_str!("../settings_mcp.rs"));
    assert!(
        mcp_src.contains("section_card(")
            && mcp_src.contains("settings_action_button(")
            && !mcp_src.contains(".text_xs()")
            && !mcp_src.contains("surface_raised"),
        "MCP screen must use section_card + settings_action_button + >=13px captions without flat surface_raised"
    );
    let lsp_src = prod_source(include_str!("../lsp/card.rs"));
    assert!(
        !lsp_src.contains(".text_xs()") && lsp_src.contains("settings_caption_px"),
        "LSP screen must use settings_caption_px (13px) instead of 12px text_xs captions"
    );
    let ssh_src = prod_source(include_str!("../settings_ssh.rs"));
    assert!(
        !ssh_src.contains(".text_xs()")
            && (ssh_src.contains("glass_card_style(") || ssh_src.contains("section_card(")),
        "SSH screen must use >=13px captions and glass-aware card tokens"
    );
    let plugins_src = prod_source(include_str!("../settings_plugins.rs"));
    assert!(
        !plugins_src.contains(".text_xs()") && plugins_src.contains("surface_overlay"),
        "Plugins screen must use >=13px captions and readable opaque error surface_overlay"
    );

    // Once unified buttons render, primary actions carry real measurable debug selectors too.
    let (view, vtc) = mount_on_palette(cx, ThemePalette::GlassDark);
    view.update(vtc, |v, cx| {
        v.dispatch(Message::SetSettingsScreen(SettingsScreen::Mcp), cx);
    });
    vtc.run_until_parked();
    draw_now(vtc);
    assert!(
        vtc.debug_bounds("mcp-add-server-btn").is_some(),
        "MCP Add server primary button must expose debug selector mcp-add-server-btn"
    );
}
