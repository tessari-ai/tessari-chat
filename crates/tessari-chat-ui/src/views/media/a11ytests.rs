//! W010-C dark/light token and live accessibility-tree window tests.

use std::path::Path;

use gpui::TestAppContext;
use tessari_chat_engine::fit::FitLevel;

use crate::app::Message;
use crate::theme::{Theme, ThemePalette};

use super::model::{ModalityTab, NewMediaItem};
use super::{testsupport as ts, windowhelp as wh};

fn has_hex_color_literal(src: &str) -> bool {
    let bytes = src.as_bytes();
    (0..bytes.len().saturating_sub(6)).any(|i| {
        bytes[i] == b'#'
            && bytes[i + 1..i + 7].iter().all(|b| b.is_ascii_hexdigit())
            && bytes
                .get(i + 7)
                .map(|b| !b.is_ascii_alphanumeric() && *b != b'_')
                .unwrap_or(true)
    })
}

fn view_sources_have_no_hex() -> bool {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/views/media");
    [
        "gallery.rs",
        "viewer.rs",
        "playview.rs",
        "resultsui.rs",
        "page.rs",
        "panels.rs",
        "memoryui.rs",
        "promptui.rs",
        "builderui.rs",
        "manualui.rs",
        "picker.rs",
        "rowcard.rs",
        "newmedia.rs",
        "menus.rs",
    ]
    .iter()
    .all(|name| {
        std::fs::read_to_string(dir.join(name))
            .map(|s| !has_hex_color_literal(&s))
            .unwrap_or(false)
    })
}

#[gpui::test]
fn dark_and_light_themes_render_without_panic_and_keep_contrast_tokens(cx: &mut TestAppContext) {
    let (view, vtc, _rec) = wh::mount_rec(cx);
    let dir = ts::temp_dir("vtheme");
    let item = wh::sample_item("t1", &dir, ModalityTab::Images, 12, 13);
    let mut m = ts::ready_image(FitLevel::Good);
    m.gallery_items = vec![item.clone()];
    wh::set_model(&view, vtc, m);
    wh::send_loaded(&view, vtc, vec![item]);
    wh::click(vtc, "media-open-t1");

    for pal in [
        ThemePalette::ClassicDark,
        ThemePalette::ClassicLight,
        ThemePalette::GlassDark,
        ThemePalette::GlassLight,
    ] {
        view.update(vtc, |v, cx| {
            let mut s = v.state.app_settings.clone();
            s.appearance.theme_palette = pal;
            v.dispatch(Message::AppSettingsChanged(s), cx);
        });
        vtc.run_until_parked();
        wh::draw(vtc);
        wh::draw(vtc);
        let (active_pal, bg, fg, raised) = view.read_with(vtc, |v, _| {
            let t: Theme = v.theme();
            (
                t.palette,
                t.colors.surface_base,
                t.colors.text_primary,
                t.colors.surface_raised,
            )
        });
        assert_eq!(active_pal, pal);
        assert!(
            Theme::contrast_of(fg, bg) >= 4.5,
            "text contrast >=4.5 on {pal:?}"
        );
        assert!(
            Theme::contrast_of(fg, raised) >= 4.5,
            "text contrast >=4.5 on raised {pal:?}"
        );
        assert!(vtc.debug_bounds("media-modality-images").is_some());
        assert!(vtc.debug_bounds("media-gallery-header").is_some());
        assert!(vtc.debug_bounds("media-viewer-card").is_some());
        assert!(vtc.debug_bounds("media-reuse-settings").is_some());
    }
    assert!(
        view_sources_have_no_hex(),
        "0 raw hex color literals in views/media"
    );
    assert!(!has_hex_color_literal("plain text without colors"));
    assert!(has_hex_color_literal("color: #A1B2C3;"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[gpui::test]
fn live_a11y_tree_exposes_roles_labels_and_states_after_activation(cx: &mut TestAppContext) {
    let (view, vtc, _rec) = wh::mount_rec(cx);
    let dir = ts::temp_dir("va11y");
    let item = wh::sample_item("a1", &dir, ModalityTab::Images, 42, 43);
    let mut m = ts::ready_image(FitLevel::Good);
    m.gallery_items = vec![item.clone()];
    wh::set_model(&view, vtc, m);
    wh::send_loaded(&view, vtc, vec![item]);

    vtc.simulate_accessibility_activation();
    vtc.run_until_parked();
    wh::draw(vtc);
    wh::draw(vtc);
    assert!(vtc.update(|w, _| w.is_a11y_active()));

    wh::click(vtc, "new-media-trigger");
    let menu_json = vtc.update(|w, _| w.debug_a11y_tree_json().unwrap_or_default());
    assert!(menu_json.contains("New media"));
    for item in NewMediaItem::all() {
        assert!(
            menu_json.contains(item.label()),
            "a11y menu contains {}",
            item.label()
        );
    }

    view.update(vtc, |v, cx| {
        v.apply_media_async(super::messages::MediaMsg::NewMediaToggled, cx)
    });
    vtc.run_until_parked();
    wh::click(vtc, "media-open-a1");
    let json = vtc.update(|w, _| w.debug_a11y_tree_json().unwrap_or_default());
    for needle in [
        "Images",
        "Videos",
        "Audios",
        "Good fit",
        "Keep the model loaded",
        "Reuse settings",
        "Edit this image",
        "Download all (.zip)",
    ] {
        assert!(json.contains(needle), "live a11y tree missing {needle}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
