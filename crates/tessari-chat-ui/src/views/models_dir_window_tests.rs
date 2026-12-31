use std::sync::Arc;

use gpui::{Entity, Focusable, TestAppContext, VisualTestContext};

use super::*;
use crate::app::{Message, NavSection, SettingsScreen};
use crate::views::test_store::FakeStore;

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

fn click_selector(vtc: &mut VisualTestContext, selector: &str) {
    let leaked: &'static str = Box::leak(selector.to_string().into_boxed_str());
    let b = vtc.debug_bounds(leaked);
    assert!(b.is_some(), "expected debug selector '{selector}' rendered");
    if let Some(bounds) = b {
        vtc.simulate_click(bounds.center(), gpui::Modifiers::default());
        vtc.run_until_parked();
        draw_now(vtc);
    }
}

fn mount_models_screen(
    cx: &mut TestAppContext,
    store: Arc<FakeStore>,
) -> (Entity<RootView>, &mut VisualTestContext) {
    let (view, vtc) = cx.add_window_view({
        let s = store.clone();
        move |window, cx| RootView::new(s, window, cx)
    });
    vtc.run_until_parked();
    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(NavSection::Settings), cx);
        v.dispatch(Message::SetSettingsScreen(SettingsScreen::Models), cx);
    });
    vtc.simulate_resize(gpui::size(gpui::px(1600.0), gpui::px(3600.0)));
    vtc.run_until_parked();
    draw_now(vtc);
    (view, vtc)
}

#[gpui::test]
fn models_dir_screen_set_save_reopen_reset_and_refusals(cx: &mut TestAppContext) {
    cx.update(gpui_component::init);
    let store = Arc::new(FakeStore::default());
    let (view, vtc) = mount_models_screen(cx, store.clone());

    assert!(
        vtc.debug_bounds("settings-nav-Models").is_some(),
        "Models rail item rendered"
    );
    assert_eq!(
        crate::app::sidebar_more_nav().len(),
        4,
        "More flyout has 4 items (C18)"
    );
    assert!(
        vtc.debug_bounds("models-dir-current").is_some(),
        "current folder label rendered"
    );
    assert!(
        vtc.debug_bounds("models-dir-input").is_some(),
        "path input rendered"
    );
    assert!(
        vtc.debug_bounds("models-dir-choose").is_some(),
        "Choose folder button rendered (never clicked in tests)"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.app_settings.models_dir.clone()),
        ""
    );

    // Invalid relative path typed and saved: refused with non-color error text, store unchanged.
    let input_entity = view.read_with(vtc, |v, _| v.models_dir_input.clone());
    let fh = input_entity.read_with(vtc, |e, cx| e.focus_handle(cx));
    vtc.update(|window, cx| fh.focus(window, cx));
    let wh = vtc.update(|window, _| window.window_handle());
    vtc.cx.simulate_keystrokes(wh, "r e l - d i r");
    vtc.run_until_parked();
    click_selector(vtc, "models-dir-save");

    let err1 = view.read_with(vtc, |v, _| v.models_dir_error.clone());
    assert!(
        err1.is_some(),
        "models_dir_error recorded after invalid save"
    );
    let err1 = err1.unwrap_or_default();
    assert!(
        err1.contains("absolute"),
        "error names absolute path requirement, got '{err1}'"
    );
    assert!(
        vtc.debug_bounds("models-dir-error").is_some(),
        "error text element rendered"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.app_settings.models_dir.clone()),
        ""
    );
    assert_eq!(
        store
            .app_settings
            .lock()
            .map(|s| s.models_dir.clone())
            .unwrap_or_default(),
        "",
        "store settings untouched after invalid path"
    );

    let base = std::env::temp_dir().join(format!(
        "mdwin{}",
        tessari_chat_types::ChatId::new()
            .to_string()
            .replace('-', "")
    ));
    std::fs::create_dir_all(&base).unwrap_or_else(|e| panic!("mkdir custom target: {e}"));
    let custom_str = base.to_string_lossy().into_owned();
    vtc.update(|window, cx| {
        input_entity.update(cx, |i, cx| i.set_value(custom_str.clone(), window, cx));
    });
    draw_now(vtc);
    click_selector(vtc, "models-dir-save");

    assert_eq!(
        view.read_with(vtc, |v, _| v.models_dir_error.clone()),
        None,
        "valid absolute models_dir saves without error"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.app_settings.models_dir.clone()),
        custom_str
    );
    assert_eq!(
        store
            .app_settings
            .lock()
            .map(|s| s.models_dir.clone())
            .unwrap_or_default(),
        custom_str,
        "custom models_dir persisted in store"
    );
    assert!(vtc.debug_bounds("models-dir-error").is_none());

    // Fresh window on same store simulates reopening Settings: loads persisted custom path.
    let (view2, vtc2) = mount_models_screen(&mut vtc.cx, store.clone());
    assert_eq!(
        view2.read_with(vtc2, |v, _| v.state.app_settings.models_dir.clone()),
        custom_str,
        "fresh RootView loads persisted custom models_dir on open"
    );

    // Bridge-level refusal (existing regular file path, passes pure format check): UI must show store error.
    let not_dir = base.join("regular-file-not-dir");
    std::fs::write(&not_dir, b"file").unwrap_or_else(|e| panic!("write not-dir file: {e}"));
    let not_dir_str = not_dir.to_string_lossy().into_owned();
    vtc.update(|window, cx| {
        input_entity.update(cx, |i, cx| i.set_value(not_dir_str.clone(), window, cx));
    });
    draw_now(vtc);
    click_selector(vtc, "models-dir-save");

    let bridge_err = view
        .read_with(vtc, |v, _| v.models_dir_error.clone())
        .unwrap_or_default();
    assert!(
        bridge_err.contains("directory"),
        "UI surfaces bridge store refusal for non-directory path, got '{bridge_err}'"
    );
    assert!(
        vtc.debug_bounds("models-dir-error").is_some(),
        "store error rendered in UI"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.app_settings.models_dir.clone()),
        custom_str,
        "previous custom models_dir kept after bridge refusal"
    );
    assert_eq!(
        store
            .app_settings
            .lock()
            .map(|s| s.models_dir.clone())
            .unwrap_or_default(),
        custom_str,
        "stored custom models_dir unchanged after bridge refusal"
    );

    // Reset button restores default and persists reset.
    click_selector(vtc, "models-dir-reset");
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.app_settings.models_dir.clone()),
        ""
    );
    assert_eq!(
        store
            .app_settings
            .lock()
            .map(|s| s.models_dir.clone())
            .unwrap_or_default(),
        ""
    );
    assert_eq!(
        view.read_with(vtc, |v, cx| v.models_dir_input.read(cx).value().to_string()),
        "",
        "input cleared to empty placeholder on Reset"
    );
    let _ = std::fs::remove_dir_all(&base);
}
