//! GPUI window tests for offering companion parts in HF repo download options.

use std::sync::Arc;

use gpui::{px, size, TestAppContext, VisualTestContext};

use super::RootView;
use crate::app::{CatalogFileInfo, Message, ModelSearchItem, NavSection};
use crate::views::test_store::{sample_chat, FakeStore};

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

#[test]
fn test_download_options_offer_mmproj_companion_with_download_button_and_default_main_choice() {
    // Arrange
    let mut cx = TestAppContext::single();
    cx.update(gpui_component::init);
    let store = Arc::new(FakeStore::with_chat_and_skills(sample_chat(1), Vec::new()));
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(store, window, cx));
    vtc.run_until_parked();
    vtc.simulate_resize(size(px(1600.0), px(2600.0)));

    let repo = "lmstudio-community/Qwen4-35B-A3B-GGUF".to_string();
    let files = vec![
        CatalogFileInfo {
            name: "mmproj-Qwen4-35B-A3B-BF16.gguf".to_string(),
            size_bytes: 903_000_000,
        },
        CatalogFileInfo {
            name: "Qwen4-35B-A3B-Q4_K_M.gguf".to_string(),
            size_bytes: 19_000_000_000,
        },
    ];
    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(NavSection::ModelSearch), cx);
        v.state.catalog_results = vec![ModelSearchItem {
            repo_id: repo.clone(),
            downloads: 1,
            likes: 0,
            last_modified: None,
        }];
        v.state.catalog_selected = Some(repo.clone());
        v.dispatch(Message::CatalogFilesLoaded(files), cx);
        v.state.catalog_tab = crate::model_tabs::ModelTab::All;
        v.state.catalog_searched = true;
        v.state.catalog_searching = false;
        v.state.catalog_loading_files = false;
        v.state.catalog_file_menu_open = false;
        cx.notify();
    });
    vtc.run_until_parked();
    draw_now(vtc);
    draw_now(vtc);

    // Assert
    view.update(vtc, |v, _cx| {
        assert_eq!(
            v.state.catalog_download_choice.as_deref(),
            Some("Qwen4-35B-A3B-Q4_K_M.gguf"),
            "default choice must be the main model file, never mmproj"
        );
    });
    assert!(
        vtc.debug_bounds("catalog-companions-section").is_some(),
        "companions section must be offered in download options"
    );
    assert!(
        vtc.debug_bounds("catalog-companion-download-0").is_some(),
        "companion Download button must be rendered"
    );

    // Open main variant menu: mmproj must not be listed as a main variant option.
    view.update(vtc, |v, cx| {
        v.state.catalog_file_menu_open = true;
        cx.notify();
    });
    vtc.run_until_parked();
    draw_now(vtc);
    draw_now(vtc);
    assert!(
        vtc.debug_bounds("catalog-companions-section").is_some(),
        "companions section remains visible with menu open"
    );
    let mmproj_sel: &'static str = Box::leak("file-pick-mmproj-Qwen4-35B-A3B-BF16.gguf".into());
    let main_sel: &'static str = Box::leak("file-pick-Qwen4-35B-A3B-Q4_K_M.gguf".into());
    assert!(
        vtc.debug_bounds(main_sel).is_some(),
        "main quant variant must be in main dropdown"
    );
    assert!(
        vtc.debug_bounds(mmproj_sel).is_none(),
        "mmproj must not be offered as a main model variant in dropdown"
    );
}
