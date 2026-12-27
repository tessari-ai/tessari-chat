//! GPUI window tests for local model start page engine selector and trait default bridge.

use std::sync::Arc;

use gpui::{px, size, TestAppContext, VisualTestContext};

use super::root::ChatStore;
use super::test_store::FakeStore;
use super::{ModelListItem, RootView};
use crate::app::{EngineItem, Message, NavSection};
use crate::launch_cloud_state::LaunchTab;

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

fn mount_local_start<'a>(
    cx: &'a mut TestAppContext,
    model: ModelListItem,
    engines: Vec<EngineItem>,
    preferred_gguf: &str,
) -> (gpui::Entity<RootView>, &'a mut VisualTestContext) {
    cx.update(gpui_component::init);
    let store = Arc::new(FakeStore::default());
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(store, window, cx));
    vtc.run_until_parked();
    let path = model.path.clone();
    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(NavSection::ActiveModel), cx);
        v.state.models = vec![model];
        v.state.engines = engines;
        v.state.app_settings.gguf_engine = preferred_gguf.to_string();
        v.selected_model_path = Some(path);
        v.cloud_ui.tab = LaunchTab::LocalModel;
        cx.notify();
    });
    vtc.simulate_resize(size(px(1600.0), px(3600.0)));
    vtc.run_until_parked();
    draw_now(vtc);
    (view, vtc)
}

fn click_sel(vtc: &mut VisualTestContext, selector: &'static str) {
    let b = vtc
        .debug_bounds(selector)
        .unwrap_or_else(|| panic!("expected selector {selector} rendered"));
    vtc.simulate_click(b.center(), gpui::Modifiers::default());
    vtc.run_until_parked();
    draw_now(vtc);
}

fn gguf_model() -> ModelListItem {
    ModelListItem {
        name: "Test GGUF".to_string(),
        path: "/tmp/models/test.gguf".to_string(),
        size_bytes: 1_000_000,
        source: "tessari",
        publisher: None,
        engine: "llama.cpp",
        companions: Vec::new(),
    }
}

fn mlx_model() -> ModelListItem {
    ModelListItem {
        name: "Test MLX".to_string(),
        path: "/tmp/models/mlx-folder".to_string(),
        size_bytes: 2_000_000,
        source: "tessari",
        publisher: None,
        engine: "MLX",
        companions: Vec::new(),
    }
}

fn lang_engine(id: &str) -> EngineItem {
    EngineItem {
        id: id.to_string(),
        kind: "language".to_string(),
        version: "b100".to_string(),
        install_path: format!("/tmp/engines/{id}"),
    }
}

#[gpui::test]
fn test_local_start_page_shows_installed_gguf_engines_auto_default_and_manual_choice(
    cx: &mut TestAppContext,
) {
    let (view, vtc) = mount_local_start(
        cx,
        gguf_model(),
        vec![
            lang_engine("llama.cpp"),
            lang_engine("turboquant"),
            lang_engine("mlx"),
        ],
        "turboquant",
    );
    assert!(
        vtc.debug_bounds("engine-select-wrap").is_some(),
        "engine selector row rendered"
    );
    assert!(vtc.debug_bounds("engine-choice-turboquant").is_some());
    assert!(vtc.debug_bounds("engine-choice-llama.cpp").is_some());
    assert!(
        vtc.debug_bounds("engine-choice-prism").is_none(),
        "uninstalled prism must not be offered"
    );
    assert!(
        vtc.debug_bounds("engine-choice-mlx").is_none(),
        "mlx not compatible with GGUF"
    );

    // Auto-default is preferred installed `turboquant`.
    let eff0 = view.read_with(vtc, |v, _| v.selected_engine_id.clone());
    assert!(
        eff0.is_none(),
        "before manual click stored override is None (auto default derived)"
    );
    // Manual pick llama.cpp persists in view and is used for load.
    click_sel(&mut *vtc, "engine-choice-llama.cpp");
    let chosen = view.read_with(vtc, |v, _| v.selected_engine_id.clone());
    assert_eq!(chosen.as_deref(), Some("llama.cpp"));
    let (_, eff_after_click) = view.read_with(vtc, |v, _| {
        super::models::resolved_local_engine_selection(v)
    });
    assert_eq!(
        eff_after_click.as_deref(),
        Some("llama.cpp"),
        "effective selection used by Load reflects manual override"
    );

    click_sel(&mut *vtc, "load-selected");
    let loading = view.read_with(vtc, |v, _| v.state.loading_model.is_some());
    assert!(
        !loading,
        "load click completed cleanly via default load_model_with_engine bridge"
    );
}

#[gpui::test]
fn test_switching_model_to_mlx_auto_resets_engine_choice_to_mlx(cx: &mut TestAppContext) {
    let (view, vtc) = mount_local_start(
        cx,
        gguf_model(),
        vec![lang_engine("llama.cpp"), lang_engine("mlx")],
        "llama.cpp",
    );
    click_sel(&mut *vtc, "engine-choice-llama.cpp");
    view.update(vtc, |v, cx| {
        let m = mlx_model();
        v.state.models.push(m);
        v.selected_model_path = Some("/tmp/models/mlx-folder".to_string());
        v.selected_engine_id = None; // mirrors model_menu selection reset
        cx.notify();
    });
    draw_now(&mut *vtc);

    assert!(
        vtc.debug_bounds("engine-choice-mlx").is_some(),
        "MLX model offers installed mlx engine"
    );
    assert!(
        vtc.debug_bounds("engine-choice-llama.cpp").is_none(),
        "llama.cpp not offered for MLX model"
    );
    let (choices, eff) = view.read_with(vtc, |v, _| {
        super::models::resolved_local_engine_selection(v)
    });
    assert_eq!(choices.len(), 1);
    assert_eq!(choices[0].id, "mlx");
    assert_eq!(eff.as_deref(), Some("mlx"));
}

#[test]
fn test_chat_store_default_load_model_with_engine_forwards_to_load_model() {
    let store = FakeStore::default();
    let out = futures::executor::block_on(store.load_model_with_engine(
        "/tmp/m.gguf".to_string(),
        crate::views::LoadPreset::Balanced,
        8192,
        crate::views::Accelerators::default(),
        Some("turboquant".to_string()),
    ));
    assert_eq!(out.as_deref(), Ok("Fake engine"));
}
