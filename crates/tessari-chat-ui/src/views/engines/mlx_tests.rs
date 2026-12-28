//! GPUI window tests for MLX engine card Install visibility once installed.

use std::sync::Arc;

use gpui::{px, size, TestAppContext, VisualTestContext};

use super::super::test_store::FakeStore;
use super::super::RootView;
use crate::app::{EngineItem, Message, NavSection};

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

#[gpui::test]
fn mlx_install_button_shown_only_when_runtime_not_installed(cx: &mut TestAppContext) {
    cx.update(gpui_component::init);
    let store = Arc::new(FakeStore::default());
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(store, window, cx));
    vtc.run_until_parked();
    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(NavSection::Engines), cx);
        v.state.engines.retain(|engine| engine.id != "mlx");
        v.state.engines.push(EngineItem {
            id: "llama.cpp".to_string(),
            kind: "language".to_string(),
            version: "1".to_string(),
            install_path: "/tmp/llama".to_string(),
        });
        cx.notify();
    });
    vtc.simulate_resize(size(px(1600.0), px(3600.0)));
    vtc.run_until_parked();
    draw_now(vtc);

    assert!(
        vtc.debug_bounds("mlx-engine-row").is_some(),
        "MLX row renders on Engines page"
    );
    assert!(
        vtc.debug_bounds("mlx-install").is_some(),
        "MLX runtime missing -> Install button shown"
    );

    view.update(vtc, |v, cx| {
        v.state.engines.push(EngineItem {
            id: "mlx".to_string(),
            kind: "language".to_string(),
            version: "mlx-lm 0.32.2".to_string(),
            install_path: "/tmp/mlx-venv".to_string(),
        });
        cx.notify();
    });
    vtc.run_until_parked();
    draw_now(vtc);
    draw_now(vtc);

    assert!(
        vtc.debug_bounds("mlx-engine-row").is_some(),
        "installed MLX row still renders status card"
    );
    assert!(
        vtc.debug_bounds("mlx-install").is_none(),
        "MLX status is Installed -> Install button must be hidden"
    );
}
