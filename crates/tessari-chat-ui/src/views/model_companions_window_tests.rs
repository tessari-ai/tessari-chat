//! GPUI window tests for showing installed model companions on row expand.

use std::sync::Arc;

use gpui::{px, size, TestAppContext, VisualTestContext};

use super::{ModelCompanionItem, ModelListItem, RootView};
use crate::app::{Message, NavSection};
use crate::views::test_store::{sample_chat, FakeStore};

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

fn sample_model(companions: Vec<ModelCompanionItem>) -> ModelListItem {
    ModelListItem {
        name: "Ternary-Bonsai-2.5-27B-Uncensored-Q2_0".to_string(),
        path: "/tmp/models/bonsai/Ternary-Bonsai-2.5-27B-Uncensored-Q2_0.gguf".to_string(),
        size_bytes: 7_673_194_848,
        source: "tessari",
        publisher: None,
        engine: "llama.cpp",
        companions,
    }
}

#[test]
fn test_expanded_main_model_lists_its_companions_and_collapsed_or_empty_hides_block() {
    let mut cx = TestAppContext::single();
    cx.update(gpui_component::init);
    let store = Arc::new(FakeStore::with_chat_and_skills(sample_chat(1), Vec::new()));
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(store, window, cx));
    vtc.run_until_parked();
    vtc.simulate_resize(size(px(1280.0), px(900.0)));

    let model = sample_model(vec![ModelCompanionItem {
        label: "Image reader (mmproj)".to_string(),
        file_name: "Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf".to_string(),
        size_bytes: 629_246_976,
    }]);
    let model_path = model.path.clone();
    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(NavSection::Library), cx);
        v.state.models = vec![model];
        v.state.expanded_models.clear();
        cx.notify();
    });
    vtc.run_until_parked();
    draw_now(vtc);
    assert!(
        vtc.debug_bounds("model-companions-list").is_none(),
        "collapsed row must not render expanded companions list"
    );

    view.update(vtc, |v, cx| {
        v.state.expanded_models.insert(model_path);
        cx.notify();
    });
    vtc.run_until_parked();
    draw_now(vtc);
    draw_now(vtc);
    assert!(
        vtc.debug_bounds("model-companions-list").is_some(),
        "expanded model with companions must render companions block"
    );
    assert!(
        vtc.debug_bounds("model-companion-0").is_some(),
        "first companion row must be rendered inside expanded model"
    );

    let bare = sample_model(Vec::new());
    let bare_path = bare.path.clone();
    view.update(vtc, |v, cx| {
        v.state.models = vec![bare];
        v.state.expanded_models.clear();
        v.state.expanded_models.insert(bare_path);
        cx.notify();
    });
    vtc.run_until_parked();
    draw_now(vtc);
    assert!(
        vtc.debug_bounds("model-companions-list").is_none(),
        "model without companions must not render empty companions block"
    );
}
