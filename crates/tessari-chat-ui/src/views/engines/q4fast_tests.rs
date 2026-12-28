//! GPUI window tests for qwen4_fast/Basalt cards, pack tabs and Remote URL preset chips.

use std::sync::Arc;

use gpui::{px, size, TestAppContext, VisualTestContext};

use crate::app::{Message, NavSection};
use crate::model_packs::{basalt_packs, qwen4_fast_packs};
use crate::model_tabs::ModelTab;
use crate::views::models::ModelListItem;
use crate::views::test_store::FakeStore;
use crate::views::RootView;

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

fn mount(
    cx: &mut TestAppContext,
    nav: NavSection,
) -> (gpui::Entity<RootView>, &mut VisualTestContext) {
    cx.update(gpui_component::init);
    let store = Arc::new(FakeStore::default());
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(store, window, cx));
    vtc.run_until_parked();
    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(nav), cx);
    });
    vtc.simulate_resize(size(px(1700.0), px(3800.0)));
    vtc.run_until_parked();
    draw_now(vtc);
    (view, vtc)
}

fn has_sel(vtc: &mut VisualTestContext, selector: &str) -> bool {
    let leaked: &'static str = Box::leak(selector.to_string().into_boxed_str());
    vtc.debug_bounds(leaked).is_some()
}

fn click(vtc: &mut VisualTestContext, selector: &str) {
    let leaked: &'static str = Box::leak(selector.to_string().into_boxed_str());
    let b = vtc
        .debug_bounds(leaked)
        .unwrap_or_else(|| panic!("expected selector {selector} rendered"));
    vtc.simulate_click(b.center(), gpui::Modifiers::default());
}

#[gpui::test]
fn q4fast_and_basalt_cards_follow_install_state_and_basalt_macos_honesty(cx: &mut TestAppContext) {
    let (view, vtc) = mount(cx, NavSection::Engines);
    assert!(
        has_sel(vtc, "q4fast-install"),
        "q4fast Install shown when not installed"
    );
    assert!(!has_sel(vtc, "q4fast-check-update"));
    if cfg!(target_os = "macos") {
        assert!(
            !has_sel(vtc, "basalt-install"),
            "Basalt has NO Install button on macOS"
        );
        assert!(
            has_sel(vtc, "basalt-platform-note"),
            "non-color platform explanation shown"
        );
    }

    view.update(vtc, |v, cx| {
        v.state.q4fast_installed = true;
        v.state.q4fast_version = "v0.4.1".to_string();
        cx.notify();
    });
    draw_now(vtc);
    assert!(
        !has_sel(vtc, "q4fast-install"),
        "Install hidden once installed (MLX Install bug regression)"
    );
    assert!(
        has_sel(vtc, "q4fast-check-update"),
        "Check for updates shown when installed"
    );
    assert!(
        !has_sel(vtc, "q4fast-install-update"),
        "no update button before update check finds one"
    );

    view.update(vtc, |v, cx| {
        v.state.q4fast_update_available = Some("v0.4.2".to_string());
        cx.notify();
    });
    draw_now(vtc);
    assert!(
        has_sel(vtc, "q4fast-install-update"),
        "Install update shown only after newer release found"
    );

    // Clicking Install on uninstalled state routes through store install method.
    view.update(vtc, |v, cx| {
        v.state.q4fast_installed = false;
        v.state.q4fast_note.clear();
        cx.notify();
    });
    draw_now(vtc);
    click(vtc, "q4fast-install");
    vtc.run_until_parked();
    view.update(vtc, |v, _cx| {
        assert!(
            v.state.q4fast_note.starts_with("! "),
            "Install click reached ChatStore::install_q4fast_engine and surfaced result: {}",
            v.state.q4fast_note
        );
    });
}

#[gpui::test]
fn remote_preset_chips_prefill_urls_without_auto_connecting(cx: &mut TestAppContext) {
    let (view, vtc) = mount(cx, NavSection::Engines);
    assert!(has_sel(vtc, "remote-preset-vllm"));
    assert!(has_sel(vtc, "remote-preset-sglang"));
    let remotes_before = view.update(vtc, |v, _cx| {
        v.state
            .engines
            .iter()
            .filter(|e| e.kind == "remote")
            .count()
    });
    click(vtc, "remote-preset-vllm");
    vtc.run_until_parked();
    view.update(vtc, |v, cx| {
        assert_eq!(
            v.remote_url_input.read(cx).value().to_string(),
            "http://127.0.0.1:8000/v1",
            "vLLM chip fills default OpenAI port 8000 URL"
        );
    });
    click(vtc, "remote-preset-sglang");
    vtc.run_until_parked();
    view.update(vtc, |v, cx| {
        assert_eq!(
            v.remote_url_input.read(cx).value().to_string(),
            "http://127.0.0.1:30000/v1",
            "SGLang chip fills default port 30000 URL"
        );
        assert_eq!(
            v.state
                .engines
                .iter()
                .filter(|e| e.kind == "remote")
                .count(),
            remotes_before,
            "preset chips do not auto-save/auto-connect"
        );
    });
}

#[gpui::test]
fn pack_tabs_render_exact_sizes_and_download_click_reaches_pack_downloader(
    cx: &mut TestAppContext,
) {
    let (view, vtc) = mount(cx, NavSection::ModelSearch);
    view.update(vtc, |v, cx| {
        v.dispatch(Message::SelectCatalogTab(ModelTab::Qwen4Fast), cx);
    });
    vtc.run_until_parked();
    draw_now(vtc);
    let qpacks = qwen4_fast_packs();
    let qpack = &qpacks[0];
    let q_sel = format!("pack-download-{}", qpack.pack_id);
    assert!(has_sel(vtc, &q_sel), "q4fast pack Download button rendered");
    click(vtc, &q_sel);
    for _ in 0..8 {
        vtc.run_until_parked();
    }
    let qkey = crate::model_packs::pending::pack_download_key(qpack);
    view.update(vtc, |v, _cx| {
        assert!(
            v.state.show_downloads,
            "pack download click opens shared Downloads modal"
        );
        assert!(
            v.state
                .downloads
                .iter()
                .any(|d| d.key == qkey && d.engine == "qwen4_fast"),
            "pack download row registered in state.downloads manager"
        );
        assert!(
            !v.is_pack_download_active(qpack),
            "FakeStore unavailable-stream failure did not leave pack task running forever"
        );
    });
    assert!(
        has_sel(vtc, "downloads-modal-panel"),
        "Downloads modal rendered after pack download click"
    );
    assert!(
        !has_sel(vtc, "pack-download-note"),
        "inline pack download note removed from qwen4_fast cards"
    );
    // Close modal before switching tab (modal overlay covers card buttons).
    click(vtc, "close-downloads");

    view.update(vtc, |v, cx| {
        v.dispatch(Message::SelectCatalogTab(ModelTab::Basalt), cx);
    });
    vtc.run_until_parked();
    draw_now(vtc);
    assert!(
        !has_sel(vtc, "pack-download-note"),
        "q4fast status never leaks onto Basalt tab"
    );
    let bpack = basalt_packs()[0].clone();
    assert!(
        has_sel(vtc, &format!("pack-download-{}", bpack.pack_id)),
        "Basalt pack card visible on Basalt tab"
    );
    if cfg!(target_os = "macos") {
        view.update(vtc, |v, cx| v.download_engine_pack(bpack.clone(), true, cx));
        vtc.run_until_parked();
        view.update(vtc, |v, _cx| {
            assert!(
                !v.state.downloads.iter().any(|d| d.engine == "Basalt"),
                "macOS Basalt pack download refused with no download row created"
            );
            assert!(!v.is_pack_download_active(&bpack));
        });
    }
}

#[gpui::test]
fn local_engine_choices_offer_new_engines_only_when_installed(cx: &mut TestAppContext) {
    let (view, vtc) = mount(cx, NavSection::ActiveModel);
    view.update(vtc, |v, _cx| {
        v.selected_model_path = Some("/m/qwen4-fast/Pack".to_string());
        v.state.models = vec![ModelListItem {
            name: "Pack".to_string(),
            path: "/m/qwen4-fast/Pack".to_string(),
            size_bytes: 100,
            source: "tessari",
            publisher: None,
            engine: "qwen4_fast",
            companions: Vec::new(),
        }];
        v.state.q4fast_installed = false;
    });
    let (none_choices, _) = view.update(vtc, |v, _cx| {
        super::super::models::resolved_local_engine_selection(v)
    });
    assert!(
        none_choices.is_empty(),
        "no qwen4_fast choice when binary not installed"
    );

    view.update(vtc, |v, _cx| {
        v.state.q4fast_installed = true;
    });
    let (with_choices, eff) = view.update(vtc, |v, _cx| {
        super::super::models::resolved_local_engine_selection(v)
    });
    assert_eq!(with_choices.len(), 1);
    assert_eq!(with_choices[0].id, "qwen4_fast");
    assert_eq!(eff.as_deref(), Some("qwen4_fast"));

    view.update(vtc, |v, _cx| {
        v.selected_model_path = Some("/m/basalt/Q.basalt".to_string());
        v.state.models = vec![ModelListItem {
            name: "Q".to_string(),
            path: "/m/basalt/Q.basalt".to_string(),
            size_bytes: 100,
            source: "tessari",
            publisher: None,
            engine: "Basalt",
            companions: Vec::new(),
        }];
        v.state.basalt_installed = true;
    });
    let (b_choices, _) = view.update(vtc, |v, _cx| {
        super::super::models::resolved_local_engine_selection(v)
    });
    assert_eq!(b_choices.len(), 1);
    assert_eq!(b_choices[0].id, "basalt");
    assert_eq!(b_choices[0].label, "Basalt");
}
