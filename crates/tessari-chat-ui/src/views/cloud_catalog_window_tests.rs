//! Window tests for the expanded 29-preset cloud catalog and logos.

use std::sync::Arc;

use gpui::{Bounds, Modifiers, TestAppContext, VisualTestContext};

use crate::views::test_store::FakeStore;

use super::cloud_manage_window_tests::{draw_now, mount_manage_launch};

const ALL_29_IDS: [&str; 29] = [
    "openrouter",
    "kimi-subscription",
    "moonshot",
    "openai",
    "anthropic",
    "gemini",
    "deepseek",
    "groq",
    "xai",
    "mistral",
    "qwen",
    "minimax",
    "nvidia",
    "huggingface",
    "meta",
    "zai",
    "siliconflow",
    "volcengine-ark",
    "stepfun",
    "deepinfra",
    "requesty",
    "ollama-cloud",
    "aimlapi",
    "edenai",
    "vercel-gateway",
    // GOAL-019 C02 four subscription presets
    "minimax-subscription",
    "qwen-subscription",
    "volcengine-coding-subscription",
    "mimo-subscription",
];

fn sel_s(prefix: &str, id: &str) -> &'static str {
    Box::leak(format!("{prefix}{id}").into_boxed_str())
}

fn click_sel(vtc: &mut VisualTestContext, selector: &'static str) {
    let b: Bounds<gpui::Pixels> = vtc
        .debug_bounds(selector)
        .unwrap_or_else(|| panic!("expected selector {selector} rendered"));
    vtc.simulate_click(b.center(), Modifiers::default());
    vtc.run_until_parked();
    draw_now(vtc);
}

fn assert_nonzero(vtc: &mut VisualTestContext, selector: &'static str) {
    let b = vtc
        .debug_bounds(selector)
        .unwrap_or_else(|| panic!("bounds missing for {selector}"));
    assert!(
        b.size.width > gpui::px(0.0) && b.size.height > gpui::px(0.0),
        "zero bounds for {selector}"
    );
}

#[gpui::test]
fn cloud_catalog_all_29_presets_render_on_providers_page_and_not_in_launch(
    cx: &mut TestAppContext,
) {
    let (view, vtc) = mount_manage_launch(cx, Arc::new(FakeStore::default()));
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.nav),
        crate::app::NavSection::CloudProviders
    );

    for id in ALL_29_IDS {
        assert_nonzero(vtc, sel_s("cloud-preset-", id));
        assert_nonzero(vtc, sel_s("cloud-logo-", id));
    }
    assert_eq!(crate::app::sidebar_more_nav().len(), 5);

    view.update(vtc, |v, cx| {
        v.dispatch(
            crate::app::Message::Nav(crate::app::NavSection::ActiveModel),
            cx,
        );
    });
    vtc.run_until_parked();
    draw_now(vtc);
    click_sel(vtc, "launch-tab-cloud");
    for id in ALL_29_IDS {
        assert!(
            vtc.debug_bounds(sel_s("cloud-launch-preset-", id))
                .is_none(),
            "preset-creation chip {id} must not render in Launch"
        );
    }
}

#[gpui::test]
fn cloud_catalog_new_presets_fill_urls_regions_and_logos(cx: &mut TestAppContext) {
    let (view, vtc) = mount_manage_launch(cx, Arc::new(FakeStore::default()));
    click_sel(vtc, "cloud-preset-zai");
    assert!(vtc.debug_bounds("cloud-region-china").is_some());
    click_sel(vtc, "cloud-region-china");
    assert_eq!(
        view.read_with(vtc, |v, _| v.cloud_ui.form.base_url.clone()),
        "https://open.bigmodel.cn/api/paas/v4"
    );

    click_sel(vtc, "cloud-preset-siliconflow");
    assert_eq!(
        view.read_with(vtc, |v, _| v.cloud_ui.form.base_url.clone()),
        "https://api.siliconflow.com/v1"
    );
    click_sel(vtc, "cloud-region-china");
    assert_eq!(
        view.read_with(vtc, |v, _| v.cloud_ui.form.base_url.clone()),
        "https://api.siliconflow.cn/v1"
    );

    for (id, url) in [
        ("nvidia", "https://integrate.api.nvidia.com/v1"),
        ("huggingface", "https://router.huggingface.co/v1"),
        ("meta", "https://api.meta.ai/v1"),
        ("volcengine-ark", "https://ark.cn-beijing.volces.com/api/v3"),
        ("stepfun", "https://api.stepfun.com/v1"),
        ("deepinfra", "https://api.deepinfra.com/v1/openai"),
        ("requesty", "https://router.requesty.ai/v1"),
        ("ollama-cloud", "https://ollama.com/v1"),
        ("aimlapi", "https://api.aimlapi.com/v1"),
        ("edenai", "https://api.edenai.run/v3"),
        ("vercel-gateway", "https://ai-gateway.vercel.sh/v1"),
    ] {
        click_sel(vtc, sel_s("cloud-preset-", id));
        assert_eq!(
            view.read_with(vtc, |v, _| v.cloud_ui.form.base_url.clone()),
            url,
            "preset {id} click fills default base URL"
        );
        assert_nonzero(vtc, sel_s("cloud-logo-", id));
    }
}
