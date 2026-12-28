//! GOAL-019 C04 GPUI window tests: subscription preset cards, icons and protocol override selector.

use std::sync::Arc;

use gpui::TestAppContext;

use crate::views::test_store::FakeStore;

use super::cloud_manage_window_tests::{click_sel, draw_now, mount_manage_launch};

#[gpui::test]
fn test_c04_subscription_presets_render_icons_and_protocol_selector_only_when_supported(
    cx: &mut TestAppContext,
) {
    let (_view, vtc) = mount_manage_launch(cx, Arc::new(FakeStore::default()));

    let cases = [
        (
            "minimax-subscription",
            "cloud-preset-minimax-subscription",
            "cloud-logo-minimax-subscription",
            true,
        ),
        (
            "qwen-subscription",
            "cloud-preset-qwen-subscription",
            "cloud-logo-qwen-subscription",
            false,
        ),
        (
            "volcengine-coding-subscription",
            "cloud-preset-volcengine-coding-subscription",
            "cloud-logo-volcengine-coding-subscription",
            false,
        ),
        (
            "mimo-subscription",
            "cloud-preset-mimo-subscription",
            "cloud-logo-mimo-subscription",
            false,
        ),
    ];
    for (_id, sel, logo_sel, expect_override) in cases {
        click_sel(vtc, sel);
        draw_now(vtc);
        assert!(
            vtc.debug_bounds(logo_sel).is_some(),
            "logo must render for selector {logo_sel}"
        );
        if expect_override {
            assert!(
                vtc.debug_bounds("cloud-family-openai").is_some(),
                "protocol override selector must show for minimax-subscription like kimi-subscription"
            );
            assert!(vtc.debug_bounds("cloud-family-anthropic").is_some());
        } else {
            assert!(
                vtc.debug_bounds("cloud-family-openai").is_none(),
                "protocol override selector must NOT show for {sel}"
            );
        }
    }

    // Existing Kimi protocol selector still renders (behavior preserved).
    click_sel(vtc, "cloud-preset-kimi-subscription");
    assert!(vtc.debug_bounds("cloud-family-openai").is_some());
}
