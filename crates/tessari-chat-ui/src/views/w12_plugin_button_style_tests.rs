//! W12 GPUI window tests: unified button style across Plugins screens and plugin skill blocks.

use std::sync::Arc;

use gpui::{point, px, size, Modifiers, TestAppContext, VisualTestContext};

use super::plugins_window_store::PluginsWindowStore;
use super::root::ChatStore;
use super::RootView;
use crate::app::{Message, NavSection, SettingsScreen, SkillItem};
use crate::plugin_state::{PluginItem, PluginOverviewData};
use crate::views::test_store;

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

fn bounds_of(vtc: &mut VisualTestContext, selector: &str) -> gpui::Bounds<gpui::Pixels> {
    vtc.debug_bounds(Box::leak(selector.to_string().into_boxed_str()))
        .unwrap_or_else(|| panic!("missing debug bounds for {selector}"))
}

fn click_selector(vtc: &mut VisualTestContext, selector: &str) {
    let b = bounds_of(vtc, selector);
    let pos = point(
        b.origin.x + b.size.width / 2.0,
        b.origin.y + b.size.height / 2.0,
    );
    vtc.simulate_click(pos, Modifiers::default());
    vtc.run_until_parked();
    draw_now(vtc);
}

fn assert_uniform_height(vtc: &mut VisualTestContext, selector: &str) {
    let b = bounds_of(vtc, selector);
    let h: f32 = b.size.height.into();
    assert!(
        (h - 32.0).abs() < 0.01,
        "button {selector} must match MCP gpui_component::Button default 32px height (got {h:.2})"
    );
}

fn assert_switch_size(vtc: &mut VisualTestContext, selector: &str) {
    let b = bounds_of(vtc, selector);
    let w: f32 = b.size.width.into();
    let h: f32 = b.size.height.into();
    assert!(
        (w - 44.0).abs() < 0.01 && (h - 26.0).abs() < 0.01,
        "iOS switch {selector} must have 44x26 geometry (got {w:.2}x{h:.2})"
    );
}

fn center_y(vtc: &mut VisualTestContext, selector: &str) -> f32 {
    let b = bounds_of(vtc, selector);
    f32::from(b.origin.y) + f32::from(b.size.height) / 2.0
}

fn mount_plugins(
    cx: &mut TestAppContext,
    overview: PluginOverviewData,
    skills: Vec<SkillItem>,
) -> (
    gpui::Entity<RootView>,
    &mut VisualTestContext,
    Arc<PluginsWindowStore>,
) {
    cx.update(gpui_component::init);
    let chat = test_store::sample_chat(2);
    let mut store = PluginsWindowStore::new(chat, overview);
    store.inner.skills = skills;
    let store = Arc::new(store);
    let dyn_store: Arc<dyn ChatStore> = store.clone();
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(dyn_store, window, cx));
    vtc.run_until_parked();
    vtc.simulate_resize(size(px(1400.0), px(1050.0)));
    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(NavSection::Settings), cx);
        v.dispatch(Message::SetSettingsScreen(SettingsScreen::Plugins), cx);
    });
    vtc.run_until_parked();
    draw_now(vtc);
    (view, vtc, store)
}

fn sample_git_plugin() -> PluginItem {
    PluginItem {
        id: "p1".to_string(),
        name: "pack".to_string(),
        display_name: "pack".to_string(),
        description: "Pack with long labels".to_string(),
        version: "1.2.0".to_string(),
        origin: "git".to_string(),
        plugin_dir: "/tmp/plugins/pack".to_string(),
        enabled: true,
        is_git: true,
        trust_command_hooks: false,
        skills_count: 1,
        commands_count: 0,
        mcp_servers_count: 1,
        declarative_hooks_count: 1,
        command_hooks_count: 1,
        ..Default::default()
    }
}

#[gpui::test]
fn w12_plugin_action_buttons_have_unified_height_and_row_alignment(cx: &mut TestAppContext) {
    let mut item = sample_git_plugin();
    item.pending_capability_review = true;
    let ov = PluginOverviewData {
        plugins: vec![item],
        ..Default::default()
    };
    let (_view, vtc, _store) = mount_plugins(cx, ov, Vec::new());

    for sel in [
        "plugin-open-0",
        "plugin-update-0",
        "plugin-remove-0",
        "plugin-apply-review-0",
    ] {
        assert_uniform_height(vtc, sel);
    }
    assert_switch_size(vtc, "plugin-toggle-0");
    assert_switch_size(vtc, "plugin-trust-0");
    assert!(
        (center_y(vtc, "plugin-toggle-0") - center_y(vtc, "plugin-open-0")).abs() < 0.5,
        "switch and action buttons align on the same row center-y"
    );
    assert!(
        (center_y(vtc, "plugin-toggle-0") - center_y(vtc, "plugin-trust-0")).abs() < 0.5,
        "switches in the same row align on the same center-y"
    );

    click_selector(vtc, "plugin-open-0");
    assert_uniform_height(vtc, "plugin-detail-back");
    assert_switch_size(vtc, "plugin-detail-master-toggle");

    click_selector(vtc, "plugin-detail-back");
    click_selector(vtc, "plugins-tab-marketplaces");
    assert_uniform_height(vtc, "plugins-add-marketplace-btn");

    click_selector(vtc, "plugins-tab-add");
    assert_uniform_height(vtc, "plugins-git-clone-btn");
    assert_uniform_height(vtc, "plugins-link-external-btn");
}

#[gpui::test]
fn w12_skill_block_toggle_matches_shared_plugin_button_height(cx: &mut TestAppContext) {
    let skills = vec![SkillItem {
        id: "plugin:/plug/skills/alpha".to_string(),
        name: "pack:alpha".to_string(),
        description: "Alpha skill".to_string(),
        source: "plugin".to_string(),
        path: "/tmp/alpha".to_string(),
        enabled: true,
        load_error: None,
    }];
    let (view, vtc, _store) = mount_plugins(
        cx,
        PluginOverviewData {
            plugins: vec![sample_git_plugin()],
            ..Default::default()
        },
        skills,
    );
    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(NavSection::Skills), cx);
    });
    vtc.run_until_parked();
    draw_now(vtc);
    click_selector(vtc, "skills-tab-plugin");
    assert!(vtc.debug_bounds("plugin-block-pack").is_some());

    let sel = "plugin-skill-toggle-plugin:/plug/skills/alpha";
    assert!(
        vtc.debug_bounds(sel).is_some(),
        "plugin skill toggle has shared debug selector"
    );
    assert_switch_size(vtc, sel);
}
