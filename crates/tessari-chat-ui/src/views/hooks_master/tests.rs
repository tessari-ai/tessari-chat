//! Window tests for the global plugin hooks toggle in Settings -> Plugins.

use std::sync::Arc;

use gpui::{point, px, size, Modifiers, TestAppContext, VisualTestContext};

use crate::app::{Message, NavSection, SettingsScreen, SkillItem};
use crate::plugin_state::{
    HookItemInfo, PluginCommandItem, PluginItem, PluginOverviewData, PluginSkillInfo,
};
use crate::views::plugins_window_store::PluginsWindowStore;
use crate::views::root::{ChatStore, RootView};
use crate::views::test_store;

fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

fn has_bounds(vtc: &mut VisualTestContext, selector: &str) -> bool {
    vtc.debug_bounds(Box::leak(selector.to_string().into_boxed_str()))
        .is_some()
}

fn click_selector(vtc: &mut VisualTestContext, selector: &str) {
    let b = vtc
        .debug_bounds(Box::leak(selector.to_string().into_boxed_str()))
        .unwrap_or_else(|| panic!("missing debug bounds for {selector}"));
    let pos = point(
        b.origin.x + b.size.width / 2.0,
        b.origin.y + b.size.height / 2.0,
    );
    vtc.simulate_click(pos, Modifiers::default());
    for _ in 0..3 {
        vtc.run_until_parked();
    }
    draw_now(vtc);
}

fn overview() -> PluginOverviewData {
    PluginOverviewData {
        plugins: vec![PluginItem {
            id: "p1".to_string(),
            name: "pack".to_string(),
            enabled: true,
            skill_items: vec![PluginSkillInfo {
                name: "pack:alpha".to_string(),
                description: "Alpha skill".to_string(),
                enabled: true,
            }],
            hook_rule_items: vec![HookItemInfo {
                key: "r1".to_string(),
                label: "pack:r1".to_string(),
                detail: "event: PreToolUse".to_string(),
                enabled: true,
            }],
            ..Default::default()
        }],
        commands: vec![PluginCommandItem {
            name: "pack:deploy".to_string(),
            description: "Deploy app".to_string(),
            argument_hint: None,
            plugin_id: "p1".to_string(),
            plugin_name: "pack".to_string(),
            local_name: "deploy".to_string(),
        }],
        hooks_enabled: true,
        ..Default::default()
    }
}

#[gpui::test]
fn master_hooks_toggle_disables_all_hooks_but_keeps_plugin_commands_and_skills(
    cx: &mut TestAppContext,
) {
    cx.update(gpui_component::init);
    let chat = test_store::sample_chat(2);
    let mut store = PluginsWindowStore::new(chat, overview());
    store.inner.skills = vec![SkillItem {
        id: "s1".to_string(),
        name: "pack:alpha".to_string(),
        description: "Alpha".to_string(),
        source: "plugin".to_string(),
        path: "/tmp/alpha".to_string(),
        enabled: true,
        load_error: None,
    }];
    let store = Arc::new(store);
    let dyn_store: Arc<dyn ChatStore> = store.clone();
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(dyn_store, window, cx));
    vtc.run_until_parked();
    vtc.simulate_resize(size(px(1400.0), px(1050.0)));
    draw_now(vtc);
    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(NavSection::Settings), cx);
        v.dispatch(Message::SetSettingsScreen(SettingsScreen::Plugins), cx);
    });
    for _ in 0..3 {
        vtc.run_until_parked();
    }
    draw_now(vtc);

    assert!(
        has_bounds(vtc, "plugins-hooks-master-toggle"),
        "Plugins settings screen renders global hooks master toggle button"
    );
    assert!(view.read_with(vtc, |v, _| v.plugins_hooks_enabled));
    assert!(
        !view.read_with(vtc, |v, _| v.plugin_commands.is_empty()),
        "plugin commands loaded before toggle"
    );

    click_selector(vtc, "plugins-hooks-master-toggle");

    assert!(
        store.calls_lock().iter().any(|c| c == "hooks_master:false"),
        "toggle click called set_plugins_hooks_enabled(false): {:?}",
        store.calls_lock()
    );
    assert!(
        !view.read_with(vtc, |v, _| v.plugins_hooks_enabled),
        "view state updated to hooks disabled"
    );
    assert!(
        !view.read_with(vtc, |v, _| v.plugin_commands.is_empty()),
        "plugin slash commands stay active when all hooks disabled"
    );
    assert!(
        view.read_with(vtc, |v, _| v.plugin_items[0].enabled),
        "plugin stays enabled"
    );
    assert!(
        view.read_with(vtc, |v, _| v.plugin_items[0].skill_items[0].enabled),
        "plugin skills stay enabled"
    );

    // Toggle back on.
    click_selector(vtc, "plugins-hooks-master-toggle");
    assert!(view.read_with(vtc, |v, _| v.plugins_hooks_enabled));
    assert!(store.calls_lock().iter().any(|c| c == "hooks_master:true"));
}
