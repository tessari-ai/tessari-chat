//! W4 GPUI window tests: plugin command palette execution, Skills plugin tab and plugin detail drill-in.

use std::sync::Arc;

use gpui::{point, px, size, Modifiers, TestAppContext, VisualTestContext};

use super::{ChatStore, RootView};
use crate::app::{Message, NavSection, SettingsScreen, SkillItem};
use crate::plugin_state::{
    HookItemInfo, McpItemInfo, PluginCommandItem, PluginItem, PluginOverviewData, PluginSkillInfo,
};
use crate::views::plugins_window_store::PluginsWindowStore;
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
    vtc.run_until_parked();
    draw_now(vtc);
}

fn mount_view(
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
    draw_now(vtc);
    (view, vtc, store)
}

fn sample_detail_plugin() -> PluginItem {
    PluginItem {
        id: "p1".to_string(),
        name: "pack".to_string(),
        description: "Plugin pack".to_string(),
        version: "1.0.0".to_string(),
        origin: "external".to_string(),
        plugin_dir: "/tmp/pack".to_string(),
        enabled: true,
        skills_count: 1,
        commands_count: 0,
        mcp_servers_count: 1,
        declarative_hooks_count: 1,
        command_hooks_count: 1,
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
        command_hook_items: vec![HookItemInfo {
            key: "PreToolUse#0".to_string(),
            label: "pack:hook".to_string(),
            detail: "echo hi (untrusted - skipped)".to_string(),
            enabled: true,
        }],
        mcp_items: vec![McpItemInfo {
            key: "srv".to_string(),
            name: "pack:srv".to_string(),
            enabled: true,
        }],
        ..Default::default()
    }
}

fn skill_row(id: &str, name: &str, source: &str) -> SkillItem {
    SkillItem {
        id: id.to_string(),
        name: name.to_string(),
        description: format!("Desc of {name}"),
        source: source.to_string(),
        path: format!("/tmp/{name}"),
        enabled: true,
        load_error: None,
    }
}

#[gpui::test]
fn pg3_palette_lists_plugin_command_and_enter_sends_raw_with_expanded_instruction(
    cx: &mut TestAppContext,
) {
    let ov = PluginOverviewData {
        plugins: vec![sample_detail_plugin()],
        commands: vec![PluginCommandItem {
            name: "pack:deploy".to_string(),
            description: "Deploy app".to_string(),
            argument_hint: Some("<env>".to_string()),
            plugin_id: "p1".to_string(),
            plugin_name: "pack".to_string(),
            local_name: "deploy".to_string(),
        }],
        ..Default::default()
    };
    let (view, vtc, store) = mount_view(
        cx,
        ov,
        vec![skill_row(
            "plugin:/plug/skills/alpha",
            "pack:alpha",
            "plugin",
        )],
    );

    vtc.update(|window, cx| {
        view.update(cx, |v, cx| {
            v.composer
                .update(cx, |i, cx| i.set_value("/pack".to_string(), window, cx));
            v.dispatch(Message::DraftChanged("/pack".to_string()), cx);
        });
    });
    vtc.run_until_parked();
    draw_now(vtc);

    assert!(
        view.read_with(vtc, |v, _| v.palette_open),
        "typing slash opens palette"
    );
    let rows = view.read_with(vtc, |v, cx| v.palette_rows(cx));
    assert!(
        rows.iter().any(|r| r.0 == "/pack:deploy"),
        "palette rows must list /<plugin>:<cmd> for active plugin commands, got {rows:?}"
    );
    assert!(
        rows.iter().any(|r| r.0 == "/pack:alpha"),
        "palette rows must list /<plugin>:<skill> for enabled plugin skill"
    );

    vtc.update(|window, cx| {
        view.update(cx, |v, cx| {
            v.composer.update(cx, |i, cx| {
                i.set_value("/pack:deploy prod east".to_string(), window, cx)
            });
            v.dispatch(
                Message::DraftChanged("/pack:deploy prod east".to_string()),
                cx,
            );
            v.send_draft(window, cx);
        });
    });
    vtc.run_until_parked();
    vtc.run_until_parked();
    draw_now(vtc);

    let calls: Vec<String> = store.calls.lock().map(|c| c.clone()).unwrap_or_default();
    assert!(
        calls
            .iter()
            .any(|c| c == "render_plugin_command:pack:deploy:prod east"),
        "send_draft expands plugin command via store bridge, got {calls:?}"
    );
    assert!(
        calls
            .iter()
            .any(|c| c == "sent_prompt:/pack:deploy prod east"),
        "raw typed command is shown/stored as the user message, got {calls:?}"
    );
    assert!(
        !calls
            .iter()
            .any(|c| c == "sent_prompt:EXPANDED FOR prod east"),
        "expanded command body is NOT sent as the user prompt bubble, got {calls:?}"
    );
    assert!(
        calls
            .iter()
            .any(|c| c.starts_with("sent_skill:command /pack:deploy\n")
                && c.contains("EXPANDED FOR prod east")),
        "expanded plugin command body rides the model instruction channel, got {calls:?}"
    );

    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(NavSection::Settings), cx);
        v.dispatch(Message::SetSettingsScreen(SettingsScreen::Plugins), cx);
    });
    vtc.run_until_parked();
    draw_now(vtc);
    click_selector(vtc, "plugin-toggle-0");
    assert!(view.read_with(vtc, |v, _| !v.plugin_items[0].enabled));
    assert!(
        view.read_with(vtc, |v, _| v.plugin_commands.is_empty()),
        "disabled plugin commands removed from RootView.plugin_commands"
    );
    vtc.update(|window, cx| {
        view.update(cx, |v, cx| {
            v.composer.update(cx, |i, cx| {
                i.set_value("/pack:deploy".to_string(), window, cx)
            });
            v.dispatch(Message::DraftChanged("/pack:deploy".to_string()), cx);
        });
    });
    vtc.run_until_parked();
    let off_rows = view.read_with(vtc, |v, cx| v.palette_rows(cx));
    assert!(
        off_rows.iter().all(|r| r.0 != "/pack:deploy"),
        "disabled plugin command absent from palette_rows: {off_rows:?}"
    );

    click_selector(vtc, "plugin-toggle-0");
    assert!(view.read_with(vtc, |v, _| v.plugin_items[0].enabled));
    vtc.update(|window, cx| {
        view.update(cx, |v, cx| {
            v.composer.update(cx, |i, cx| {
                i.set_value("/pack:deploy".to_string(), window, cx)
            });
            v.dispatch(Message::DraftChanged("/pack:deploy".to_string()), cx);
        });
    });
    vtc.run_until_parked();
    let on_rows = view.read_with(vtc, |v, cx| v.palette_rows(cx));
    assert!(
        on_rows.iter().any(|r| r.0 == "/pack:deploy"),
        "re-enabled plugin command back in palette_rows"
    );
}

#[gpui::test]
fn pg3_skills_page_plugin_tab_and_plugin_badges_render(cx: &mut TestAppContext) {
    let skills = vec![
        skill_row("plugin:/plug/skills/alpha", "pack:alpha", "plugin"),
        skill_row("custom:/custom/beta", "custom-beta", "custom"),
    ];
    let (view, vtc, _store) = mount_view(cx, PluginOverviewData::default(), skills);
    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(NavSection::Skills), cx)
    });
    vtc.run_until_parked();
    draw_now(vtc);

    assert!(
        has_bounds(vtc, "skills-tab-all"),
        "Skills All tab rendered via page_tab_button"
    );
    assert!(
        has_bounds(vtc, "skills-tab-plugin"),
        "Skills Plugin skills tab rendered"
    );

    click_selector(vtc, "skills-tab-plugin");
    assert!(
        has_bounds(vtc, "plugin-block-pack"),
        "Plugin skills tab renders per-plugin component block for pack"
    );
    assert_eq!(
        view.read_with(vtc, |v, _| v.state.skills_tab),
        crate::app::SkillsTab::Plugins,
        "clicking skills-tab-plugin switches RootView skills_tab state"
    );

    click_selector(vtc, "skills-tab-all");
    let sid = crate::skill_toggle::skill_selector_id("plugin:/plug/skills/alpha");
    assert!(
        has_bounds(vtc, &format!("skill-plugin-badge-{sid}")),
        "All view shows non-color plugin badge on plugin skill row"
    );
}

#[gpui::test]
fn pg3_plugin_detail_opens_toggles_each_item_and_back_works(cx: &mut TestAppContext) {
    let ov = PluginOverviewData {
        plugins: vec![sample_detail_plugin()],
        ..Default::default()
    };
    let (view, vtc, store) = mount_view(cx, ov, Vec::new());
    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(NavSection::Settings), cx);
        v.dispatch(Message::SetSettingsScreen(SettingsScreen::Plugins), cx);
    });
    vtc.run_until_parked();
    draw_now(vtc);

    assert!(
        has_bounds(vtc, "plugin-badge-0"),
        "Plugins page card shows Plugin: <name> badge"
    );
    assert!(
        has_bounds(vtc, "plugin-counts-0"),
        "Plugins page card shows component counts/status"
    );
    click_selector(vtc, "plugin-open-0");
    for sel in [
        "plugin-detail-back",
        "plugin-detail-master-toggle",
        "plugin-detail-skill-toggle-0",
        "plugin-detail-hook-toggle-0",
        "plugin-detail-cmd-toggle-0",
        "plugin-detail-mcp-toggle-0",
    ] {
        assert!(
            has_bounds(vtc, sel),
            "detail selector {sel} must be rendered"
        );
    }

    click_selector(vtc, "plugin-detail-master-toggle");
    click_selector(vtc, "plugin-detail-skill-toggle-0");
    click_selector(vtc, "plugin-detail-hook-toggle-0");
    click_selector(vtc, "plugin-detail-cmd-toggle-0");
    click_selector(vtc, "plugin-detail-mcp-toggle-0");

    let calls: Vec<String> = store.calls.lock().map(|c| c.clone()).unwrap_or_default();
    assert!(
        calls.iter().any(|c| c == "set_enabled:p1:false"),
        "master toggle calls set_plugin_enabled on plugin: {calls:?}"
    );
    assert!(
        calls.iter().any(|c| c.starts_with("skill_toggle:")),
        "per-skill toggle calls set_skill_enabled: {calls:?}"
    );
    assert!(
        calls.iter().any(|c| c == "hook_item:p1:r1:false"),
        "per-hook toggle calls store with rule key r1 and enabled=false: {calls:?}"
    );
    assert!(
        calls.iter().any(|c| c == "cmd_item:p1:PreToolUse#0:false"),
        "per-command-hook toggle calls store with entry key: {calls:?}"
    );
    assert!(
        calls.iter().any(|c| c == "mcp_item:p1:srv:false"),
        "per-MCP toggle calls store with server key srv and enabled=false: {calls:?}"
    );

    click_selector(vtc, "plugin-detail-back");
    assert!(
        has_bounds(vtc, "plugins-tab-installed"),
        "Back button returns to Plugins tabs view"
    );
}

#[gpui::test]
fn bulk_hooks_ui_detail_disable_all_enable_one_enable_all(cx: &mut TestAppContext) {
    cx.update(gpui_component::init);
    let mut p1 = sample_detail_plugin();
    p1.hook_rule_items.push(HookItemInfo {
        key: "r2".to_string(),
        label: "pack:r2".to_string(),
        detail: "event: Stop".to_string(),
        enabled: true,
    });
    let mut p2 = sample_detail_plugin();
    p2.id = "p2".to_string();
    p2.name = "other".to_string();
    let ov = PluginOverviewData {
        plugins: vec![p1, p2],
        ..Default::default()
    };
    let (view, vtc, store) = mount_view(cx, ov, Vec::new());
    view.update(vtc, |v, cx| {
        v.dispatch(Message::Nav(NavSection::Settings), cx);
        v.dispatch(Message::SetSettingsScreen(SettingsScreen::Plugins), cx);
    });
    vtc.run_until_parked();
    draw_now(&mut *vtc);
    click_selector(&mut *vtc, "plugin-open-0");
    assert!(has_bounds(vtc, "plugin-detail-disable-all-hooks"));
    assert!(has_bounds(vtc, "plugin-detail-enable-all-hooks"));

    // Disable all hooks on plugin p1 -> all declarative and command switches OFF, skill/MCP untouched.
    click_selector(&mut *vtc, "plugin-detail-disable-all-hooks");
    view.update(vtc, |v, _| {
        let item = v
            .plugin_items
            .iter()
            .find(|p| p.id == "p1")
            .unwrap_or_else(|| panic!("p1 missing"));
        assert!(item.hook_rule_items.iter().all(|h| !h.enabled));
        assert!(item.command_hook_items.iter().all(|h| !h.enabled));
        assert!(item.skill_items.iter().all(|s| s.enabled));
        assert!(item.mcp_items.iter().all(|m| m.enabled));
        let other = v
            .plugin_items
            .iter()
            .find(|p| p.id == "p2")
            .unwrap_or_else(|| panic!("p2 missing"));
        assert!(other.hook_rule_items.iter().all(|h| h.enabled));
    });
    draw_now(&mut *vtc);

    // Enable one item -> only that item ON, other rule and command hook remain OFF.
    click_selector(&mut *vtc, "plugin-detail-hook-toggle-0");
    view.update(vtc, |v, _| {
        let item = v
            .plugin_items
            .iter()
            .find(|p| p.id == "p1")
            .unwrap_or_else(|| panic!("p1 missing"));
        assert!(item.hook_rule_items[0].enabled);
        assert!(!item.hook_rule_items[1].enabled);
        assert!(item.command_hook_items.iter().all(|h| !h.enabled));
    });

    // Enable all hooks -> all items ON again.
    click_selector(&mut *vtc, "plugin-detail-enable-all-hooks");
    view.update(vtc, |v, _| {
        let item = v
            .plugin_items
            .iter()
            .find(|p| p.id == "p1")
            .unwrap_or_else(|| panic!("p1 missing"));
        assert!(item.hook_rule_items.iter().all(|h| h.enabled));
        assert!(item.command_hook_items.iter().all(|h| h.enabled));
    });
    let calls: Vec<String> = store.calls.lock().map(|c| c.clone()).unwrap_or_default();
    assert!(
        calls.iter().any(|c| c == "all_hooks:p1:false"),
        "bulk disable logged: {calls:?}"
    );
    assert!(
        calls.iter().any(|c| c == "all_hooks:p1:true"),
        "bulk enable logged: {calls:?}"
    );
}
