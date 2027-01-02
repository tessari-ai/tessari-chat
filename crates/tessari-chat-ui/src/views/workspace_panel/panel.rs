//! Workspace tabs bar, explorer pane and workspace body selector.

use std::path::{Path, PathBuf};

use gpui::{
    div, px, AnyElement, Context, InteractiveElement, IntoElement, ParentElement, Role,
    SharedString, StatefulInteractiveElement, Styled,
};
use gpui_component::{h_flex, v_flex};

use crate::theme::Theme;
use crate::views::RootView;

use super::consoles::render_consoles_workspace;
use super::explorer::{list_dir_safe, resolve_inside_root};
use super::model::{PlayerState, WorkspaceTab};
use super::viewer::render_file_viewer;

pub(crate) fn workspace_tabs_bar(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> AnyElement {
    let t = theme.colors;
    let cur = this.workspace_panel.tab;
    let tabs = [
        ("workspace-tab-files", "Files", WorkspaceTab::Files),
        ("workspace-tab-browser", "Browser", WorkspaceTab::Browser),
        ("workspace-tab-consoles", "Consoles", WorkspaceTab::Consoles),
    ];
    let items: Vec<AnyElement> = tabs
        .into_iter()
        .map(|(sel, label, target)| {
            let active = cur == target;
            div()
                .id(SharedString::from(format!("{sel}-el")))
                .debug_selector(move || sel.to_string())
                .role(Role::Button)
                .aria_label(format!("Open {label} tab in right panel"))
                .cursor_pointer()
                .h(px(26.0))
                .px_2()
                .flex()
                .items_center()
                .rounded(px(theme.radius_interactive))
                .bg(if active {
                    t.surface_hover
                } else {
                    t.surface_base
                })
                .border_1()
                .border_color(t.border)
                .text_xs()
                .text_color(if active { t.accent } else { t.text_secondary })
                .child(label)
                .on_click(cx.listener(move |this, _ev, _w, cx| {
                    this.workspace_panel.tab = target;
                    if target != WorkspaceTab::Browser {
                        this.preview_native.hide();
                    }
                    cx.notify();
                }))
                .into_any_element()
        })
        .collect();
    h_flex()
        .id("workspace-tabs-bar")
        .debug_selector(|| "workspace-tabs-bar".to_string())
        .w_full()
        .px_2()
        .py_1()
        .gap_1()
        .children(items)
        .into_any_element()
}

pub(crate) fn render_files_workspace(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> AnyElement {
    let t = theme.colors;
    let root: PathBuf = this
        .workspace_panel
        .root_override
        .clone()
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
    let entries = list_dir_safe(&root, "").unwrap_or_default();
    let rows: Vec<AnyElement> = entries
        .into_iter()
        .map(|e| {
            let rel = e.rel.clone();
            let is_dir = e.is_dir;
            let sel_str = e.selector.clone();
            let root_c = root.clone();
            let label = if is_dir {
                format!("{}/", e.name)
            } else {
                e.name.clone()
            };
            let is_sel = this
                .workspace_panel
                .selected_path
                .as_ref()
                .map(|p| p.ends_with(&rel))
                .unwrap_or(false);
            div()
                .id(SharedString::from(format!("{sel_str}-el")))
                .debug_selector(move || sel_str.clone())
                .role(Role::Button)
                .aria_label(format!("Open workspace entry {rel}"))
                .cursor_pointer()
                .w_full()
                .h(px(24.0))
                .px_1()
                .flex()
                .items_center()
                .rounded(px(theme.radius_interactive))
                .bg(if is_sel {
                    t.surface_hover
                } else {
                    t.surface_base
                })
                .text_xs()
                .text_color(t.text_primary)
                .child(label)
                .on_click(cx.listener(move |this, _ev, _w, cx| {
                    if is_dir {
                        return;
                    }
                    match resolve_inside_root(&root_c, Path::new(&rel)) {
                        Ok(canon) => {
                            this.workspace_panel.selected_path = Some(canon);
                            this.workspace_panel.image_zoom = 1.0;
                            this.workspace_panel.player = PlayerState::default();
                            this.workspace_panel.last_export = None;
                            this.workspace_panel.notice = None;
                        }
                        Err(err) => this.workspace_panel.notice = Some(err),
                    }
                    cx.notify();
                }))
                .into_any_element()
        })
        .collect();

    v_flex()
        .id("workspace-files-pane")
        .debug_selector(|| "workspace-files-pane".to_string())
        .w_full()
        .flex_1()
        .min_h_0()
        .p_2()
        .gap_2()
        .child(
            div()
                .text_xs()
                .text_color(t.text_secondary)
                .child(format!("Workspace: {}", root.display())),
        )
        .child(
            v_flex()
                .id("workspace-explorer")
                .debug_selector(|| "workspace-explorer".to_string())
                .w_full()
                .max_h(px(140.0))
                .flex_none()
                .overflow_y_scroll()
                .on_scroll(|_, _, cx: &mut gpui::App| cx.stop_propagation())
                .gap_0p5()
                .children(rows),
        )
        .child(render_file_viewer(this, theme, cx))
        .into_any_element()
}

pub(crate) fn select_workspace_body(
    this: &RootView,
    theme: &Theme,
    browser_body: AnyElement,
    cx: &mut Context<RootView>,
) -> AnyElement {
    match this.workspace_panel.tab {
        WorkspaceTab::Files => render_files_workspace(this, theme, cx),
        WorkspaceTab::Consoles => render_consoles_workspace(this, theme, cx),
        WorkspaceTab::Browser => browser_body,
    }
}
