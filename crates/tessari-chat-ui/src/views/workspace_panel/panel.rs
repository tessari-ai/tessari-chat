//! Workspace tabs bar, explorer pane and workspace body selector.

use std::path::{Path, PathBuf};

use gpui::{
    div, px, AnyElement, Context, InteractiveElement, IntoElement, ParentElement, Role,
    SharedString, StatefulInteractiveElement, Styled,
};
use gpui_component::{h_flex, v_flex};

use crate::terminal::pane::render_terminal_pane;
use crate::theme::Theme;
use crate::views::RootView;

use super::explorer::{entry_selector, list_dir_safe, resolve_inside_root};
use super::model::{PlayerState, WorkspaceTab};
use super::rootnav;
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
        ("workspace-tab-terminal", "Terminal", WorkspaceTab::Terminal),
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
                .on_click(cx.listener(move |this, _ev, window, cx| {
                    this.workspace_panel.tab = target;
                    if target != WorkspaceTab::Browser {
                        this.preview_native.hide();
                    }
                    if target == WorkspaceTab::Terminal {
                        this.ensure_terminal_session(window, cx);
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
    let chat = this
        .state
        .current
        .and_then(|cid| this.state.chats.iter().find(|c| c.id() == cid))
        .or_else(|| this.state.chats.first());
    let chat_wd = chat.and_then(|c| c.working_dir()).map(str::to_string);
    let proj_wd = chat
        .and_then(|c| c.project_id())
        .and_then(|pid| this.state.projects.iter().find(|p| p.id() == pid))
        .and_then(|p| p.default_working_dir())
        .map(str::to_string);
    let proc_cwd = std::env::current_dir().ok();
    let home = std::env::var_os("HOME").map(PathBuf::from);
    let base_root = rootnav::resolve_explorer_base_root(
        this.workspace_panel.root_override.as_deref(),
        chat_wd.as_deref(),
        proj_wd.as_deref(),
        proc_cwd.as_deref(),
        home.as_deref(),
    );
    let mut rel_dir = this.workspace_panel.explorer_rel_dir.clone();
    let entries = match list_dir_safe(&base_root, &rel_dir) {
        Ok(e) => e,
        Err(_) => {
            rel_dir = String::new();
            list_dir_safe(&base_root, "").unwrap_or_default()
        }
    };

    let up_base = base_root.clone();
    let up_btn = div()
        .id("workspace-explorer-up")
        .debug_selector(|| "workspace-explorer-up".to_string())
        .role(Role::Button)
        .aria_label("Go up one folder")
        .cursor_pointer()
        .h(px(26.0))
        .px_2()
        .flex()
        .items_center()
        .rounded(px(theme.radius_interactive))
        .bg(t.surface_base)
        .text_xs()
        .text_color(if rel_dir.is_empty() {
            t.text_secondary
        } else {
            t.accent
        })
        .child("Up")
        .on_click(cx.listener(move |this, _ev, _w, cx| {
            let next = rootnav::up_folder_rel(&up_base, &this.workspace_panel.explorer_rel_dir);
            this.workspace_panel.explorer_rel_dir = next;
            this.workspace_panel.selected_path = None;
            cx.notify();
        }));

    let crumb = if rel_dir.is_empty() {
        base_root.display().to_string()
    } else {
        format!("{}/{}", base_root.display(), rel_dir)
    };
    let header_row = h_flex()
        .w_full()
        .items_center()
        .gap_2()
        .child(up_btn)
        .child(
            div()
                .id("workspace-root-label")
                .debug_selector(|| "workspace-root-label".to_string())
                .text_xs()
                .text_color(t.text_secondary)
                .child(format!("Workspace: {crumb}")),
        );

    let rows: Vec<AnyElement> = entries
        .into_iter()
        .map(|e| {
            let rel = e.rel.clone();
            let is_dir = e.is_dir;
            let sel_str = entry_selector(&rel);
            let base_c = base_root.clone();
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
                        match rootnav::enter_folder_rel(&base_c, &rel) {
                            Ok(next_rel) => {
                                this.workspace_panel.explorer_rel_dir = next_rel;
                                this.workspace_panel.selected_path = None;
                                this.workspace_panel.notice = None;
                            }
                            Err(err) => this.workspace_panel.notice = Some(err),
                        }
                    } else {
                        match resolve_inside_root(&base_c, Path::new(&rel)) {
                            Ok(canon) => {
                                this.workspace_panel.selected_path = Some(canon);
                                this.workspace_panel.image_zoom = 1.0;
                                this.workspace_panel.player = PlayerState::default();
                                this.workspace_panel.last_export = None;
                                this.workspace_panel.notice = None;
                            }
                            Err(err) => this.workspace_panel.notice = Some(err),
                        }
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
        .child(header_row)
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
        WorkspaceTab::Terminal => render_terminal_pane(this, theme, cx),
        WorkspaceTab::Browser => browser_body,
    }
}
