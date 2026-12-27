//! Sidebar chat tree: project groups with collapsible membership, inline
//! rename, and deletion that routes through the confirmation dialog.

use gpui::{
    div, px, Context, FontWeight, InteractiveElement, IntoElement, ParentElement, Role,
    SharedString, StatefulInteractiveElement, Styled, Window,
};
use gpui_component::{h_flex, v_flex};
use tessari_chat_types::{ChatId, ProjectId};

use crate::app::{DeleteSubject, Message, RenameSubject};
use crate::theme::Theme;

use super::RootView;

/// The full tree: projects with their chats, then ungrouped chats.
pub(super) fn chat_tree(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> impl IntoElement {
    let t = theme.colors;
    v_flex()
        .gap(px(theme.space_1))
        .child(
            h_flex()
                .items_center()
                .justify_between()
                .px_3()
                .py_1()
                .child(
                    div()
                        .text_xs()
                        .text_color(t.text_secondary)
                        .child("PROJECTS"),
                )
                .child(
                    div()
                        .id("new-project")
                        .role(Role::Button)
                        .cursor_pointer()
                        .text_xs()
                        .text_color(t.text_secondary)
                        .child("+ New")
                        .on_click(cx.listener(|this, _event, window, cx| {
                            new_project(this, window, cx);
                        })),
                ),
        )
        .children(
            this.state
                .projects
                .iter()
                .map(|project| project_group(this, project.id(), theme, cx)),
        )
        .child(
            div()
                .px_3()
                .py_1()
                .text_xs()
                .text_color(t.text_secondary)
                .child("CHATS"),
        )
        .children(
            this.state
                .visible_ungrouped_chats()
                .map(|chat| chat_row(this, chat.id(), 0, theme, cx)),
        )
}

/// Creates a project ("New project"); the user renames it with the ✎ button.
fn new_project(this: &mut RootView, _window: &mut Window, cx: &mut Context<RootView>) {
    let store = this.store.clone();
    cx.spawn(async move |this, cx| {
        let message = match store.create_project("New project".to_string()).await {
            Ok(project) => Message::ProjectUpserted(project),
            Err(error) => Message::Error(error),
        };
        let _ = this.update(&mut *cx, |this, cx| this.dispatch(message, cx));
    })
    .detach();
}

/// One project group: header (collapse, rename, delete, new chat) + member rows.
fn project_group(
    this: &RootView,
    project_id: ProjectId,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> impl IntoElement {
    let t = theme.colors;
    let Some(project) = this
        .state
        .projects
        .iter()
        .find(|project| project.id() == project_id)
        .cloned()
    else {
        return v_flex().into_any_element();
    };
    let collapsed = this.state.collapsed_projects.contains(&project_id);
    let renaming = this.state.renaming == Some(RenameSubject::Project(project_id));
    let count = this.state.visible_chats_in(project_id).count();

    let mut group = v_flex().gap(px(theme.space_1)).child(
        h_flex()
            .id(SharedString::from(format!("project-{project_id}")))
            .role(Role::Button)
            .rounded(px(theme.radius_interactive))
            .px_3()
            .py_2()
            .cursor_pointer()
            .items_center()
            .gap(px(theme.space_2))
            .child(
                div()
                    .text_xs()
                    .text_color(t.text_secondary)
                    .child(if collapsed { "▸" } else { "▾" }),
            )
            .child(if renaming {
                rename_editor(this, theme, cx)
            } else {
                div()
                    .flex_1()
                    .min_w_0()
                    .overflow_hidden()
                    .text_sm()
                    .font_weight(FontWeight::MEDIUM)
                    .text_color(t.text_primary)
                    .child(project.name().to_string())
                    .into_any_element()
            })
            .child(
                div()
                    .text_xs()
                    .text_color(t.text_secondary)
                    .child(count.to_string()),
            )
            .child(
                div()
                    .id(SharedString::from(format!("project-add-{project_id}")))
                    .role(Role::Button)
                    .cursor_pointer()
                    .text_xs()
                    .text_color(t.text_secondary)
                    .child("+")
                    .on_click(cx.listener(move |this, _event, window, cx| {
                        this.new_chat_in(Some(project_id), window, cx);
                    })),
            )
            .child(
                div()
                    .id(SharedString::from(format!("project-rename-{project_id}")))
                    .role(Role::Button)
                    .cursor_pointer()
                    .text_xs()
                    .text_color(t.text_secondary)
                    .child("✎")
                    .on_click(cx.listener(move |this, _event, window, cx| {
                        this.begin_rename(RenameSubject::Project(project_id), window, cx);
                    })),
            )
            .child(
                div()
                    .id(SharedString::from(format!("project-del-{project_id}")))
                    .role(Role::Button)
                    .cursor_pointer()
                    .text_xs()
                    .text_color(t.text_secondary)
                    .child("✕")
                    .on_click(cx.listener(move |this, _event, _window, cx| {
                        this.dispatch(
                            Message::ConfirmDelete(DeleteSubject::Project(project_id)),
                            cx,
                        );
                    })),
            )
            .on_click(cx.listener(move |this, _event, _window, cx| {
                this.dispatch(Message::ToggleProject(project_id), cx);
            })),
    );
    let folder_text = format!(
        "Folder: {}",
        project.default_working_dir().unwrap_or("set default")
    );
    let has_default_dir = project.default_working_dir().is_some();
    let pick_selector = format!("project-default-dir-{project_id}");
    let clear_selector = format!("project-default-dir-clear-{project_id}");
    let mut folder_row = h_flex().px_3().gap(px(theme.space_2)).items_center().child(
        div()
            .id(SharedString::from(format!(
                "project-folder-pick-{project_id}"
            )))
            .debug_selector(move || pick_selector.clone())
            .role(Role::Button)
            .aria_label("Set project default folder for new chats")
            .flex_1()
            .min_w_0()
            .overflow_hidden()
            .cursor_pointer()
            .text_xs()
            .text_color(t.text_secondary)
            .child(folder_text)
            .on_click(cx.listener(move |this, _event, window, cx| {
                this.pick_project_default_dir(project_id, window, cx);
            })),
    );
    if has_default_dir {
        folder_row = folder_row.child(
            div()
                .id(SharedString::from(format!(
                    "project-folder-clear-{project_id}"
                )))
                .debug_selector(move || clear_selector.clone())
                .role(Role::Button)
                .aria_label("Clear project default folder")
                .flex_shrink_0()
                .cursor_pointer()
                .text_xs()
                .text_color(t.text_secondary)
                .child("Clear")
                .on_click(cx.listener(move |this, _event, _window, cx| {
                    this.apply_project_folder_choice(project_id, None, cx);
                })),
        );
    }
    group = group.child(folder_row);
    if !collapsed {
        group = group.children(
            this.state
                .visible_chats_in(project_id)
                .map(|chat| chat_row(this, chat.id(), 1, theme, cx)),
        );
    }
    group.into_any_element()
}

/// One conversation row: title (or rename editor), rename, delete.
fn chat_row(
    this: &RootView,
    chat_id: ChatId,
    depth: u8,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> impl IntoElement {
    let t = theme.colors;
    let Some(chat) = this
        .state
        .chats
        .iter()
        .find(|chat| chat.id() == chat_id)
        .cloned()
    else {
        return div().into_any_element();
    };
    let selected = this.state.current == Some(chat_id);
    let renaming = this.state.renaming == Some(RenameSubject::Chat(chat_id));
    let indent = px(f32::from(depth) * 14.0);

    let now = std::time::SystemTime::now();
    let age_label = crate::sidebar_marquee::relative_age_label(now, chat.updated_at());
    let busy_dot = super::sidebar_busy::sidebar_busy_dot_element(
        super::sidebar_busy::sidebar_chat_is_busy(this.active_turn_chat, chat_id),
        cx.reduce_motion(),
        chat_id,
        theme,
    );
    h_flex()
        .id(SharedString::from(format!("chat-{chat_id}")))
        .debug_selector(move || format!("chat-{chat_id}"))
        .role(Role::Button)
        .rounded(px(theme.radius_interactive))
        .px_3()
        .py_2()
        .ml(indent)
        .cursor_pointer()
        .bg(if selected {
            t.surface_hover
        } else {
            gpui::transparent_black()
        })
        .items_center()
        .gap(px(theme.space_2))
        .child(if renaming {
            rename_editor(this, theme, cx)
        } else {
            let offset = super::sidebar_marquee::title_offset_for(this, chat_id);
            div()
                .flex_1()
                .min_w_0()
                .overflow_hidden()
                .text_color(t.text_primary)
                .text_sm()
                .child(
                    div()
                        .whitespace_nowrap()
                        .ml(px(-offset))
                        .child(chat.title().to_string()),
                )
                .into_any_element()
        })
        .child(match busy_dot {
            Some(dot) => dot,
            None => div().w(px(0.0)).flex_none().into_any_element(),
        })
        .child(
            div()
                .id(SharedString::from(format!("chat-age-{chat_id}")))
                .debug_selector(move || format!("chat-age-{chat_id}"))
                .flex_none()
                .text_xs()
                .text_color(t.text_secondary)
                .whitespace_nowrap()
                .child(age_label),
        )
        .child(
            div()
                .id(SharedString::from(format!("chat-rename-{chat_id}")))
                .debug_selector(move || format!("chat-rename-{chat_id}"))
                .flex_none()
                .role(Role::Button)
                .cursor_pointer()
                .text_xs()
                .text_color(t.text_secondary)
                .child("\u{270e}")
                .on_click(cx.listener(move |this, _event, window, cx| {
                    this.begin_rename(RenameSubject::Chat(chat_id), window, cx);
                })),
        )
        .child(
            div()
                .id(SharedString::from(format!("chat-del-{chat_id}")))
                .debug_selector(move || format!("chat-del-{chat_id}"))
                .flex_none()
                .role(Role::Button)
                .cursor_pointer()
                .text_xs()
                .text_color(t.text_secondary)
                .child("\u{2715}")
                .on_click(cx.listener(move |this, _event, _window, cx| {
                    this.dispatch(Message::ConfirmDelete(DeleteSubject::Chat(chat_id)), cx);
                })),
        )
        .on_hover(cx.listener(move |this, hovered: &bool, _window, cx| {
            super::sidebar_marquee::row_hover_changed(this, chat_id, *hovered, cx);
        }))
        .on_click(cx.listener(move |this, _event, _window, cx| {
            // Selecting a conversation always returns to the Chats section.
            this.dispatch(Message::Nav(crate::app::NavSection::Chats), cx);
            this.dispatch(Message::SelectChat(chat_id), cx);
        }))
        .children(super::sidebar_popover::row_popover_element(
            this, chat_id, theme, cx,
        ))
        .into_any_element()
}

/// The inline rename editor; Enter commits, Escape cancels (keys are handled
/// on the wrapping container, like the composer does).
fn rename_editor(this: &RootView, theme: &Theme, cx: &mut Context<RootView>) -> gpui::AnyElement {
    let t = theme.colors;
    div()
        .flex_1()
        .on_key_down(cx.listener(|this, event: &gpui::KeyDownEvent, window, cx| {
            match event.keystroke.key.as_str() {
                "enter" => this.commit_rename(window, cx),
                "escape" => this.cancel_rename(cx),
                _ => {}
            }
        }))
        .child(
            gpui_component::input::Input::new(&this.rename_input)
                .w_full()
                .text_sm()
                .bg(t.surface_base)
                .text_color(t.text_primary),
        )
        .into_any_element()
}
