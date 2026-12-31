//! Project drill-in block inside the expanded sidebar glass card (`C11`).

use gpui::{
    div, px, Context, FontWeight, InteractiveElement, IntoElement, ParentElement, Role,
    SharedString, StatefulInteractiveElement, Styled,
};
use tessari_chat_types::{ChatId, ProjectId};

use crate::app::{DeleteSubject, Message, RenameSubject};
use crate::theme::Theme;
use crate::views::glass::glass_circle_button;
use crate::views::RootView;

fn drill_action_button(
    selector: &'static str,
    label: &'static str,
    primary: bool,
    theme: &Theme,
    cx: &mut Context<RootView>,
    action: impl Fn(&mut RootView, &mut gpui::Window, &mut Context<RootView>) + 'static,
) -> gpui::Stateful<gpui::Div> {
    let t = theme.colors;
    let idle_bg = if theme.is_glass() {
        t.glass_hover_pill
    } else {
        t.surface_hover
    };
    div()
        .id(SharedString::from(selector))
        .debug_selector(move || selector.to_string())
        .role(Role::Button)
        .aria_label(label)
        .cursor_pointer()
        .rounded(px(999.0))
        .border_1()
        .border_color(if primary { t.accent } else { t.hairline_rim })
        .bg(if primary { t.accent } else { idle_bg })
        .text_color(if primary {
            t.text_on_accent
        } else {
            t.text_primary
        })
        .text_xs()
        .font_weight(FontWeight::MEDIUM)
        .px(px(10.0))
        .py(px(5.0))
        .min_h(px(26.0))
        .flex()
        .flex_none()
        .items_center()
        .justify_center()
        .whitespace_nowrap()
        .active(|s| s.opacity(0.9))
        .child(label)
        .on_click(cx.listener(move |this, _event, window, cx| {
            cx.stop_propagation();
            action(this, window, cx);
        }))
}

/// Dedicated project block: top-left circular Back, title/subtitle, real management pills and project chats.
pub(super) fn drill_in_panel(
    this: &RootView,
    project_id: ProjectId,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    let t = theme.colors;
    let project_name = this
        .state
        .projects
        .iter()
        .find(|p| p.id() == project_id)
        .map(|p| p.name().to_string())
        .unwrap_or_else(|| "Project".to_string());
    let chat_ids: Vec<ChatId> = this
        .state
        .visible_chats_in(project_id)
        .map(|c| c.id())
        .collect();
    let count = chat_ids.len();

    let title_content: gpui::AnyElement = if matches!(this.state.renaming, Some(RenameSubject::Project(id)) if id == project_id)
    {
        crate::views::chat_tree::rename_editor(this, theme, cx)
    } else {
        div()
            .text_base()
            .font_weight(FontWeight::BOLD)
            .text_color(t.text_primary)
            .child(project_name)
            .into_any_element()
    };

    let back_btn = glass_circle_button(
        "project-drill-back",
        "<",
        "Back to sidebar",
        true,
        theme,
        cx,
        |this, cx| this.dispatch(Message::CloseProjectDrillIn, cx),
    );

    let header = div()
        .w_full()
        .flex()
        .items_center()
        .gap(px(10.0))
        .child(back_btn)
        .child(
            div()
                .flex_1()
                .min_w_0()
                .flex()
                .flex_col()
                .gap(px(2.0))
                .child(title_content)
                .child(
                    div()
                        .text_xs()
                        .text_color(t.text_secondary)
                        .child(format!("{count} chats")),
                ),
        );

    let actions = div()
        .w_full()
        .flex()
        .flex_wrap()
        .gap(px(6.0))
        .child(drill_action_button(
            "project-drill-new-chat",
            "+ New chat",
            true,
            theme,
            cx,
            move |this, window, cx| this.new_chat_in(Some(project_id), window, cx),
        ))
        .child(drill_action_button(
            "project-drill-rename",
            "Rename",
            false,
            theme,
            cx,
            move |this, window, cx| {
                this.begin_rename(RenameSubject::Project(project_id), window, cx);
            },
        ))
        .child(drill_action_button(
            "project-drill-settings",
            "Settings",
            false,
            theme,
            cx,
            move |this, _window, cx| this.open_project_settings(project_id, cx),
        ))
        .child(drill_action_button(
            "project-drill-delete",
            "Delete",
            false,
            theme,
            cx,
            move |this, _window, cx| {
                this.dispatch(
                    Message::ConfirmDelete(DeleteSubject::Project(project_id)),
                    cx,
                );
            },
        ));

    let mut list = div().flex().flex_col().gap(px(4.0)).pb(px(4.0));
    if chat_ids.is_empty() {
        list = list.child(
            div()
                .text_xs()
                .text_color(t.text_secondary)
                .child("No chats in this project yet"),
        );
    }
    for cid in chat_ids {
        list = list.child(crate::views::chat_tree::chat_row(this, cid, 0, theme, cx));
    }

    div()
        .id("project-drill-panel")
        .debug_selector(|| "project-drill-panel".to_string())
        .w_full()
        .flex()
        .flex_col()
        .gap(px(10.0))
        .child(header)
        .child(actions)
        .child(
            div()
                .text_xs()
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(t.text_secondary)
                .child("PROJECT CHATS"),
        )
        .child(list)
        .into_any_element()
}
