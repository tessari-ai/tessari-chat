//! Composer slice of `RootView` (pure code motion from `views/root.rs`).

use super::*;

/// One strata-style composer selector chip with a flat icon lead; clicking
/// opens its dropdown menu.
pub(crate) fn composer_chip(
    _this: &RootView,
    theme: &crate::theme::Theme,
    cx: &mut Context<RootView>,
    id: &'static str,
    menu: crate::app::ComposerMenu,
    icon: &'static str,
    label: &'static str,
) -> impl IntoElement {
    let t = theme.colors;
    div()
        .id(id)
        .role(gpui::Role::Button)
        .cursor_pointer()
        .rounded(px(theme.radius_interactive))
        .px_2p5()
        .py_1()
        .bg(t.surface_hover)
        .text_color(t.text_secondary)
        .child(crate::views::icon_lead(icon, label))
        .on_click(cx.listener(move |this, _event, _window, cx| {
            this.dispatch(Message::ToggleComposerMenu(menu), cx);
        }))
}

/// Working-folder bar above the tools row (strata style): icon, label,
/// bold folder name; clicking picks a folder, "Open" reveals it in Finder.
pub(crate) fn folder_bar(
    this: &RootView,
    chat: Option<&tessari_chat_core::chats::Chat>,
    theme: &crate::theme::Theme,
    cx: &mut Context<RootView>,
) -> impl IntoElement {
    let t = theme.colors;
    let (name, dir) = match chat.and_then(|chat| chat.working_dir()) {
        Some(dir) => {
            let name = std::path::Path::new(dir)
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_else(|| dir.to_string());
            (name, Some(dir.to_string()))
        }
        None => ("Select a folder".to_string(), None),
    };
    let row = h_flex()
        .w_full()
        .items_center()
        .gap(px(theme.space_2))
        .child(
            h_flex()
                .id("working-folder-bar")
                .role(gpui::Role::Button)
                .cursor_pointer()
                .flex_1()
                .min_w_0()
                .h(px(24.0))
                .items_center()
                .gap(px(theme.space_2))
                .child(
                    div()
                        .text_base()
                        .flex_none()
                        .text_color(t.text_secondary)
                        .child("\u{25a4}"),
                )
                .child(
                    div()
                        .text_xs()
                        .text_color(t.text_secondary)
                        .child("Working folder"),
                )
                .child(
                    div()
                        .text_xs()
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(t.text_primary)
                        .child(match &dir {
                            Some(d) => d.clone(),
                            None => name.clone(),
                        }),
                )
                .on_click(cx.listener(move |this, _event, _window, cx| {
                    this.pick_working_folder(cx);
                })),
        )
        .child(
            div()
                .relative()
                .flex_none()
                .child(crate::views::worktree_strategy_view::render_strategy_chip(
                    this, theme, cx,
                ))
                .children(
                    (this.state.composer_menu == Some(crate::app::ComposerMenu::Strategy)).then(
                        || {
                            crate::views::worktree_strategy_view::render_strategy_menu(
                                this, theme, cx,
                            )
                        },
                    ),
                ),
        )
        .child(
            div()
                .relative()
                .flex_none()
                .child(crate::views::ssh_location_view::render_location_chip(
                    this, theme, cx,
                ))
                .children(this.ssh_ui.picker_open.then(|| {
                    crate::views::ssh_location_view::render_location_panel(this, theme, cx)
                })),
        )
        .children(dir.map(|dir| {
            div()
                .id("working-folder-open")
                .role(gpui::Role::Button)
                .cursor_pointer()
                .px_2()
                .py_1()
                .text_xs()
                .text_color(t.text_secondary)
                .child("Open")
                .on_click(cx.listener(move |this, _event, _window, cx| {
                    this.open_working_folder(dir.clone(), cx);
                }))
        }));
    row
}

/// Attachment line for a message bubble: image preview or file chip.
pub(crate) fn attachment_element(path: &str, theme: &crate::theme::Theme) -> gpui::AnyElement {
    let t = theme.colors;
    let file_name = std::path::Path::new(path)
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.to_string());
    let is_image = matches!(
        std::path::Path::new(path)
            .extension()
            .and_then(|ext| ext.to_str())
            .map(str::to_lowercase)
            .as_deref(),
        Some("png" | "jpg" | "jpeg" | "gif" | "webp")
    );
    if is_image {
        gpui::img(path.to_string())
            .max_w(px(360.0))
            .rounded(px(theme.radius_card))
            .into_any_element()
    } else {
        h_flex()
            .items_center()
            .gap(px(theme.space_1))
            .rounded(px(theme.radius_interactive))
            .px_2p5()
            .py_1()
            .bg(t.surface_hover)
            .text_color(t.text_secondary)
            .text_xs()
            .child(format!("\u{2261} {file_name}"))
            .into_any_element()
    }
}

/// The dropdown menu of a composer selector, rendered above the tools row.
pub(crate) fn composer_menu(
    this: &RootView,
    menu: crate::app::ComposerMenu,
    theme: &crate::theme::Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    match menu {
        ComposerMenu::Attach => attach_menu(theme, cx),
        ComposerMenu::Effort => effort_menu(this, theme, cx),
        ComposerMenu::Mode => mode_menu(this, theme, cx),
        // Strategy menu renders anchored above its chip inside folder_bar.
        ComposerMenu::Strategy => div().into_any_element(),
    }
}

/// The attach menu: files/photos, folder, slash commands.
pub(crate) fn attach_menu(
    theme: &crate::theme::Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    let t = theme.colors;
    let card = v_flex()
        .id("attach-menu")
        .debug_selector(|| "attach-menu".to_string())
        .absolute()
        .bottom(px(84.0))
        .left(px(12.0))
        .min_w(px(240.0))
        .rounded(px(theme.radius_card))
        .border_1()
        .border_color(t.border)
        .bg(t.surface_raised)
        .p_1()
        .gap(px(2.0))
        .child(
            menu_row(theme, "attach-files", "\u{2261}", "Add files or photos").on_mouse_down(
                gpui::MouseButton::Left,
                cx.listener(|this, _event, window, cx| {
                    this.dispatch(Message::ToggleComposerMenu(ComposerMenu::Attach), cx);
                    this.pick_attachments(window, cx);
                    cx.stop_propagation();
                }),
            ),
        )
        .child(
            menu_row(theme, "attach-folder", "\u{25a4}", "Add folder").on_mouse_down(
                gpui::MouseButton::Left,
                cx.listener(|this, _event, window, cx| {
                    this.dispatch(Message::ToggleComposerMenu(ComposerMenu::Attach), cx);
                    this.pick_attachment_folder(window, cx);
                    cx.stop_propagation();
                }),
            ),
        )
        .child(
            menu_row(theme, "attach-slash", "/", "Slash commands").on_mouse_down(
                gpui::MouseButton::Left,
                cx.listener(|this, _event, window, cx| {
                    this.dispatch(Message::ToggleComposerMenu(ComposerMenu::Attach), cx);
                    this.composer.update(cx, |input, cx| {
                        input.set_value("/", window, cx);
                    });
                    cx.stop_propagation();
                }),
            ),
        );
    crate::views::chat_chrome::popup_surface(card, theme)
}

/// One attach-menu row: flat icon lead + label.
pub(crate) fn menu_row(
    theme: &crate::theme::Theme,
    id: &'static str,
    icon: &'static str,
    label: &'static str,
) -> gpui::Stateful<gpui::Div> {
    let t = theme.colors;
    h_flex()
        .id(id)
        .role(gpui::Role::Button)
        .cursor_pointer()
        .rounded(px(theme.radius_interactive))
        .px_2p5()
        .py_1p5()
        .items_center()
        .gap(px(theme.space_2))
        .text_sm()
        .text_color(t.text_primary)
        .child(
            div()
                .text_xl()
                .flex_none()
                .text_color(t.text_secondary)
                .child(icon),
        )
        .child(label)
}
