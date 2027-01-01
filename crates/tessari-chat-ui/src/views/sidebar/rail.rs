//! Collapsed Glass rail capsule: large monochrome icons, project/chat flyout menus and active model badge.

use gpui::{
    div, px, Context, FontWeight, InteractiveElement, IntoElement, ParentElement, Role,
    SharedString, StatefulInteractiveElement, Styled,
};
use tessari_chat_types::{ChatId, ProjectId};

use crate::app::{Message, NavSection, RailFlyout, RailItemKey};
use crate::theme::Theme;
use crate::views::glass::{glass_card_shadows, glass_circle_button, ui_icon};
use crate::views::RootView;

/// Tooltip label + optional count model (`Monitor` or `Monitor 3`).
pub fn rail_tooltip_label(item: RailItemKey, count: Option<usize>) -> String {
    match count {
        Some(n) => format!("{} {n}", item.label()),
        None => item.label().to_string(),
    }
}

/// Expanded/collapsed switch affordance used on expanded header too.
pub(super) fn collapse_button(
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::Stateful<gpui::Div> {
    glass_circle_button(
        "sidebar-collapse-button",
        "<",
        "Collapse sidebar",
        true,
        theme,
        cx,
        |this, cx| this.dispatch(Message::ToggleSidebarCollapsed, cx),
    )
}

fn rail_icon_slot(
    label: &str,
    stem: &str,
    size_px: f32,
    color: gpui::Hsla,
) -> gpui::Stateful<gpui::Div> {
    let sel = format!("rail-icon-{label}");
    div()
        .id(SharedString::from(format!("{sel}-el")))
        .debug_selector(move || sel.clone())
        .w(px(size_px))
        .h(px(size_px))
        .flex_none()
        .flex()
        .items_center()
        .justify_center()
        .child(ui_icon(stem, size_px, color))
}

fn rail_chip(
    selector: &str,
    label: &str,
    selected: bool,
    theme: &Theme,
    cx: &mut Context<RootView>,
    icon: gpui::AnyElement,
    on_click: impl Fn(&mut RootView, &mut gpui::Context<RootView>) + 'static,
) -> gpui::Stateful<gpui::Div> {
    let sel = selector.to_string();
    let aria = label.to_string();
    div()
        .id(SharedString::from(format!("{selector}-el")))
        .debug_selector(move || sel.clone())
        .role(Role::Button)
        .aria_label(aria)
        .cursor_pointer()
        .size(px(44.0))
        .flex_none()
        .rounded(px(12.0))
        .bg(if selected {
            theme.colors.glass_active_pill
        } else {
            theme.colors.glass_hover_pill.opacity(0.6)
        })
        .border_1()
        .border_color(if selected {
            theme.colors.hairline_rim
        } else {
            gpui::transparent_black()
        })
        .flex()
        .items_center()
        .justify_center()
        .child(icon)
        .active(|s| s.opacity(0.85))
        .on_click(cx.listener(move |this, _event, _window, cx| {
            on_click(this, cx);
        }))
}

fn hoverable_chip(
    key: RailItemKey,
    hovered_now: bool,
    theme: &Theme,
    cx: &mut Context<RootView>,
    chip: gpui::Stateful<gpui::Div>,
) -> gpui::Div {
    let chip = chip.on_hover(cx.listener(move |this, h: &bool, _window, cx| {
        let next = if *h { Some(key) } else { None };
        this.dispatch(Message::RailHover(next), cx);
    }));
    let mut holder = div()
        .relative()
        .w(px(60.0))
        .flex()
        .justify_center()
        .child(chip);
    if hovered_now {
        let text = rail_tooltip_label(key, None);
        holder = holder.child(
            super::shell::rail_tooltip_pill(&text, theme)
                .absolute()
                .left(px(70.0))
                .top(px(4.0)),
        );
    }
    holder
}

fn key_for_nav_section(section: NavSection) -> RailItemKey {
    match section {
        NavSection::Library => RailItemKey::Library,
        NavSection::ModelSearch => RailItemKey::Search,
        NavSection::Monitor => RailItemKey::Monitor,
        _ => RailItemKey::Settings,
    }
}

fn anchored_canvas(card_any: gpui::AnyElement) -> gpui::AnyElement {
    use gpui::{point, px as gp_px, Anchor, AvailableSpace};
    gpui::canvas(
        move |item, window, cx| {
            let mut submenu = gpui::deferred(
                gpui::anchored()
                    .attach(item, Anchor::TopRight)
                    .anchor(Anchor::TopLeft)
                    .offset(point(gp_px(10.0), gp_px(-2.0)))
                    .snap_to_window_with_margin(gp_px(8.0))
                    .child(card_any),
            )
            .into_any_element();
            submenu.prepaint_as_root(item.origin, AvailableSpace::min_size(), window, cx);
            submenu
        },
        |_, mut submenu, window, cx| submenu.paint(window, cx),
    )
    .absolute()
    .top_0()
    .left_0()
    .size_full()
    .into_any_element()
}

fn chat_menu_card(
    menu_selector: &'static str,
    title: &str,
    items: Vec<(ChatId, String)>,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    let t = theme.colors;
    let mut card = gpui_component::v_flex()
        .id(menu_selector)
        .debug_selector(move || menu_selector.to_string())
        .role(Role::Menu)
        .aria_label(title.to_string())
        .w(px(248.0))
        .max_h(px(380.0))
        .overflow_y_scroll()
        .rounded(px(10.0))
        .border_1()
        .border_color(t.hairline_rim)
        .bg(t.surface_overlay)
        .p(px(8.0))
        .gap(px(3.0))
        .on_mouse_down_out(cx.listener(|this, _event, _window, cx| {
            this.dispatch(Message::CloseRailFlyout, cx);
        }))
        .child(
            div()
                .px(px(8.0))
                .py(px(5.0))
                .text_xs()
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(t.text_secondary)
                .child(title.to_string()),
        )
        .child(div().w_full().h(px(1.0)).my(px(2.0)).bg(t.hairline_rim));

    if items.is_empty() {
        card = card.child(
            div()
                .px(px(8.0))
                .py(px(7.0))
                .text_xs()
                .text_color(t.text_secondary)
                .child("No chats yet"),
        );
    }
    for (cid, chat_title) in items {
        let id_str = cid.to_string();
        card = card.child(
            div()
                .id(SharedString::from(format!("rail-flyout-chat-{id_str}")))
                .debug_selector(move || format!("rail-flyout-chat-{id_str}"))
                .role(Role::MenuItem)
                .cursor_pointer()
                .w_full()
                .px(px(8.0))
                .py(px(7.0))
                .rounded(px(6.0))
                .text_sm()
                .text_color(t.text_primary)
                .whitespace_nowrap()
                .overflow_hidden()
                .text_ellipsis()
                .child(chat_title)
                .hover(|s| s.bg(t.surface_hover))
                .on_click(cx.listener(move |this, _event, _window, cx| {
                    cx.stop_propagation();
                    this.dispatch(Message::SelectChat(cid), cx);
                    this.dispatch(Message::CloseRailFlyout, cx);
                })),
        );
    }
    card.into_any_element()
}

fn flyout_slot(holder: gpui::Div, flyout: Option<gpui::AnyElement>) -> gpui::Div {
    let mut h = holder.relative();
    if let Some(el) = flyout {
        h = h.child(el);
    }
    h
}

/// Collapsed Glass rail view with large icons, project/chat flyout menus and bottom active model badge.
pub(super) fn rail_sidebar(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    let t = theme.colors;
    let hovered = this.state.rail_hovered;

    let mut capsule = div()
        .id("glass-rail-capsule")
        .debug_selector(|| "glass-rail-capsule".to_string())
        .w(px(60.0))
        .h_full()
        .rounded(px(theme.glass.rail_radius))
        .bg(if theme.is_glass() {
            t.glass_rail
        } else {
            t.surface_raised
        })
        .border_1()
        .border_color(if theme.is_glass() {
            t.hairline_rim
        } else {
            t.border
        })
        .pt(px(12.0))
        .pb(px(14.0))
        .flex()
        .flex_col()
        .items_center()
        .justify_between();
    if theme.is_glass() {
        capsule = capsule.shadow(glass_card_shadows(theme));
    }

    let new_cta_chip = div()
        .id("rail-new-chat-el")
        .debug_selector(|| "rail-new-chat".to_string())
        .role(Role::Button)
        .aria_label("New chat")
        .cursor_pointer()
        .size(px(44.0))
        .flex_none()
        .rounded(px(12.0))
        .bg(t.accent)
        .flex()
        .items_center()
        .justify_center()
        .child(ui_icon("plus", 24.0, t.text_on_accent))
        .active(|s| s.opacity(0.88))
        .on_click(cx.listener(|this, event, window, cx| this.new_chat(event, window, cx)));

    let top_block = div()
        .flex()
        .flex_col()
        .items_center()
        .gap(px(10.0))
        .child(super::shell::brand_logo_badge(theme, "rail-brand-logo"))
        .child(div().w(px(30.0)).h(px(1.0)).bg(t.hairline_rim))
        .child(hoverable_chip(
            RailItemKey::NewChat,
            hovered == Some(RailItemKey::NewChat),
            theme,
            cx,
            new_cta_chip,
        ));

    // Chats flyout entry: opens full chat list as a dropdown menu to the right of the rail.
    let chats_open = this.state.rail_flyout == Some(RailFlyout::Chats);
    let chats_icon = rail_icon_slot("chats", "notebook", 24.0, t.text_primary).into_any_element();
    let chats_chip = rail_chip(
        "rail-chats-btn",
        "Chats",
        chats_open,
        theme,
        cx,
        chats_icon,
        |this, cx| {
            this.dispatch(Message::ToggleRailFlyout(RailFlyout::Chats), cx);
        },
    );
    let chats_flyout = if chats_open {
        let items: Vec<(ChatId, String)> = this
            .state
            .chats
            .iter()
            .take(40)
            .map(|c| (c.id(), c.title().to_string()))
            .collect();
        Some(anchored_canvas(chat_menu_card(
            "rail-chats-menu",
            "Chats",
            items,
            theme,
            cx,
        )))
    } else {
        None
    };
    let chats_holder = flyout_slot(
        div()
            .relative()
            .w(px(60.0))
            .flex()
            .justify_center()
            .child(chats_chip),
        chats_flyout,
    );

    // Project icons (up to 4 directly in rail): each opens its project's chat list flyout.
    let mut projects_col = div().flex().flex_col().items_center().gap(px(8.0));
    projects_col = projects_col.child(chats_holder);
    for proj in this.state.projects.iter().take(4) {
        let pid: ProjectId = proj.id();
        let is_open = this.state.rail_flyout == Some(RailFlyout::Project(pid));
        let title = proj.name().to_string();
        let icon = ui_icon(
            "folder",
            24.0,
            if is_open { t.accent } else { t.text_primary },
        )
        .into_any_element();
        let chip = rail_chip(
            &format!("rail-project-btn-{pid}"),
            &title,
            is_open,
            theme,
            cx,
            icon,
            move |this, cx| {
                this.dispatch(Message::ToggleRailFlyout(RailFlyout::Project(pid)), cx);
            },
        );
        let flyout = if is_open {
            let items: Vec<(ChatId, String)> = this
                .state
                .chats
                .iter()
                .filter(|c| c.project_id() == Some(pid))
                .map(|c| (c.id(), c.title().to_string()))
                .collect();
            Some(anchored_canvas(chat_menu_card(
                "rail-project-menu",
                &title,
                items,
                theme,
                cx,
            )))
        } else {
            None
        };
        projects_col = projects_col.child(flyout_slot(
            div()
                .relative()
                .w(px(60.0))
                .flex()
                .justify_center()
                .child(chip),
            flyout,
        ));
    }

    let mut nav_group = div().flex().flex_col().items_center().gap(px(8.0));
    for (section, label, _icon) in crate::app::sidebar_primary_nav() {
        let selected = this.state.nav == section;
        let key = key_for_nav_section(section);
        let stem = super::nav_icon_stem(label);
        let icon_el = rail_icon_slot(
            label,
            stem,
            24.0,
            if selected { t.accent } else { t.text_primary },
        )
        .into_any_element();
        let nav_chip = rail_chip(
            &format!("rail-nav-{label}"),
            label,
            selected,
            theme,
            cx,
            icon_el,
            move |this, cx| this.dispatch(Message::Nav(section), cx),
        );
        nav_group = nav_group.child(hoverable_chip(
            key,
            hovered == Some(key),
            theme,
            cx,
            nav_chip,
        ));
    }

    // More flyout directly from collapsed rail (does NOT expand sidebar).
    let more_open = this.state.sidebar_more_open;
    let more_icon = rail_icon_slot("more", "more", 24.0, t.text_secondary).into_any_element();
    let more_inner = rail_chip(
        "rail-more",
        "More",
        more_open,
        theme,
        cx,
        more_icon,
        |this, cx| {
            this.dispatch(Message::ToggleSidebarMore, cx);
        },
    );
    let more_chip = hoverable_chip(
        RailItemKey::More,
        hovered == Some(RailItemKey::More),
        theme,
        cx,
        more_inner,
    );
    let more_flyout = if more_open {
        Some(super::flyout_canvas(this, theme, cx))
    } else {
        None
    };

    let cluster = div()
        .flex()
        .flex_col()
        .items_center()
        .gap(px(10.0))
        .child(top_block)
        .child(projects_col)
        .child(nav_group)
        .child(div().w(px(30.0)).h(px(1.0)).bg(t.hairline_rim))
        .child(flyout_slot(more_chip, more_flyout));

    // Bottom active neural-network model badge (same monogram + status dot as expanded card).
    let label = this
        .state
        .engine_label
        .clone()
        .unwrap_or_else(|| "Model".to_string());
    let initial = label
        .chars()
        .next()
        .map(|c| c.to_uppercase().to_string())
        .unwrap_or_else(|| "M".to_string());
    let dot_color = if this.state.streaming.is_some() {
        t.accent
    } else if this.state.engine_label.is_some() {
        t.success
    } else {
        t.text_secondary
    };
    let model_badge = div()
        .id("rail-active-model")
        .debug_selector(|| "rail-active-model".to_string())
        .role(Role::Button)
        .aria_label(format!("Active model: {label}"))
        .cursor_pointer()
        .relative()
        .size(px(40.0))
        .rounded(px(999.0))
        .bg(t.glass_active_pill)
        .border_1()
        .border_color(t.hairline_rim)
        .flex()
        .items_center()
        .justify_center()
        .child(
            div()
                .text_sm()
                .font_weight(FontWeight::BOLD)
                .text_color(t.text_primary)
                .child(initial),
        )
        .child(
            div()
                .absolute()
                .bottom(px(1.0))
                .right(px(1.0))
                .size(px(11.0))
                .rounded(px(999.0))
                .bg(dot_color),
        )
        .on_click(cx.listener(|this, _event, _window, cx| {
            this.dispatch(Message::Nav(NavSection::ActiveModel), cx);
        }));

    let expand_bubble = glass_circle_button(
        "glass-rail-expand",
        ">",
        "Expand sidebar",
        true,
        theme,
        cx,
        |this, cx| this.dispatch(Message::ToggleSidebarCollapsed, cx),
    )
    .w(px(26.0))
    .h(px(26.0))
    .absolute()
    .top(px(56.0))
    .right(px(1.0));

    div()
        .id("sidebar-rail-slot")
        .debug_selector(|| "sidebar-rail-slot".to_string())
        .relative()
        .w(px(74.0))
        .h_full()
        .flex_none()
        .pt(px(44.0))
        .pb(px(8.0))
        .flex()
        .justify_center()
        .child(capsule.child(cluster).child(model_badge))
        .child(expand_bubble)
        .into_any_element()
}

#[cfg(test)]
mod tests;
