//! Collapsed Glass rail capsule (`58px` inside `68px` slot) with OUR logo, `>` bubble, chips and tooltips.

use gpui::{
    div, px, Context, FontWeight, InteractiveElement, IntoElement, ParentElement, Role,
    SharedString, StatefulInteractiveElement, Styled,
};

use crate::app::{Message, NavSection, RailItemKey};
use crate::theme::Theme;
use crate::views::glass::{glass_card_shadows, glass_circle_button};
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

fn rail_circle_chip(
    selector: &str,
    glyph: &'static str,
    label: &str,
    selected: bool,
    theme: &Theme,
    cx: &mut Context<RootView>,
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
        .size(px(40.0))
        .flex_none()
        .rounded(px(999.0))
        .bg(if selected {
            theme.colors.glass_active_pill
        } else {
            gpui::transparent_black()
        })
        .border_1()
        .border_color(if selected {
            theme.glass.active_pill_rim
        } else {
            gpui::transparent_black()
        })
        .text_color(if selected {
            theme.colors.accent
        } else {
            theme.colors.text_primary
        })
        .text_base()
        .font_weight(FontWeight::MEDIUM)
        .flex()
        .items_center()
        .justify_center()
        .child(glyph)
        .active(|s| s.opacity(0.88))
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
    let mut holder = div().relative().child(chip);
    if hovered_now {
        let text = rail_tooltip_label(key, None);
        holder = holder.child(
            super::shell::rail_tooltip_pill(&text, theme)
                .absolute()
                .left(px(64.0))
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

/// Collapsed Glass rail view (S7 reference proportions + user spacing refinement).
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
        .w(px(58.0))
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
        .pt(px(10.0))
        .pb(px(12.0))
        .flex()
        .flex_col()
        .items_center()
        .justify_between();
    if theme.is_glass() {
        capsule = capsule.shadow(glass_card_shadows(theme));
    }

    let new_cta_chip = div()
        .id("rail-new-chat")
        .debug_selector(|| "rail-new-chat".to_string())
        .role(Role::Button)
        .aria_label("New chat")
        .cursor_pointer()
        .size(px(40.0))
        .rounded(px(999.0))
        .bg(t.accent)
        .text_color(t.text_on_accent)
        .text_base()
        .font_weight(FontWeight::BOLD)
        .flex()
        .items_center()
        .justify_center()
        .child("+")
        .on_click(cx.listener(|this, event, window, cx| this.new_chat(event, window, cx)));

    let top_block = div()
        .flex()
        .flex_col()
        .items_center()
        .gap(px(12.0))
        .child(super::shell::brand_logo_badge(theme, "rail-brand-logo"))
        .child(div().w(px(28.0)).h(px(1.0)).bg(t.hairline_rim))
        .child(hoverable_chip(
            RailItemKey::NewChat,
            hovered == Some(RailItemKey::NewChat),
            theme,
            cx,
            new_cta_chip,
        ));

    let mut nav_group = div().flex().flex_col().items_center().gap(px(8.0));
    for (section, label, icon) in crate::app::sidebar_primary_nav() {
        let selected = this.state.nav == section;
        let key = key_for_nav_section(section);
        let nav_chip = rail_circle_chip(
            &format!("rail-nav-{label}"),
            icon,
            label,
            selected,
            theme,
            cx,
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

    let more_inner_chip = rail_circle_chip(
        "rail-more",
        "\u{22ef}",
        "More",
        false,
        theme,
        cx,
        |this, cx| {
            this.dispatch(Message::ToggleSidebarCollapsed, cx);
            this.dispatch(Message::ToggleSidebarMore, cx);
        },
    );
    let more_chip = hoverable_chip(
        RailItemKey::More,
        hovered == Some(RailItemKey::More),
        theme,
        cx,
        more_inner_chip,
    );

    let cluster = div()
        .flex()
        .flex_col()
        .items_center()
        .gap(px(10.0))
        .child(top_block)
        .child(nav_group)
        .child(div().w(px(28.0)).h(px(1.0)).bg(t.hairline_rim))
        .child(more_chip);

    let status_block = div()
        .id("rail-status-chip")
        .debug_selector(|| "rail-status".to_string())
        .size(px(34.0))
        .rounded(px(999.0))
        .bg(t.glass_inner_card)
        .border_1()
        .border_color(t.hairline_rim)
        .flex()
        .items_center()
        .justify_center()
        .child(div().size(px(10.0)).rounded(px(999.0)).bg(t.success));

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
    .top(px(44.0))
    .right(px(4.0));

    div()
        .id("sidebar-rail-slot")
        .debug_selector(|| "sidebar-rail-slot".to_string())
        .relative()
        .w(px(68.0))
        .h_full()
        .flex_none()
        .py(px(8.0))
        .flex()
        .justify_center()
        .child(capsule.child(cluster).child(status_block))
        .child(expand_bubble)
        .into_any_element()
}

#[cfg(test)]
mod tests;
