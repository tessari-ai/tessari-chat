//! Collapsed Glass rail capsule (`58px` inside `68px` outer slot) with OUR logo, expand `>` bubble and icon chips.

use gpui::{
    div, px, Context, FontWeight, InteractiveElement, IntoElement, ParentElement, Role,
    SharedString, StatefulInteractiveElement, Styled,
};

use crate::app::Message;
use crate::theme::Theme;
use crate::views::glass::{glass_card_shadows, glass_circle_button};
use crate::views::RootView;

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

/// Collapsed Glass rail view (S7 reference proportions + user spacing refinement).
pub(super) fn rail_sidebar(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    let t = theme.colors;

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
        .pb(px(10.0))
        .flex()
        .flex_col()
        .items_center()
        .justify_between();
    if theme.is_glass() {
        capsule = capsule.shadow(glass_card_shadows(theme));
    }

    let top_block = div()
        .flex()
        .flex_col()
        .items_center()
        .gap(px(12.0))
        .child(super::shell::brand_logo_badge(theme, "rail-brand-logo"))
        .child(div().w(px(28.0)).h(px(1.0)).bg(t.hairline_rim));

    let mut mid_block = div().flex().flex_col().items_center().gap(px(8.0));

    let new_chip = div()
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

    for (section, label, icon) in crate::app::sidebar_primary_nav() {
        let selected = this.state.nav == section;
        mid_block = mid_block.child(rail_circle_chip(
            &format!("rail-nav-{label}"),
            icon,
            label,
            selected,
            theme,
            cx,
            move |this, cx| this.dispatch(Message::Nav(section), cx),
        ));
    }

    let bottom_block = div()
        .flex()
        .flex_col()
        .items_center()
        .gap(px(10.0))
        .child(div().w(px(28.0)).h(px(1.0)).bg(t.hairline_rim))
        .child(new_chip);

    let capsule_with_children = capsule
        .child(top_block)
        .child(mid_block)
        .child(bottom_block);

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
    .top(px(50.0))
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
        .child(capsule_with_children)
        .child(expand_bubble)
        .into_any_element()
}
