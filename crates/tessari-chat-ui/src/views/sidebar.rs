//! Sidebar: brand, navigation, chat list.

use gpui::{
    div, px, Context, FontWeight, InteractiveElement, IntoElement, ParentElement, Role,
    StatefulInteractiveElement, Styled,
};
use gpui_component::{h_flex, v_flex};

mod drill_in;
mod rail;
pub(crate) mod resize;
pub(crate) mod shell;

use crate::app::Message;
use crate::menu_density::{
    bottom_row_height_px, card_gap_px, icon_label_gap_px, icon_slot_px, menu_container_gap_px,
    more_row_height_px, nav_row_font_weight, outer_inset_px, right_slot_px, row_px_px,
    slot_inner_box_height_px,
};

use crate::theme::Theme;

use super::RootView;

pub(super) fn sidebar(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    if this.state.sidebar_collapsed {
        return rail::rail_sidebar(this, theme, cx);
    }
    let t = theme.colors;
    let panel_radius = if theme.is_glass() {
        theme.glass.panel_radius
    } else {
        theme.radius_card
    };
    let mut card = div()
        .id("sidebar-glass-panel")
        .debug_selector(|| "sidebar-glass-panel".to_string())
        .w_full()
        .h_full()
        .rounded(px(panel_radius))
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
        .px(px(12.0))
        .pt(px(28.0))
        .pb(px(12.0))
        .flex()
        .flex_col();
    if theme.is_glass() {
        card = card.shadow(crate::views::glass::glass_card_shadows(theme));
    }

    let model_plate = crate::views::glass::model_plate_style(theme);
    let divider = div()
        .w_full()
        .h(px(1.0))
        .my(px(6.0))
        .bg(if theme.is_glass() {
            t.hairline_rim
        } else {
            t.border
        });

    let card = card
        .child(
            h_flex().w_full().items_center().justify_between().child(
                h_flex()
                    .items_center()
                    .gap(px(8.0))
                    .child(shell::brand_logo_badge(theme, "sidebar-brand-logo"))
                    .child(
                        div()
                            .id("sidebar-brand-name")
                            .debug_selector(|| "sidebar-brand-name".to_string())
                            .flex()
                            .flex_col()
                            .gap(px(1.0))
                            .child(
                                div()
                                    .text_base()
                                    .font_weight(FontWeight::BOLD)
                                    .text_color(t.text_primary)
                                    .child(tessari_chat_constants::APP_NAME),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(t.text_secondary)
                                    .child("AI workspace"),
                            ),
                    ),
            ),
        )
        .child(shell::search_pill(this, theme, cx))
        .child(shell::new_chat_cta(this, theme, cx))
        .child(crate::views::media::newmedia::block(this, theme, cx))
        .child(
            div()
                .id("chat-list-scroll")
                .debug_selector(|| "chat-list-scroll".to_string())
                .flex_1()
                .min_h(px(64.0))
                .mt(px(8.0))
                .overflow_y_scroll()
                .child(match this.state.sidebar_drill_in {
                    Some(pid) => drill_in::drill_in_panel(this, pid, theme, cx),
                    None => super::chat_tree::chat_tree(this, theme, cx).into_any_element(),
                }),
        )
        .child(
            div()
                .w_full()
                .mt(px(4.0))
                .child(bottom_nav_bar(this, theme, cx)),
        )
        .child(shell::night_mode_row(this, theme, cx))
        .child(divider)
        .child(
            div()
                .id("active-model-glass-backing-el")
                .debug_selector(|| "active-model-glass-backing".to_string())
                .rounded(px(model_plate.radius))
                .bg(model_plate.bg)
                .border_1()
                .border_color(model_plate.rim)
                .p(px(4.0))
                .shadow_md()
                .child(loaded_model_block(this, theme, cx)),
        );

    div()
        .id("left-sidebar-shell")
        .debug_selector(|| "left-sidebar-shell".to_string())
        .relative()
        .w(px(this.sidebar_width_px()))
        .h_full()
        .flex_none()
        .px(px(8.0))
        .pt(px(44.0))
        .pb(px(8.0))
        .flex()
        .child(card)
        .children(
            this.sidebar_width_menu_open
                .then(|| resize::controls::sidebar_width_context_menu(this, theme, cx)),
        )
        .child(resize::handle::sidebar_resize_handle(this, theme, cx))
        .on_mouse_down(
            gpui::MouseButton::Right,
            cx.listener(|this, _event: &gpui::MouseDownEvent, _window, cx| {
                this.sidebar_width_menu_open = true;
                cx.notify();
            }),
        )
        .into_any_element()
}

fn bottom_nav_bar(this: &RootView, theme: &Theme, cx: &mut Context<RootView>) -> impl IntoElement {
    let mut col = v_flex()
        .id("bottom-nav-bar")
        .debug_selector(|| "bottom-nav-bar".to_string())
        .w_full()
        .gap(px(menu_container_gap_px(theme)));
    for (section, label, icon) in crate::app::sidebar_primary_nav() {
        col = col.child(vertical_nav_row(this, label, icon, section, theme, cx));
    }
    col = col.child(more_block(this, theme, cx));
    col
}

pub(super) fn nav_icon_stem(label: &str) -> &'static str {
    match label {
        "Library" => "folder",
        "Search" => "search",
        "Monitor" => "activity",
        _ => "settings",
    }
}

fn vertical_nav_row(
    this: &RootView,
    label: &'static str,
    _icon: &'static str,
    section: crate::app::NavSection,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    let t = theme.colors;
    let selected = this.state.nav == section;
    div()
        .id(gpui::SharedString::from(format!("bottom-nav-{label}")))
        .debug_selector(move || format!("bottom-nav-row-{label}"))
        .role(Role::Button)
        .aria_label(label)
        .w_full()
        .rounded(px(if theme.is_glass() {
            theme.glass.pill_radius
        } else {
            theme.radius_interactive
        }))
        .border_1()
        .border_color(if selected && theme.is_glass() {
            theme.glass.active_pill_rim
        } else {
            gpui::transparent_black()
        })
        .px(px(row_px_px(theme)))
        .h(px(bottom_row_height_px(theme)))
        .flex()
        .items_center()
        .font_weight(nav_row_font_weight(selected))
        .cursor_pointer()
        .text_sm()
        .bg(if selected {
            if theme.is_glass() {
                t.glass_active_pill
            } else {
                t.surface_hover
            }
        } else {
            gpui::transparent_black()
        })
        .text_color(t.text_primary)
        .child(
            h_flex()
                .w_full()
                .gap(px(icon_label_gap_px(theme)))
                .child(
                    div()
                        .id(gpui::SharedString::from(format!("bottom-icon-el-{label}")))
                        .flex()
                        .items_center()
                        .justify_center()
                        .debug_selector(move || format!("bottom-icon-{label}"))
                        .h(px(slot_inner_box_height_px(theme)))
                        .w(px(icon_slot_px(theme)))
                        .flex_none()
                        .child(crate::views::glass::ui_icon(
                            nav_icon_stem(label),
                            14.0,
                            if selected { t.accent } else { t.text_secondary },
                        )),
                )
                .child(
                    div()
                        .id(gpui::SharedString::from(format!("bottom-label-el-{label}")))
                        .flex()
                        .items_center()
                        .debug_selector(move || format!("bottom-label-{label}"))
                        .h(px(slot_inner_box_height_px(theme)))
                        .flex_1()
                        .min_w_0()
                        .whitespace_nowrap()
                        .text_ellipsis()
                        .child(label),
                ),
        )
        .on_click(cx.listener(move |this, _event, _window, cx| {
            this.dispatch(Message::Nav(section), cx);
        }))
        .into_any_element()
}

fn more_block(this: &RootView, theme: &Theme, cx: &mut Context<RootView>) -> gpui::AnyElement {
    let t = theme.colors;
    let active = this.state.sidebar_more_open
        || crate::app::sidebar_more_nav()
            .iter()
            .any(|(section, _, _)| *section == this.state.nav);
    let row = div()
        .id("bottom-nav-more")
        .debug_selector(|| "bottom-nav-more".to_string())
        .role(Role::Button)
        .aria_label("More")
        .w_full()
        .rounded(px(theme.radius_interactive))
        .px(px(row_px_px(theme)))
        .h(px(bottom_row_height_px(theme)))
        .flex()
        .items_center()
        .font_weight(nav_row_font_weight(active))
        .cursor_pointer()
        .text_sm()
        .bg(if active {
            if theme.is_glass() {
                t.glass_active_pill
            } else {
                t.surface_hover
            }
        } else {
            gpui::transparent_black()
        })
        .text_color(t.text_primary)
        .child(
            h_flex()
                .w_full()
                .gap(px(icon_label_gap_px(theme)))
                .child(
                    div()
                        .id("more-trigger-icon-el")
                        .flex()
                        .items_center()
                        .justify_center()
                        .debug_selector(|| "more-trigger-icon".to_string())
                        .h(px(slot_inner_box_height_px(theme)))
                        .w(px(icon_slot_px(theme)))
                        .flex_none()
                        .child(crate::views::glass::ui_icon(
                            "more",
                            14.0,
                            if active { t.accent } else { t.text_secondary },
                        )),
                )
                .child(
                    div()
                        .id("more-trigger-label-el")
                        .flex()
                        .items_center()
                        .debug_selector(|| "more-trigger-label".to_string())
                        .h(px(slot_inner_box_height_px(theme)))
                        .flex_1()
                        .min_w_0()
                        .whitespace_nowrap()
                        .child("More"),
                )
                .child(
                    div()
                        .id("more-trigger-chevron-el")
                        .debug_selector(|| "more-trigger-chevron".to_string())
                        .h(px(slot_inner_box_height_px(theme)))
                        .w(px(right_slot_px(theme)))
                        .flex_none()
                        .flex()
                        .items_center()
                        .justify_center()
                        .text_color(t.text_secondary)
                        .child("\u{25b8}"),
                ),
        )
        .on_click(cx.listener(|this, _event, _window, cx| {
            this.dispatch(Message::ToggleSidebarMore, cx);
        }));

    let mut holder = div().relative().w_full().child(row);
    if this.state.sidebar_more_open {
        holder = holder.child(flyout_canvas(this, theme, cx));
    }
    holder.into_any_element()
}

pub(super) fn flyout_canvas(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    use gpui::{point, px as gp_px, Anchor, AvailableSpace};
    let t = theme.colors;
    let mut menu_card = v_flex()
        .id("sidebar-more-menu")
        .debug_selector(|| "sidebar-more-menu".to_string())
        .role(Role::Menu)
        .aria_label("More navigation")
        .w(px(188.0))
        .rounded(px(theme.radius_interactive))
        .border_1()
        .border_color(t.border)
        .bg(t.surface_overlay)
        .p(px(outer_inset_px(theme)))
        .gap(px(card_gap_px(theme)))
        .on_mouse_down_out(cx.listener(|this, _event, _window, cx| {
            if this.state.sidebar_more_open {
                this.dispatch(Message::CloseSidebarMore, cx);
            }
        }));
    for (section, label, icon) in crate::app::sidebar_more_nav() {
        let selected = this.state.nav == section;
        menu_card = menu_card.child(
            div()
                .id(gpui::SharedString::from(format!("more-item-{label}")))
                .debug_selector(move || format!("more-item-{label}"))
                .role(Role::MenuItem)
                .aria_label(label)
                .cursor_pointer()
                .rounded(px(theme.radius_interactive))
                .px(px(row_px_px(theme)))
                .h(px(more_row_height_px(theme)))
                .flex()
                .items_center()
                .font_weight(nav_row_font_weight(selected))
                .text_sm()
                .bg(if selected {
                    t.surface_hover
                } else {
                    gpui::transparent_black()
                })
                .text_color(t.text_primary)
                .child(
                    h_flex()
                        .w_full()
                        .gap(px(icon_label_gap_px(theme)))
                        .child(
                            div()
                                .id(gpui::SharedString::from(format!("more-icon-el-{label}")))
                                .flex()
                                .items_center()
                                .debug_selector(move || format!("more-icon-{label}"))
                                .h(px(slot_inner_box_height_px(theme)))
                                .text_sm()
                                .w(px(icon_slot_px(theme)))
                                .flex_none()
                                .text_color(t.text_secondary)
                                .child(icon),
                        )
                        .child(
                            div()
                                .id(gpui::SharedString::from(format!("more-label-el-{label}")))
                                .flex()
                                .items_center()
                                .debug_selector(move || format!("more-label-{label}"))
                                .h(px(slot_inner_box_height_px(theme)))
                                .flex_1()
                                .min_w_0()
                                .whitespace_nowrap()
                                .text_ellipsis()
                                .child(label),
                        )
                        .child(
                            div()
                                .id(gpui::SharedString::from(format!("more-chevron-el-{label}")))
                                .flex()
                                .items_center()
                                .justify_center()
                                .debug_selector(move || format!("more-chevron-{label}"))
                                .h(px(slot_inner_box_height_px(theme)))
                                .w(px(right_slot_px(theme)))
                                .flex_none()
                                .text_xs()
                                .flex()
                                .items_center()
                                .justify_center()
                                .text_color(t.text_secondary)
                                .child("\u{25b8}"),
                        ),
                )
                .on_mouse_down(
                    gpui::MouseButton::Left,
                    cx.listener(move |this, _event, _window, cx| {
                        cx.stop_propagation();
                        this.dispatch(Message::Nav(section), cx);
                    }),
                ),
        );
    }
    let card_any = menu_card.into_any_element();

    gpui::canvas(
        move |item, window, cx| {
            let mut submenu = gpui::deferred(
                gpui::anchored()
                    .attach(item, Anchor::RightCenter)
                    .anchor(Anchor::LeftCenter)
                    .offset(point(gp_px(8.0), gp_px(0.0)))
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

/// Bottom-left card: the active model and its key parameters. Clicking it
/// opens the model page (load/unload, selection, context).
fn loaded_model_block(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> impl IntoElement {
    let t = theme.colors;
    let loaded = this.state.engine_label.is_some();
    let label = this
        .state
        .engine_label
        .clone()
        .unwrap_or_else(|| "No model loaded".to_string());
    let status = if this.state.streaming.is_some() {
        "Generating a reply"
    } else if loaded {
        "Idle"
    } else {
        "Load a model to start"
    };
    let initial = label
        .chars()
        .next()
        .map(|c| c.to_uppercase().to_string())
        .unwrap_or_else(|| "T".to_string());
    let dot_color = if this.state.streaming.is_some() {
        t.accent
    } else if loaded {
        t.success
    } else {
        t.text_secondary
    };
    let status_line = match this
        .state
        .context_window
        .filter(|window| *window > 0)
        .map(super::stats::format_context_tokens)
    {
        Some(tokens) => format!("{status} · {tokens} ctx"),
        None => status.to_string(),
    };
    let block = v_flex()
        .id("loaded-model-block")
        .debug_selector(|| "loaded-model-block".to_string())
        .role(Role::Button)
        .cursor_pointer()
        .w_full()
        .rounded(px(theme.glass.model_backing_radius))
        .bg(gpui::transparent_black())
        .p(px(6.0))
        .child(
            gpui_component::h_flex()
                .w_full()
                .items_center()
                .gap(px(10.0))
                .child(
                    div()
                        .size(px(28.0))
                        .flex_none()
                        .rounded(px(999.0))
                        .bg(t.glass_active_pill)
                        .border_1()
                        .border_color(t.hairline_rim)
                        .flex()
                        .items_center()
                        .justify_center()
                        .text_xs()
                        .font_weight(FontWeight::BOLD)
                        .text_color(t.text_primary)
                        .child(initial),
                )
                .child(
                    v_flex()
                        .flex_1()
                        .min_w_0()
                        .gap(px(2.0))
                        .child(
                            div()
                                .text_sm()
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(t.text_primary)
                                .whitespace_nowrap()
                                .overflow_hidden()
                                .text_ellipsis()
                                .child(label),
                        )
                        .child(
                            gpui_component::h_flex()
                                .items_center()
                                .gap(px(5.0))
                                .child(
                                    div()
                                        .size(px(6.0))
                                        .flex_none()
                                        .rounded(px(999.0))
                                        .bg(dot_color),
                                )
                                .child(
                                    div()
                                        .text_xs()
                                        .text_color(t.text_secondary)
                                        .whitespace_nowrap()
                                        .child(status_line),
                                ),
                        ),
                ),
        );
    block.on_click(cx.listener(|this, _event, _window, cx| {
        this.dispatch(Message::Nav(crate::app::NavSection::ActiveModel), cx);
    }))
}

#[cfg(test)]
mod logo_tests {
    #[test]
    fn sidebar_logo_svg_is_dark_with_white_center_block_and_outlines() {
        let svg = include_str!("../../assets/logo-mark-light.svg");
        assert!(
            svg.contains("fill=\"#1B1D27\""),
            "dark outer format tile: {svg}"
        );
        assert!(
            svg.contains("fill=\"#FFFFFF\""),
            "white center block: {svg}"
        );
        assert!(
            svg.matches("stroke=").count() >= 2,
            "both dark tile and white center block carry outline strokes: {svg}"
        );
    }
}

#[cfg(test)]
mod drill_in_tests;
#[cfg(test)]
mod tests;
