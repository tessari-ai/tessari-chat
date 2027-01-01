//! Sidebar `New media` button directly under `New chat` (`R-004`) and downward 5-item dropdown.

use gpui::{
    div, px, Context, FontWeight, InteractiveElement, IntoElement, ParentElement, Role,
    StatefulInteractiveElement, Styled,
};
use gpui_component::{h_flex, v_flex};

use super::messages::MediaMsg;
use super::model::{DropdownKey, NewMediaItem};
use super::text;
use crate::theme::Theme;
use crate::views::glass::ui_icon;
use crate::views::RootView;

pub(crate) fn item_selector(item: NewMediaItem) -> &'static str {
    match item {
        NewMediaItem::Photo => "new-media-item-photo",
        NewMediaItem::Video => "new-media-item-video",
        NewMediaItem::Music => "new-media-item-music",
        NewMediaItem::Voice => "new-media-item-voice",
        NewMediaItem::SoundEffects => "new-media-item-sfx",
    }
}

fn item_row(
    idx: usize,
    item: NewMediaItem,
    highlight: bool,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> impl IntoElement {
    let t = theme.colors;
    let sel = item_selector(item);
    let weight = if highlight {
        FontWeight::SEMIBOLD
    } else {
        FontWeight::NORMAL
    };
    v_flex()
        .id(sel)
        .debug_selector(move || sel.to_string())
        .role(Role::MenuItem)
        .aria_label(item.label())
        .aria_selected(highlight)
        .cursor_pointer()
        .w_full()
        .min_h(px(46.0))
        .px(px(10.0))
        .py(px(6.0))
        .rounded(px(theme.radius_interactive))
        .gap(px(3.0))
        .bg(if highlight {
            t.surface_hover
        } else {
            gpui::transparent_black()
        })
        .on_click(cx.listener(move |this, _e, window, cx| {
            cx.stop_propagation();
            this.dispatch_media(MediaMsg::NewMediaItemSelected(item), window, cx);
            let _ = idx;
        }))
        .child(
            h_flex()
                .w_full()
                .items_center()
                .gap(px(8.0))
                .child(ui_icon(item.icon_stem(), 16.0, t.accent))
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .text_sm()
                        .font_weight(weight)
                        .text_color(t.text_primary)
                        .child(item.label()),
                ),
        )
        .child(
            div()
                .pl(px(24.0))
                .text_xs()
                .text_color(t.text_secondary)
                .child(item.description()),
        )
}

pub(crate) fn block(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    let t = theme.colors;
    let open = this.media.model.new_media_open();

    let trigger = div()
        .id("new-media-trigger")
        .debug_selector(|| "new-media-trigger".to_string())
        .track_focus(&this.media.trigger_focus)
        .role(Role::Button)
        .aria_label(text::NEW_MEDIA)
        .aria_expanded(open)
        .cursor_pointer()
        .w_full()
        .h(px(36.0))
        .mt(px(6.0))
        .px(px(12.0))
        .rounded(px(999.0))
        .bg(t.surface_base)
        .border_1()
        .border_color(t.border)
        .text_color(t.text_primary)
        .font_weight(FontWeight::SEMIBOLD)
        .text_sm()
        .flex()
        .items_center()
        .justify_center()
        .gap(px(8.0))
        .active(|s| s.opacity(0.88))
        .child(ui_icon("sparkles", 14.0, t.accent))
        .child(text::NEW_MEDIA)
        .child(ui_icon("chevron-down", 14.0, t.text_secondary))
        .on_click(cx.listener(|this, _e, window, cx| {
            cx.stop_propagation();
            this.dispatch_media(MediaMsg::NewMediaToggled, window, cx);
        }));

    let mut wrap = div().relative().w_full().flex().flex_col().child(trigger);
    if open {
        let mut card = v_flex()
            .id("new-media-menu")
            .debug_selector(|| "new-media-menu".to_string())
            .track_focus(&this.media.menu_focus)
            .role(Role::Menu)
            .aria_label("New media menu")
            .absolute()
            .top_full()
            .left_0()
            .mt(px(6.0))
            .w_full()
            .min_w(px(236.0))
            .p(px(6.0))
            .gap(px(4.0))
            .rounded(px(theme.radius_card))
            .border_1()
            .border_color(t.border)
            .bg(t.surface_overlay)
            .on_key_down(cx.listener(|this, ev: &gpui::KeyDownEvent, window, cx| {
                let key = match ev.keystroke.key.as_str() {
                    "up" => Some(DropdownKey::Up),
                    "down" => Some(DropdownKey::Down),
                    "enter" => Some(DropdownKey::Enter),
                    "escape" => Some(DropdownKey::Escape),
                    _ => None,
                };
                if let Some(k) = key {
                    cx.stop_propagation();
                    this.dispatch_media(MediaMsg::MenuKeyPressed(k), window, cx);
                }
            }));

        for (idx, item) in NewMediaItem::all().into_iter().enumerate() {
            card = card.child(item_row(
                idx,
                item,
                idx == this.media.model.menu_highlight,
                theme,
                cx,
            ));
        }
        wrap = wrap.child(crate::views::chat_chrome::surface::popup_surface(
            card, theme,
        ));
    }
    wrap.into_any_element()
}
