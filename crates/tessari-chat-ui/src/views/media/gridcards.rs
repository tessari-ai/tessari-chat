//! Gallery item card tiles and filter pill builders.

use gpui::prelude::StyledImage;
use gpui::{
    div, px, Context, InteractiveElement, IntoElement, ObjectFit, ParentElement, Role,
    SharedString, StatefulInteractiveElement, Styled,
};
use gpui_component::{h_flex, v_flex};

use super::gallery::thumb_path_for;
use super::manifest::GalleryItem;
use super::menus::{gated_button, GateFlags};
use super::messages::MediaMsg;
use super::model::{GalleryFilter, ModalityTab};
use crate::theme::Theme;
use crate::views::RootView;

fn card_tile(
    item: &GalleryItem,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::Stateful<gpui::Div> {
    let t = theme.colors;
    let sel = format!("media-open-{}", item.id);
    let sel_cb = sel.clone();
    let id_open = item.id.clone();
    let open = div()
        .id(SharedString::from(sel))
        .debug_selector(move || sel_cb.clone())
        .role(Role::Button)
        .aria_label(format!("Open item {}: {}", item.id, item.prompt))
        .cursor_pointer()
        .w_full()
        .h(px(180.0))
        .rounded(px(theme.radius_interactive))
        .overflow_hidden()
        .bg(t.surface_base)
        .border_1()
        .border_color(t.border)
        .flex()
        .items_center()
        .justify_center()
        .active(|s| s.opacity(0.85))
        .on_click(cx.listener(move |this, _e, w, cx| {
            cx.stop_propagation();
            this.dispatch_media(MediaMsg::GalleryItemSelected(id_open.clone()), w, cx);
        }));
    if item.modality == ModalityTab::Images {
        if let Some(tp) = thumb_path_for(item) {
            return open.child(
                gpui::img(gpui::ImageSource::from(tp))
                    .w(px(240.0))
                    .h(px(168.0))
                    .object_fit(ObjectFit::Contain),
            );
        }
    }
    let placeholder = match item.modality {
        ModalityTab::Audios => "Audio clip",
        ModalityTab::Videos => "Video item",
        ModalityTab::Images if !item.is_complete => "Generating — preview pending",
        ModalityTab::Images => "Preview not available",
    };
    open.child(
        div()
            .text_sm()
            .text_color(t.text_secondary)
            .child(placeholder),
    )
}

pub(crate) fn gallery_card(
    item: &GalleryItem,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    let t = theme.colors;
    let id_root = format!("media-card-{}", item.id);
    let id_cb = id_root.clone();
    let mut tags = h_flex().gap(px(6.0));
    if item.pinned {
        tags = tags.child(div().text_xs().text_color(t.accent).child("Pinned"));
    }
    if item.archived {
        tags = tags.child(
            div()
                .text_xs()
                .text_color(t.text_secondary)
                .child("Archived"),
        );
    }
    if !item.is_complete {
        tags = tags.child(
            div()
                .text_xs()
                .text_color(t.text_secondary)
                .child("Not finished"),
        );
    }
    let caption: String = if item.prompt.is_empty() {
        format!("Item {}", item.item_index.saturating_add(1))
    } else {
        item.prompt.chars().take(32).collect()
    };
    v_flex()
        .id(SharedString::from(id_root))
        .debug_selector(move || id_cb.clone())
        .w(px(256.0))
        .flex_none()
        .p(px(8.0))
        .gap(px(6.0))
        .rounded(px(theme.radius_card))
        .border_1()
        .border_color(t.border)
        .bg(t.surface_raised)
        .child(card_tile(item, theme, cx))
        .child(div().text_xs().text_color(t.text_primary).child(caption))
        .child(tags)
        .into_any_element()
}

pub(crate) fn filter_btn(
    sel: &str,
    label: &str,
    target: GalleryFilter,
    current: GalleryFilter,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    gated_button(
        sel.to_string(),
        label,
        GateFlags {
            enabled: true,
            selected: current == target,
            is_switch: false,
        },
        theme,
        move |this, window, cx| {
            this.dispatch_media(MediaMsg::GalleryFilterSelected(target), window, cx);
        },
        cx,
    )
    .into_any_element()
}
