//! Selected item viewer card, metadata and item action buttons.

use gpui::{
    div, px, Context, InteractiveElement, IntoElement, ParentElement, Role,
    StatefulInteractiveElement, Styled,
};
use gpui_component::{h_flex, v_flex};

use super::manifest::GalleryItem;
use super::menus::{action_button, section_label};
use super::messages::MediaMsg;
use super::model::{MediaStudioModel, ModalityTab};
use super::playview;
use crate::theme::Theme;
use crate::views::RootView;

fn meta_line(
    sel: &'static str,
    label: &str,
    value: &str,
    theme: &Theme,
) -> gpui::Stateful<gpui::Div> {
    div()
        .id(sel)
        .debug_selector(move || sel.to_string())
        .text_xs()
        .text_color(theme.colors.text_primary)
        .aria_label(format!("{label}: {value}"))
        .child(format!("{label}: {value}"))
}

fn row_button(
    sel: &'static str,
    label: &str,
    selected: bool,
    theme: &Theme,
    make_msg: fn(&str) -> MediaMsg,
    item_id: &str,
    cx: &mut Context<RootView>,
) -> gpui::Stateful<gpui::Div> {
    let id = item_id.to_string();
    action_button(
        sel,
        label,
        selected,
        false,
        theme,
        move |this, window, cx| {
            this.dispatch_media(make_msg(&id), window, cx);
        },
        cx,
    )
}

fn action_rows(item: &GalleryItem, theme: &Theme, cx: &mut Context<RootView>) -> gpui::AnyElement {
    let save_label = if item.modality == ModalityTab::Audios {
        "Export…"
    } else {
        "Save as…"
    };
    let primary = h_flex()
        .w_full()
        .flex_wrap()
        .gap(px(6.0))
        .child(row_button(
            "media-reuse-settings",
            "Reuse settings",
            false,
            theme,
            |id| MediaMsg::ReuseSettingsPressed {
                item_id: id.to_string(),
            },
            &item.id,
            cx,
        ))
        .child(row_button(
            "media-save-as",
            save_label,
            false,
            theme,
            |id| MediaMsg::SaveItemAsPressed {
                item_id: id.to_string(),
            },
            &item.id,
            cx,
        ))
        .child(row_button(
            "media-reveal",
            "Reveal in folder",
            false,
            theme,
            |id| MediaMsg::RevealItemPressed {
                item_id: id.to_string(),
            },
            &item.id,
            cx,
        ));

    let mut actions = h_flex().w_full().flex_wrap().gap(px(6.0));
    if item.modality == ModalityTab::Images {
        actions = actions
            .child(row_button(
                "media-use-reference",
                "Use as reference",
                false,
                theme,
                |id| MediaMsg::UseAsReferencePressed {
                    item_id: id.to_string(),
                },
                &item.id,
                cx,
            ))
            .child(row_button(
                "media-edit-image",
                "Edit this image",
                false,
                theme,
                |id| MediaMsg::EditThisImagePressed {
                    item_id: id.to_string(),
                },
                &item.id,
                cx,
            ));
    }

    let pin_label = if item.pinned { "Pinned" } else { "Pin" };
    let arch_label = if item.archived { "Archived" } else { "Archive" };
    let state_row = h_flex()
        .w_full()
        .flex_wrap()
        .gap(px(6.0))
        .child(row_button(
            "media-pin",
            pin_label,
            item.pinned,
            theme,
            |id| MediaMsg::PinToggled {
                item_id: id.to_string(),
            },
            &item.id,
            cx,
        ))
        .child(row_button(
            "media-archive",
            arch_label,
            item.archived,
            theme,
            |id| MediaMsg::ArchiveToggled {
                item_id: id.to_string(),
            },
            &item.id,
            cx,
        ))
        .child(row_button(
            "media-delete",
            "Delete",
            false,
            theme,
            |id| MediaMsg::DeleteRequested {
                item_ids: vec![id.to_string()],
            },
            &item.id,
            cx,
        ));

    v_flex()
        .w_full()
        .gap(px(6.0))
        .child(primary)
        .child(actions)
        .child(state_row)
        .into_any_element()
}

pub(crate) fn viewer_block(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> Option<gpui::AnyElement> {
    let model: &MediaStudioModel = &this.media.model;
    let sel_id = model.selected_item_id.as_deref()?;
    let item = model.gallery_items.iter().find(|i| i.id == sel_id)?;
    let t = theme.colors;

    let mut card = v_flex()
        .id("media-viewer-card")
        .debug_selector(|| "media-viewer-card".to_string())
        .role(Role::Group)
        .aria_label("Selected media item details")
        .w_full()
        .p(px(12.0))
        .gap(px(8.0))
        .rounded(px(theme.radius_card))
        .border_1()
        .border_color(t.border)
        .bg(t.surface_raised)
        .child(section_label("Item details", theme))
        .child(meta_line(
            "media-recipe-prompt",
            "Prompt",
            &item.prompt,
            theme,
        ))
        .child(meta_line(
            "media-recipe-seeds",
            "Seeds",
            &format!("{} batch · {} item", item.batch_seed, item.item_seed),
            theme,
        ))
        .child(meta_line(
            "media-recipe-dims",
            "Size",
            &format!(
                "{} × {} · steps {} · cfg {:.1}",
                item.width, item.height, item.steps, item.cfg
            ),
            theme,
        ))
        .child(meta_line(
            "media-recipe-model",
            "Model",
            &format!("{} · {}", item.model_label, item.quant_label),
            theme,
        ))
        .child(meta_line(
            "media-recipe-lora",
            "Accelerator",
            &item.lora_label,
            theme,
        ))
        .child(meta_line(
            "media-recipe-anchor",
            "Anchor",
            &item.anchor_label,
            theme,
        ));

    if let Some(neg) = &item.negative_prompt {
        if !neg.is_empty() {
            card = card.child(meta_line("media-recipe-negative", "Negative", neg, theme));
        }
    }
    if !item.style_text.is_empty() {
        card = card.child(meta_line(
            "media-recipe-style",
            "Style",
            &item.style_text,
            theme,
        ));
    }
    if let Some(err) = &model.inline_error {
        card = card.child(
            div()
                .id("media-viewer-error")
                .debug_selector(|| "media-viewer-error".to_string())
                .role(Role::Status)
                .text_xs()
                .text_color(t.error)
                .child(err.clone()),
        );
    }

    match item.modality {
        ModalityTab::Audios => {
            card = card.child(playview::audio_controls(model, item, theme, cx));
        }
        ModalityTab::Videos => {
            card = card.child(playview::video_controls(model, item, theme, cx));
        }
        ModalityTab::Images => {}
    }

    Some(card.child(action_rows(item, theme, cx)).into_any_element())
}
