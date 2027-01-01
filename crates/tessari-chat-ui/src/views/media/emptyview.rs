//! Classified first-use empty state with model-aware CTA for Media Studio.

use gpui::{div, px, Context, FontWeight, InteractiveElement, IntoElement, ParentElement, Styled};
use gpui_component::v_flex;

use super::messages::MediaMsg;
use super::model::{MediaStudioModel, ModalityTab};
use super::{menus, text};
use crate::theme::Theme;
use crate::views::glass::ui_icon;
use crate::views::RootView;

pub(crate) fn empty_state(
    m: &MediaStudioModel,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    let t = theme.colors;
    let row = m.selected_catalog_row();
    let installed_or_local = m.catalog.iter().any(|r| r.installed_locally);
    let can_dl = row.map(|r| r.can_download()).unwrap_or(false);
    let cta = text::empty_state_cta_label(installed_or_local, can_dl);
    v_flex()
        .id("media-empty-state")
        .debug_selector(|| "media-empty-state".to_string())
        .w_full()
        .flex_1()
        .items_center()
        .justify_center()
        .gap(px(10.0))
        .child(
            div()
                .size(px(56.0))
                .rounded(px(theme.radius_card))
                .bg(t.surface_raised)
                .flex()
                .items_center()
                .justify_center()
                .child(ui_icon(
                    match m.modality {
                        ModalityTab::Images => "image",
                        ModalityTab::Videos => "film",
                        ModalityTab::Audios => "music",
                    },
                    28.0,
                    t.accent,
                )),
        )
        .child(
            div()
                .text_base()
                .font_weight(FontWeight::BOLD)
                .text_color(t.text_primary)
                .child(text::empty_state_title(m.modality)),
        )
        .child(
            div()
                .text_sm()
                .text_color(t.text_secondary)
                .child(text::empty_state_reason(m.modality)),
        )
        .child(menus::action_button(
            "media-empty-cta",
            cta,
            false,
            false,
            theme,
            |this, window, cx| {
                let msg = match text::empty_state_cta_label(
                    this.media.model.catalog.iter().any(|r| r.installed_locally),
                    this.media
                        .model
                        .selected_catalog_row()
                        .map(|r| r.can_download())
                        .unwrap_or(false),
                ) {
                    text::DOWNLOAD => {
                        if let Some(r) = this.media.model.catalog.iter().find(|r| r.can_download())
                        {
                            MediaMsg::DownloadModelPressed {
                                family_id: r.descriptor.family_id.as_str().to_string(),
                                quant_idx: r.quant_idx,
                            }
                        } else {
                            MediaMsg::ImportLocalModelClicked
                        }
                    }
                    text::SELECT => {
                        if let Some(r) = this
                            .media
                            .model
                            .catalog
                            .iter()
                            .find(|r| r.installed_locally)
                        {
                            MediaMsg::ModelSelected {
                                family_id: r.descriptor.family_id.as_str().to_string(),
                                quant_id: r.current_quant().map(|q| q.id.clone()),
                            }
                        } else {
                            MediaMsg::ImportLocalModelClicked
                        }
                    }
                    _ => MediaMsg::ImportLocalModelClicked,
                };
                this.dispatch_media(msg, window, cx);
            },
            cx,
        ))
        .into_any_element()
}
