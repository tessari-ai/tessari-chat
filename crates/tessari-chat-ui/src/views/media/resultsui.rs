//! Results pane for W010-B (classified first-use empty state CTA and live job progress header).

use gpui::px;
use gpui::{
    div, Context, FontWeight, InteractiveElement, IntoElement, ParentElement, Role,
    StatefulInteractiveElement, Styled,
};
use gpui_component::{h_flex, v_flex};

use super::messages::MediaMsg;
use super::model::{JobPhase, ModalityTab};
use super::{menus, text};
use crate::theme::Theme;
use crate::views::glass::ui_icon;
use crate::views::RootView;

pub(crate) fn results_pane(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    let m = &this.media.model;
    let t = theme.colors;
    let mut pane = v_flex()
        .flex_1()
        .min_w_0()
        .min_h_0()
        .h_full()
        .p(px(16.0))
        .gap(px(12.0))
        .rounded(px(theme.radius_card))
        .border_1()
        .border_color(t.border)
        .bg(t.surface_base);

    if m.phase.is_active() || m.phase == JobPhase::Failed {
        let done_shot = m
            .completed_items
            .saturating_add(1)
            .min(m.total_items.max(1));
        let total_shots = m.total_items.max(1);
        let mut prog = v_flex()
            .id("media-progress-card")
            .debug_selector(|| "media-progress-card".to_string())
            .w_full()
            .p(px(12.0))
            .gap(px(6.0))
            .rounded(px(theme.radius_interactive))
            .border_1()
            .border_color(t.border)
            .bg(t.surface_raised)
            .child(
                h_flex()
                    .w_full()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .text_sm()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(t.text_primary)
                            .child(format!(
                                "Shot {done_shot}/{total_shots} · {} ready · seed {}",
                                m.completed_items, m.active_batch_seed
                            )),
                    )
                    .child(action_button_stop(this, theme, cx)),
            )
            .child(div().text_xs().text_color(t.text_secondary).child(
                if m.progress_total_steps > 0 {
                    format!(
                        "{} · step {} / {} · {}s elapsed",
                        m.stage_label, m.progress_step, m.progress_total_steps, m.elapsed_secs
                    )
                } else {
                    format!("{} · {}s elapsed", m.stage_label, m.elapsed_secs)
                },
            ));
        if let Some(err) = &m.error_banner {
            prog = prog.child(
                div()
                    .id("media-job-error-text")
                    .role(Role::Status)
                    .text_xs()
                    .text_color(t.error)
                    .child(err.clone()),
            );
        }
        pane = pane.child(prog);
    }

    if !m.phase.is_active() && m.gallery_items.is_empty() {
        let row = m.selected_catalog_row();
        let installed_or_local = m.catalog.iter().any(|r| r.installed_locally);
        let can_dl = row.map(|r| r.can_download()).unwrap_or(false);
        let cta = text::empty_state_cta_label(installed_or_local, can_dl);
        pane = pane.child(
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
                                if let Some(r) =
                                    this.media.model.catalog.iter().find(|r| r.can_download())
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
                )),
        );
    } else if !m.phase.is_active() {
        pane = pane.child(
            div()
                .id("media-gallery-placeholder")
                .debug_selector(|| "media-gallery-placeholder".to_string())
                .text_sm()
                .text_color(t.text_secondary)
                .child(format!(
                    "{} items ready in manifest.",
                    m.gallery_items.len()
                )),
        );
    }

    pane.into_any_element()
}

fn action_button_stop(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> impl IntoElement {
    let label = if this.media.model.phase == JobPhase::Stopping {
        text::STOPPING
    } else {
        text::CANCEL
    };
    menus::action_button(
        "media-progress-stop",
        label,
        true,
        false,
        theme,
        |this, window, cx| {
            this.dispatch_media(MediaMsg::StopPressed, window, cx);
        },
        cx,
    )
}
