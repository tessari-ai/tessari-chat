//! Prompt card, source reference chips, Generate/Stop lifecycle buttons and feedback banners.

use gpui::{
    div, px, Context, InteractiveElement, IntoElement, ParentElement, Role,
    StatefulInteractiveElement, Styled,
};
use gpui_component::input::Textarea;
use gpui_component::{h_flex, v_flex};

use super::controls;
use super::menus::{action_button, field_block, input_box};
use super::messages::MediaMsg;
use super::model::JobPhase;
use super::{picker, text};
use crate::theme::Theme;
use crate::views::RootView;

pub(crate) fn prompt_card(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    let m = &this.media.model;
    let t = theme.colors;
    let d = m.draft();

    let mut card = v_flex()
        .w_full()
        .p(px(12.0))
        .gap(px(10.0))
        .rounded(px(theme.radius_card))
        .border_1()
        .border_color(t.border)
        .bg(t.surface_raised)
        .child(picker::mode_dropdown(this, theme, cx));

    // Source reference strip (limits surfaced explicitly, existing refs preserved).
    let cap = m.mode.max_source_images();
    let mut refs_row = h_flex()
        .w_full()
        .items_center()
        .gap(px(6.0))
        .flex_wrap()
        .child(
            div()
                .text_xs()
                .text_color(t.text_secondary)
                .child(if cap > 0 {
                    format!("References: {} / {cap}", d.source_images.len())
                } else {
                    "Reference images optional in this mode".to_string()
                }),
        );
    for (idx, p) in d.source_images.iter().enumerate() {
        let sel: &'static str = Box::leak(format!("media-ref-remove-{idx}").into_boxed_str());
        let name = p
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| p.display().to_string());
        refs_row = refs_row.child(action_button(
            sel,
            &format!("Remove {name}"),
            false,
            false,
            theme,
            move |this, window, cx| {
                let cur: Vec<_> = this.media.model.draft().source_images.clone();
                if let Some(path) = cur.get(idx).cloned() {
                    this.dispatch_media(MediaMsg::SourceImageRemoved(path), window, cx);
                }
            },
            cx,
        ));
    }
    refs_row = refs_row.child(action_button(
        "media-add-ref",
        "Add reference",
        false,
        false,
        theme,
        |this, window, cx| {
            this.dispatch_media(MediaMsg::AddSourceImagesClicked, window, cx);
        },
        cx,
    ));
    card = card.child(refs_row);

    let prompt_input = Textarea::new(&this.media.inputs.prompt)
        .appearance(false)
        .text_color(t.text_primary)
        .h(px(96.0));
    card = card.child(field_block(
        "Prompt",
        input_box("media-prompt-input", prompt_input, theme),
        theme,
    ));

    let supports_neg = m
        .selected_catalog_row()
        .map(|r| controls::supports_negative(&r.descriptor))
        .unwrap_or(true);
    if supports_neg {
        let neg_input = Textarea::new(&this.media.inputs.negative)
            .appearance(false)
            .text_color(t.text_primary)
            .h(px(56.0));
        card = card.child(field_block(
            "Negative prompt",
            input_box("media-negative-input", neg_input, theme),
            theme,
        ));
    }

    card = card.child(action_button(
        "media-builder-toggle",
        text::PROMPT_BUILDER,
        m.builder_open,
        false,
        theme,
        |this, window, cx| {
            let next = !this.media.model.builder_open;
            this.dispatch_media(MediaMsg::BuilderToggled(next), window, cx);
        },
        cx,
    ));

    let btn_row = if m.phase.is_active() {
        let stop_label = if m.phase == JobPhase::Stopping {
            text::STOPPING
        } else {
            text::STOP
        };
        h_flex().w_full().gap(px(8.0)).child(action_button(
            "media-stop-btn",
            stop_label,
            true,
            false,
            theme,
            |this, window, cx| {
                this.dispatch_media(MediaMsg::StopPressed, window, cx);
            },
            cx,
        ))
    } else {
        h_flex().w_full().gap(px(8.0)).child(action_button(
            "media-generate-btn",
            text::GENERATE,
            false,
            false,
            theme,
            |this, window, cx| {
                this.dispatch_media(MediaMsg::GeneratePressed, window, cx);
            },
            cx,
        ))
    };
    card = card.child(btn_row);

    if let Some(reason) = m.disabled_reason() {
        card = card.child(
            div()
                .id("media-disabled-reason")
                .debug_selector(|| "media-disabled-reason".to_string())
                .role(Role::Status)
                .aria_label(reason.message())
                .text_xs()
                .text_color(t.text_secondary)
                .child(text::disabled_text(reason)),
        );
    }
    if let Some(err) = &m.inline_error {
        card = card.child(
            div()
                .id("media-inline-error")
                .debug_selector(|| "media-inline-error".to_string())
                .role(Role::Status)
                .aria_label(err.clone())
                .text_xs()
                .text_color(t.error)
                .child(err.clone()),
        );
    }
    if let Some(notice) = &m.notice {
        card = card.child(
            div()
                .id("media-notice")
                .debug_selector(|| "media-notice".to_string())
                .role(Role::Status)
                .aria_label(notice.clone())
                .text_xs()
                .text_color(t.text_primary)
                .child(notice.clone()),
        );
    }

    if m.fit_confirm_open {
        let model_label = m
            .selected_catalog_row()
            .map(|r| r.descriptor.display_name.clone())
            .unwrap_or_else(|| "Selected model".to_string());
        let confirm = v_flex()
            .w_full()
            .p(px(10.0))
            .gap(px(8.0))
            .rounded(px(theme.radius_interactive))
            .border_1()
            .border_color(t.warning)
            .bg(t.surface_base)
            .child(
                div()
                    .text_xs()
                    .text_color(t.text_primary)
                    .child(text::fit_confirm_text(&model_label)),
            )
            .child(
                h_flex()
                    .gap(px(8.0))
                    .child(action_button(
                        "media-fit-confirm-accept",
                        "Confirm and generate",
                        true,
                        false,
                        theme,
                        |this, window, cx| {
                            this.dispatch_media(MediaMsg::FitConfirmAccepted, window, cx);
                        },
                        cx,
                    ))
                    .child(action_button(
                        "media-fit-confirm-cancel",
                        text::CANCEL,
                        false,
                        false,
                        theme,
                        |this, window, cx| {
                            this.dispatch_media(MediaMsg::FitConfirmCancelled, window, cx);
                        },
                        cx,
                    )),
            );
        card = card.child(
            div()
                .id("media-fit-confirm")
                .debug_selector(|| "media-fit-confirm".to_string())
                .role(Role::Dialog)
                .aria_label("Confirm memory fit before loading")
                .child(confirm),
        );
    }

    card.into_any_element()
}
