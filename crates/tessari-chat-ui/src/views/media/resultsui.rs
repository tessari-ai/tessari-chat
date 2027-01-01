//! Results pane: progress card, classified empty CTA, viewer/gallery body, error and delete dialog.

use gpui::{
    div, px, relative, Context, FontWeight, InteractiveElement, IntoElement, ParentElement, Role,
    StatefulInteractiveElement, Styled,
};
use gpui_component::{h_flex, v_flex};

use super::messages::MediaMsg;
use super::model::{JobPhase, MediaStudioModel};
use super::{confirmview, emptyview, gallery, menus, text, viewer};
use crate::theme::Theme;
use crate::views::RootView;

fn progress_fraction(step: u32, total: u32) -> f32 {
    if total == 0 {
        return 0.0;
    }
    let scaled = step.min(total).saturating_mul(1000) / total;
    let permille = u16::try_from(scaled).unwrap_or(1000).min(1000);
    f32::from(permille) / 1000.0
}

fn progress_card(
    m: &MediaStudioModel,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    let t = theme.colors;
    let done_shot = m
        .completed_items
        .saturating_add(1)
        .min(m.total_items.max(1));
    let total_shots = m.total_items.max(1);
    let mut card =
        v_flex()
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
                    .child(action_button_stop(m, theme, cx)),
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

    if m.progress_total_steps > 0 {
        let frac = progress_fraction(m.progress_step, m.progress_total_steps);
        card = card.child(
            div()
                .id("media-progress-track")
                .debug_selector(|| "media-progress-track".to_string())
                .w_full()
                .h(px(6.0))
                .rounded(px(3.0))
                .bg(t.border)
                .child(
                    div()
                        .id("media-progress-fill")
                        .debug_selector(|| "media-progress-fill".to_string())
                        .h_full()
                        .w(relative(frac))
                        .rounded(px(3.0))
                        .bg(t.accent),
                ),
        );
        if let Some(eta) =
            gallery::eta_text(m.progress_step, m.progress_total_steps, m.elapsed_secs)
        {
            card = card.child(
                div()
                    .id("media-progress-eta")
                    .debug_selector(|| "media-progress-eta".to_string())
                    .role(Role::Status)
                    .text_xs()
                    .text_color(t.text_secondary)
                    .child(eta),
            );
        }
    } else if m.phase.is_active() {
        card = card.child(
            div()
                .id("media-indeterminate-note")
                .debug_selector(|| "media-indeterminate-note".to_string())
                .role(Role::Status)
                .text_xs()
                .text_color(t.text_secondary)
                .child(format!(
                    "{} · {}s elapsed · phase in progress",
                    m.stage_label, m.elapsed_secs
                )),
        );
    }

    card.into_any_element()
}

fn error_banner(
    m: &MediaStudioModel,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> Option<gpui::AnyElement> {
    let err = m.error_banner.as_ref()?;
    Some(
        h_flex()
            .w_full()
            .flex_wrap()
            .items_center()
            .gap(px(8.0))
            .child(
                div()
                    .id("media-job-error-text")
                    .debug_selector(|| "media-job-error-text".to_string())
                    .role(Role::Status)
                    .text_xs()
                    .text_color(theme.colors.error)
                    .child(err.clone()),
            )
            .child(menus::action_button(
                "media-retry-btn",
                text::RETRY,
                false,
                false,
                theme,
                |this, window, cx| {
                    this.dispatch_media(MediaMsg::RetryLastPressed, window, cx);
                },
                cx,
            ))
            .into_any_element(),
    )
}

pub(crate) fn results_pane(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    let m = &this.media.model;
    let t = theme.colors;
    let mut pane = v_flex()
        .relative()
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
        pane = pane.child(progress_card(m, theme, cx));
    }
    if let Some(banner) = error_banner(m, theme, cx) {
        pane = pane.child(banner);
    }

    let mut body = v_flex()
        .id("media-results-body")
        .debug_selector(|| "media-results-body".to_string())
        .w_full()
        .flex_1()
        .min_h_0()
        .overflow_y_scroll()
        .gap(px(12.0));
    if !m.phase.is_active() && m.gallery_items.is_empty() {
        body = body.child(emptyview::empty_state(m, theme, cx));
    } else {
        if let Some(v) = viewer::viewer_block(this, theme, cx) {
            body = body.child(v);
        }
        if let Some(g) = gallery::gallery_block(this, theme, cx) {
            body = body.child(g);
        }
    }
    pane = pane.child(body);

    if let Some(d) = confirmview::delete_confirm_dialog(this, theme, cx) {
        pane = pane.child(d);
    }
    pane.into_any_element()
}

fn action_button_stop(
    m: &MediaStudioModel,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::Stateful<gpui::Div> {
    let label = if m.phase == JobPhase::Stopping {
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
