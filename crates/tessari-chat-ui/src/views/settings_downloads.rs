//! Settings -> Downloads page: active download manager controls plus persistent DB history.

use gpui::{
    div, px, Context, FontWeight, InteractiveElement, IntoElement, ParentElement, SharedString,
    Styled,
};
use gpui_component::{h_flex, v_flex};

use crate::app::{DeleteSubject, Message};
use crate::download_history::format_history_time_utc;
use crate::model_packs::pending::find_engine_pack_by_download_key;
use crate::model_tabs::format_byte_size;
use crate::theme::Theme;

use super::chat_typography::settings_caption_px;
use super::glass::ButtonVariant;
use super::settings_rows::{settings_action_button, SettingsActionSpec};
use super::RootView;

pub(crate) fn downloads_screen(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> impl IntoElement {
    let t = theme.colors;

    // 1) Active download manager card (same handlers as Downloads modal).
    let active_rows: Vec<gpui::AnyElement> = this
        .state
        .downloads
        .iter()
        .enumerate()
        .map(|(idx, dl)| {
            let key = dl.key.clone();
            let cancel_key = key.clone();
            let interrupted = !dl.done && this.download_error_for(&dl.key).is_some();
            let can_resume = interrupted && find_engine_pack_by_download_key(&key).is_some();
            let status_text = if dl.done {
                "Downloaded".to_string()
            } else if interrupted {
                "Interrupted".to_string()
            } else if let Some(total) = dl.total.filter(|t| *t > 0) {
                format!("{}%", (dl.downloaded.saturating_mul(100) / total).min(100))
            } else {
                "Downloading".to_string()
            };
            h_flex()
                .w_full()
                .min_w_0()
                .items_center()
                .gap(px(theme.space_3))
                .child(
                    v_flex()
                        .flex_1()
                        .min_w_0()
                        .gap(px(2.0))
                        .child(
                            div()
                                .w_full()
                                .overflow_hidden()
                                .text_ellipsis()
                                .whitespace_nowrap()
                                .text_sm()
                                .text_color(t.text_primary)
                                .child(format!("{} · {}", dl.file_name, dl.engine)),
                        )
                        .child(
                            div()
                                .text_size(px(settings_caption_px()))
                                .text_color(t.text_secondary)
                                .child(format!(
                                    "{} · {} of {}",
                                    status_text,
                                    format_byte_size(dl.downloaded),
                                    dl.total
                                        .map(format_byte_size)
                                        .unwrap_or_else(|| "unknown".to_string())
                                )),
                        ),
                )
                .child(
                    div()
                        .flex_none()
                        .flex()
                        .items_center()
                        .gap(px(theme.space_2))
                        .children(if can_resume {
                            let rkey = key.clone();
                            Some(settings_action_button(
                                SettingsActionSpec {
                                    id: format!("settings-dl-resume-btn-{idx}").into(),
                                    selector: format!("settings-download-resume-{idx}").into(),
                                    label: "Resume".into(),
                                    variant: ButtonVariant::Secondary,
                                    enabled: true,
                                },
                                theme,
                                cx,
                                move |this, cx| {
                                    this.resume_pack_download_by_key(&rkey, cx);
                                },
                            ))
                        } else {
                            None
                        })
                        .children(if !dl.done {
                            let cancel_key_c = cancel_key.clone();
                            Some(settings_action_button(
                                SettingsActionSpec {
                                    id: format!("settings-dl-cancel-btn-{idx}").into(),
                                    selector: format!("settings-download-cancel-{idx}").into(),
                                    label: "Cancel".into(),
                                    variant: ButtonVariant::Secondary,
                                    enabled: true,
                                },
                                theme,
                                cx,
                                move |this, cx| {
                                    this.cancel_download(&cancel_key_c, cx);
                                },
                            ))
                        } else {
                            None
                        }),
                )
                .into_any_element()
        })
        .collect();

    let manager_card = super::settings::section_card("Download manager", theme).child(
        v_flex()
            .id("settings-downloads-active")
            .w_full()
            .min_w_0()
            .gap(px(theme.space_2))
            .debug_selector(|| "settings-downloads-active".to_string())
            .child(
                div()
                    .text_size(px(settings_caption_px()))
                    .text_color(t.text_secondary)
                    .child("Active and recently finished downloads. Use the ↓ badge in the top bar to open the downloads popup."),
            )
            .children(if active_rows.is_empty() {
                Some(
                    div()
                        .text_sm()
                        .text_color(t.text_secondary)
                        .child("No downloads in progress right now."),
                )
            } else {
                None
            })
            .children(active_rows),
    );

    // 2) DB-backed history card with per-entry Delete (confirmation modal on click).
    let history_rows: Vec<gpui::AnyElement> = this
        .state
        .download_history
        .iter()
        .map(|entry| {
            let row_sel = format!("history-row-{}", entry.id);
            let del_sel = format!("history-delete-{}", entry.id);
            let del_id = entry.id.clone();
            let subject_id = entry.id.clone();
            let line1 = format!(
                "{} · {} · {}",
                entry.status.label(),
                entry.title,
                entry.engine
            );
            let line2 = format!(
                "{} · {}",
                format_history_time_utc(entry.finished_at_ms),
                format_byte_size(entry.downloaded_bytes)
            );
            let line3 = format!("{} · from {}", entry.dest_path, entry.source);
            h_flex()
                .id(SharedString::from(row_sel.clone()))
                .debug_selector(move || row_sel.clone())
                .w_full()
                .min_w_0()
                .items_center()
                .gap(px(theme.space_3))
                .rounded(px(theme.radius_interactive))
                .border_1()
                .border_color(t.hairline_rim)
                .px_3()
                .py(px(10.0))
                .child(
                    v_flex()
                        .flex_1()
                        .min_w_0()
                        .gap(px(2.0))
                        .child(
                            div()
                                .w_full()
                                .overflow_hidden()
                                .text_ellipsis()
                                .whitespace_nowrap()
                                .text_sm()
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(t.text_primary)
                                .child(line1),
                        )
                        .child(
                            div()
                                .w_full()
                                .overflow_hidden()
                                .text_ellipsis()
                                .whitespace_nowrap()
                                .text_size(px(settings_caption_px()))
                                .text_color(t.text_secondary)
                                .child(line2),
                        )
                        .child(
                            div()
                                .w_full()
                                .overflow_hidden()
                                .text_ellipsis()
                                .whitespace_nowrap()
                                .text_size(px(settings_caption_px()))
                                .text_color(t.text_secondary)
                                .child(line3),
                        ),
                )
                .child(div().flex_none().child(settings_action_button(
                    SettingsActionSpec {
                        id: format!("history-del-btn-{del_id}").into(),
                        selector: del_sel.clone().into(),
                        label: "Delete".into(),
                        variant: ButtonVariant::Secondary,
                        enabled: true,
                    },
                    theme,
                    cx,
                    move |this, cx| {
                        this.dispatch(
                            Message::ConfirmDelete(DeleteSubject::DownloadHistory(
                                subject_id.clone(),
                            )),
                            cx,
                        );
                    },
                )))
                .into_any_element()
        })
        .collect();

    let history_count = this.state.download_history.len();
    let history_card = super::settings::section_card(
        format!("Download history ({history_count})"),
        theme,
    )
    .child(
        v_flex()
            .id("settings-downloads-history")
            .w_full()
            .min_w_0()
            .gap(px(theme.space_2))
            .debug_selector(|| "settings-downloads-history".to_string())
            .children(if history_rows.is_empty() {
                Some(
                    div()
                        .text_sm()
                        .text_color(t.text_secondary)
                        .child("No downloads recorded yet. Completed, cancelled and failed downloads are saved here in the app database and survive restarts."),
                )
            } else {
                None
            })
            .children(history_rows),
    );

    v_flex()
        .id("settings-downloads-page")
        .w_full()
        .min_w_0()
        .gap(px(theme.space_4))
        .debug_selector(|| "settings-downloads-page".to_string())
        .child(manager_card)
        .child(history_card)
}
