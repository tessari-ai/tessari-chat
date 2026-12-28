//! Render slice of `RootView` (pure code motion from `views/root.rs`).

use super::*;

/// Top-bar download icon; visible while downloads are running or queued.
pub(crate) fn download_badge(
    state: &AppState,
    theme: &crate::theme::Theme,
    cx: &mut Context<RootView>,
) -> Option<gpui::AnyElement> {
    let t = theme.colors;
    let active = state
        .downloads
        .iter()
        .filter(|download| !download.done)
        .count();
    if active == 0 {
        return None;
    }
    let el = div()
        .id("downloads-toggle")
        .debug_selector(|| "downloads-toggle".to_string())
        .role(gpui::Role::Button)
        .cursor_pointer()
        .rounded(px(theme.radius_interactive))
        .px_2()
        .py_1()
        .text_xs()
        .text_color(if active > 0 {
            t.accent
        } else {
            t.text_secondary
        })
        .child(format!("↓ {active}"))
        .on_click(cx.listener(|this, _event, _window, cx| {
            this.dispatch(Message::ToggleDownloadsWindow, cx);
        }))
        .into_any_element();
    Some(el)
}

/// Flat text-presentation close glyph used by compact modal close controls (R-003).
pub(crate) const DOWNLOADS_CLOSE_GLYPH: &str = "\u{2715}";

/// Modal panel width bounded both by a pixel cap and a fraction of the viewport width.
pub(crate) fn downloads_panel_width(viewport_w: f32) -> f32 {
    760.0_f32.min(viewport_w * 0.92).min(viewport_w).max(0.0)
}

/// Progress track width spanning the full modal body (`p_4` = 16px on each side).
pub(crate) fn download_track_width(panel_w: f32) -> f32 {
    (panel_w - 32.0).max(0.0)
}

/// Inner fill width for a ratio clamped to [0, 1].
pub(crate) fn progress_fill_width(track_w: f32, ratio: f64) -> f32 {
    let w = track_w * ratio.clamp(0.0, 1.0) as f32;
    w.max(0.0).min(track_w)
}

/// The downloads modal: opaque elevated table-like window with X close, full-width progress tracks and Cancel buttons.
pub(crate) fn downloads_window(
    this: &RootView,
    theme: &crate::theme::Theme,
    window: &Window,
    cx: &mut Context<RootView>,
) -> impl IntoElement {
    let t = theme.colors;
    let viewport = window.viewport_size();
    let vw = f32::from(viewport.width);
    let vh = f32::from(viewport.height);
    let panel_w = downloads_panel_width(vw);
    let track_w = download_track_width(panel_w);
    let panel_max_h = (vh * 0.85).clamp(180.0, 520.0);

    let rows = this
        .state
        .downloads
        .iter()
        .enumerate()
        .map(|(idx, download)| {
            let ratio = download.ratio().unwrap_or(0.0);
            let percent = format!("{:.0}%", ratio * 100.0);
            let size = match download.total {
                Some(total) => format!(
                    "{:.2} / {:.2} GB",
                    download.downloaded as f64 / 1_073_741_824.0,
                    total as f64 / 1_073_741_824.0
                ),
                None => format!("{:.2} GB", download.downloaded as f64 / 1_073_741_824.0),
            };
            let speed = format!(
                "{:.1} MB/s",
                download.bytes_per_second(now_millis()) / 1_048_576.0
            );
            let interrupted = !download.done && this.download_error_for(&download.key).is_some();
            let track_sel = format!("download-progress-track-{idx}");
            let fill_sel = format!("download-progress-fill-{idx}");
            let fill_w = progress_fill_width(track_w, ratio);

            v_flex()
                .w_full()
                .min_w_0()
                .gap(px(theme.space_2))
                .child(
                    h_flex()
                        .w_full()
                        .items_center()
                        .gap(px(theme.space_3))
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .overflow_hidden()
                                .text_ellipsis()
                                .whitespace_nowrap()
                                .text_sm()
                                .text_color(t.text_primary)
                                .child(format!("{} · {}", download.file_name, download.engine)),
                        )
                        .child(
                            div()
                                .debug_selector(move || format!("download-stats-{idx}"))
                                .flex_none()
                                .whitespace_nowrap()
                                .text_xs()
                                .text_color(t.text_secondary)
                                .child(if download.done {
                                    "Downloaded".to_string()
                                } else if interrupted {
                                    "Interrupted".to_string()
                                } else {
                                    format!("{percent} · {size} · {speed}")
                                }),
                        )
                        .children(if download.done {
                            None
                        } else {
                            let key = download.key.clone();
                            let cancel_key = key.clone();
                            let cancel_sel = format!("cancel-{}", download.key);
                            let can_resume = interrupted
                                && crate::model_packs::pending::find_engine_pack_by_download_key(
                                    &key,
                                )
                                .is_some();
                            let resume_sel = format!("resume-{key}");
                            Some(
                                div()
                                    .flex_none()
                                    .flex()
                                    .items_center()
                                    .gap(px(theme.space_2))
                                    .children(if can_resume {
                                        Some(
                                            Button::new(format!("resume-{cancel_key}"))
                                                .label("Resume")
                                                .accessibility_label("Resume download")
                                                .debug_selector(move || resume_sel.clone())
                                                .flex_none()
                                                .on_click(cx.listener(
                                                    move |this, _event, _window, cx| {
                                                        this.resume_pack_download_by_key(&key, cx);
                                                    },
                                                )),
                                        )
                                    } else {
                                        None
                                    })
                                    .child(
                                        Button::new(format!("cancel-{}", download.key))
                                            .label("Cancel")
                                            .accessibility_label("Cancel download")
                                            .debug_selector(move || cancel_sel.clone())
                                            .flex_none()
                                            .on_click(cx.listener(
                                                move |this, _event, _window, cx| {
                                                    this.cancel_download(&cancel_key, cx);
                                                },
                                            )),
                                    ),
                            )
                        }),
                )
                .children(this.download_error_for(&download.key).and_then(|err| {
                    if download.done {
                        return None;
                    }
                    Some(
                        div()
                            .w(px(track_w))
                            .min_w_0()
                            .overflow_hidden()
                            .text_ellipsis()
                            .whitespace_nowrap()
                            .text_xs()
                            .text_color(t.error)
                            .child(format!("Interrupted: {err}")),
                    )
                }))
                .child(
                    div()
                        .debug_selector(move || track_sel.clone())
                        .w(px(track_w))
                        .h(px(10.0))
                        .rounded_full()
                        .bg(t.surface_hover)
                        .child(
                            div()
                                .debug_selector(move || fill_sel.clone())
                                .w(px(fill_w))
                                .h(px(10.0))
                                .rounded_full()
                                .bg(t.accent),
                        ),
                )
        })
        .collect::<Vec<_>>();
    let empty = this.state.downloads.is_empty();

    let overlay = div()
        .absolute()
        .left(px(0.0))
        .top(px(0.0))
        .w(px(vw))
        .h(px(vh))
        .flex()
        .items_center()
        .justify_center()
        .bg(t.surface_base.opacity(0.6))
        .child(
            v_flex()
                .id("downloads-modal-panel")
                .debug_selector(|| "downloads-modal-panel".to_string())
                .role(gpui::Role::Dialog)
                .aria_label("Downloads")
                .w(px(panel_w))
                .max_h(px(panel_max_h))
                .min_w_0()
                .overflow_hidden()
                .rounded(px(theme.radius_card))
                .border_1()
                .border_color(t.border)
                .bg(crate::views::chat_chrome::surface::popup_panel_bg(theme))
                .shadow_md()
                .p_4()
                .gap(px(theme.space_3))
                .child(
                    h_flex()
                        .w_full()
                        .items_center()
                        .justify_between()
                        .gap(px(theme.space_3))
                        .child(
                            div()
                                .text_base()
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(t.text_primary)
                                .child("Downloads"),
                        )
                        .child(
                            div()
                                .id("close-downloads")
                                .debug_selector(|| "close-downloads".to_string())
                                .role(gpui::Role::Button)
                                .aria_label("Close downloads")
                                .cursor_pointer()
                                .flex_none()
                                .w(px(28.0))
                                .h(px(28.0))
                                .flex()
                                .items_center()
                                .justify_center()
                                .rounded(px(theme.radius_interactive))
                                .text_sm()
                                .text_color(t.text_secondary)
                                .child(DOWNLOADS_CLOSE_GLYPH)
                                .on_click(cx.listener(|this, _event, _window, cx| {
                                    this.dispatch(Message::ToggleDownloadsWindow, cx);
                                })),
                        ),
                )
                .child(if empty {
                    div()
                        .id("downloads-modal-empty")
                        .debug_selector(|| "downloads-modal-empty".to_string())
                        .text_sm()
                        .text_color(t.text_secondary)
                        .child("No downloads yet.")
                        .into_any_element()
                } else {
                    v_flex()
                        .w_full()
                        .min_w_0()
                        .gap(px(theme.space_4))
                        .children(rows)
                        .into_any_element()
                }),
        );
    gpui::deferred(overlay)
}
