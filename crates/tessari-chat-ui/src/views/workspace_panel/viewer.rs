//! File viewer rendering: syntax code, image with zoom, video and audio controls plus info below.

use std::io::Read as _;

use gpui::prelude::StyledImage;
use gpui::{
    div, px, AnyElement, Context, InteractiveElement, IntoElement, ObjectFit, ParentElement,
    StatefulInteractiveElement, Styled,
};
use gpui_component::{h_flex, v_flex};

use crate::theme::Theme;
use crate::views::RootView;

use super::code::{highlight_line, lang_for_ext, span_color};
use super::explorer::{kind_for_path, FileViewKind};
use super::media::file_info;
use super::playbar::{download_button, player_controls_row, text_btn};

pub(crate) fn render_file_viewer(
    this: &RootView,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> AnyElement {
    let t = theme.colors;
    let Some(path) = this.workspace_panel.selected_path.clone() else {
        return v_flex()
            .id("ws-no-file")
            .debug_selector(|| "ws-no-file".to_string())
            .flex_1()
            .w_full()
            .p_3()
            .text_xs()
            .text_color(t.text_secondary)
            .child("Select a file in Explorer above to preview it.")
            .into_any_element();
    };

    let info = file_info(&path).ok();
    let kind = kind_for_path(&path);
    let mut info_line = info
        .as_ref()
        .map(|fi| format!("{} · {} bytes", fi.ext.to_ascii_uppercase(), fi.size_bytes))
        .unwrap_or_else(|| "file info unavailable".to_string());
    if let Some((w, h)) = info.as_ref().and_then(|fi| fi.dimensions) {
        info_line.push_str(&format!(" · {w}x{h} px"));
    }
    if kind == FileViewKind::Image {
        info_line.push_str(&format!(
            " · zoom {:.0}%",
            this.workspace_panel.image_zoom * 100.0
        ));
    }
    if let Some(exp) = &this.workspace_panel.last_export {
        info_line.push_str(&format!(" · saved: {}", exp.display()));
    }
    if let Some(notice) = &this.workspace_panel.notice {
        info_line.push_str(&format!(" · {notice}"));
    }

    let download_btn = download_button(&path, theme, cx);

    let mut viewer_col = v_flex().w_full().flex_1().min_h_0().gap_1();
    match kind {
        FileViewKind::Code => {
            let raw = std::fs::File::open(&path)
                .ok()
                .map(|f| {
                    let mut buf = Vec::new();
                    let limit = 256u64 * 1024;
                    let mut limited = f.take(limit);
                    let _ = limited.read_to_end(&mut buf);
                    buf
                })
                .unwrap_or_default();
            let text = String::from_utf8_lossy(&raw);
            let ext = path
                .extension()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_default();
            let lang = lang_for_ext(&ext);
            let lines: Vec<AnyElement> = text
                .lines()
                .take(160)
                .map(|line| {
                    let spans: Vec<AnyElement> = highlight_line(line, lang)
                        .into_iter()
                        .map(|sp| {
                            div()
                                .text_xs()
                                .text_color(span_color(sp.kind, theme))
                                .child(sp.text)
                                .into_any_element()
                        })
                        .collect();
                    h_flex()
                        .w_full()
                        .flex_wrap()
                        .children(spans)
                        .into_any_element()
                })
                .collect();
            viewer_col = viewer_col.child(
                v_flex()
                    .id("ws-code-view")
                    .debug_selector(|| "ws-code-view".to_string())
                    .w_full()
                    .h(px(150.0))
                    .flex_none()
                    .p_1()
                    .overflow_y_scroll()
                    .on_scroll(|_, _, cx: &mut gpui::App| cx.stop_propagation())
                    .children(lines),
            );
            viewer_col = viewer_col.child(h_flex().w_full().gap_1().child(download_btn));
        }
        FileViewKind::Image => {
            let z = this.workspace_panel.image_zoom;
            viewer_col = viewer_col.child(
                v_flex()
                    .id("ws-image-view")
                    .debug_selector(|| "ws-image-view".to_string())
                    .w(px(240.0 * z))
                    .h(px(150.0 * z))
                    .flex_none()
                    .child(
                        gpui::img(gpui::ImageSource::from(path.clone()))
                            .w_full()
                            .h_full()
                            .object_fit(ObjectFit::Contain),
                    ),
            );
            viewer_col = viewer_col.child(
                h_flex()
                    .w_full()
                    .flex_wrap()
                    .gap_1()
                    .child(text_btn(
                        "ws-zoom-in-el",
                        "ws-zoom-in",
                        "Zoom +".to_string(),
                        theme,
                        cx,
                        |this, cx| {
                            this.workspace_panel.zoom_in();
                            cx.notify();
                        },
                    ))
                    .child(text_btn(
                        "ws-zoom-out-el",
                        "ws-zoom-out",
                        "Zoom -".to_string(),
                        theme,
                        cx,
                        |this, cx| {
                            this.workspace_panel.zoom_out();
                            cx.notify();
                        },
                    ))
                    .child(text_btn(
                        "ws-zoom-reset-el",
                        "ws-zoom-reset",
                        "100%".to_string(),
                        theme,
                        cx,
                        |this, cx| {
                            this.workspace_panel.image_zoom = 1.0;
                            cx.notify();
                        },
                    ))
                    .child(download_btn),
            );
        }
        FileViewKind::Video => {
            viewer_col = viewer_col.child(
                v_flex()
                    .id("ws-video-player")
                    .debug_selector(|| "ws-video-player".to_string())
                    .w_full()
                    .h(px(130.0))
                    .flex_none()
                    .items_center()
                    .justify_center()
                    .rounded(px(theme.radius_interactive))
                    .bg(t.surface_base)
                    .text_xs()
                    .text_color(t.text_secondary)
                    .child("Video preview player surface"),
            );
            viewer_col =
                viewer_col.child(player_controls_row(&path, this, theme, cx, download_btn));
        }
        FileViewKind::Audio => {
            let pos = this.workspace_panel.player.position_ms;
            viewer_col = viewer_col.child(
                v_flex()
                    .id("ws-audio-player")
                    .debug_selector(|| "ws-audio-player".to_string())
                    .w_full()
                    .p_2()
                    .gap_1()
                    .flex_none()
                    .rounded(px(theme.radius_interactive))
                    .border_1()
                    .border_color(t.border)
                    .bg(t.surface_base)
                    .child(
                        div()
                            .id("ws-player-pos")
                            .debug_selector(|| "ws-player-pos".to_string())
                            .text_xs()
                            .text_color(t.text_secondary)
                            .child(format!("Audio position: {pos} ms")),
                    )
                    .child(player_controls_row(&path, this, theme, cx, download_btn)),
            );
        }
        FileViewKind::Other => {
            viewer_col = viewer_col
                .child(
                    div()
                        .text_xs()
                        .text_color(t.text_secondary)
                        .child("File can be downloaded from side panel."),
                )
                .child(h_flex().w_full().gap_1().child(download_btn));
        }
    }

    viewer_col
        .child(
            v_flex()
                .id("ws-file-info")
                .debug_selector(|| "ws-file-info".to_string())
                .w_full()
                .flex_none()
                .p_1()
                .text_xs()
                .text_color(t.text_secondary)
                .child(info_line),
        )
        .into_any_element()
}
