//! Sent-image thumbnails and click-to-enlarge image preview overlay.

use std::path::{Path, PathBuf};

use gpui::prelude::StyledImage;
use gpui::{
    div, px, AnyElement, Context, InteractiveElement, IntoElement, ObjectFit, ParentElement, Role,
    SharedString, StatefulInteractiveElement, Styled, Window,
};
use gpui_component::{h_flex, v_flex};

use crate::theme::Theme;
use crate::views::RootView;

pub(crate) const THUMB_W: f32 = 220.0;
pub(crate) const THUMB_H: f32 = 160.0;

const CLOSE_GLYPH: &str = "\u{2715}";

#[cfg(test)]
mod tests;

/// Local filesystem image source (`Resource::Path`, never `Embedded`).
pub(crate) fn local_image_source(path: &str) -> gpui::ImageSource {
    gpui::ImageSource::from(PathBuf::from(path))
}

/// Whether a file path has a supported local image extension (case-insensitive).
pub(crate) fn is_image_path(path: &str) -> bool {
    matches!(
        Path::new(path)
            .extension()
            .and_then(|ext| ext.to_str())
            .map(str::to_lowercase)
            .as_deref(),
        Some("png" | "jpg" | "jpeg" | "gif" | "webp")
    )
}

/// Enlarged preview inner image box `(width, height)` bounded by viewport.
pub(crate) fn image_preview_box_size(viewport_w: f32, viewport_h: f32) -> (f32, f32) {
    let w = (viewport_w * 0.86 - 32.0)
        .clamp(0.0, 1168.0)
        .min(viewport_w.max(0.0));
    let h = (viewport_h * 0.78)
        .clamp(0.0, 760.0)
        .min(viewport_h.max(0.0));
    (w, h)
}

impl RootView {
    pub(crate) fn open_image_preview(&mut self, path: String, cx: &mut Context<Self>) {
        self.enlarged_image = Some(path);
        cx.notify();
    }

    pub(crate) fn close_image_preview(&mut self, cx: &mut Context<Self>) {
        self.enlarged_image = None;
        cx.notify();
    }

    /// Message attachment element: clickable bounded image thumbnail for images, file chip otherwise.
    pub(crate) fn attachment_preview(
        &self,
        selector_id: &str,
        path: &str,
        theme: &Theme,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = theme.colors;
        if is_image_path(path) {
            let path_for_click = path.to_string();
            let selector_owned = selector_id.to_string();
            div()
                .id(SharedString::from(selector_id.to_string()))
                .debug_selector(move || selector_owned.clone())
                .role(Role::Button)
                .aria_label("Enlarge attached image")
                .cursor_pointer()
                .flex_none()
                .w(px(THUMB_W))
                .h(px(THUMB_H))
                .rounded(px(theme.radius_interactive))
                .overflow_hidden()
                .bg(t.surface_hover)
                .child(
                    gpui::img(local_image_source(path))
                        .w(px(THUMB_W))
                        .h(px(THUMB_H))
                        .object_fit(ObjectFit::Contain),
                )
                .on_click(cx.listener(move |this, _event, _window, cx| {
                    cx.stop_propagation();
                    this.open_image_preview(path_for_click.clone(), cx);
                }))
                .into_any_element()
        } else {
            let file_name = Path::new(path)
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_else(|| path.to_string());
            h_flex()
                .items_center()
                .gap(px(theme.space_1))
                .rounded(px(theme.radius_interactive))
                .px_2p5()
                .py_1()
                .bg(t.surface_hover)
                .text_color(t.text_secondary)
                .text_xs()
                .child(format!("\u{2261} {file_name}"))
                .into_any_element()
        }
    }
}

/// Full-window lightbox for the currently enlarged attached image.
pub(crate) fn image_preview_modal(
    this: &RootView,
    theme: &Theme,
    window: &Window,
    cx: &mut Context<RootView>,
) -> Option<AnyElement> {
    let path = this.enlarged_image.clone()?;
    let t = theme.colors;
    let viewport = window.viewport_size();
    let vw = f32::from(viewport.width);
    let vh = f32::from(viewport.height);
    let (img_w, img_h) = image_preview_box_size(vw, vh);
    let panel_w = (img_w + 32.0).min(vw.max(0.0));

    let file_name = Path::new(&path)
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.clone());

    let overlay = div()
        .id("image-preview-backdrop")
        .debug_selector(|| "image-preview-backdrop".to_string())
        .absolute()
        .left(px(0.0))
        .top(px(0.0))
        .w(px(vw))
        .h(px(vh))
        .flex()
        .items_center()
        .justify_center()
        .bg(t.surface_base.opacity(0.88))
        .on_mouse_down(
            gpui::MouseButton::Left,
            cx.listener(|this, _event, _window, cx| {
                this.close_image_preview(cx);
            }),
        )
        .child(
            v_flex()
                .id("image-preview-modal")
                .debug_selector(|| "image-preview-panel".to_string())
                .role(Role::Dialog)
                .aria_label("Image preview")
                .w(px(panel_w))
                .max_h(px(vh * 0.92))
                .rounded(px(theme.radius_card))
                .border_1()
                .border_color(t.border)
                .bg(crate::views::chat_chrome::surface::popup_panel_bg(theme))
                .shadow_md()
                .p_4()
                .gap(px(theme.space_2))
                .on_mouse_down(gpui::MouseButton::Left, |_event, _window, cx| {
                    cx.stop_propagation();
                })
                .child(
                    h_flex()
                        .w_full()
                        .items_center()
                        .justify_between()
                        .gap(px(theme.space_2))
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .overflow_hidden()
                                .text_ellipsis()
                                .whitespace_nowrap()
                                .text_sm()
                                .text_color(t.text_primary)
                                .child(file_name),
                        )
                        .child(
                            div()
                                .id("close-image-preview")
                                .debug_selector(|| "image-preview-close".to_string())
                                .role(Role::Button)
                                .aria_label("Close image preview")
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
                                .child(CLOSE_GLYPH)
                                .on_click(cx.listener(|this, _event, _window, cx| {
                                    this.close_image_preview(cx);
                                })),
                        ),
                )
                .child(
                    div()
                        .id("image-preview-large-box")
                        .debug_selector(|| "image-preview-large".to_string())
                        .w(px(img_w))
                        .h(px(img_h))
                        .flex_none()
                        .flex()
                        .items_center()
                        .justify_center()
                        .rounded(px(theme.radius_interactive))
                        .bg(t.surface_base)
                        .child(
                            gpui::img(local_image_source(&path))
                                .max_w(px(img_w))
                                .max_h(px(img_h))
                                .object_fit(ObjectFit::Contain),
                        ),
                ),
        );

    Some(gpui::deferred(overlay).into_any_element())
}
