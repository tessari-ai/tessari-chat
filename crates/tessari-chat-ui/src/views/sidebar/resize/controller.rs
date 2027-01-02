//! `RootView` methods for sidebar width/resize (`C18`).

use super::state::{drag_width_for_pointer, SidebarDragSession, SIDEBAR_WIDTH_STEP_PX};
use crate::app_settings::{clamp_sidebar_width_bounds, SIDEBAR_DEFAULT_PX};
use gpui::{Context, Window};

impl crate::views::RootView {
    pub(crate) fn sidebar_width_px(&self) -> f32 {
        self.sidebar_width_px
    }

    pub(crate) fn sidebar_drag_active(&self) -> bool {
        self.sidebar_drag.is_some()
    }

    pub(crate) fn begin_sidebar_drag(
        &mut self,
        start_x_px: f32,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.sidebar_drag = Some(SidebarDragSession {
            start_x_px,
            start_width_px: self.sidebar_width_px,
        });
        self.sidebar_width_menu_open = false;
        let fh = self.sidebar_handle_focus.clone();
        fh.focus(window, cx);
        cx.notify();
    }

    pub(crate) fn preview_sidebar_drag(&mut self, pointer_x_px: f32, cx: &mut Context<Self>) {
        if let Some(drag) = self.sidebar_drag {
            let next = drag_width_for_pointer(drag.start_width_px, pointer_x_px - drag.start_x_px);
            if (next - self.sidebar_width_px).abs() > f32::EPSILON {
                self.sidebar_width_px = next;
                cx.notify();
            }
        }
    }

    pub(crate) fn end_sidebar_drag(
        &mut self,
        pointer_x_px: Option<f32>,
        commit: bool,
        cx: &mut Context<Self>,
    ) {
        if !commit {
            self.cancel_sidebar_drag(cx);
            return;
        }
        if let Some(drag) = self.sidebar_drag.take() {
            let target = pointer_x_px.map_or(self.sidebar_width_px, |px_x| {
                drag_width_for_pointer(drag.start_width_px, px_x - drag.start_x_px)
            });
            self.commit_sidebar_width_value(target, cx);
        }
    }

    pub(crate) fn cancel_sidebar_drag(&mut self, cx: &mut Context<Self>) {
        if let Some(drag) = self.sidebar_drag.take() {
            self.sidebar_width_px = drag.start_width_px;
            cx.notify();
        }
    }

    pub(crate) fn commit_sidebar_width_value(&mut self, width_px: f32, cx: &mut Context<Self>) {
        let clamped = clamp_sidebar_width_bounds(width_px);
        self.sidebar_width_px = clamped;
        self.state.app_settings.appearance.sidebar_width_px = clamped;
        let settings = self.state.app_settings.clone();
        self.persist_app_settings_to_store(&settings, cx);
        cx.notify();
    }

    pub(crate) fn reset_sidebar_width_default(&mut self, cx: &mut Context<Self>) {
        self.sidebar_drag = None;
        self.commit_sidebar_width_value(SIDEBAR_DEFAULT_PX, cx);
    }

    pub(crate) fn handle_resize_key(
        &mut self,
        key: &str,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) -> bool {
        match key {
            "left" => {
                self.commit_sidebar_width_value(self.sidebar_width_px - SIDEBAR_WIDTH_STEP_PX, cx);
                true
            }
            "right" => {
                self.commit_sidebar_width_value(self.sidebar_width_px + SIDEBAR_WIDTH_STEP_PX, cx);
                true
            }
            "escape" if self.sidebar_width_menu_open => {
                self.sidebar_width_menu_open = false;
                cx.notify();
                true
            }
            "escape" if self.sidebar_drag_active() => {
                self.cancel_sidebar_drag(cx);
                true
            }
            "enter" => {
                self.sidebar_width_menu_open = !self.sidebar_width_menu_open;
                cx.notify();
                true
            }
            _ => false,
        }
    }
}
