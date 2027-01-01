//! Non-macOS stub for native preview webview (`is_available()` = false; UI offers external browser).

use std::ffi::c_void;

use gpui::{Bounds, Pixels, Window};

use super::{NativePreviewCommand, NativePreviewRect};

#[doc(hidden)]
pub struct NativePreviewWebView;

impl Default for NativePreviewWebView {
    fn default() -> Self {
        Self::new()
    }
}

impl NativePreviewWebView {
    pub fn new() -> Self {
        Self
    }

    pub fn is_available() -> bool {
        false
    }

    pub fn sync(
        &mut self,
        _window: &mut Window,
        _bounds: Bounds<Pixels>,
        _visible: bool,
        _command: Option<NativePreviewCommand>,
    ) {
    }

    pub fn hide(&mut self) {}

    pub fn current_url(&self) -> Option<String> {
        None
    }

    pub fn page_title(&self) -> Option<String> {
        None
    }

    /// Non-macOS no-op placeholder matching the macOS E2E harness signature.
    ///
    /// # Safety
    /// No-op on non-macOS targets; pointer is never dereferenced.
    // SAFETY: non-macOS no-op body; `host_ns_view` is never dereferenced.
    pub unsafe fn sync_in_native_view(
        &mut self,
        _host_ns_view: *mut c_void,
        _rect: NativePreviewRect,
        _visible: bool,
        _command: Option<NativePreviewCommand>,
    ) {
    }

    pub fn native_view_ptr(&self) -> Option<*mut c_void> {
        None
    }
}
