//! Native webview bridge module: platform bridge + typed frame rectangle.

#[cfg(target_os = "macos")]
mod macos;
#[cfg(not(target_os = "macos"))]
mod stub;

/// One-shot native webview command executed when native host syncs.
#[doc(hidden)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NativePreviewCommand {
    Load(String),
    Back,
    Forward,
    Reload,
}

/// Rectangle in host coordinates (`x`/`y_from_top` measured from host top-left).
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NativePreviewRect {
    pub x: f64,
    pub y_from_top: f64,
    pub w: f64,
    pub h: f64,
}

#[cfg(target_os = "macos")]
pub use macos::NativePreviewWebView;
#[cfg(not(target_os = "macos"))]
pub use stub::NativePreviewWebView;
