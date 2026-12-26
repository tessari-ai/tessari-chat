//! Preloaded per-turn attachment content prepared off the async runtime.

/// One user-attached path prepared once per user turn (never re-read from disk
/// on subsequent tool rounds). Pixel and text payloads are bounded by the
/// loader; `detail` carries human-readable size/kind/truncation/skip info.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedAttachment {
    /// Original attachment path as persisted on the user message.
    pub path: String,
    /// Validated `data:<mime>;base64,...` URL for a supported image.
    pub image_data_url: Option<String>,
    /// Image MIME type (`image/png`, `image/jpeg`, `image/webp`, `image/gif`).
    pub mime_type: Option<String>,
    /// Bounded UTF-8 file text for non-image text attachments.
    pub text_content: Option<String>,
    /// Human-readable detail (dimensions/size, truncation or skip reason).
    pub detail: String,
}
