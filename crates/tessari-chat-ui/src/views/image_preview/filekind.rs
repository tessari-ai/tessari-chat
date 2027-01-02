//! Deterministic attachment file-type classification, monochrome SVG icon stem and badge (`C04`).

use std::path::Path;

/// Typed category for attachment chip icon routing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AttachmentTypeKind {
    /// Image thumbnail viewer category.
    Image,
    /// Plain text file.
    Text,
    /// PDF document.
    Pdf,
    /// Markdown document.
    Markdown,
    /// Office word-processing document.
    Document,
    /// Archive/compressed bundle.
    Archive,
    /// Structured data or tabular file (`json`, `csv`, etc.).
    Data,
    /// Audio track.
    Audio,
    /// Video clip.
    Video,
    /// Source code or script.
    Code,
    /// Fallback file details category.
    Other,
}

/// Icon stem from the shared monochrome SVG pack, uppercase badge and image flag.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct AttachmentTypeInfo {
    /// Typed category.
    pub(crate) kind: AttachmentTypeKind,
    /// Monochrome Outline SVG stem in `tool_icons::icon_bytes`.
    pub(crate) icon_stem: &'static str,
    /// Uppercase extension badge (`"PDF"`, `"TXT"`, `"FILE"` fallback).
    pub(crate) badge: String,
    /// Whether this path is rendered as image thumbnail.
    pub(crate) is_image: bool,
}

/// Maps path extension (case-insensitive) to deterministic icon stem and uppercase badge.
pub(crate) fn attachment_type_icon_for_path(path: &Path) -> AttachmentTypeInfo {
    use AttachmentTypeKind::*;
    let ext = path
        .extension()
        .map(|s| s.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    let badge = if ext.is_empty() {
        "FILE".to_string()
    } else {
        ext.to_ascii_uppercase()
    };
    let (kind, icon_stem, is_image) = match ext.as_str() {
        "png" | "jpg" | "jpeg" | "gif" | "webp" => (Image, "image", true),
        "txt" => (Text, "notebook", false),
        "pdf" => (Pdf, "book", false),
        "md" | "markdown" => (Markdown, "notebook", false),
        "doc" | "docx" => (Document, "report-findings", false),
        "zip" | "tar" | "gz" | "tgz" | "bz2" | "xz" | "rar" | "7z" => (Archive, "zip", false),
        "json" | "csv" | "tsv" | "xml" | "yaml" | "yml" | "toml" => (Data, "table", false),
        "mp3" | "wav" | "m4a" | "flac" | "ogg" | "aac" => (Audio, "music", false),
        "mp4" | "mov" | "webm" | "mkv" | "avi" | "m4v" => (Video, "video", false),
        "rs" | "py" | "js" | "jsx" | "ts" | "tsx" | "c" | "h" | "cpp" | "hpp" | "cc" | "go"
        | "java" | "rb" | "swift" | "kt" | "sh" | "bash" | "zsh" | "css" | "html" | "htm"
        | "sql" | "php" | "lua" | "zig" | "vue" | "svelte" => (Code, "terminal", false),
        _ => (Other, "tool", false),
    };
    AttachmentTypeInfo {
        kind,
        icon_stem,
        badge,
        is_image,
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attachment_type_icon_mapping_covers_common_and_unknown_extensions() {
        use AttachmentTypeKind::*;
        let cases = [
            ("pic.png", Image, "image", "PNG", true),
            ("photo.JPG", Image, "image", "JPG", true),
            ("notes.txt", Text, "notebook", "TXT", false),
            ("doc.pdf", Pdf, "book", "PDF", false),
            ("readme.md", Markdown, "notebook", "MD", false),
            ("paper.docx", Document, "report-findings", "DOCX", false),
            ("bundle.zip", Archive, "zip", "ZIP", false),
            ("archive.tar.gz", Archive, "zip", "GZ", false),
            ("data.json", Data, "table", "JSON", false),
            ("rows.csv", Data, "table", "CSV", false),
            ("song.mp3", Audio, "music", "MP3", false),
            ("sound.wav", Audio, "music", "WAV", false),
            ("clip.mp4", Video, "video", "MP4", false),
            ("movie.mov", Video, "video", "MOV", false),
            ("main.rs", Code, "terminal", "RS", false),
            ("mod.ts", Code, "terminal", "TS", false),
            ("page.html", Code, "terminal", "HTML", false),
            ("blob.unknownext", Other, "tool", "UNKNOWNEXT", false),
            ("no_extension", Other, "tool", "FILE", false),
        ];
        for (file_name, kind, stem, badge, is_img) in cases {
            let got = attachment_type_icon_for_path(Path::new(file_name));
            assert_eq!(
                got.kind, kind,
                "attachment_type_icon_for_path kind mismatch for {file_name}: {got:?}"
            );
            assert_eq!(
                got.icon_stem, stem,
                "attachment_type_icon_for_path icon_stem mismatch for {file_name}: {got:?}"
            );
            assert_eq!(
                got.badge, badge,
                "attachment_type_icon_for_path uppercase badge mismatch for {file_name}: {got:?}"
            );
            assert_eq!(
                got.is_image, is_img,
                "attachment_type_icon_for_path is_image mismatch for {file_name}: {got:?}"
            );
            assert!(
                !crate::tool_icons::icon_bytes(got.icon_stem).is_empty(),
                "icon_bytes must be non-empty for mapped icon stem of {file_name}"
            );
            if got.kind != Other {
                assert_ne!(
                    crate::tool_icons::icon_bytes(got.icon_stem),
                    crate::tool_icons::icon_bytes("tool"),
                    "non-fallback category must use specific monochrome SVG icon not fallback tool.svg for {file_name}"
                );
            }
        }
    }
}
