//! Media Studio monochrome outline icon stems (`R-003` single outline SVG family).

#[cfg(test)]
const NEW_ICON_STEMS: [&str; 16] = [
    "archive", "clock", "download", "film", "link", "mic", "music", "pin", "play", "sparkles",
    "stop", "trash", "upload", "video", "waveform", "zip",
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sixteen_new_media_svgs_are_valid_monochrome_outlines() {
        assert_eq!(NEW_ICON_STEMS.len(), 16);
        let mut sorted = NEW_ICON_STEMS.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), 16);
        for stem in NEW_ICON_STEMS {
            let bytes = crate::tool_icons::icon_bytes(stem);
            let text = std::str::from_utf8(bytes).expect("utf8 svg");
            assert!(text.starts_with("<svg"), "{stem} starts with svg tag");
            for needle in [
                r#"viewBox="0 0 24 24""#,
                r#"stroke="currentColor""#,
                r#"stroke-width="1.5""#,
                r#"fill="none""#,
                r#"stroke-linecap="round""#,
                r#"stroke-linejoin="round""#,
            ] {
                assert!(text.contains(needle), "{stem} missing {needle}");
            }
            assert!(!text.contains('#'), "{stem} no hex colors");
            let open_tag = text.split('>').next().unwrap_or("");
            assert!(!open_tag.contains(" width=") && !open_tag.contains(" height="));
        }
    }
}
