//! LSP position encoding negotiation and exact byte-offset math.

use serde_json::Value;

/// Negotiated line position encoding (`utf-8` byte units or `utf-16` code units).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PositionEncoding {
    /// UTF-8 byte offsets within a line.
    Utf8,
    /// UTF-16 code units within a line (LSP default).
    #[default]
    Utf16,
}

impl PositionEncoding {
    /// Wire string per LSP 3.17 (`utf-8` or `utf-16`).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Utf8 => "utf-8",
            Self::Utf16 => "utf-16",
        }
    }
}

/// Reads `capabilities.positionEncoding`; defaults to `utf-16` per spec when omitted.
pub fn parse_position_encoding(capabilities: &Value) -> PositionEncoding {
    match capabilities.get("positionEncoding").and_then(Value::as_str) {
        Some("utf-8") => PositionEncoding::Utf8,
        _ => PositionEncoding::Utf16,
    }
}

fn line_bounds(text: &str, target_line: u32) -> Option<(usize, &str)> {
    let mut cur_line: u32 = 0;
    let mut start: usize = 0;
    for segment in text.split('\n') {
        if cur_line == target_line {
            let content = segment.strip_suffix('\r').unwrap_or(segment);
            return Some((start, content));
        }
        start = start.checked_add(segment.len())?.checked_add(1)?;
        cur_line = cur_line.checked_add(1)?;
    }
    None
}

/// Converts LSP `(line, character)` to exact 0-based UTF-8 byte offset in `text`.
/// Returns `None` for out-of-range line/column or a position inside a surrogate pair
/// or multi-byte UTF-8 character.
pub fn byte_offset_from_position(
    text: &str,
    line: u32,
    character: u32,
    enc: PositionEncoding,
) -> Option<usize> {
    let (line_start, content) = line_bounds(text, line)?;
    let col = usize::try_from(character).ok()?;
    match enc {
        PositionEncoding::Utf8 => {
            if col > content.len() || !content.is_char_boundary(col) {
                return None;
            }
            line_start.checked_add(col)
        }
        PositionEncoding::Utf16 => {
            let mut units: usize = 0;
            for (byte_idx, ch) in content.char_indices() {
                if units == col {
                    return line_start.checked_add(byte_idx);
                }
                units = units.checked_add(ch.len_utf16())?;
                if units > col {
                    return None;
                }
            }
            if units == col {
                return line_start.checked_add(content.len());
            }
            None
        }
    }
}

/// Converts a 0-based UTF-8 byte offset to LSP `(line, character)` in `enc`.
/// Returns `None` when `byte_offset` is not a char boundary or exceeds `text.len()`.
pub fn position_from_byte_offset(
    text: &str,
    byte_offset: usize,
    enc: PositionEncoding,
) -> Option<(u32, u32)> {
    if byte_offset > text.len() || !text.is_char_boundary(byte_offset) {
        return None;
    }
    let prefix = &text[..byte_offset];
    let line_idx = u32::try_from(prefix.bytes().filter(|b| *b == b'\n').count()).ok()?;
    let line_start = prefix.rfind('\n').map(|i| i.saturating_add(1)).unwrap_or(0);
    let rel = &text[line_start..byte_offset];
    let character = match enc {
        PositionEncoding::Utf8 => u32::try_from(rel.len()).ok()?,
        PositionEncoding::Utf16 => u32::try_from(rel.encode_utf16().count()).ok()?,
    };
    Some((line_idx, character))
}

/// Computes 1-based `(line, char_column)` suitable for a human/model diagnostic
/// summary, converting from negotiated `character` units into char columns on
/// `text` with a safe line-start fallback instead of panicking.
pub fn display_line_col(
    text: &str,
    line: u32,
    character: u32,
    enc: PositionEncoding,
) -> (u32, u32) {
    let one_based_line = line.saturating_add(1);
    let Some(off) = byte_offset_from_position(text, line, character, enc) else {
        return (one_based_line, 1);
    };
    let line_start = text[..off]
        .rfind('\n')
        .map(|i| i.saturating_add(1))
        .unwrap_or(0);
    let char_before = text[line_start..off].chars().count();
    (
        one_based_line,
        u32::try_from(char_before)
            .unwrap_or(u32::MAX)
            .saturating_add(1),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    // Probe-verified line from L1 C23: literal starts at byte 35 (utf16 col 26) and ends at byte 47 (utf16 col 33).
    const LINE: &str = "    let привет_мир: u32 = \"мир🚀\";";

    #[test]
    fn negotiated_encoding_parses_and_defaults_to_utf16() {
        assert_eq!(
            parse_position_encoding(&json!({"positionEncoding": "utf-8"})),
            PositionEncoding::Utf8
        );
        assert_eq!(
            parse_position_encoding(&json!({"positionEncoding": "utf-16"})),
            PositionEncoding::Utf16
        );
        assert_eq!(parse_position_encoding(&json!({})), PositionEncoding::Utf16);
        assert_eq!(PositionEncoding::default().as_str(), "utf-16");
        assert_eq!(PositionEncoding::Utf8.as_str(), "utf-8");
    }

    #[test]
    fn literal_span_offsets_match_probe_for_both_encodings() {
        let start_u16 =
            byte_offset_from_position(LINE, 0, 26, PositionEncoding::Utf16).expect("u16 start");
        let end_u16 =
            byte_offset_from_position(LINE, 0, 33, PositionEncoding::Utf16).expect("u16 end");
        assert_eq!(&LINE[start_u16..end_u16], "\"мир🚀\"");

        let start_u8 =
            byte_offset_from_position(LINE, 0, 35, PositionEncoding::Utf8).expect("u8 start");
        let end_u8 =
            byte_offset_from_position(LINE, 0, 47, PositionEncoding::Utf8).expect("u8 end");
        assert_eq!(&LINE[start_u8..end_u8], "\"мир🚀\"");
        assert_eq!((start_u8, end_u8), (35, 47));
        assert_eq!((start_u16, end_u16), (start_u8, end_u8));

        assert_eq!(
            position_from_byte_offset(LINE, 35, PositionEncoding::Utf16),
            Some((0, 26))
        );
        assert_eq!(
            position_from_byte_offset(LINE, 47, PositionEncoding::Utf16),
            Some((0, 33))
        );
        assert_eq!(
            position_from_byte_offset(LINE, 35, PositionEncoding::Utf8),
            Some((0, 35))
        );
        assert_eq!(
            position_from_byte_offset(LINE, 47, PositionEncoding::Utf8),
            Some((0, 47))
        );
    }

    #[test]
    fn surrogate_pair_and_utf8_interior_offsets_are_refused() {
        // Rocket byte offset is 42; its utf-16 range is 30..32 (mid-surrogate col 31).
        let rocket_byte = LINE.find('🚀').expect("rocket present");
        assert_eq!(rocket_byte, 42);
        assert_eq!(
            position_from_byte_offset(LINE, rocket_byte, PositionEncoding::Utf16),
            Some((0, 30))
        );
        assert_eq!(
            byte_offset_from_position(LINE, 0, 31, PositionEncoding::Utf16),
            None,
            "mid-surrogate must be refused"
        );
        assert_eq!(
            byte_offset_from_position(LINE, 0, 37, PositionEncoding::Utf8),
            None
        );
        assert!(
            !LINE.is_char_boundary(37),
            "byte 37 is interior of two-byte Cyrillic char"
        );
        let interior_byte = rocket_byte.saturating_add(1);
        assert_eq!(
            position_from_byte_offset(LINE, interior_byte, PositionEncoding::Utf8),
            None
        );
    }

    #[test]
    fn out_of_range_line_and_col_and_crlf_are_handled() {
        let crlf = "ab\r\ncd\n";
        assert_eq!(
            byte_offset_from_position(crlf, 1, 1, PositionEncoding::Utf8),
            Some(5)
        );
        assert_eq!(
            byte_offset_from_position(crlf, 0, 3, PositionEncoding::Utf8),
            None,
            "CRLF terminator is not in column space"
        );
        assert_eq!(
            byte_offset_from_position(crlf, 5, 0, PositionEncoding::Utf16),
            None
        );
        assert_eq!(
            byte_offset_from_position(crlf, u32::MAX, 0, PositionEncoding::Utf16),
            None
        );
    }

    #[test]
    fn round_trip_differential_property_with_control_arm() {
        let sample = "αβγ😀🚀漢字z\n第二行🎉test\n";
        let mut checked = 0;
        for byte_off in 0..=sample.len() {
            if !sample.is_char_boundary(byte_off) {
                continue;
            }
            for enc in [PositionEncoding::Utf8, PositionEncoding::Utf16] {
                let pos = position_from_byte_offset(sample, byte_off, enc)
                    .expect("valid boundary position");
                let back =
                    byte_offset_from_position(sample, pos.0, pos.1, enc).expect("inverse offset");
                assert_eq!(
                    back, byte_off,
                    "round trip must be identity at byte {byte_off} for {enc:?}"
                );
                checked += 1;
            }
        }
        assert!(checked > 20, "sample must have >20 char boundaries");
        // Control arm: perturbing position column by +1 must NOT reproduce the same offset at an interior position.
        let rocket_b = sample.find('🚀').expect("rocket");
        let pos =
            position_from_byte_offset(sample, rocket_b, PositionEncoding::Utf16).expect("pos");
        assert_ne!(
            byte_offset_from_position(
                sample,
                pos.0,
                pos.1.saturating_add(2),
                PositionEncoding::Utf16
            ),
            Some(rocket_b)
        );
    }

    #[test]
    fn display_line_col_returns_one_based_char_columns() {
        assert_eq!(
            display_line_col(LINE, 0, 26, PositionEncoding::Utf16),
            (1, 27)
        );
        // Position 35 in utf-8 is inside literal; 1-based line stays 1.
        let (l, c) = display_line_col(LINE, 0, 35, PositionEncoding::Utf8);
        assert_eq!(l, 1);
        assert_eq!(
            c,
            u32::try_from(LINE[..35].chars().count())
                .expect("fits u32")
                .saturating_add(1)
        );
        // Unconvertible column falls back to column 1 on requested 1-based line.
        assert_eq!(
            display_line_col(LINE, 2, 5, PositionEncoding::Utf16),
            (3, 1)
        );
    }
}
