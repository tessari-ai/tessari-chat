//! LSP base protocol `Content-Length` framing with strict byte caps.

use super::error::{LspError, LspResult};

/// Maximum header block size (64 KiB, matching LSP stdio framing hygiene).
pub const MAX_HEADER_BYTES: usize = 65_536;
/// Maximum JSON body size (16 MiB).
pub const MAX_BODY_BYTES: usize = 16 * 1024 * 1024;

/// Encodes one JSON body into an LSP `Content-Length` frame. Length counts bytes.
pub fn encode_frame(body: &[u8]) -> Vec<u8> {
    let header = format!("Content-Length: {}\r\n\r\n", body.len());
    let mut out = Vec::with_capacity(header.len().saturating_add(body.len()));
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(body);
    out
}

/// Incremental frame decoder for arbitrary pipe chunk boundaries.
#[derive(Debug, Default)]
pub struct FrameDecoder {
    buf: Vec<u8>,
}

impl FrameDecoder {
    /// Creates an empty decoder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends newly read bytes from stdout.
    pub fn push(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }

    /// Extracts the next complete frame body, or `Ok(None)` when incomplete.
    pub fn next_frame(&mut self) -> LspResult<Option<Vec<u8>>> {
        const SEP: &[u8] = b"\r\n\r\n";
        let Some(header_end) = self.buf.windows(SEP.len()).position(|w| w == SEP) else {
            if self.buf.len() > MAX_HEADER_BYTES {
                self.buf.clear();
                return Err(LspError::Framing(
                    "header block exceeds 64 KiB cap".to_string(),
                ));
            }
            return Ok(None);
        };
        if header_end > MAX_HEADER_BYTES {
            self.buf.clear();
            return Err(LspError::Framing(
                "header block exceeds 64 KiB cap".to_string(),
            ));
        }
        let header_bytes = &self.buf[..header_end];
        if !header_bytes.is_ascii() {
            self.buf.clear();
            return Err(LspError::Framing("header block must be ASCII".to_string()));
        }
        let header_str = std::str::from_utf8(header_bytes)
            .map_err(|_| LspError::Framing("header block is not valid UTF-8".to_string()))?;
        let mut content_length: Option<usize> = None;
        for line in header_str.split("\r\n") {
            if line.is_empty() {
                continue;
            }
            let Some((name, raw_val)) = line.split_once(':') else {
                self.buf.clear();
                return Err(LspError::Framing(
                    "malformed header line without colon".to_string(),
                ));
            };
            if name.trim().eq_ignore_ascii_case("Content-Length") {
                let val = raw_val.trim();
                if val.is_empty() || !val.bytes().all(|b| b.is_ascii_digit()) {
                    self.buf.clear();
                    return Err(LspError::Framing(
                        "Content-Length must be ASCII digits".to_string(),
                    ));
                }
                let parsed = val
                    .parse::<u64>()
                    .ok()
                    .and_then(|v| usize::try_from(v).ok())
                    .ok_or_else(|| {
                        LspError::Framing("Content-Length integer overflow".to_string())
                    })?;
                if parsed > MAX_BODY_BYTES {
                    self.buf.clear();
                    return Err(LspError::Framing("body exceeds 16 MiB cap".to_string()));
                }
                content_length = Some(parsed);
            }
        }
        let Some(len) = content_length else {
            self.buf.clear();
            return Err(LspError::Framing(
                "Content-Length header missing".to_string(),
            ));
        };
        let body_start = header_end.saturating_add(SEP.len());
        let total = body_start.saturating_add(len);
        if self.buf.len() < total {
            return Ok(None);
        }
        let body = self.buf[body_start..total].to_vec();
        self.buf.drain(..total);
        Ok(Some(body))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_frame_counts_utf8_bytes_not_chars() {
        let body = "{\"msg\":\"мир🚀\"}".as_bytes();
        let frame = encode_frame(body);
        let header = format!("Content-Length: {}\r\n\r\n", body.len());
        let mut expected = header.into_bytes();
        expected.extend_from_slice(body);
        assert_eq!(
            frame, expected,
            "frame header must declare exact byte length"
        );
        assert_ne!(
            frame.len(),
            std::str::from_utf8(body).expect("utf8").chars().count()
        );
    }

    #[test]
    fn decoder_handles_one_byte_fragmentation_and_multiple_frames() {
        let first = "{\"id\":1,\"text\":\"привет\"}".as_bytes();
        let second = "{\"id\":2,\"emoji\":\"🚀✨\"}".as_bytes();
        let mut stream = encode_frame(first);
        stream.extend_from_slice(&encode_frame(second));
        let mut dec = FrameDecoder::new();
        let mut got = Vec::new();
        for b in &stream {
            dec.push(std::slice::from_ref(b));
            while let Some(f) = dec.next_frame().expect("frame decode ok") {
                got.push(f);
            }
        }
        assert_eq!(got, vec![first.to_vec(), second.to_vec()]);
    }

    #[test]
    fn decoder_accepts_case_insensitive_content_length_and_ignores_extra_headers() {
        let body = b"{}";
        let mut raw = format!(
            "content-type: application/vscode-jsonrpc; charset=utf-8\r\nContent-Length: {}\r\n\r\n",
            body.len()
        )
        .into_bytes();
        raw.extend_from_slice(body);
        let mut dec = FrameDecoder::new();
        dec.push(&raw);
        assert_eq!(dec.next_frame().expect("decode"), Some(body.to_vec()));
        assert_eq!(dec.next_frame().expect("empty"), None);
    }

    #[test]
    fn decoder_rejects_oversized_header_before_body_arrives() {
        let mut dec = FrameDecoder::new();
        let junk = format!("X-Pad: {}\r\n", "a".repeat(MAX_HEADER_BYTES + 16));
        dec.push(junk.as_bytes());
        assert!(dec.next_frame().is_err(), "header cap exceeded must error");
    }

    #[test]
    fn decoder_rejects_body_length_above_cap_before_body_arrives() {
        let mut dec = FrameDecoder::new();
        let header = format!("Content-Length: {}\r\n\r\n", MAX_BODY_BYTES + 1);
        dec.push(header.as_bytes());
        assert!(
            dec.next_frame().is_err(),
            "body cap must be checked before buffering body"
        );
    }

    #[test]
    fn decoder_rejects_missing_or_non_digit_content_length() {
        let mut missing = FrameDecoder::new();
        missing.push(b"Content-Type: application/json\r\n\r\n{}");
        assert!(
            missing.next_frame().is_err(),
            "missing Content-Length must fail"
        );

        let mut non_digit = FrameDecoder::new();
        non_digit.push(b"Content-Length: 12abc\r\n\r\n{}");
        assert!(
            non_digit.next_frame().is_err(),
            "non-digit Content-Length must fail"
        );

        let mut negative = FrameDecoder::new();
        negative.push(b"Content-Length: -4\r\n\r\n");
        assert!(
            negative.next_frame().is_err(),
            "negative Content-Length must fail"
        );
    }
}
