//! Path-to-`file://` URI encoding without external crates.

use std::path::Path;

use super::error::{LspError, LspResult};

/// Converts an absolute filesystem path to a `file://` URI using RFC 3986
/// percent-encoding (unreserved characters and `/` stay literal).
pub fn path_to_file_uri(path: &Path) -> LspResult<String> {
    if !path.is_absolute() {
        return Err(LspError::Protocol(format!(
            "file URI requires absolute path, got {}",
            path.display()
        )));
    }
    #[cfg(unix)]
    let bytes: &[u8] = {
        use std::os::unix::ffi::OsStrExt;
        path.as_os_str().as_bytes()
    };
    #[cfg(not(unix))]
    let owned = path.to_string_lossy().into_owned();
    #[cfg(not(unix))]
    let bytes: &[u8] = owned.as_bytes();

    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut out = String::with_capacity(bytes.len().saturating_add(16));
    out.push_str("file://");
    for &b in bytes {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_' | b'~' | b'/') {
            out.push(char::from(b));
        } else {
            out.push('%');
            out.push(char::from(HEX[usize::from(b >> 4)]));
            out.push(char::from(HEX[usize::from(b & 0x0f)]));
        }
    }
    Ok(out)
}

/// Short last-component label for `workspaceFolders[].name`.
pub fn path_basename_label(path: &Path) -> String {
    path.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn encodes_spaces_percent_hash_question_and_cyrillic() {
        let uri = path_to_file_uri(Path::new("/tmp/мой проект/a%b#c?d.rs")).expect("absolute uri");
        assert_eq!(
            uri,
            "file:///tmp/%D0%BC%D0%BE%D0%B9%20%D0%BF%D1%80%D0%BE%D0%B5%D0%BA%D1%82/a%25b%23c%3Fd.rs"
        );
    }

    #[test]
    fn unreserved_and_slashes_stay_literal() {
        let uri = path_to_file_uri(Path::new("/opt/src/lib-file_test.rs")).expect("uri");
        assert_eq!(uri, "file:///opt/src/lib-file_test.rs");
    }

    #[test]
    fn relative_path_is_refused() {
        assert!(path_to_file_uri(Path::new("src/lib.rs")).is_err());
    }

    #[test]
    fn basename_label_uses_last_component() {
        assert_eq!(path_basename_label(&PathBuf::from("/tmp/myproj")), "myproj");
        assert_eq!(path_basename_label(&PathBuf::from("/")), "");
    }
}
