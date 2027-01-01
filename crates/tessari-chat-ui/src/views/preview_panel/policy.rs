//! Pure URL, auto-preview parsing and panel width policy (no GUI dependencies).

use std::path::Path;

const DANGEROUS_SCHEMES: &[&str] = &[
    "javascript",
    "vbscript",
    "data",
    "file",
    "blob",
    "about",
    "mailto",
    "ftp",
    "ws",
    "wss",
    "tel",
    "sms",
    "chrome",
    "chrome-extension",
    "moz-extension",
    "view-source",
    "jar",
];

fn is_valid_scheme_token(token: &str) -> bool {
    let mut chars = token.chars();
    match chars.next() {
        Some(c) if c.is_ascii_alphabetic() => {}
        _ => return false,
    }
    chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'))
}

fn valid_port(text: &str) -> bool {
    !text.is_empty()
        && text.bytes().all(|b| b.is_ascii_digit())
        && text.parse::<u16>().map(|p| p >= 1).unwrap_or(false)
}

fn is_loopback_host(host: &str) -> bool {
    let bare = host.trim_start_matches('[').trim_end_matches(']');
    host.eq_ignore_ascii_case("localhost") || bare == "::1" || bare.starts_with("127.")
}

fn host_from_authority(authority: &str) -> Option<&str> {
    if authority.is_empty() || authority.contains('@') {
        return None;
    }
    if authority.starts_with('[') {
        let close = authority.find(']')?;
        let host = &authority[1..close];
        if host.is_empty()
            || !host
                .bytes()
                .all(|b| b.is_ascii_hexdigit() || b == b':' || b == b'%')
        {
            return None;
        }
        let tail = &authority[close + 1..];
        if !tail.is_empty() {
            let port = tail.strip_prefix(':')?;
            if !valid_port(port) {
                return None;
            }
        }
        return Some(&authority[..close + 1]);
    }
    let (host, port_opt) = match authority.rsplit_once(':') {
        Some((h, p)) => (h, Some(p)),
        None => (authority, None),
    };
    if host.is_empty()
        || !host
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))
    {
        return None;
    }
    if let Some(p) = port_opt {
        if !valid_port(p) {
            return None;
        }
    }
    Some(host)
}

fn authority_bounds(rest_after_scheme: &str) -> &str {
    let end = rest_after_scheme
        .find(['/', '?', '#'])
        .unwrap_or(rest_after_scheme.len());
    &rest_after_scheme[..end]
}

/// Normalizes a user-entered address to `http` or `https` URL (loopback http default).
/// Rejects `file:`, `javascript:`, `data:`, `blob:` and every non-http(s) scheme,
/// embedded credentials (`user:pass@`), whitespace/control characters and bad ports.
pub fn normalize_preview_url(input: &str) -> Result<String, String> {
    let s = input.trim();
    if s.is_empty() {
        return Err("Enter a URL such as http://localhost:3000 or https://example.com".to_string());
    }
    if s.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return Err("URL must not contain spaces or control characters".to_string());
    }

    if let Some((colon_prefix, _)) = s.split_once(':') {
        let lp = colon_prefix.to_ascii_lowercase();
        if DANGEROUS_SCHEMES.contains(&lp.as_str()) {
            return Err("Only http:// and https:// URLs can open in Preview".to_string());
        }
        // Colon before first slash indicates a scheme unless it is host:port.
        let colon_idx = s.find(':').unwrap_or(s.len());
        let first_slash = s.find('/').unwrap_or(s.len());
        if colon_idx < first_slash {
            let prefix = &s[..colon_idx];
            if is_valid_scheme_token(prefix) {
                let after = &s[colon_idx + 1..];
                let port_part = after.split(['/', '?', '#']).next().unwrap_or("");
                let host_port_form = valid_port(port_part)
                    && prefix
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'));
                if !host_port_form {
                    if prefix.eq_ignore_ascii_case("localhost") || prefix.starts_with("127.") {
                        return Err(format!(
                            "Invalid port in URL ({port_part}): expected a port from 1 to 65535"
                        ));
                    }
                    let lower = prefix.to_ascii_lowercase();
                    if lower != "http" && lower != "https" {
                        return Err(format!(
                            "Unsupported URL scheme '{prefix}': only http and https are allowed"
                        ));
                    }
                    if !after.starts_with("//") {
                        return Err("Use full http:// or https:// URL".to_string());
                    }
                }
            }
        }
    }

    let normalized = if s.contains("://") {
        let scheme_end = s.find("://").unwrap_or(0);
        let scheme = &s[..scheme_end];
        let lower = scheme.to_ascii_lowercase();
        if (lower != "http" && lower != "https") || !is_valid_scheme_token(scheme) {
            return Err("Only http:// and https:// URLs can open in Preview".to_string());
        }
        format!("{lower}://{}", &s[scheme_end + 3..])
    } else {
        let default_scheme = match s.find(':') {
            Some(p) if s[..p].contains('[') || s.starts_with('[') => "http",
            _ => {
                let authority_guess = authority_bounds(s);
                let host = host_from_authority(authority_guess).unwrap_or(authority_guess);
                if is_loopback_host(host) {
                    "http"
                } else {
                    "https"
                }
            }
        };
        if s.starts_with('[') {
            format!("{default_scheme}://{s}")
        } else if let Some(p) = s.find(':') {
            let before = &s[..p];
            let after = &s[p + 1..];
            let port_part = after.split(['/', '?', '#']).next().unwrap_or("");
            if !before.contains('/') && valid_port(port_part) {
                let scheme = if is_loopback_host(before) {
                    "http"
                } else {
                    "https"
                };
                format!("{scheme}://{s}")
            } else {
                format!("{default_scheme}://{s}")
            }
        } else {
            format!("{default_scheme}://{s}")
        }
    };

    let rest = normalized
        .strip_prefix("http://")
        .or_else(|| normalized.strip_prefix("https://"))
        .ok_or_else(|| "Only http:// and https:// URLs can open in Preview".to_string())?;
    let authority = authority_bounds(rest);
    host_from_authority(authority).ok_or_else(|| {
        "Invalid host or port in URL (embedded credentials are not allowed)".to_string()
    })?;
    Ok(normalized)
}

/// Extracts `.html` / `.htm` paths from `present` tool output lines (`Presented <path>`).
pub fn presented_html_paths_from_output(output: &str) -> Vec<String> {
    let mut found: Vec<String> = Vec::new();
    for line in output.lines() {
        let Some(path_part) = line.trim().strip_prefix("Presented ") else {
            continue;
        };
        let candidate = path_part.trim();
        if candidate.is_empty() {
            continue;
        }
        let is_html = Path::new(candidate)
            .extension()
            .and_then(|ext| ext.to_str())
            .map(|ext| ext.eq_ignore_ascii_case("html") || ext.eq_ignore_ascii_case("htm"))
            .unwrap_or(false);
        if !is_html || found.iter().any(|existing| existing == candidate) {
            continue;
        }
        found.push(candidate.to_string());
        if found.len() >= 8 {
            break;
        }
    }
    found
}

/// Effective `push` track width for the preview panel so the chat keeps room.
pub fn effective_preview_width(viewport_w: f32, preferred_w: f32) -> f32 {
    if !viewport_w.is_finite() || viewport_w <= 0.0 {
        return 0.0;
    }
    let pref_raw = if preferred_w.is_finite() {
        preferred_w
    } else {
        440.0
    };
    let pref = pref_raw.clamp(280.0, 620.0);
    let max_pct = viewport_w * 0.6;
    let max_for_chat = (viewport_w - 240.0).max(200.0);
    pref.min(max_pct).min(max_for_chat)
}
