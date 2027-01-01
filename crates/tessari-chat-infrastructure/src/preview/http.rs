//! Minimal HTTP/1.1 request parsing, confinement checks and file responses.

use std::collections::VecDeque;
use std::fs;
use std::io::{self, Read, Write};
use std::net::{Shutdown, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use super::codec::{mime_for_path, percent_decode_strict};
use super::server::lock_unpoisoned;

pub(crate) const MAX_HEADER_BYTES: usize = 16 * 1024;

pub(crate) struct RootEntry {
    pub token: String,
    pub root: PathBuf,
}

pub(crate) fn handle_connection(
    stream: &mut TcpStream,
    port: u16,
    roots: &Mutex<VecDeque<RootEntry>>,
) {
    let _ = respond(stream, port, roots);
    let _ = stream.flush();
    // Half-close write so clients see FIN and full body instead of RST.
    let _ = stream.shutdown(Shutdown::Write);
}

fn respond(
    stream: &mut TcpStream,
    port: u16,
    roots: &Mutex<VecDeque<RootEntry>>,
) -> io::Result<bool> {
    let head = match read_header_block(stream) {
        Ok(Some(bytes)) => bytes,
        Ok(None) => return Ok(false),
        Err(code) => {
            write_error(stream, code, false)?;
            return Ok(false);
        }
    };
    let text = match std::str::from_utf8(&head) {
        Ok(t) => t,
        Err(_) => {
            write_error(stream, 400, false)?;
            return Ok(false);
        }
    };
    let mut lines = text.split("\r\n");
    let request_line = lines.next().unwrap_or("");
    let mut parts = request_line.split_whitespace();
    let (method, target, version) = (parts.next(), parts.next(), parts.next());
    let (Some(method), Some(target), Some(version)) = (method, target, version) else {
        write_error(stream, 400, false)?;
        return Ok(false);
    };
    if parts.next().is_some() || !version.starts_with("HTTP/1.") || !target.starts_with('/') {
        write_error(stream, 400, false)?;
        return Ok(false);
    }
    if method != "GET" && method != "HEAD" {
        write_error(stream, 405, false)?;
        return Ok(false);
    }
    let is_head = method == "HEAD";

    let mut host_seen = false;
    let mut host_ok = false;
    for line in lines {
        if line.is_empty() {
            continue;
        }
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("host") && !host_seen {
                host_seen = true;
                let h = v.trim().to_ascii_lowercase();
                host_ok = h == format!("127.0.0.1:{port}") || h == format!("localhost:{port}");
            }
        }
    }
    if !host_seen {
        write_error(stream, 400, is_head)?;
        return Ok(true);
    }
    if !host_ok {
        write_error(stream, 403, is_head)?;
        return Ok(true);
    }

    let raw_path = target.split(['?', '#']).next().unwrap_or("/");
    let trimmed = raw_path.trim_start_matches('/');
    let (token_part, rest_part) = match trimmed.split_once('/') {
        Some((t, r)) => (t, r),
        None => (trimmed, ""),
    };
    if token_part.is_empty() {
        write_error(stream, 404, is_head)?;
        return Ok(true);
    }
    let root_dir: Option<PathBuf> = {
        let guard = lock_unpoisoned(roots);
        guard
            .iter()
            .find(|e| e.token == token_part)
            .map(|e| e.root.clone())
    };
    let Some(root_dir) = root_dir else {
        write_error(stream, 404, is_head)?;
        return Ok(true);
    };

    let Some(decoded) = percent_decode_strict(rest_part) else {
        write_error(stream, 400, is_head)?;
        return Ok(true);
    };
    if decoded.contains('\\') {
        write_error(stream, 403, is_head)?;
        return Ok(true);
    }
    let mut rel = PathBuf::new();
    for seg in decoded.split('/') {
        if seg.is_empty() {
            continue;
        }
        // Covers "." and ".." as well as dotfiles (".env", ".git", ...).
        if seg.starts_with('.') {
            write_error(stream, 403, is_head)?;
            return Ok(true);
        }
        rel.push(seg);
    }
    if rel.as_os_str().is_empty() || raw_path.ends_with('/') {
        rel.push("index.html");
    }

    let candidate = root_dir.join(&rel);
    let canon = match fs::canonicalize(&candidate) {
        Ok(p) => p,
        Err(_) => {
            write_error(stream, 404, is_head)?;
            return Ok(true);
        }
    };
    let Ok(rel_canon) = canon.strip_prefix(&root_dir) else {
        write_error(stream, 403, is_head)?;
        return Ok(true);
    };
    if rel_canon.as_os_str().is_empty()
        || rel_canon.components().any(|c| {
            let s = c.as_os_str().to_string_lossy();
            s.starts_with('.') || s == ".."
        })
    {
        write_error(stream, 403, is_head)?;
        return Ok(true);
    }
    let meta = match fs::metadata(&canon) {
        Ok(m) if m.is_file() => m,
        _ => {
            write_error(stream, 404, is_head)?;
            return Ok(true);
        }
    };
    let mut file = match fs::File::open(&canon) {
        Ok(f) => f,
        Err(_) => {
            write_error(stream, 403, is_head)?;
            return Ok(true);
        }
    };
    let headers = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: {}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nReferrer-Policy: no-referrer\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n",
        mime_for_path(Path::new(&canon)),
        meta.len()
    );
    stream.write_all(headers.as_bytes())?;
    if !is_head {
        io::copy(&mut file, stream)?;
    }
    Ok(true)
}

fn read_header_block(stream: &mut TcpStream) -> Result<Option<Vec<u8>>, u16> {
    let mut buf = Vec::with_capacity(2048);
    let mut chunk = [0u8; 1024];
    loop {
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            let end = pos + 4;
            if end > MAX_HEADER_BYTES {
                return Err(431);
            }
            return Ok(Some(buf[..end].to_vec()));
        }
        if buf.len() >= MAX_HEADER_BYTES {
            return Err(431);
        }
        match stream.read(&mut chunk) {
            Ok(0) => return Ok(None),
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
            Err(ref e)
                if e.kind() == io::ErrorKind::TimedOut || e.kind() == io::ErrorKind::WouldBlock =>
            {
                return Ok(None);
            }
            Err(_) => return Err(400),
        }
    }
}

fn write_error(stream: &mut TcpStream, code: u16, is_head: bool) -> io::Result<()> {
    let reason = match code {
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        431 => "Request Header Fields Too Large",
        503 => "Service Unavailable",
        _ => "Error",
    };
    let body = format!("{code} {reason}\n");
    let allow = if code == 405 {
        "Allow: GET, HEAD\r\n"
    } else {
        ""
    };
    let head = format!(
        "HTTP/1.1 {code} {reason}\r\nContent-Type: text/plain; charset=utf-8\r\nContent-Length: {}\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nConnection: close\r\n{allow}\r\n",
        body.len()
    );
    stream.write_all(head.as_bytes())?;
    if !is_head {
        stream.write_all(body.as_bytes())?;
    }
    Ok(())
}

pub(crate) fn write_busy(stream: &mut TcpStream) {
    let _ = write_error(stream, 503, false);
    let _ = stream.flush();
    let _ = stream.shutdown(Shutdown::Write);
}
