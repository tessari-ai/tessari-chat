//! Security and confinement tests for `PreviewServer`.

use std::fs;

use super::tests::{base_token_url, body_of, http_url, raw_http, status_of, TempDir};
use super::PreviewServer;
use std::path::Path;

#[test]
fn rejects_traversal_and_backslash_and_dotfiles_with_exact_403_and_no_leak() {
    let outer = TempDir::new("outer-secret");
    let root = outer.path.join("site");
    fs::create_dir_all(&root).expect("create site dir");
    fs::write(root.join("index.html"), "public ok").expect("write index");
    fs::write(root.join(".env"), "SUPER_SECRET_DOTENV_TOKEN").expect("write .env");
    fs::write(outer.path.join("secret.txt"), "SUPER_SECRET_OUTSIDE_ROOT")
        .expect("write outer secret");
    fs::create_dir_all(root.join("sub")).expect("mkdir sub");

    let server = PreviewServer::start().expect("start preview server");
    let base = base_token_url(&server, &fs::canonicalize(&root).expect("canon site"));

    let cases = [
        (format!("{base}/../secret.txt"), 403u16, "plain dotdot"),
        (format!("{base}/%2e%2e/secret.txt"), 403, "encoded dotdot"),
        (
            format!("{base}/sub/%2E%2E/%2e%2e/secret.txt"),
            403,
            "nested encoded dotdot",
        ),
        (
            format!("{base}/..%2fsecret.txt"),
            403,
            "encoded slash dotdot",
        ),
        (
            format!("{base}/%2e%2e%5csecret.txt"),
            403,
            "backslash traversal",
        ),
        (format!("{base}/.env"), 403, "dotenv dotfile"),
        (format!("{base}/.git/config"), 403, "git dotdir"),
        (format!("{base}/./index.html"), 403, "dot segment"),
    ];
    for (url, expected, label) in cases {
        let resp = http_url(&url, "GET", None);
        assert_eq!(status_of(&resp), Some(expected), "{label} url={url}");
        let body_text = String::from_utf8_lossy(resp.as_slice());
        assert!(
            !body_text.contains("SUPER_SECRET_")
                && !body_text.contains("SUPER_SECRET_DOTENV_TOKEN"),
            "{label} leaked secret bytes: {body_text}"
        );
    }

    // Control arm: the same server serves allowed public files inside root.
    let ok_resp = http_url(&format!("{base}/index.html"), "GET", None);
    assert_eq!(status_of(&ok_resp), Some(200));
}

#[cfg(unix)]
#[test]
fn symlink_escaping_root_is_refused_without_leaking_target() {
    let outer = TempDir::new("symlink-outer");
    let root = outer.path.join("site");
    fs::create_dir_all(&root).expect("create site dir");
    fs::write(root.join("index.html"), "inside").expect("write index");
    fs::write(outer.path.join("secret.txt"), "OUTSIDE_SYMLINK_SECRET").expect("write secret");
    std::os::unix::fs::symlink(outer.path.join("secret.txt"), root.join("leak.html"))
        .expect("create symlink");

    let server = PreviewServer::start().expect("start preview server");
    let base = base_token_url(&server, &fs::canonicalize(&root).expect("canon site"));
    let resp = http_url(&format!("{base}/leak.html"), "GET", None);
    assert_eq!(status_of(&resp), Some(403));
    assert!(!String::from_utf8_lossy(body_of(&resp)).contains("OUTSIDE_SYMLINK_SECRET"));

    // Control arm: symlink pointing inside root is fine or root index still serves.
    let inside = http_url(&format!("{base}/index.html"), "GET", None);
    assert_eq!(status_of(&inside), Some(200));
}

#[test]
fn unknown_token_bad_hex_and_missing_files_are_distinct_and_non_leaking() {
    let dir = TempDir::new("status-codes");
    fs::write(dir.path.join("index.html"), "known").expect("write index");
    let server = PreviewServer::start().expect("start preview server");
    let root = dir.canonical();
    let url = server.url_for_entry(&root, Path::new("index.html"));
    let base = base_token_url(&server, &root);

    let wrong_root = format!(
        "http://{}/deadbeefdeadbeefdeadbeefdeadbeef/index.html",
        server.local_addr()
    );
    let resp_unknown = http_url(&wrong_root, "GET", None);
    assert_eq!(status_of(&resp_unknown), Some(404), "unknown token -> 404");

    let missing = http_url(&format!("{base}/does-not-exist.html"), "GET", None);
    assert_eq!(
        status_of(&missing),
        Some(404),
        "missing file inside allowed root -> 404"
    );

    let bad_pct = http_url(&format!("{base}/bad%ZZname.html"), "GET", None);
    assert_eq!(
        status_of(&bad_pct),
        Some(400),
        "invalid percent-encoding -> 400"
    );

    let valid = http_url(&url, "GET", None);
    assert_eq!(
        status_of(&valid),
        Some(200),
        "valid URL -> 200 (control arm)"
    );
    assert_eq!(super::tests::body_of(&valid), b"known");
}

#[test]
fn host_header_allowlist_blocks_dns_rebinding_and_wrong_method_blocked() {
    let dir = TempDir::new("host-method");
    fs::write(dir.path.join("index.html"), "host-safe").expect("write index");
    let server = PreviewServer::start().expect("start preview server");
    let url = server.url_for_entry(&dir.canonical(), Path::new("index.html"));

    let evil_host = http_url(&url, "GET", Some("evil.example.com"));
    assert_eq!(status_of(&evil_host), Some(403), "foreign Host -> 403");

    let wrong_port_host = http_url(&url, "GET", Some("127.0.0.1:1"));
    assert_eq!(
        status_of(&wrong_port_host),
        Some(403),
        "wrong Host port -> 403"
    );

    let local_host = http_url(
        &url,
        "GET",
        Some(&format!("localhost:{}", server.local_addr().port())),
    );
    assert_eq!(
        status_of(&local_host),
        Some(200),
        "localhost:<port> Host allowed"
    );

    let post = http_url(&url, "POST", None);
    assert_eq!(status_of(&post), Some(405), "POST -> 405");

    let del = http_url(&url, "DELETE", None);
    assert_eq!(status_of(&del), Some(405), "DELETE -> 405");

    let get = http_url(&url, "GET", None);
    assert_eq!(status_of(&get), Some(200), "GET still 200");
}

#[test]
fn oversized_headers_and_malformed_request_line_are_refused_with_exact_codes() {
    let dir = TempDir::new("oversized");
    fs::write(dir.path.join("index.html"), "small").expect("write index");
    let server = PreviewServer::start().expect("start preview server");
    let addr = server.local_addr();
    let url = server.url_for_entry(&dir.canonical(), Path::new("index.html"));
    let rest = url
        .strip_prefix(&format!("http://{addr}"))
        .expect("strip origin");

    let pad = "a".repeat(20 * 1024);
    let big = format!("GET {rest} HTTP/1.1\r\nHost: {addr}\r\nX-Pad: {pad}\r\n\r\n");
    let resp_big = raw_http(addr, big.as_bytes()).expect("oversized request completes");
    assert_eq!(status_of(&resp_big), Some(431), "headers > 16 KiB -> 431");

    let malformed = format!("NONSENSE\r\nHost: {addr}\r\n\r\n");
    let resp_bad = raw_http(addr, malformed.as_bytes()).expect("malformed request completes");
    assert_eq!(
        status_of(&resp_bad),
        Some(400),
        "malformed request line -> 400"
    );

    let ok = http_url(&url, "GET", None);
    assert_eq!(
        status_of(&ok),
        Some(200),
        "subsequent valid request still works"
    );
}
