//! Unit tests for preview policy and main panel interaction window tests.

use gpui::{Focusable, TestAppContext};

use super::policy::{
    effective_preview_width, normalize_preview_url, presented_html_paths_from_output,
};
use super::support::{
    bounds_opt, click_selector, draw_now, mount_preview, require_bounds, right_of, width_of,
};

#[test]
fn url_policy_accepts_http_https_and_loopback_defaults() {
    let ok_cases = [
        ("http://localhost:3000", "http://localhost:3000"),
        (
            "https://example.com/game.html",
            "https://example.com/game.html",
        ),
        (
            "http://127.0.0.1:8080/index.html?a=1#top",
            "http://127.0.0.1:8080/index.html?a=1#top",
        ),
        ("localhost:5173", "http://localhost:5173"),
        (
            "localhost:5173/game.html",
            "http://localhost:5173/game.html",
        ),
        ("127.0.0.1:8080", "http://127.0.0.1:8080"),
        ("  http://127.0.0.1:3000/  ", "http://127.0.0.1:3000/"),
        ("example.com/site", "https://example.com/site"),
        ("https://[::1]:3000/x", "https://[::1]:3000/x"),
        ("[::1]:3000", "http://[::1]:3000"),
    ];
    for (input, expected) in ok_cases {
        assert_eq!(
            normalize_preview_url(input).as_deref(),
            Ok(expected),
            "input={input}"
        );
    }
}

#[test]
fn url_policy_rejects_dangerous_schemes_credentials_spaces_and_invalid_urls() {
    let bad_inputs = [
        "file:///etc/passwd",
        "file:///Users/x/site/index.html",
        "javascript:alert(1)",
        "javascript:1",
        "JaVaScRiPt:alert(1)",
        "data:text/html,<script>alert(1)</script>",
        "blob:http://localhost/123",
        "about:blank",
        "ftp://example.com/a",
        "vbscript:msgbox(1)",
        "mailto:a@b.c",
        "http://user:pass@localhost:3000",
        "https://user@example.com",
        "http://user%40x:pass@127.0.0.1:8080",
        "http://local host:3000",
        "java\nscript:alert(1)",
        "java\tscript:alert(1)",
        "",
        "   ",
        "http://",
        "http:///path",
        "https://",
        "localhost:99999",
        "localhost:0",
        "http://example.com:badport",
    ];
    for input in bad_inputs {
        let result = normalize_preview_url(input);
        assert!(
            result.is_err(),
            "expected refusal for {input:?}, got {result:?}"
        );
        if let Err(msg) = result {
            assert!(
                !msg.is_empty(),
                "error message must be non-empty for {input:?}"
            );
        }
    }
}

#[test]
fn present_output_parser_extracts_only_html_paths_deduped_and_bounded() {
    let output = "Presented /tmp/game/index.html\n\
                  Presented /tmp/game/notes.md\n\
                  Presented /tmp/game/other.HTM\n\
                  Presented /tmp/game/index.html\n\
                  Some other line mentioning /tmp/x/evil.html\n\
                  Presented /tmp/game/third.htm\n";
    let got = presented_html_paths_from_output(output);
    assert_eq!(
        got,
        vec![
            "/tmp/game/index.html".to_string(),
            "/tmp/game/other.HTM".to_string(),
            "/tmp/game/third.htm".to_string(),
        ]
    );
    let mut many = String::new();
    for i in 0..12 {
        many.push_str(&format!("Presented /tmp/site/page_{i}.html\n"));
    }
    assert_eq!(presented_html_paths_from_output(&many).len(), 8);
    assert!(presented_html_paths_from_output("").is_empty());
}

#[test]
fn preview_width_clamps_panel_and_protects_chat_column() {
    let wide = effective_preview_width(1440.0, 440.0);
    assert!(
        (wide - 440.0).abs() < 0.01,
        "1440 viewport -> 440, got {wide}"
    );
    let medium = effective_preview_width(800.0, 440.0);
    assert!(medium > 200.0 && 800.0 - medium >= 239.0);
    assert!(medium <= 800.0 * 0.6 + 0.01);
    let narrow = effective_preview_width(500.0, 620.0);
    assert!(narrow > 0.0 && 500.0 - narrow >= 239.0);
    assert!(effective_preview_width(1440.0, 5000.0) <= 620.0 + 0.01);
    assert!(effective_preview_width(1440.0, 10.0) >= 280.0 - 0.01);
}

#[gpui::test]
fn preview_toggle_sits_at_far_top_right_and_push_panel_toggles_without_covering_chat(
    cx: &mut TestAppContext,
) {
    let (view, vtc) = mount_preview(cx, None);
    assert!(
        bounds_opt(vtc, "preview-panel").is_none(),
        "preview starts closed"
    );

    let bar = require_bounds(vtc, "global-top-bar");
    let model = require_bounds(vtc, "status-bar-model-link");
    let toggle = require_bounds(vtc, "preview-panel-toggle-btn");
    assert!(
        f32::from(toggle.origin.x) > f32::from(model.origin.x),
        "toggle button sits right of model link"
    );
    let bar_right = right_of(bar);
    let toggle_right = right_of(toggle);
    assert!(
        bar_right - toggle_right >= 0.0 && bar_right - toggle_right <= 18.0,
        "toggle is rightmost control in far top-right (bar_right={bar_right}, toggle_right={toggle_right})"
    );

    let center_before = width_of(require_bounds(vtc, "chat-center-column"));
    click_selector(vtc, "preview-panel-toggle-btn");
    assert!(
        view.read_with(vtc, |v, _| v.preview_open),
        "icon opens panel"
    );

    let panel = require_bounds(vtc, "preview-panel");
    // C23 (G24-AMEND-3): URL toolbar lives on Browser tab only; tabs sit above toolbar.
    for sel in ["preview-panel-close-btn", "workspace-tabs-bar"] {
        let b = require_bounds(vtc, sel);
        assert!(
            f32::from(b.origin.y) >= f32::from(panel.origin.y) - 0.5
                && f32::from(b.size.width) >= 24.0,
            "always-mounted control {sel} inside preview panel bounds"
        );
    }
    assert!(
        bounds_opt(vtc, "preview-address-input").is_none(),
        "URL input hidden on default Files tab per C23"
    );
    click_selector(vtc, "workspace-tab-browser");
    let tabs_b = require_bounds(vtc, "workspace-tabs-bar");
    let panel = require_bounds(vtc, "preview-panel");
    assert!(
        f32::from(tabs_b.origin.y)
            < f32::from(require_bounds(vtc, "preview-address-input").origin.y),
        "tabs bar above browser URL toolbar"
    );
    for sel in [
        "preview-panel-close-btn",
        "preview-back-btn",
        "preview-forward-btn",
        "preview-reload-btn",
        "preview-address-input",
        "preview-go-btn",
        "preview-open-external-btn",
    ] {
        let b = require_bounds(vtc, sel);
        let top = f32::from(b.origin.y);
        let bot = top + f32::from(b.size.height);
        assert!(
            f32::from(panel.origin.y) - 0.5 <= top
                && bot <= f32::from(panel.origin.y) + f32::from(panel.size.height) + 0.5
                && f32::from(b.size.width) >= 24.0,
            "toolbar control {sel} must render inside preview panel bounds"
        );
    }
    let center_open = require_bounds(vtc, "chat-center-column");
    let center_w_open = width_of(center_open);
    assert!(
        center_before - center_w_open >= 350.0,
        "push mode gives up real width (before={center_before}, after={center_w_open})"
    );
    let center_right = right_of(center_open);
    let panel_left = f32::from(panel.origin.x);
    assert!(
        center_right <= panel_left + 1.0,
        "side-by-side not overlapping (chat_right={center_right}, panel_left={panel_left})"
    );
    assert!(right_of(require_bounds(vtc, "global-top-bar")) <= panel_left + 1.0);

    click_selector(vtc, "preview-panel-close-btn");
    assert!(
        !view.read_with(vtc, |v, _| v.preview_open),
        "close hides panel"
    );
    assert!(bounds_opt(vtc, "preview-panel").is_none());
    let center_restored = width_of(require_bounds(vtc, "chat-center-column"));
    assert!(
        (center_restored - center_before).abs() <= 1.5,
        "closing restores chat width (before={center_before}, restored={center_restored})"
    );
    let composer_fh = view.read_with(vtc, |v, cx| v.composer.focus_handle(cx));
    let focused_back = vtc.update(|window, _cx| composer_fh.is_focused(window));
    assert!(
        focused_back,
        "close returns keyboard focus to chat composer"
    );
}

#[gpui::test]
fn preview_url_bar_validates_urls_preserves_bad_input_and_normalizes_good_url(
    cx: &mut TestAppContext,
) {
    let (view, vtc) = mount_preview(cx, None);
    click_selector(vtc, "preview-panel-toggle-btn");

    vtc.update(|window, cx| {
        view.update(cx, |v, cx| {
            v.set_preview_address_text("javascript:alert(1)", window, cx);
            v.submit_preview_address_from_input(cx);
        });
    });
    draw_now(vtc);
    let (err_after_bad, url_after_bad, input_after_bad) = view.read_with(vtc, |v, cx| {
        (
            v.preview_error.clone(),
            v.preview_url.clone(),
            v.preview_address.read(cx).value().to_string(),
        )
    });
    assert!(
        err_after_bad.is_some(),
        "javascript: URL sets preview error"
    );
    assert!(url_after_bad.is_none(), "javascript: URL never loads");
    assert_eq!(
        input_after_bad, "javascript:alert(1)",
        "input preserved on error"
    );

    vtc.update(|window, cx| {
        view.update(cx, |v, cx| {
            v.set_preview_address_text("localhost:5173/play", window, cx);
            v.submit_preview_address_from_input(cx);
        });
    });
    for _ in 0..3 {
        vtc.run_until_parked();
    }
    draw_now(vtc);
    let (err_after_ok, url_after_ok, input_after_ok) = view.read_with(vtc, |v, cx| {
        (
            v.preview_error.clone(),
            v.preview_url.clone(),
            v.preview_address.read(cx).value().to_string(),
        )
    });
    assert!(err_after_ok.is_none(), "valid loopback URL clears error");
    assert_eq!(url_after_ok.as_deref(), Some("http://localhost:5173/play"));
    assert_eq!(input_after_ok, "http://localhost:5173/play");
}
