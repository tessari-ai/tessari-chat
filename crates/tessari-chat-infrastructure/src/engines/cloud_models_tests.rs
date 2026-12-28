//! Pure unit tests for cloud URL/header builders, redaction and parser (C1 parity).

use std::collections::BTreeMap;

use tessari_chat_types::{cloud_preset, KeyCheck, ProtocolFamily};

use super::cloud_http::{
    build_chat_headers_anthropic, build_chat_headers_openai, build_fetch_headers,
    ensure_not_own_server, key_check_url, models_urls, redacted_excerpt, CloudFetchError,
};
use super::cloud_models_parse::extract_models;

fn ok_or_panic<T, E: std::fmt::Display>(r: Result<T, E>) -> T {
    match r {
        Ok(v) => v,
        Err(e) => panic!("expected Ok, got {e}"),
    }
}

fn hm(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
    pairs
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

fn lookup<'a>(list: &'a [(String, String)], name: &str) -> Option<&'a str> {
    list.iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(name))
        .map(|(_, v)| v.as_str())
}

#[test]
fn cloud_models_urls_primary_and_404_fallback_only_without_v1_segment() {
    let u = ok_or_panic(models_urls("https://openrouter.ai/api/v1/"));
    assert_eq!(u, vec!["https://openrouter.ai/api/v1/models".to_string()]);
    let u2 = ok_or_panic(models_urls("http://127.0.0.1:9000/gateway"));
    assert_eq!(
        u2,
        vec![
            "http://127.0.0.1:9000/gateway/models".to_string(),
            "http://127.0.0.1:9000/gateway/v1/models".to_string(),
        ]
    );
    let u3 = ok_or_panic(models_urls("https://example.com/api/v1beta"));
    assert_eq!(u3.len(), 2, "v1beta is not an exact v1 segment");
    for bad in [
        "ftp://example.com/v1",
        "https://user:pw@example.com/v1",
        "https://example.com/v1?api_key=x",
        "http://",
        "",
    ] {
        let err = models_urls(bad).expect_err("invalid base URL must fail");
        assert_eq!(err.category(), "validation", "{err}");
    }
}

#[test]
fn openrouter_preset_exact_base_models_and_key_check_urls_and_bearer_headers() {
    let p = cloud_preset("openrouter").unwrap_or_else(|| panic!("openrouter preset"));
    assert_eq!(p.default_base_url, "https://openrouter.ai/api/v1");
    assert_eq!(p.protocol_family, ProtocolFamily::OpenaiChatCompletions);
    let u = ok_or_panic(models_urls(p.default_base_url));
    assert_eq!(u[0], "https://openrouter.ai/api/v1/models");
    let kc = p
        .key_check
        .unwrap_or_else(|| panic!("openrouter key_check"));
    assert_eq!(
        ok_or_panic(key_check_url(p.default_base_url, &kc)),
        "https://openrouter.ai/api/v1/key"
    );
    let h = build_fetch_headers(p.protocol_family, "test-key-0001", &BTreeMap::new());
    assert_eq!(lookup(&h, "Authorization"), Some("Bearer test-key-0001"));
}

#[test]
fn kimi_subscription_preset_exact_overseas_and_china_base_urls_family_listing_and_headers() {
    let p = cloud_preset("kimi-subscription").unwrap_or_else(|| panic!("kimi preset"));
    assert_eq!(p.default_base_url, "https://api.kimi.ai/coding/v1");
    assert_eq!(p.alt_base_urls, &["https://api.kimi.com/coding/v1"]);
    assert_eq!(p.protocol_family, ProtocolFamily::OpenaiChatCompletions);
    assert!(
        p.supports_model_listing,
        "user directive 2026-12-26: pull models via /models"
    );
    assert!(p.key_check.is_none());
    assert!(!p.curated_models.is_empty());
    let u = ok_or_panic(models_urls(p.default_base_url));
    assert_eq!(u[0], "https://api.kimi.ai/coding/v1/models");
    assert_eq!(u.len(), 1, "coding/v1 has exact v1 segment so no fallback");
    let u_cn = ok_or_panic(models_urls("https://api.kimi.com/coding/v1"));
    assert_eq!(u_cn[0], "https://api.kimi.com/coding/v1/models");
}

#[test]
fn kimi_platform_moonshot_preset_exact_global_and_china_base_urls_and_distinct_from_subscription() {
    let sub = cloud_preset("kimi-subscription").unwrap_or_else(|| panic!("sub"));
    let p = cloud_preset("moonshot").unwrap_or_else(|| panic!("moonshot"));
    assert_eq!(p.default_base_url, "https://api.moonshot.ai/v1");
    assert_eq!(p.alt_base_urls, &["https://api.moonshot.cn/v1"]);
    assert_ne!(p.default_base_url, sub.default_base_url);
    assert!(p.supports_model_listing);
    let u = ok_or_panic(models_urls(p.default_base_url));
    assert_eq!(u[0], "https://api.moonshot.ai/v1/models");
    assert_eq!(
        ok_or_panic(models_urls("https://api.moonshot.cn/v1"))[0],
        "https://api.moonshot.cn/v1/models"
    );
}

#[test]
fn fetch_headers_include_dual_headers_for_models_and_bearer_only_for_openai_chat() {
    let custom = hm(&[
        ("HTTP-Referer", "https://app.example"),
        ("x-api-key", "custom-override"),
    ]);
    let f = build_fetch_headers(
        ProtocolFamily::OpenaiChatCompletions,
        "test-key-0001",
        &custom,
    );
    assert_eq!(lookup(&f, "authorization"), Some("Bearer test-key-0001"));
    assert_eq!(lookup(&f, "content-type"), Some("application/json"));
    let count_auth = f
        .iter()
        .filter(|(k, _)| k.eq_ignore_ascii_case("x-api-key"))
        .count();
    assert_eq!(
        count_auth, 1,
        "custom x-api-key replaces default, never duplicates: {f:?}"
    );
    assert_eq!(lookup(&f, "x-api-key"), Some("custom-override"));

    let c_open = build_chat_headers_openai("test-key-0001", &BTreeMap::new());
    assert_eq!(
        lookup(&c_open, "authorization"),
        Some("Bearer test-key-0001")
    );
    assert_eq!(lookup(&c_open, "x-api-key"), None);
}

#[test]
fn anthropic_fetch_headers_have_version_and_chat_headers_use_x_api_key_only_without_bearer() {
    let f = build_fetch_headers(
        ProtocolFamily::AnthropicMessages,
        "sk-ant-test",
        &BTreeMap::new(),
    );
    assert_eq!(lookup(&f, "x-api-key"), Some("sk-ant-test"));
    assert_eq!(lookup(&f, "authorization"), Some("Bearer sk-ant-test"));
    assert_eq!(lookup(&f, "anthropic-version"), Some("2023-06-01"));

    let c = build_chat_headers_anthropic("sk-ant-test", &BTreeMap::new());
    assert_eq!(lookup(&c, "x-api-key"), Some("sk-ant-test"));
    assert_eq!(lookup(&c, "anthropic-version"), Some("2023-06-01"));
    assert_eq!(
        lookup(&c, "authorization"),
        None,
        "Anthropic chat must not send Bearer"
    );
}

#[test]
fn key_check_relative_path_rejects_protocol_relative_and_absolute_requires_https_related_host() {
    assert_eq!(
        ok_or_panic(key_check_url(
            "https://openrouter.ai/api/v1",
            &KeyCheck::Path("/key")
        )),
        "https://openrouter.ai/api/v1/key"
    );
    for bad in [
        KeyCheck::Path("//evil.example/key"),
        KeyCheck::Path("key"),
        KeyCheck::Path("/"),
    ] {
        assert!(key_check_url("https://openrouter.ai/api/v1", &bad).is_err());
    }
    assert_eq!(
        ok_or_panic(key_check_url(
            "https://api.example.com/v1",
            &KeyCheck::Url("https://sub.api.example.com/key"),
        )),
        "https://sub.api.example.com/key"
    );
    assert_eq!(
        ok_or_panic(key_check_url(
            "https://sub.api.example.com/v1",
            &KeyCheck::Url("https://api.example.com/key"),
        )),
        "https://api.example.com/key"
    );
    for bad_url in [
        "http://api.example.com/key",
        "https://evil.example/key",
        "https://notapi.example.com.evil.tld/key",
    ] {
        assert!(
            key_check_url("https://api.example.com/v1", &KeyCheck::Url(bad_url)).is_err(),
            "foreign or cleartext key check URL must be refused: {bad_url}"
        );
    }
}

#[test]
fn ensure_not_own_server_refuses_loopback_on_configured_port_and_allows_other_loopback_ports() {
    for base in [
        "http://127.0.0.1:48731/v1",
        "http://localhost:48731",
        "http://[::1]:48731",
    ] {
        assert!(ensure_not_own_server(base, &[48731]).is_err());
    }
    assert!(ensure_not_own_server("http://127.0.0.1:48732/v1", &[48731]).is_ok());
    assert!(ensure_not_own_server("https://openrouter.ai/api/v1", &[48731]).is_ok());
    assert!(ensure_not_own_server("http://192.168.1.20:48731/v1", &[48731]).is_ok());
}

#[test]
fn redacted_excerpt_replaces_key_before_truncating_and_caps_at_300_chars() {
    let key = "test-key-0001";
    let mut s = String::from("HTTP 401 error: token=");
    s.push_str(key);
    s.push_str(" tail-secret-marker-that-must-not-be-cut-in-half");
    let out = redacted_excerpt(&s, key, 300);
    assert!(!out.contains(key), "raw key leaked: {out}");
    assert!(out.contains("****"), "mask expected: {out}");
    let long = format!("{key} {}", "x".repeat(500));
    let out_long = redacted_excerpt(&long, key, 300);
    assert_eq!(out_long.chars().count(), 300);
    assert!(!out_long.contains(key));
    let uni = redacted_excerpt("\u{00e9}\u{65e5}\u{672c}\u{8a9e} test-key-0001", key, 300);
    assert_eq!(uni.chars().count(), 9);
    assert!(uni.len() > 9);
}

#[test]
fn extract_models_accepts_data_bare_array_and_models_roots_string_and_object_items() {
    let a = ok_or_panic(extract_models(
        br#"{"data":["m1",{"id":"m2","name":"M Two"},"",{"name":"no-id"}]}"#,
        "",
    ));
    assert_eq!(
        a.iter().map(|m| m.id.as_str()).collect::<Vec<_>>(),
        vec!["m1", "m2"]
    );
    assert_eq!(a[1].label, "M Two");
    let b = ok_or_panic(extract_models(br#"["x","y"]"#, ""));
    assert_eq!(
        b.iter().map(|m| m.id.as_str()).collect::<Vec<_>>(),
        vec!["x", "y"]
    );
    let c = ok_or_panic(extract_models(
        br#"{"models":[{"id":"g1","display_name":"G One"}]}"#,
        "",
    ));
    assert_eq!(c[0].id, "g1");
    assert_eq!(c[0].label, "G One");
    let empty_obj = ok_or_panic(extract_models(br#"{"object":"list"}"#, ""));
    assert!(
        empty_obj.is_empty(),
        "valid JSON object without arrays yields []"
    );
    let bad = extract_models(b"<html>not json</html>", "");
    assert!(
        matches!(bad, Err(CloudFetchError::Malformed { .. })),
        "{bad:?}"
    );
}

#[test]
fn extract_models_extracts_first_positive_u32_context_across_six_keys_and_skips_invalid() {
    let body = br#"{"data":[
      {"id":"a","context_length":0,"contextWindow":131072,"max_model_len":4096},
      {"id":"b","context_length":-5,"max_model_len":8192},
      {"id":"c","context_length":1.5,"limit":{"context":64000}},
      {"id":"d","meta":{"n_ctx":32768}},
      {"id":"e","context_length":5000000000,"max_context_length":65536},
      {"id":"f","context_length":0,"contextWindow":-1}
    ]}"#;
    let rows = ok_or_panic(extract_models(body, ""));
    let ctx = rows.iter().map(|m| m.context_length).collect::<Vec<_>>();
    assert_eq!(
        ctx,
        vec![
            Some(131072),
            Some(8192),
            Some(64000),
            Some(32768),
            Some(65536),
            None
        ]
    );
}

#[test]
fn extract_models_labels_from_name_then_display_name_then_id_and_dedupes_first_seen() {
    let body = br#"{"data":[
      {"id":"b","display_name":"B Name","owned_by":"org-b"},
      {"id":"a","name":"A Name","display_name":"A Display"},
      {"id":"b","name":"Duplicate Later"},
      {"id":"c"}
    ]}"#;
    let rows = ok_or_panic(extract_models(body, ""));
    assert_eq!(rows.len(), 3);
    assert_eq!(rows[0].id, "b");
    assert_eq!(rows[0].label, "B Name");
    assert_eq!(rows[0].owned_by.as_deref(), Some("org-b"));
    assert_eq!(rows[1].label, "A Name");
    assert_eq!(rows[2].label, "c");
    assert_eq!(rows[2].owned_by, None);
}

#[test]
fn extract_models_2xx_error_envelope_message_is_error_not_empty_list_and_is_redacted() {
    let key = "test-key-0001";
    let body = br#"{"error":{"message":"invalid token test-key-0001","type":"auth_error"}}"#;
    let err = extract_models(body, key).expect_err("error envelope must be an error");
    assert!(
        matches!(err, CloudFetchError::UpstreamEnvelope { .. }),
        "{err:?}"
    );
    assert!(!format!("{err}").contains(key));
    assert!(!format!("{err:?}").contains(key));
    let sbody = br#"{"error":"bad credential test-key-0001"}"#;
    let err2 = extract_models(sbody, key).expect_err("string error envelope must fail");
    assert!(
        matches!(err2, CloudFetchError::UpstreamEnvelope { .. }),
        "{err2:?}"
    );
    assert!(!format!("{err2}").contains(key));
}

#[test]
fn cloud_fetch_error_category_mapping_is_stable_for_every_variant() {
    use CloudFetchError::*;
    let cases = [
        (InvalidKey { detail: "d".into() }, "unauthorized"),
        (MissingPermission { detail: "d".into() }, "forbidden"),
        (Forbidden { detail: "d".into() }, "forbidden"),
        (PaymentRequired { detail: "d".into() }, "payment_required"),
        (RateLimited { detail: "d".into() }, "rate_limited"),
        (RedirectRefused { status: 302 }, "redirect_refused"),
        (NotFound { detail: "d".into() }, "not_found"),
        (Timeout, "timeout"),
        (Unreachable { detail: "d".into() }, "unavailable"),
        (Malformed { detail: "d".into() }, "malformed_response"),
        (
            UpstreamServer {
                status: 500,
                detail: "d".into(),
            },
            "unavailable",
        ),
        (UpstreamEnvelope { detail: "d".into() }, "upstream_error"),
        (Validation { detail: "d".into() }, "validation"),
    ];
    for (err, code) in cases {
        assert_eq!(err.category(), code, "{err:?}");
    }
}

#[test]
fn test_parse_models_architecture_input_modalities_sets_supports_images() {
    let body = br#"{"data":[
        {"id":"or/vision-a","architecture":{"input_modalities":["text","image"]}},
        {"id":"or/text-only","architecture":{"input_modalities":["text"]}},
        {"id":"or/undeclared"}
    ]}"#;
    let models = super::cloud_models_parse::extract_models(body, "k")
        .unwrap_or_else(|e| panic!("parse failed: {e}"));
    assert_eq!(models.len(), 3);
    assert_eq!(
        models[0].supports_images,
        Some(true),
        "image modality declared: {models:?}"
    );
    assert_eq!(
        models[1].supports_images,
        Some(false),
        "text-only modalities declared: {models:?}"
    );
    assert_eq!(
        models[2].supports_images, None,
        "absent modality declaration stays None"
    );
}

#[test]
fn test_parse_models_top_level_input_modalities_and_capabilities() {
    let body = br#"{"data":[
        {"id":"top/vision","input_modalities":["text","image"]},
        {"id":"top/cap-vision","capabilities":["vision"]},
        {"id":"top/cap-text","capabilities":["text"]}
    ]}"#;
    let models = super::cloud_models_parse::extract_models(body, "k")
        .unwrap_or_else(|e| panic!("parse failed: {e}"));
    assert_eq!(models[0].supports_images, Some(true));
    assert_eq!(models[1].supports_images, Some(true));
    assert_eq!(
        models[2].supports_images, None,
        "generic non-image capabilities alone do not override family resolver"
    );
}

#[test]
fn test_parse_models_supports_image_in_official_kimi_flag() {
    let body = br#"{"data":[
        {"id":"k3.2-flash","context_length":1048576,"supports_image_in":true},
        {"id":"kimi-k3-text","supports_image_in":false},
        {"id":"or/modalities-win","input_modalities":["text","image"],"supports_image_in":false},
        {"id":"or/absent-flag"}
    ]}"#;
    let models = super::cloud_models_parse::extract_models(body, "k")
        .unwrap_or_else(|e| panic!("parse failed: {e}"));
    assert_eq!(models.len(), 4);
    assert_eq!(
        models[0].supports_images,
        Some(true),
        "official supports_image_in=true parsed"
    );
    assert_eq!(
        models[1].supports_images,
        Some(false),
        "official supports_image_in=false parsed"
    );
    assert_eq!(
        models[2].supports_images,
        Some(true),
        "explicit input_modalities array still takes precedence over supports_image_in"
    );
    assert_eq!(models[3].supports_images, None);
}
