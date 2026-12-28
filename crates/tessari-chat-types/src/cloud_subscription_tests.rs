//! TDD tests for GOAL-019 C02 subscription presets from the C01 research matrix.

use crate::{
    cloud_preset, cloud_preset_catalog, default_cloud_model_id, CloudProviderDraft, ProtocolFamily,
};

#[test]
fn test_c02_four_subscription_presets_exact_urls_protocols_listing_and_curated() {
    assert_eq!(
        cloud_preset_catalog().len(),
        29,
        "GOAL-019 C02 adds 4 subscription presets to the 25 existing presets"
    );

    struct Expected {
        id: &'static str,
        default_url: &'static str,
        alts: &'static [&'static str],
        family: ProtocolFamily,
        listing: bool,
        curated: &'static [(&'static str, Option<u32>)],
        hint_must_contain: &'static str,
    }
    let expected = [
        Expected {
            id: "minimax-subscription",
            default_url: "https://api.minimax.io/anthropic/v1",
            alts: &[
                "https://api.minimax.cn/anthropic/v1",
                "https://api.minimax.io/v1",
                "https://api.minimax.cn/v1",
            ],
            family: ProtocolFamily::AnthropicMessages,
            listing: true,
            curated: &[("MiniMax-M4", Some(524_288)), ("MiniMax-M3.1-Flash", None)],
            hint_must_contain: "sk-cp-",
        },
        Expected {
            id: "qwen-subscription",
            default_url: "https://coding-intl.dashscope.aliyuncs.com/v1",
            alts: &["https://coding.dashscope.aliyuncs.com/v1"],
            family: ProtocolFamily::OpenaiChatCompletions,
            listing: false,
            curated: &[
                ("qwen3.7-plus", None),
                ("qwen3.6-plus", None),
                ("qwen3.5-plus", None),
            ],
            hint_must_contain: "sk-sp-",
        },
        Expected {
            id: "volcengine-coding-subscription",
            default_url: "https://ark.cn-beijing.volces.com/api/coding/v3",
            alts: &[],
            family: ProtocolFamily::OpenaiChatCompletions,
            listing: false,
            curated: &[
                ("ark-code-latest", None),
                ("doubao-seed-2.2-turbo", None),
                ("glm-5.4", None),
                ("deepseek-v4-pro", None),
            ],
            hint_must_contain: "/api/v3",
        },
        Expected {
            id: "mimo-subscription",
            default_url: "https://token-plan-sgp.xiaomimimo.com/v1",
            alts: &[
                "https://token-plan-cn.xiaomimimo.com/v1",
                "https://token-plan-ams.xiaomimimo.com/v1",
            ],
            family: ProtocolFamily::OpenaiChatCompletions,
            listing: false,
            curated: &[("mimo-v2.6-pro", None)],
            hint_must_contain: "tp-",
        },
    ];

    for e in &expected {
        let p = cloud_preset(e.id).unwrap_or_else(|| panic!("preset {} must exist", e.id));
        assert!(
            p.display_name.contains("Subscription"),
            "{} display name",
            e.id
        );
        assert!(p.default_base_url.starts_with("https://"));
        assert_eq!(p.default_base_url, e.default_url, "{} default url", e.id);
        assert_eq!(p.alt_base_urls, e.alts, "{} alt urls", e.id);
        assert_eq!(p.protocol_family, e.family, "{} protocol", e.id);
        assert_eq!(p.supports_model_listing, e.listing, "{} listing", e.id);
        assert!(p.key_check.is_none(), "{} key_check must be None", e.id);
        let got_curated: Vec<(&str, Option<u32>)> = p
            .curated_models
            .iter()
            .map(|m| (m.id, m.context_length))
            .collect();
        assert_eq!(got_curated, e.curated.to_vec(), "{} curated seeds", e.id);
        assert!(
            p.region_hint.contains(e.hint_must_contain) && p.region_hint.contains("Subscription"),
            "{} region_hint must name key/console and subscription scope: {}",
            e.id,
            p.region_hint
        );
        assert_eq!(
            default_cloud_model_id(e.id),
            Some(e.curated[0].0.to_string()),
            "{} default model id",
            e.id
        );
        let d = CloudProviderDraft::for_preset(e.id);
        assert_eq!(d.base_url, e.default_url);
        assert_eq!(d.protocol_family, e.family);
        assert_eq!(d.supports_model_listing, e.listing);
    }

    // Existing separation invariant: Kimi subscription and Moonshot token URLs unchanged.
    let kimi = cloud_preset("kimi-subscription").expect("kimi-subscription exists");
    assert_eq!(kimi.default_base_url, "https://api.kimi.ai/coding/v1");
    assert_eq!(kimi.alt_base_urls, &["https://api.kimi.com/coding/v1"]);
    let moon = cloud_preset("moonshot").expect("moonshot exists");
    assert_eq!(moon.default_base_url, "https://api.moonshot.ai/v1");
    // Short labels must remain unique across the 29-preset catalog (picker selector labels).
    let mut labels: Vec<&str> = cloud_preset_catalog()
        .iter()
        .map(|p| p.short_label)
        .collect();
    labels.sort();
    labels.dedup();
    assert_eq!(labels.len(), 29, "all 29 short labels unique");
}
