//! GOAL-019 C02/C04 app bridge tests generalizing Kimi subscription protocol override.

use std::collections::BTreeMap;

use tessari_chat_storage::cloud_providers::CloudProviderRecord;
use tessari_chat_types::ProtocolFamily;
use tessari_chat_ui::cloud_state::CloudProviderFormDraft;

use crate::cloud_bridge::{fetch_input_from_form, fetch_input_from_record};

fn record_for(preset_id: &str, base: &str, fam: ProtocolFamily) -> CloudProviderRecord {
    CloudProviderRecord {
        id: "sub-rec-1".to_string(),
        preset_id: preset_id.to_string(),
        display_name: "Subscription record".to_string(),
        base_url: base.to_string(),
        api_key: "sub-test-key-0001".to_string(),
        enabled: true,
        protocol_family: fam,
        supports_model_listing: true,
        models_cache: Vec::new(),
        models_fetched_at_ms: None,
        custom_headers: BTreeMap::new(),
        settings_extra: BTreeMap::new(),
        schema_version: 1,
        created_at_ms: 1,
        updated_at_ms: 1,
    }
}

#[test]
fn test_c02_minimax_form_protocol_override_preserved_and_base_url_mapped_per_protocol() {
    let mut form = CloudProviderFormDraft::for_preset("minimax-subscription");
    assert_eq!(form.protocol_family, ProtocolFamily::AnthropicMessages);
    assert_eq!(form.base_url, "https://api.minimax.io/anthropic/v1");

    // User switches to OpenAI while base still points at Anthropic root -> normalized to /v1.
    form.protocol_family = ProtocolFamily::OpenaiChatCompletions;
    let input = fetch_input_from_form(&form, None, Vec::new()).expect("minimax fetch input");
    assert_eq!(
        input.protocol_family,
        ProtocolFamily::OpenaiChatCompletions,
        "minimax-subscription must honor selected OpenAI protocol family like kimi-subscription"
    );
    assert_eq!(
        input.base_url, "https://api.minimax.io/v1",
        "OpenAI protocol on MiniMax subscription uses /v1 base URL"
    );

    // Switch back to Anthropic -> base maps to /anthropic/v1 so engine posts /anthropic/v1/messages.
    form.protocol_family = ProtocolFamily::AnthropicMessages;
    let input_a = fetch_input_from_form(&form, None, Vec::new()).expect("minimax anthropic input");
    assert_eq!(input_a.protocol_family, ProtocolFamily::AnthropicMessages);
    assert_eq!(input_a.base_url, "https://api.minimax.io/anthropic/v1");

    // China host keeps its own region origin when mapping protocol roots.
    form.protocol_family = ProtocolFamily::OpenaiChatCompletions;
    form.base_url = "https://api.minimax.cn/anthropic/v1".to_string();
    let input_cn = fetch_input_from_form(&form, None, Vec::new()).expect("minimax cn input");
    assert_eq!(input_cn.base_url, "https://api.minimax.cn/v1");
}

#[test]
fn test_c04_minimax_record_stored_protocol_override_respected_and_kimi_unchanged() {
    let rec = record_for(
        "minimax-subscription",
        "https://api.minimax.io/v1",
        ProtocolFamily::OpenaiChatCompletions,
    );
    let input = fetch_input_from_record(&rec, Vec::new());
    assert_eq!(input.protocol_family, ProtocolFamily::OpenaiChatCompletions);
    assert_eq!(input.base_url, "https://api.minimax.io/v1");

    // Non-override preset still uses preset default family (existing contract preserved).
    let qwen_form = CloudProviderFormDraft::for_preset("qwen-subscription");
    let q_in = fetch_input_from_form(&qwen_form, None, Vec::new()).expect("qwen input");
    assert_eq!(q_in.protocol_family, ProtocolFamily::OpenaiChatCompletions);
    assert!(!q_in.supports_model_listing);

    // Kimi override untouched.
    let kimi_rec = record_for(
        "kimi-subscription",
        "https://api.kimi.ai/coding/v1",
        ProtocolFamily::AnthropicMessages,
    );
    let k_in = fetch_input_from_record(&kimi_rec, Vec::new());
    assert_eq!(k_in.protocol_family, ProtocolFamily::AnthropicMessages);
    assert_eq!(k_in.base_url, "https://api.kimi.ai/coding/v1");
}
