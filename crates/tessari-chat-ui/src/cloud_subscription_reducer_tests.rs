//! GOAL-019 C04 pure UI reducer and region option tests for subscription presets.

use tessari_chat_types::ProtocolFamily;

use crate::launch_cloud_reducer::{reduce_cloud, region_options, CloudUiMsg};
use crate::launch_cloud_state::LaunchCloudState;

#[test]
fn test_c04_reducer_protocol_switch_on_minimax_maps_base_url_and_keeps_listing() {
    let mut s = LaunchCloudState::default();
    s.form.preset_id = "minimax-subscription".to_string();
    s.form.base_url = "https://api.minimax.io/anthropic/v1".to_string();
    s.form.protocol_family = ProtocolFamily::AnthropicMessages;
    s.form.supports_model_listing = true;

    reduce_cloud(
        &mut s,
        CloudUiMsg::SelectProtocolFamily(ProtocolFamily::OpenaiChatCompletions),
    );
    assert_eq!(
        s.form.protocol_family,
        ProtocolFamily::OpenaiChatCompletions
    );
    assert_eq!(
        s.form.base_url, "https://api.minimax.io/v1",
        "switching MiniMax subscription to OpenAI must switch base URL to /v1 root"
    );
    assert!(s.form.supports_model_listing);

    reduce_cloud(
        &mut s,
        CloudUiMsg::SelectProtocolFamily(ProtocolFamily::AnthropicMessages),
    );
    assert_eq!(s.form.protocol_family, ProtocolFamily::AnthropicMessages);
    assert_eq!(
        s.form.base_url, "https://api.minimax.io/anthropic/v1",
        "switching back to Anthropic restores /anthropic/v1 base URL"
    );
}

#[test]
fn test_c04_region_options_present_for_multi_region_new_subscription_presets() {
    let mm = region_options("minimax-subscription");
    assert!(
        mm.iter()
            .any(|(_, u)| *u == "https://api.minimax.cn/anthropic/v1")
            && mm
                .iter()
                .any(|(_, u)| *u == "https://api.minimax.io/anthropic/v1"),
        "minimax-subscription region options must offer Global and China Anthropic bases: {mm:?}"
    );
    let qw = region_options("qwen-subscription");
    assert!(
        qw.iter()
            .any(|(_, u)| *u == "https://coding-intl.dashscope.aliyuncs.com/v1")
            && qw
                .iter()
                .any(|(_, u)| *u == "https://coding.dashscope.aliyuncs.com/v1"),
        "qwen-subscription region options must offer intl and China coding bases: {qw:?}"
    );
    let mo = region_options("mimo-subscription");
    assert!(
        mo.len() >= 3
            && mo
                .iter()
                .any(|(_, u)| *u == "https://token-plan-sgp.xiaomimimo.com/v1")
            && mo
                .iter()
                .any(|(_, u)| *u == "https://token-plan-cn.xiaomimimo.com/v1"),
        "mimo-subscription region options must offer sgp/cn/ams bases: {mo:?}"
    );
    // Existing Kimi region options unchanged.
    let kimi = region_options("kimi-subscription");
    assert_eq!(kimi.len(), 2);
}
