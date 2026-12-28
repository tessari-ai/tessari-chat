//! Static source-verified featured cloud provider presets (29 featured units).
//!
//! Every base URL traces to the C1 fidelity matrix (Atomic registry or official
//! vendor docs pinned 2026-12-25). Kimi subscription and Kimi pay-per-token
//! platform are never conflated onto one URL.

use crate::cloud::{CloudPreset, CuratedModelSeed, KeyCheck, ProtocolFamily};

const KIMI_SUB_CURATED: &[CuratedModelSeed] = &[
    CuratedModelSeed {
        id: "k3.2-flash",
        label: "K3.2 Flash (Subscription)",
        context_length: Some(1_048_576),
    },
    CuratedModelSeed {
        id: "k3.1-pro",
        label: "K3.1 Pro (Subscription)",
        context_length: Some(262_144),
    },
    CuratedModelSeed {
        id: "k3.1-pro-highspeed",
        label: "K3.1 Pro Highspeed (Subscription)",
        context_length: None,
    },
    CuratedModelSeed {
        id: "k3",
        label: "K3 (Subscription)",
        context_length: Some(262_144),
    },
    CuratedModelSeed {
        id: "k3-256k",
        label: "K3 256K (Subscription)",
        context_length: Some(262_144),
    },
    CuratedModelSeed {
        id: "kimi-for-coding",
        label: "Kimi For Coding (Subscription)",
        context_length: Some(1_048_576),
    },
    CuratedModelSeed {
        id: "kimi-for-coding-highspeed",
        label: "Kimi For Coding Highspeed (Subscription)",
        context_length: Some(262_144),
    },
];

const KIMI_SUB_HINT: &str = "Subscription plan (Kimi Code / Kimi membership), separate from pay-per-token. Keys are created in the Kimi Code Console. Overseas default https://api.kimi.ai/coding/v1; China alternative https://api.kimi.com/coding/v1 (use a key from the matching region console). Tier can allow larger context on some plans.";
const MOONSHOT_HINT: &str = "Pay-per-token platform (Moonshot open platform), separate from Kimi Code subscriptions. Global https://api.moonshot.ai/v1 uses platform.kimi.ai keys; China https://api.moonshot.cn/v1 uses platform.kimi.com keys - keys cannot be mixed across domains.";
const OPENROUTER_HINT: &str = "OpenRouter routes to many upstream text models. Manage keys and credit limits in your OpenRouter account; chat requests go to https://openrouter.ai/api/v1/chat/completions.";
const QWEN_HINT: &str = "International default https://dashscope-intl.aliyuncs.com/compatible-mode/v1; China mainland alternative https://dashscope.aliyuncs.com/compatible-mode/v1 (use a DashScope key from the matching console).";
const MINIMAX_HINT: &str = "Global default https://api.minimax.io/v1; China alternative https://api.minimaxi.com/v1 (note the minimaxi domain for China accounts).";
const STANDARD_HINT: &str = "API key is sent in the provider auth headers only to your configured Base URL. You can override Base URL for a compatible gateway or proxy.";

const MINIMAX_SUB_CURATED: &[CuratedModelSeed] = &[
    CuratedModelSeed {
        id: "MiniMax-M4",
        label: "MiniMax-M4 (Subscription)",
        context_length: Some(524_288),
    },
    CuratedModelSeed {
        id: "MiniMax-M3.1-Flash",
        label: "MiniMax-M3.1-Flash (Subscription)",
        context_length: None,
    },
];
const MINIMAX_SUB_HINT: &str = "MiniMax M Plan Subscription. Use an M Plan subscription key (sk-cp-...) from the M Plan console: global https://platform.minimax.io/console/plan or China https://platform.minimax.cn/console/plan. Keys are region-bound and never interchangeable with pay-as-you-go keys. Official OpenAI alternatives https://api.minimax.io/v1 and https://api.minimax.cn/v1 also accept M Plan keys when OpenAI protocol is selected.";
const QWEN_SUB_CURATED: &[CuratedModelSeed] = &[
    CuratedModelSeed {
        id: "qwen3.7-plus",
        label: "qwen3.7-plus (Coding Plan)",
        context_length: None,
    },
    CuratedModelSeed {
        id: "qwen3.6-plus",
        label: "qwen3.6-plus (Coding Plan)",
        context_length: None,
    },
    CuratedModelSeed {
        id: "qwen3.5-plus",
        label: "qwen3.5-plus (Coding Plan)",
        context_length: None,
    },
];
const QWEN_SUB_HINT: &str = "Alibaba Model Studio Coding Plan Subscription. Use a dedicated Coding Plan key (sk-sp-...) from the Coding Plan console page, never a regular sk- pay-as-you-go key (not interchangeable; mixing causes 401/403 or metered billing). China base: https://coding.dashscope.aliyuncs.com/v1. ToS: interactive AI coding tools only - do not use this key for automated scripts, custom app backends or non-interactive batch calls (violates ToS, risks subscription suspension).";
const ARK_SUB_CURATED: &[CuratedModelSeed] = &[
    CuratedModelSeed {
        id: "ark-code-latest",
        label: "ark-code-latest (Auto via console)",
        context_length: None,
    },
    CuratedModelSeed {
        id: "doubao-seed-2.2-turbo",
        label: "doubao-seed-2.2-turbo",
        context_length: None,
    },
    CuratedModelSeed {
        id: "glm-5.4",
        label: "glm-5.4",
        context_length: None,
    },
    CuratedModelSeed {
        id: "deepseek-v4-pro",
        label: "deepseek-v4-pro",
        context_length: None,
    },
];
const ARK_SUB_HINT: &str = "Volcengine Ark Coding Plan Subscription. Use your Coding Plan API key on https://ark.cn-beijing.volces.com/api/coding/v3 - never use pay-as-you-go https://ark.cn-beijing.volces.com/api/v3, which bypasses Coding Plan quota and bills extra per token. ToS: plan quota works only in supported interactive AI Coding tools - never use in non-AI tools or automated scripts (risk of abuse suspension).";
const MIMO_SUB_CURATED: &[CuratedModelSeed] = &[CuratedModelSeed {
    id: "mimo-v2.6-pro",
    label: "mimo-v2.6-pro (Token Plan)",
    context_length: None,
}];
const MIMO_SUB_HINT: &str = "Xiaomi MiMo Token Plan Subscription. Use a Token Plan key (tp-... or Team ttp-...) from your Token Plan console page on a token-plan-* host matching your console region (sgp Singapore, cn China, ams Europe). Never mix with sk- pay-as-you-go keys. Official rule: the exact Base URL shown on your Token Plan console page prevails; paste it here if different.";

/// Featured presets (C1 Table D order then GOAL-019 subscription presets appended).
pub static CLOUD_FEATURED_PRESETS: &[CloudPreset] = &[
    CloudPreset {
        id: "openrouter",
        display_name: "OpenRouter",
        short_label: "OpenRouter",
        default_base_url: "https://openrouter.ai/api/v1",
        alt_base_urls: &[],
        region_hint: OPENROUTER_HINT,
        protocol_family: ProtocolFamily::OpenaiChatCompletions,
        supports_model_listing: true,
        key_check: Some(KeyCheck::Path("/key")),
        curated_models: &[],
    },
    CloudPreset {
        id: "kimi-subscription",
        display_name: "Kimi (Subscription / Kimi Code)",
        short_label: "Kimi (Subscription)",
        default_base_url: "https://api.kimi.ai/coding/v1",
        alt_base_urls: &["https://api.kimi.com/coding/v1"],
        region_hint: KIMI_SUB_HINT,
        protocol_family: ProtocolFamily::OpenaiChatCompletions,
        supports_model_listing: true,
        key_check: None,
        curated_models: KIMI_SUB_CURATED,
    },
    CloudPreset {
        id: "moonshot",
        display_name: "Kimi (Platform / pay per token)",
        short_label: "Kimi (Platform)",
        default_base_url: "https://api.moonshot.ai/v1",
        alt_base_urls: &["https://api.moonshot.cn/v1"],
        region_hint: MOONSHOT_HINT,
        protocol_family: ProtocolFamily::OpenaiChatCompletions,
        supports_model_listing: true,
        key_check: None,
        curated_models: &[],
    },
    CloudPreset {
        id: "openai",
        display_name: "OpenAI",
        short_label: "OpenAI",
        default_base_url: "https://api.openai.com/v1",
        alt_base_urls: &[],
        region_hint: STANDARD_HINT,
        protocol_family: ProtocolFamily::OpenaiChatCompletions,
        supports_model_listing: true,
        key_check: None,
        curated_models: &[],
    },
    CloudPreset {
        id: "anthropic",
        display_name: "Anthropic",
        short_label: "Anthropic",
        default_base_url: "https://api.anthropic.com/v1",
        alt_base_urls: &[],
        region_hint: STANDARD_HINT,
        protocol_family: ProtocolFamily::AnthropicMessages,
        supports_model_listing: true,
        key_check: None,
        curated_models: &[],
    },
    CloudPreset {
        id: "gemini",
        display_name: "Gemini (OpenAI-compatible)",
        short_label: "Gemini",
        default_base_url: "https://generativelanguage.googleapis.com/v1beta/openai",
        alt_base_urls: &[],
        region_hint: STANDARD_HINT,
        protocol_family: ProtocolFamily::OpenaiChatCompletions,
        supports_model_listing: true,
        key_check: None,
        curated_models: &[],
    },
    CloudPreset {
        id: "deepseek",
        display_name: "DeepSeek",
        short_label: "DeepSeek",
        default_base_url: "https://api.deepseek.com/v1",
        alt_base_urls: &[],
        region_hint: STANDARD_HINT,
        protocol_family: ProtocolFamily::OpenaiChatCompletions,
        supports_model_listing: true,
        key_check: None,
        curated_models: &[],
    },
    CloudPreset {
        id: "groq",
        display_name: "Groq",
        short_label: "Groq",
        default_base_url: "https://api.groq.com/openai/v1",
        alt_base_urls: &[],
        region_hint: STANDARD_HINT,
        protocol_family: ProtocolFamily::OpenaiChatCompletions,
        supports_model_listing: true,
        key_check: None,
        curated_models: &[],
    },
    CloudPreset {
        id: "xai",
        display_name: "xAI",
        short_label: "xAI",
        default_base_url: "https://api.x.ai/v1",
        alt_base_urls: &[],
        region_hint: STANDARD_HINT,
        protocol_family: ProtocolFamily::OpenaiChatCompletions,
        supports_model_listing: true,
        key_check: None,
        curated_models: &[],
    },
    CloudPreset {
        id: "mistral",
        display_name: "Mistral",
        short_label: "Mistral",
        default_base_url: "https://api.mistral.ai/v1",
        alt_base_urls: &[],
        region_hint: STANDARD_HINT,
        protocol_family: ProtocolFamily::OpenaiChatCompletions,
        supports_model_listing: true,
        key_check: None,
        curated_models: &[],
    },
    CloudPreset {
        id: "qwen",
        display_name: "Qwen (DashScope)",
        short_label: "Qwen",
        default_base_url: "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
        alt_base_urls: &["https://dashscope.aliyuncs.com/compatible-mode/v1"],
        region_hint: QWEN_HINT,
        protocol_family: ProtocolFamily::OpenaiChatCompletions,
        supports_model_listing: true,
        key_check: None,
        curated_models: &[],
    },
    CloudPreset {
        id: "minimax",
        display_name: "MiniMax",
        short_label: "MiniMax",
        default_base_url: "https://api.minimax.io/v1",
        alt_base_urls: &["https://api.minimaxi.com/v1"],
        region_hint: MINIMAX_HINT,
        protocol_family: ProtocolFamily::OpenaiChatCompletions,
        supports_model_listing: true,
        key_check: None,
        curated_models: &[],
    },
    CloudPreset {
        id: "nvidia",
        display_name: "NVIDIA NIM",
        short_label: "NVIDIA",
        default_base_url: "https://integrate.api.nvidia.com/v1",
        alt_base_urls: &[],
        region_hint: "NVIDIA NIM hosted API (build.nvidia.com / integrate.api.nvidia.com). API keys from NVIDIA NIM console; Bearer auth, OpenAI-compatible chat.",
        protocol_family: ProtocolFamily::OpenaiChatCompletions,
        supports_model_listing: true,
        key_check: None,
        curated_models: &[],
    },
    CloudPreset {
        id: "huggingface",
        display_name: "Hugging Face Inference Providers",
        short_label: "Hugging Face",
        default_base_url: "https://router.huggingface.co/v1",
        alt_base_urls: &[],
        region_hint: "Hugging Face Inference Providers router. Use a token with Inference Providers permission from huggingface.co/settings/tokens; key check uses huggingface.co/api/whoami-v2.",
        protocol_family: ProtocolFamily::OpenaiChatCompletions,
        supports_model_listing: true,
        key_check: Some(KeyCheck::Url("https://huggingface.co/api/whoami-v2")),
        curated_models: &[],
    },
    CloudPreset {
        id: "meta",
        display_name: "Meta Model API",
        short_label: "Meta",
        default_base_url: "https://api.meta.ai/v1",
        alt_base_urls: &[],
        region_hint: "Meta Model API (Llama models on Meta hosted API, api.meta.ai/v1). Create an API key in the Meta developer console; OpenAI-compatible Bearer auth.",
        protocol_family: ProtocolFamily::OpenaiChatCompletions,
        supports_model_listing: true,
        key_check: None,
        curated_models: &[],
    },
    CloudPreset {
        id: "zai",
        display_name: "Z.AI (GLM)",
        short_label: "Z.AI GLM",
        default_base_url: "https://api.z.ai/api/paas/v4",
        alt_base_urls: &["https://open.bigmodel.cn/api/paas/v4"],
        region_hint: "Z.AI / Zhipu GLM PaaS API v4: Global https://api.z.ai/api/paas/v4, China https://open.bigmodel.cn/api/paas/v4. Keys are platform-bound; use matching region key.",
        protocol_family: ProtocolFamily::OpenaiChatCompletions,
        supports_model_listing: true,
        key_check: None,
        curated_models: &[],
    },
    CloudPreset {
        id: "siliconflow",
        display_name: "SiliconFlow",
        short_label: "SiliconFlow",
        default_base_url: "https://api.siliconflow.com/v1",
        alt_base_urls: &["https://api.siliconflow.cn/v1"],
        region_hint: "SiliconFlow international https://api.siliconflow.com/v1 and China https://api.siliconflow.cn/v1. Keys are domain-bound between .com and .cn accounts.",
        protocol_family: ProtocolFamily::OpenaiChatCompletions,
        supports_model_listing: true,
        key_check: None,
        curated_models: &[],
    },
    CloudPreset {
        id: "volcengine-ark",
        display_name: "Volcengine Ark (Doubao)",
        short_label: "Volcano Ark",
        default_base_url: "https://ark.cn-beijing.volces.com/api/v3",
        alt_base_urls: &[],
        region_hint: "ByteDance Volcano Engine Ark (Doubao models) https://ark.cn-beijing.volces.com/api/v3. Model ID can be a model id or endpoint id ep-...; API key from Volcengine Ark console.",
        protocol_family: ProtocolFamily::OpenaiChatCompletions,
        supports_model_listing: true,
        key_check: None,
        curated_models: &[],
    },
    CloudPreset {
        id: "stepfun",
        display_name: "StepFun",
        short_label: "StepFun",
        default_base_url: "https://api.stepfun.com/v1",
        alt_base_urls: &[],
        region_hint: "StepFun platform API https://api.stepfun.com/v1. Create API key in StepFun open platform console; Bearer auth and OpenAI-compatible chat.",
        protocol_family: ProtocolFamily::OpenaiChatCompletions,
        supports_model_listing: true,
        key_check: None,
        curated_models: &[],
    },
    CloudPreset {
        id: "deepinfra",
        display_name: "DeepInfra",
        short_label: "DeepInfra",
        default_base_url: "https://api.deepinfra.com/v1/openai",
        alt_base_urls: &[],
        region_hint: "Public model list without key check: Test connection reports Not verified until you confirm key with a short chat or provider console. API key from deepinfra.com dashboard.",
        protocol_family: ProtocolFamily::OpenaiChatCompletions,
        supports_model_listing: true,
        key_check: None,
        curated_models: &[],
    },
    CloudPreset {
        id: "requesty",
        display_name: "Requesty Router",
        short_label: "Requesty",
        default_base_url: "https://router.requesty.ai/v1",
        alt_base_urls: &[],
        region_hint: "Public model list without key check: Test connection reports Not verified until you confirm key with a short chat or provider console. API key from app.requesty.ai.",
        protocol_family: ProtocolFamily::OpenaiChatCompletions,
        supports_model_listing: true,
        key_check: None,
        curated_models: &[],
    },
    CloudPreset {
        id: "ollama-cloud",
        display_name: "Ollama Cloud",
        short_label: "Ollama Cloud",
        default_base_url: "https://ollama.com/v1",
        alt_base_urls: &[],
        region_hint: "Public model list without key check: Test connection reports Not verified until you confirm key with a short chat or provider console. Hosted Ollama Cloud (ollama.com, not local localhost:11434). API key from ollama.com settings.",
        protocol_family: ProtocolFamily::OpenaiChatCompletions,
        supports_model_listing: true,
        key_check: None,
        curated_models: &[],
    },
    CloudPreset {
        id: "aimlapi",
        display_name: "AI/ML API",
        short_label: "AI/ML API",
        default_base_url: "https://api.aimlapi.com/v1",
        alt_base_urls: &[],
        region_hint: "Public model list without key check: Test connection reports Not verified until you confirm key with a short chat or provider console. API key from aimlapi.com console.",
        protocol_family: ProtocolFamily::OpenaiChatCompletions,
        supports_model_listing: true,
        key_check: None,
        curated_models: &[],
    },
    CloudPreset {
        id: "edenai",
        display_name: "Eden AI",
        short_label: "Eden AI",
        default_base_url: "https://api.edenai.run/v3",
        alt_base_urls: &[],
        region_hint: "Public model list without key check: Test connection reports Not verified until you confirm key with a short chat or provider console. API key from app.edenai.run.",
        protocol_family: ProtocolFamily::OpenaiChatCompletions,
        supports_model_listing: true,
        key_check: None,
        curated_models: &[],
    },
    CloudPreset {
        id: "vercel-gateway",
        display_name: "Vercel AI Gateway",
        short_label: "Vercel AI",
        default_base_url: "https://ai-gateway.vercel.sh/v1",
        alt_base_urls: &[],
        region_hint: "Public model list without key check: Test connection reports Not verified until you confirm key with a short chat or provider console. API key from Vercel AI Gateway dashboard (AI_GATEWAY_API_KEY).",
        protocol_family: ProtocolFamily::OpenaiChatCompletions,
        supports_model_listing: true,
        key_check: None,
        curated_models: &[],
    },
    CloudPreset {
        id: "minimax-subscription",
        display_name: "MiniMax M Plan (Subscription)",
        short_label: "MiniMax (Sub)",
        default_base_url: "https://api.minimax.io/anthropic/v1",
        alt_base_urls: &[
            "https://api.minimax.cn/anthropic/v1",
            "https://api.minimax.io/v1",
            "https://api.minimax.cn/v1",
        ],
        region_hint: MINIMAX_SUB_HINT,
        protocol_family: ProtocolFamily::AnthropicMessages,
        supports_model_listing: true,
        key_check: None,
        curated_models: MINIMAX_SUB_CURATED,
    },
    CloudPreset {
        id: "qwen-subscription",
        display_name: "Qwen Coding Plan (Subscription)",
        short_label: "Qwen (Coding Sub)",
        default_base_url: "https://coding-intl.dashscope.aliyuncs.com/v1",
        alt_base_urls: &["https://coding.dashscope.aliyuncs.com/v1"],
        region_hint: QWEN_SUB_HINT,
        protocol_family: ProtocolFamily::OpenaiChatCompletions,
        supports_model_listing: false,
        key_check: None,
        curated_models: QWEN_SUB_CURATED,
    },
    CloudPreset {
        id: "volcengine-coding-subscription",
        display_name: "Volcengine Ark Coding Plan (Subscription)",
        short_label: "Ark (Coding Sub)",
        default_base_url: "https://ark.cn-beijing.volces.com/api/coding/v3",
        alt_base_urls: &[],
        region_hint: ARK_SUB_HINT,
        protocol_family: ProtocolFamily::OpenaiChatCompletions,
        supports_model_listing: false,
        key_check: None,
        curated_models: ARK_SUB_CURATED,
    },
    CloudPreset {
        id: "mimo-subscription",
        display_name: "Xiaomi MiMo Token Plan (Subscription)",
        short_label: "MiMo (Sub)",
        default_base_url: "https://token-plan-sgp.xiaomimimo.com/v1",
        alt_base_urls: &[
            "https://token-plan-cn.xiaomimimo.com/v1",
            "https://token-plan-ams.xiaomimimo.com/v1",
        ],
        region_hint: MIMO_SUB_HINT,
        protocol_family: ProtocolFamily::OpenaiChatCompletions,
        supports_model_listing: false,
        key_check: None,
        curated_models: MIMO_SUB_CURATED,
    },
];

/// Returns the 29 featured presets in fixed deterministic order.
pub fn cloud_preset_catalog() -> &'static [CloudPreset] {
    CLOUD_FEATURED_PRESETS
}

/// Returns preset ids whose `/models` endpoint returns a public catalog without checking the key.
pub static PUBLIC_MODEL_CATALOG_PRESETS: &[&str] = &[
    "deepinfra",
    "requesty",
    "ollama-cloud",
    "aimlapi",
    "edenai",
    "vercel-gateway",
];

/// Returns `true` when listing models alone cannot prove API key validity for `preset_id`.
pub fn cloud_listing_is_public(preset_id: &str) -> bool {
    PUBLIC_MODEL_CATALOG_PRESETS.contains(&preset_id)
}

/// Looks up a featured preset by exact `preset_id` (`custom` returns `None`).
pub fn cloud_preset(preset_id: &str) -> Option<&'static CloudPreset> {
    CLOUD_FEATURED_PRESETS.iter().find(|p| p.id == preset_id)
}
