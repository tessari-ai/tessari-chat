//! Monochrome outline brand marks for cloud providers (`assets/providers/*.svg`).
//! Tinted with semantic `Theme` text tokens (`currentColor`) for dark and light themes.

/// Embedded monochrome SVG bytes for a cloud preset id (`custom` covers custom endpoints).
pub fn provider_icon_bytes(preset_id: &str) -> &'static [u8] {
    match preset_id {
        "openrouter" => include_bytes!("../assets/providers/openrouter.svg"),
        "kimi-subscription" => include_bytes!("../assets/providers/kimi.svg"),
        "minimax-subscription" => include_bytes!("../assets/providers/minimax-subscription.svg"),
        "qwen-subscription" => include_bytes!("../assets/providers/qwen-subscription.svg"),
        "volcengine-coding-subscription" => {
            include_bytes!("../assets/providers/volcengine-coding-subscription.svg")
        }
        "mimo-subscription" => include_bytes!("../assets/providers/mimo-subscription.svg"),
        "moonshot" => include_bytes!("../assets/providers/moonshot.svg"),
        "openai" => include_bytes!("../assets/providers/openai.svg"),
        "anthropic" => include_bytes!("../assets/providers/anthropic.svg"),
        "gemini" => include_bytes!("../assets/providers/gemini.svg"),
        "deepseek" => include_bytes!("../assets/providers/deepseek.svg"),
        "groq" => include_bytes!("../assets/providers/groq.svg"),
        "xai" => include_bytes!("../assets/providers/xai.svg"),
        "mistral" => include_bytes!("../assets/providers/mistral.svg"),
        "qwen" => include_bytes!("../assets/providers/qwen.svg"),
        "minimax" => include_bytes!("../assets/providers/minimax.svg"),
        "nvidia" => include_bytes!("../assets/providers/nvidia.svg"),
        "huggingface" => include_bytes!("../assets/providers/huggingface.svg"),
        "meta" => include_bytes!("../assets/providers/meta.svg"),
        "zai" => include_bytes!("../assets/providers/zai.svg"),
        "siliconflow" => include_bytes!("../assets/providers/siliconflow.svg"),
        "volcengine-ark" => include_bytes!("../assets/providers/volcengine-ark.svg"),
        "stepfun" => include_bytes!("../assets/providers/stepfun.svg"),
        "deepinfra" => include_bytes!("../assets/providers/deepinfra.svg"),
        "requesty" => include_bytes!("../assets/providers/requesty.svg"),
        "ollama-cloud" => include_bytes!("../assets/providers/ollama-cloud.svg"),
        "aimlapi" => include_bytes!("../assets/providers/aimlapi.svg"),
        "edenai" => include_bytes!("../assets/providers/edenai.svg"),
        "vercel-gateway" => include_bytes!("../assets/providers/vercel-gateway.svg"),
        _ => include_bytes!("../assets/providers/custom.svg"),
    }
}

/// Compact logo edge length in pixels inside preset chips.
pub fn provider_logo_px() -> f32 {
    14.0
}

#[cfg(test)]
mod tests {
    #[test]
    fn all_featured_presets_have_distinct_ascii_monochrome_svgs() {
        let mut seen = std::collections::BTreeSet::new();
        let generic = super::provider_icon_bytes("__non_catalog_fallback_probe__");
        for p in tessari_chat_types::cloud_preset_catalog() {
            let b = super::provider_icon_bytes(p.id);
            assert_ne!(
                b, generic,
                "preset {} must use its own brand SVG, not generic fallback",
                p.id
            );
            assert!(b.is_ascii());
            let s = std::str::from_utf8(b).unwrap_or("");
            assert!(s.contains("viewBox=\"0 0 24 24\"") && s.contains("currentColor"));
            assert!(
                seen.insert(s),
                "icon bytes must differ per preset brand: {}",
                p.id
            );
        }
        assert!(seen.len() >= 25, "at least 25 distinct brand marks");
        assert_eq!(
            seen.len(),
            29,
            "GOAL-019 adds 4 distinct monochrome subscription icons"
        );
        assert_eq!(super::provider_logo_px(), 14.0);
    }
}
