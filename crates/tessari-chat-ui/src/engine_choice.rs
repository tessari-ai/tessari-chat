//! Pure local-model engine choice candidates, default selection and override validation.

/// Model family grouping for compatible launch engines.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EngineFamily {
    Gguf,
    Mlx,
    Strata,
    Qwen4Fast,
    Basalt,
}

/// One selectable installed engine option (`recommended` marks the auto-picked best default).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineChoice {
    pub id: String,
    pub label: String,
    pub recommended: bool,
}

/// Classifies model path/hint into its launch family.
pub fn model_family_for(path: &str, engine_hint: &str) -> EngineFamily {
    let lower = path.to_ascii_lowercase();
    if engine_hint.eq_ignore_ascii_case("qwen4_fast") || lower.contains("/qwen4-fast/") {
        return EngineFamily::Qwen4Fast;
    }
    if lower.ends_with(".basalt") || engine_hint.eq_ignore_ascii_case("basalt") {
        return EngineFamily::Basalt;
    }
    if lower.starts_with("strata://")
        || lower.ends_with(".strata")
        || engine_hint.eq_ignore_ascii_case("strata")
    {
        EngineFamily::Strata
    } else if lower.ends_with(".safetensors") || engine_hint.eq_ignore_ascii_case("mlx") {
        EngineFamily::Mlx
    } else {
        EngineFamily::Gguf
    }
}

/// True for installed llama-server compatible provider ids offered for GGUF.
pub fn is_llama_provider_id(id: &str) -> bool {
    matches!(id, "llama.cpp" | "turboquant" | "prism")
}

/// Human-readable short label for an engine choice id.
pub fn engine_label(id: &str) -> String {
    match id {
        "llama.cpp" => "llama.cpp".to_string(),
        "turboquant" => "TurboQuant".to_string(),
        "prism" => "Prism".to_string(),
        "mlx" => "MLX".to_string(),
        "strata" => "Strata".to_string(),
        "qwen4_fast" => "qwen4_fast".to_string(),
        "basalt" => "Basalt".to_string(),
        other => other.to_string(),
    }
}

/// Validates an explicit engine override against target model family.
pub fn validate_engine_override(id: &str, family: EngineFamily) -> Result<(), String> {
    let ok = match family {
        EngineFamily::Gguf => is_llama_provider_id(id),
        EngineFamily::Mlx => id == "mlx",
        EngineFamily::Strata => id == "strata",
        EngineFamily::Qwen4Fast => id == "qwen4_fast",
        EngineFamily::Basalt => id == "basalt",
    };
    if ok {
        Ok(())
    } else {
        Err(format!(
            "engine '{id}' is not compatible with {family:?} model family"
        ))
    }
}

/// Builds ordered choices from ONLY installed runtimes; first element is auto-default best.
pub fn engine_choices_for_family(
    family: EngineFamily,
    installed_ids: &[String],
    preferred_gguf: &str,
) -> Vec<EngineChoice> {
    let candidates: Vec<&str> = match family {
        EngineFamily::Gguf => {
            let mut out: Vec<&str> = Vec::new();
            for id in [preferred_gguf, "llama.cpp", "turboquant", "prism"] {
                if !id.is_empty()
                    && is_llama_provider_id(id)
                    && installed_ids.iter().any(|seen| seen == id)
                    && !out.contains(&id)
                {
                    out.push(id);
                }
            }
            out
        }
        EngineFamily::Mlx => ["mlx"]
            .into_iter()
            .filter(|id| installed_ids.iter().any(|seen| seen == id))
            .collect(),
        EngineFamily::Strata => ["strata"]
            .into_iter()
            .filter(|id| installed_ids.iter().any(|seen| seen == id))
            .collect(),
        EngineFamily::Qwen4Fast => ["qwen4_fast"]
            .into_iter()
            .filter(|id| installed_ids.iter().any(|seen| seen == id))
            .collect(),
        EngineFamily::Basalt => ["basalt"]
            .into_iter()
            .filter(|id| installed_ids.iter().any(|seen| seen == id))
            .collect(),
    };
    candidates
        .into_iter()
        .enumerate()
        .map(|(idx, id)| EngineChoice {
            id: id.to_string(),
            label: engine_label(id),
            recommended: idx == 0,
        })
        .collect()
}

/// Keeps user's manual choice when still valid in `choices`, else auto-selects default first.
pub fn normalize_engine_selection(
    choices: &[EngineChoice],
    current: Option<&str>,
) -> Option<String> {
    if let Some(cur) = current {
        if let Some(found) = choices.iter().find(|c| c.id == cur) {
            return Some(found.id.clone());
        }
    }
    choices.first().map(|c| c.id.clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_model_family_for_classifies_paths_and_hints() {
        assert_eq!(model_family_for("strata://qwen", ""), EngineFamily::Strata);
        assert_eq!(
            model_family_for("/m/x/Qwen.strata", ""),
            EngineFamily::Strata
        );
        assert_eq!(
            model_family_for("/m/folder", "Strata"),
            EngineFamily::Strata
        );
        assert_eq!(
            model_family_for("/m/model.safetensors", ""),
            EngineFamily::Mlx
        );
        assert_eq!(model_family_for("/m/folder", "MLX"), EngineFamily::Mlx);
        assert_eq!(
            model_family_for("/m/model.gguf", "llama.cpp"),
            EngineFamily::Gguf
        );
    }

    #[test]
    fn test_gguf_choices_offer_only_installed_with_preferred_default() {
        let installed = vec![
            "llama.cpp".to_string(),
            "turboquant".to_string(),
            "mlx".to_string(),
        ];
        let choices = engine_choices_for_family(EngineFamily::Gguf, &installed, "turboquant");
        let ids: Vec<&str> = choices.iter().map(|c| c.id.as_str()).collect();
        assert_eq!(
            ids,
            vec!["turboquant", "llama.cpp"],
            "preferred turboquant first, only installed gguf providers: {ids:?}"
        );
        assert!(choices[0].recommended && !choices[1].recommended);

        // preferred missing from installed -> fallback llama.cpp
        let c2 = engine_choices_for_family(EngineFamily::Gguf, &["llama.cpp".to_string()], "prism");
        assert_eq!(c2.len(), 1);
        assert_eq!(c2[0].id, "llama.cpp");
        assert!(c2[0].recommended);
    }

    #[test]
    fn test_family_choices_for_mlx_and_strata_only_when_installed() {
        let both = vec![
            "mlx".to_string(),
            "strata".to_string(),
            "llama.cpp".to_string(),
        ];
        let m = engine_choices_for_family(EngineFamily::Mlx, &both, "llama.cpp");
        assert_eq!(m.len(), 1);
        assert_eq!(m[0].id, "mlx");
        let s = engine_choices_for_family(EngineFamily::Strata, &both, "llama.cpp");
        assert_eq!(s.len(), 1);
        assert_eq!(s[0].id, "strata");
        assert!(engine_choices_for_family(
            EngineFamily::Mlx,
            &["llama.cpp".to_string()],
            "llama.cpp"
        )
        .is_empty());
        assert!(engine_choices_for_family(EngineFamily::Strata, &[], "llama.cpp").is_empty());
    }

    #[test]
    fn test_normalize_engine_selection_keeps_valid_manual_and_resets_else() {
        let choices = engine_choices_for_family(
            EngineFamily::Gguf,
            &["llama.cpp".to_string(), "prism".to_string()],
            "llama.cpp",
        );
        assert_eq!(
            normalize_engine_selection(&choices, Some("prism")).as_deref(),
            Some("prism")
        );
        assert_eq!(
            normalize_engine_selection(&choices, Some("gone")).as_deref(),
            Some("llama.cpp")
        );
        assert_eq!(
            normalize_engine_selection(&choices, None).as_deref(),
            Some("llama.cpp")
        );
        assert_eq!(normalize_engine_selection(&[], None), None);
    }

    #[test]
    fn test_qwen4_fast_and_basalt_families_detected_and_offered_only_when_installed() {
        assert_eq!(
            model_family_for("/m/qwen4-fast/Pack", "qwen4_fast"),
            EngineFamily::Qwen4Fast
        );
        assert_eq!(
            model_family_for("/m/Qwen4-35B-A3B-NVFP4.basalt", "Basalt"),
            EngineFamily::Basalt
        );
        assert_eq!(
            model_family_for("/m/Qwen4-35B-A3B-NVFP4.basalt", ""),
            EngineFamily::Basalt
        );
        assert_eq!(
            model_family_for("/m/qwen4_iq.q4iq", "qwen4_fast"),
            EngineFamily::Qwen4Fast
        );
        let installed = vec![
            "qwen4_fast".to_string(),
            "basalt".to_string(),
            "llama.cpp".to_string(),
        ];
        let qc = engine_choices_for_family(EngineFamily::Qwen4Fast, &installed, "llama.cpp");
        assert_eq!(qc.len(), 1);
        assert_eq!(qc[0].id, "qwen4_fast");
        assert_eq!(qc[0].label, "qwen4_fast");
        let bc = engine_choices_for_family(EngineFamily::Basalt, &installed, "llama.cpp");
        assert_eq!(bc.len(), 1);
        assert_eq!(bc[0].id, "basalt");
        assert_eq!(bc[0].label, "Basalt");
        assert!(engine_choices_for_family(
            EngineFamily::Qwen4Fast,
            &["llama.cpp".into()],
            "llama.cpp"
        )
        .is_empty());
        assert!(engine_choices_for_family(EngineFamily::Basalt, &[], "llama.cpp").is_empty());
        assert!(validate_engine_override("qwen4_fast", EngineFamily::Qwen4Fast).is_ok());
        assert!(validate_engine_override("basalt", EngineFamily::Basalt).is_ok());
        assert!(validate_engine_override("llama.cpp", EngineFamily::Qwen4Fast).is_err());
        assert!(validate_engine_override("qwen4_fast", EngineFamily::Gguf).is_err());
        assert!(validate_engine_override("mlx", EngineFamily::Basalt).is_err());
    }

    #[test]
    fn test_validate_engine_override_rejects_cross_family_and_unknown() {
        assert!(validate_engine_override("turboquant", EngineFamily::Gguf).is_ok());
        assert!(validate_engine_override("mlx", EngineFamily::Mlx).is_ok());
        assert!(validate_engine_override("strata", EngineFamily::Strata).is_ok());
        assert!(validate_engine_override("mlx", EngineFamily::Gguf).is_err());
        assert!(validate_engine_override("llama.cpp", EngineFamily::Mlx).is_err());
        assert!(validate_engine_override("llama.cpp", EngineFamily::Strata).is_err());
        assert!(validate_engine_override("unknown-engine", EngineFamily::Gguf).is_err());
    }
}
