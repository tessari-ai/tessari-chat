//! Shared model tabs (`All`, `Tessari.AI`, `Strata`, `qwen4_fast`, `Basalt`) and byte-size labels.

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ModelTab {
    #[default]
    All,
    TessariAi,
    Strata,
    Qwen4Fast,
    Basalt,
}

impl ModelTab {
    pub const ALL: [Self; 5] = [
        Self::All,
        Self::TessariAi,
        Self::Strata,
        Self::Qwen4Fast,
        Self::Basalt,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::All => "All",
            Self::TessariAi => "Tessari.AI",
            Self::Strata => "Strata",
            Self::Qwen4Fast => "qwen4_fast",
            Self::Basalt => "Basalt",
        }
    }
}

/// Human-readable provenance label distinguishing our downloads, run-configs and external folders.
pub fn model_source_origin_label(source: &str, path: &str) -> String {
    if source == "tessari" {
        return "Tessari download".to_string();
    }
    if path.starts_with("strata://") || source == "strata" {
        return "Strata run-config entry".to_string();
    }
    match source {
        "folder" => "External folder".to_string(),
        "lm-studio" => "LM Studio".to_string(),
        "ollama" => "Ollama".to_string(),
        other => other.to_string(),
    }
}

/// Matches one Library item against its selected tab.
pub fn library_tab_matches(
    tab: ModelTab,
    source: &str,
    engine: &str,
    publisher: Option<&str>,
    path: &str,
) -> bool {
    match tab {
        ModelTab::All => true,
        ModelTab::TessariAi => {
            path.split(['/', '\\']).any(|seg| seg == "tessari.ai")
                || publisher.is_some_and(|p| p.to_ascii_lowercase().contains("tessari-ai"))
        }
        ModelTab::Strata => {
            source == "strata" || engine == "Strata" || path.starts_with("strata://")
        }
        ModelTab::Qwen4Fast => engine == "qwen4_fast",
        ModelTab::Basalt => engine == "Basalt" || path.to_ascii_lowercase().ends_with(".basalt"),
    }
}

/// Empty-state hint for a Library tab (each tab names its own model kind and source).
pub fn library_empty_hint(tab: ModelTab) -> &'static str {
    match tab {
        ModelTab::All => "No models found yet. Download models from Model Search.",
        ModelTab::TessariAi => "No Tessari.AI models yet. Download them from Model Search -> Tessari.AI (saved under tessari.ai/ in your Models folder; see Settings -> Models).",
        ModelTab::Strata => "No Strata models found yet. Download them from Model Search -> Strata.",
        ModelTab::Qwen4Fast => "No qwen4_fast models yet. Download the pack from Model Search -> qwen4_fast (saved under qwen4-fast/ in your Models folder).",
        ModelTab::Basalt => "No Basalt models yet. Download a .basalt pack on Windows or Linux from Model Search -> Basalt (saved under basalt/ in your Models folder).",
    }
}

/// Decimal byte size (`B` / `KB` / `MB` / `GB`, 1 GB = 1e9 B to match Strata/HF labels).
pub fn format_byte_size(bytes: u64) -> String {
    if bytes < 1_000 {
        format!("{bytes} B")
    } else if bytes < 1_000_000 {
        format!("{:.1} KB", bytes as f64 / 1_000.0)
    } else if bytes < 1_000_000_000 {
        format!("{:.1} MB", bytes as f64 / 1_000_000.0)
    } else {
        format!("{:.2} GB", bytes as f64 / 1_000_000_000.0)
    }
}

/// One row of the official Strata catalog shown in the `Strata` tab.
#[derive(Debug, Clone, PartialEq)]
pub struct StrataCatalogRow {
    pub family: String,
    pub family_title: String,
    pub model: String,
    pub catalog_id: String,
    pub about: String,
    pub download_bytes: u64,
    pub ram_needed_gb: Option<f64>,
    pub on_this_pc: String,
    pub installed: bool,
}

/// Filters Strata catalog rows by case-insensitive query across family, title, model and about.
pub fn filter_strata_rows(items: &[StrataCatalogRow], query: &str) -> Vec<StrataCatalogRow> {
    let needle = query.trim().to_ascii_lowercase();
    if needle.is_empty() {
        return items.to_vec();
    }
    items
        .iter()
        .filter(|item| {
            item.family.to_ascii_lowercase().contains(&needle)
                || item.family_title.to_ascii_lowercase().contains(&needle)
                || item.model.to_ascii_lowercase().contains(&needle)
                || item.about.to_ascii_lowercase().contains(&needle)
        })
        .cloned()
        .collect()
}

/// A model family grouping Strata catalog variants in official catalog order.
#[derive(Debug, Clone, PartialEq)]
pub struct StrataFamilyGroup {
    pub family: String,
    pub family_title: String,
    pub variants: Vec<StrataCatalogRow>,
    pub min_download_bytes: u64,
    pub max_download_bytes: u64,
    pub installed_count: usize,
}

pub fn group_strata_families(items: &[StrataCatalogRow], query: &str) -> Vec<StrataFamilyGroup> {
    let mut groups: Vec<StrataFamilyGroup> = Vec::new();
    for row in filter_strata_rows(items, query) {
        if let Some(g) = groups.iter_mut().find(|g| g.family == row.family) {
            g.variants.push(row);
        } else {
            let family = row.family.clone();
            let family_title = row.family_title.clone();
            groups.push(StrataFamilyGroup {
                family,
                family_title,
                variants: vec![row],
                min_download_bytes: 0,
                max_download_bytes: 0,
                installed_count: 0,
            });
        }
    }
    for g in &mut groups {
        g.min_download_bytes = g
            .variants
            .iter()
            .map(|v| v.download_bytes)
            .min()
            .unwrap_or(0);
        g.max_download_bytes = g
            .variants
            .iter()
            .map(|v| v.download_bytes)
            .max()
            .unwrap_or(0);
        g.installed_count = g.variants.iter().filter(|v| v.installed).count();
    }
    groups
}

pub fn strata_family_meta_label(group: &StrataFamilyGroup) -> String {
    let count_label = if group.variants.len() == 1 {
        "1 variant".to_string()
    } else {
        format!("{} variants", group.variants.len())
    };
    let size_label = if group.min_download_bytes == 0 && group.max_download_bytes == 0 {
        download_size_label(0)
    } else if group.min_download_bytes == group.max_download_bytes {
        download_size_label(group.min_download_bytes)
    } else {
        format!(
            "{} - {}",
            download_size_label(group.min_download_bytes),
            download_size_label(group.max_download_bytes)
        )
    };
    if group.installed_count > 0 {
        format!(
            "{count_label} | {size_label} | {} installed",
            group.installed_count
        )
    } else {
        format!("{count_label} | {size_label}")
    }
}

pub fn strata_variant_by_choice<'a>(
    variants: &'a [StrataCatalogRow],
    choice: Option<&str>,
) -> Option<&'a StrataCatalogRow> {
    choice
        .and_then(|id| variants.iter().find(|v| v.catalog_id == id))
        .or_else(|| variants.first())
}

/// Size label for downloads/models where 0 means unknown rather than a real zero-byte file.
pub fn download_size_label(bytes: u64) -> String {
    if bytes == 0 {
        "size unknown".to_string()
    } else {
        format_byte_size(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_model_source_origin_label_distinguishes_downloads_run_configs_and_external() {
        assert_eq!(
            model_source_origin_label("tessari", "/m/strata/f"),
            "Tessari download"
        );
        assert_eq!(
            model_source_origin_label("strata", "strata://qwen"),
            "Strata run-config entry"
        );
        assert_eq!(
            model_source_origin_label("strata", "strata://x"),
            "Strata run-config entry"
        );
        assert_eq!(
            model_source_origin_label("folder", "/opt/work/llms/strata/models/a"),
            "External folder"
        );
        assert_eq!(
            model_source_origin_label("lm-studio", "/lm/a.gguf"),
            "LM Studio"
        );
        assert_eq!(model_source_origin_label("ollama", "/ollama/a"), "Ollama");
    }

    #[test]
    fn tabs_have_exact_labels_and_order() {
        // Explicit user directive (2026-12-28): specialized qwen4_fast and Basalt pack tabs beside existing three.
        assert_eq!(
            ModelTab::ALL.map(ModelTab::label),
            ["All", "Tessari.AI", "Strata", "qwen4_fast", "Basalt"]
        );
        assert_eq!(ModelTab::default(), ModelTab::All);
    }

    #[test]
    fn library_tab_matching_separates_tessari_strata_and_keeps_all() {
        assert!(library_tab_matches(
            ModelTab::All,
            "strata",
            "Strata",
            None,
            "strata://a"
        ));
        assert!(library_tab_matches(
            ModelTab::All,
            "folder",
            "llama.cpp",
            None,
            "/x/m.gguf"
        ));

        assert!(library_tab_matches(
            ModelTab::TessariAi,
            "tessari",
            "llama.cpp",
            None,
            "/root/models/tessari.ai/m1/a.gguf"
        ));
        assert!(library_tab_matches(
            ModelTab::TessariAi,
            "lm-studio",
            "llama.cpp",
            Some("Tessari-AI"),
            "/root/.lmstudio/m1/a.gguf"
        ));
        assert!(!library_tab_matches(
            ModelTab::TessariAi,
            "lm-studio",
            "llama.cpp",
            Some("Qwen"),
            "/root/.lmstudio/q.gguf"
        ));
        assert!(!library_tab_matches(
            ModelTab::TessariAi,
            "strata",
            "Strata",
            None,
            "strata://compact"
        ));

        assert!(library_tab_matches(
            ModelTab::Strata,
            "strata",
            "Strata",
            None,
            "strata://x"
        ));
        assert!(library_tab_matches(
            ModelTab::Strata,
            "folder",
            "Strata",
            None,
            "/opt/work/llms/strata/models/x/a.strata"
        ));
        assert!(!library_tab_matches(
            ModelTab::Strata,
            "tessari",
            "llama.cpp",
            None,
            "/root/models/tessari.ai/m/a.gguf"
        ));
    }

    #[test]
    fn library_empty_hint_per_tab_names_own_kind_and_never_leaks_strata() {
        assert_eq!(
            library_empty_hint(ModelTab::Strata),
            "No Strata models found yet. Download them from Model Search -> Strata."
        );
        assert!(library_empty_hint(ModelTab::TessariAi).contains("Tessari.AI"));
        let q = library_empty_hint(ModelTab::Qwen4Fast);
        assert!(
            q.contains("qwen4_fast"),
            "q4fast hint names qwen4_fast: {q}"
        );
        assert!(
            !q.contains("Strata"),
            "q4fast hint must not mention Strata: {q}"
        );
        let b = library_empty_hint(ModelTab::Basalt);
        assert!(b.contains("Basalt"), "basalt hint names Basalt: {b}");
        assert!(
            !b.contains("Strata"),
            "basalt hint must not mention Strata: {b}"
        );
    }

    #[test]
    fn byte_size_formatting_never_shows_zero_gb_for_real_sizes() {
        assert_eq!(format_byte_size(512), "512 B");
        assert_eq!(format_byte_size(2_000), "2.0 KB");
        assert_eq!(format_byte_size(17_846_456_268), "17.85 GB");
        assert_eq!(format_byte_size(42_500_000), "42.5 MB");
        assert_eq!(download_size_label(0), "size unknown");
        assert_eq!(download_size_label(28_051_256_304), "28.05 GB");
    }

    fn sample_family_rows() -> Vec<StrataCatalogRow> {
        vec![
            StrataCatalogRow {
                family: "qwen4-35b-a3b".to_string(),
                family_title: "Qwen Qwen4-35B-A3B".to_string(),
                model: "Compact".to_string(),
                catalog_id: "qwen4-35b-a3b-compact".to_string(),
                about: "compact build".to_string(),
                download_bytes: 28_051_256_304,
                ram_needed_gb: Some(27.0),
                on_this_pc: "fits".to_string(),
                installed: true,
            },
            StrataCatalogRow {
                family: "qwen4-35b-a3b".to_string(),
                family_title: "Qwen Qwen4-35B-A3B".to_string(),
                model: "Balanced".to_string(),
                catalog_id: "qwen4-35b-a3b-balanced".to_string(),
                about: "balanced build".to_string(),
                download_bytes: 37_658_309_616,
                ram_needed_gb: Some(36.0),
                on_this_pc: "fits".to_string(),
                installed: false,
            },
            StrataCatalogRow {
                family: "glimmer".to_string(),
                family_title: "Meta Muse-Glimmer 1.5 30B".to_string(),
                model: "GSQ-RCO-IQ3_S".to_string(),
                catalog_id: "glimmer-gsq-rco-iq3_s".to_string(),
                about: "glimmer build".to_string(),
                download_bytes: 17_100_000_000,
                ram_needed_gb: None,
                on_this_pc: "fits".to_string(),
                installed: false,
            },
        ]
    }

    #[test]
    fn strata_families_group_preserves_order_counts_and_size_range() {
        let rows = sample_family_rows();
        let groups = group_strata_families(&rows, "");
        assert_eq!(
            groups.len(),
            2,
            "61-row catalog collapses to families: {groups:?}"
        );
        assert_eq!(groups[0].family, "qwen4-35b-a3b");
        assert_eq!(groups[0].family_title, "Qwen Qwen4-35B-A3B");
        assert_eq!(groups[0].variants.len(), 2);
        assert_eq!(groups[0].min_download_bytes, 28_051_256_304);
        assert_eq!(groups[0].max_download_bytes, 37_658_309_616);
        assert_eq!(groups[0].installed_count, 1);
        assert_eq!(groups[1].family, "glimmer");
        assert_eq!(groups[1].installed_count, 0);

        assert_eq!(
            strata_family_meta_label(&groups[0]),
            "2 variants | 28.05 GB - 37.66 GB | 1 installed"
        );
        assert_eq!(strata_family_meta_label(&groups[1]), "1 variant | 17.10 GB");

        // Query narrows variants inside families and drops empty families, order kept.
        let filtered = group_strata_families(&rows, "balanced");
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].family, "qwen4-35b-a3b");
        assert_eq!(filtered[0].variants.len(), 1);
        assert_eq!(filtered[0].variants[0].catalog_id, "qwen4-35b-a3b-balanced");
        assert_eq!(filtered[0].min_download_bytes, 37_658_309_616);
        assert_eq!(filtered[0].max_download_bytes, 37_658_309_616);
        assert_eq!(filtered[0].installed_count, 0);

        let by_family_name = group_strata_families(&rows, "glimmer");
        assert_eq!(by_family_name.len(), 1);
        assert_eq!(by_family_name[0].family, "glimmer");
        assert_eq!(group_strata_families(&rows, "no-such-model").len(), 0);

        let empty: Vec<StrataCatalogRow> = Vec::new();
        assert!(group_strata_families(&empty, "").is_empty());
    }

    #[test]
    fn strata_variant_choice_selects_requested_or_first_variant() {
        let rows = sample_family_rows();
        let groups = group_strata_families(&rows, "");
        let g = &groups[0];
        assert_eq!(
            strata_variant_by_choice(&g.variants, None).map(|r| r.catalog_id.as_str()),
            Some("qwen4-35b-a3b-compact")
        );
        assert_eq!(
            strata_variant_by_choice(&g.variants, Some("qwen4-35b-a3b-balanced"))
                .map(|r| r.catalog_id.as_str()),
            Some("qwen4-35b-a3b-balanced")
        );
        // Unknown / foreign variant choice falls back to first variant of THIS family only.
        assert_eq!(
            strata_variant_by_choice(&g.variants, Some("glimmer-gsq-rco-iq3_s"))
                .map(|r| r.catalog_id.as_str()),
            Some("qwen4-35b-a3b-compact")
        );
        assert!(strata_variant_by_choice(&[], Some("anything")).is_none());
    }

    #[test]
    fn strata_rows_filter_matches_family_model_and_about() {
        let rows = vec![
            StrataCatalogRow {
                family: "qwen4-35b-a3b".to_string(),
                family_title: "Qwen4-35B-A3B".to_string(),
                model: "Compact".to_string(),
                catalog_id: "qwen4-35b-a3b-compact".to_string(),
                about: "smallest build".to_string(),
                download_bytes: 28_051_256_304,
                ram_needed_gb: Some(27.0),
                on_this_pc: "fits".to_string(),
                installed: true,
            },
            StrataCatalogRow {
                family: "glimmer".to_string(),
                family_title: "Muse Glimmer".to_string(),
                model: "GSQ-RCO-IQ3_S".to_string(),
                catalog_id: "glimmer-gsq-rco-iq3_s".to_string(),
                about: "balanced".to_string(),
                download_bytes: 17_100_000_000,
                ram_needed_gb: None,
                on_this_pc: "fits".to_string(),
                installed: false,
            },
        ];
        assert_eq!(filter_strata_rows(&rows, "compact").len(), 1);
        assert_eq!(filter_strata_rows(&rows, "GLIMMER").len(), 1);
        assert_eq!(filter_strata_rows(&rows, "smallest").len(), 1);
        assert_eq!(filter_strata_rows(&rows, "  ").len(), 2);
        assert_eq!(filter_strata_rows(&rows, "no-such-thing").len(), 0);
    }
    #[test]
    fn library_tessari_ai_tab_excludes_qwen4_basalt_and_general_hf_downloads() {
        // Screenshot #23: qwen4_fast pack under qwen4-fast/ has source == "tessari" (app models root tag).
        assert!(!library_tab_matches(
            ModelTab::TessariAi,
            "tessari",
            "qwen4_fast",
            None,
            "/root/models/qwen4-fast/Qwen4-35B-A3B-iq3_xxs"
        ));
        assert!(!library_tab_matches(
            ModelTab::TessariAi,
            "tessari",
            "Basalt",
            None,
            "/root/models/basalt/nvfp4/m.basalt"
        ));
        assert!(!library_tab_matches(
            ModelTab::TessariAi,
            "tessari",
            "llama.cpp",
            Some("Qwen"),
            "/root/models/org/a.gguf"
        ));
        // Positive controls: real Tessari.AI paths (slash/backslash) and publisher match.
        assert!(library_tab_matches(
            ModelTab::TessariAi,
            "tessari",
            "llama.cpp",
            None,
            "/root/models/tessari.ai/m1/a.gguf"
        ));
        assert!(library_tab_matches(
            ModelTab::TessariAi,
            "tessari",
            "llama.cpp",
            None,
            "C:\\models\\tessari.ai\\m1\\a.gguf"
        ));
        assert!(library_tab_matches(
            ModelTab::TessariAi,
            "lm-studio",
            "llama.cpp",
            Some("tessari-ai"),
            "/root/.lmstudio/m1/a.gguf"
        ));
        // Other tabs still own those packs; All keeps everything.
        assert!(library_tab_matches(
            ModelTab::Qwen4Fast,
            "tessari",
            "qwen4_fast",
            None,
            "/root/models/qwen4-fast/Qwen4-35B-A3B-iq3_xxs"
        ));
        assert!(library_tab_matches(
            ModelTab::Basalt,
            "tessari",
            "Basalt",
            None,
            "/root/models/basalt/nvfp4/m.basalt"
        ));
        assert!(library_tab_matches(
            ModelTab::All,
            "tessari",
            "qwen4_fast",
            None,
            "/root/models/qwen4-fast/Qwen4-35B-A3B-iq3_xxs"
        ));
    }
}
