//! Classification of main model variants vs optional companion files in an HF repo.

use crate::app::CatalogFileInfo;

/// True for companion parts of a repo (e.g. `mmproj` vision projectors), not main quant variants.
pub(crate) fn is_repo_companion_file(file_name: &str) -> bool {
    let low = file_name.to_ascii_lowercase();
    low.contains("mmproj") || matches!(low.as_str(), "mtp.safetensors" | "dflash2.safetensors")
}

/// Main model files offered in the model variant dropdown (companions excluded).
pub(crate) fn main_variant_files(files: &[CatalogFileInfo]) -> Vec<&CatalogFileInfo> {
    files
        .iter()
        .filter(|f| !is_repo_companion_file(&f.name))
        .collect()
}

/// Optional companion files offered in their own section with Download buttons.
pub(crate) fn repo_companion_files(files: &[CatalogFileInfo]) -> Vec<&CatalogFileInfo> {
    files
        .iter()
        .filter(|f| is_repo_companion_file(&f.name))
        .collect()
}

/// Default selected main variant: first non-companion file (never mmproj when a model file exists).
pub(crate) fn default_catalog_choice(files: &[CatalogFileInfo]) -> Option<String> {
    main_variant_files(files).first().map(|f| f.name.clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn info(name: &str, size_bytes: u64) -> CatalogFileInfo {
        CatalogFileInfo {
            name: name.to_string(),
            size_bytes,
        }
    }

    #[test]
    fn test_repo_companion_split_separates_mmproj_from_main_variants_and_keeps_mtp_model_variant() {
        // Arrange: mmproj listed first to stress default choice.
        let files = vec![
            info("mmproj-Qwen4-35B-A3B-BF16.gguf", 903_000_000),
            info("Qwen4-35B-A3B-Q4_K_M.gguf", 19_000_000_000),
            info("Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf", 20_000_000_000),
        ];

        // Act
        let main = main_variant_files(&files);
        let comps = repo_companion_files(&files);
        let choice = default_catalog_choice(&files);

        // Assert
        assert_eq!(
            main.len(),
            2,
            "mmproj must not be a main model variant: {main:?}"
        );
        assert_eq!(comps.len(), 1, "mmproj must be offered as companion part");
        assert_eq!(comps[0].name, "mmproj-Qwen4-35B-A3B-BF16.gguf");
        assert_eq!(choice.as_deref(), Some("Qwen4-35B-A3B-Q4_K_M.gguf"));

        // Full -mtp.gguf quant variants in Bonsai-style repos are main models, not sidecars.
        let bonsai = vec![
            info("Ternary-2.5-Uncensored-Q2_0-mtp.gguf", 7_912_178_944),
            info("Ternary-2.5-Uncensored-Q2_0.gguf", 7_673_194_848),
        ];
        assert_eq!(main_variant_files(&bonsai).len(), 2);
        assert!(repo_companion_files(&bonsai).is_empty());

        // safetensors mtp sidecar is a companion.
        assert!(is_repo_companion_file("mtp.safetensors"));
        assert!(is_repo_companion_file("dflash2.safetensors"));
        assert!(!is_repo_companion_file("model.safetensors"));
    }

    #[test]
    fn test_default_catalog_choice_empty_or_all_companions_returns_none() {
        assert_eq!(default_catalog_choice(&[]), None);
        let only_comp = vec![info("mmproj-only.gguf", 100)];
        assert_eq!(default_catalog_choice(&only_comp), None);
    }
}
