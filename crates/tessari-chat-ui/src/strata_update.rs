//! Pure update-check decision and managed-path helper for the Strata engine card.

/// Button label for checking feed without installing.
pub const STRATA_CHECK_UPDATES_LABEL: &str = "Check for updates";

/// Result of checking our managed Strata engine against the official release manifest.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct StrataUpdateCheck {
    pub installed_managed: bool,
    pub current_version: Option<String>,
    pub available_version: String,
    pub update_available: bool,
    pub status_text: String,
}

/// True when the resolved Strata CLI path is our managed `strata-engine/current` binary.
pub fn is_managed_strata_cli_path(path: &str) -> bool {
    let norm = path.replace('\\', "/");
    norm.trim_end_matches('/')
        .ends_with("/strata-engine/current/bin/strata")
}

fn version_parts(v: &str) -> Vec<u64> {
    v.split('.')
        .map(|part| {
            let digits: String = part.chars().take_while(|c| c.is_ascii_digit()).collect();
            digits.parse::<u64>().unwrap_or(0)
        })
        .collect()
}

fn version_gt(a: &str, b: &str) -> bool {
    let pa = version_parts(a);
    let pb = version_parts(b);
    for i in 0..pa.len().max(pb.len()) {
        let x = pa.get(i).copied().unwrap_or(0);
        let y = pb.get(i).copied().unwrap_or(0);
        if x != y {
            return x > y;
        }
    }
    false
}

/// Decides whether a newer official version exists for an installed managed Strata engine.
pub fn evaluate_strata_update(
    installed_managed: bool,
    current_version: Option<&str>,
    available_version: &str,
) -> StrataUpdateCheck {
    if !installed_managed {
        return StrataUpdateCheck {
            installed_managed: false,
            current_version: current_version.map(str::to_string),
            available_version: available_version.to_string(),
            update_available: false,
            status_text: String::new(),
        };
    }
    match current_version {
        Some(cur) if version_gt(available_version, cur) => StrataUpdateCheck {
            installed_managed: true,
            current_version: Some(cur.to_string()),
            available_version: available_version.to_string(),
            update_available: true,
            status_text: format!("Update available: {cur} -> {available_version}"),
        },
        Some(cur) => StrataUpdateCheck {
            installed_managed: true,
            current_version: Some(cur.to_string()),
            available_version: available_version.to_string(),
            update_available: false,
            status_text: format!("Up to date: {cur}"),
        },
        None => StrataUpdateCheck {
            installed_managed: true,
            current_version: None,
            available_version: available_version.to_string(),
            update_available: true,
            status_text: format!(
                "Update available to {available_version} (current version unknown)"
            ),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_is_managed_strata_cli_path_matches_only_managed_layout() {
        assert_eq!(STRATA_CHECK_UPDATES_LABEL, "Check for updates");
        assert!(is_managed_strata_cli_path(
            "/Users/boogvar/.tessari.ai/tessari-chat/engines/strata-engine/current/bin/strata"
        ));
        assert!(!is_managed_strata_cli_path(
            "/Users/boogvar/.local/bin/strata"
        ));
        assert!(!is_managed_strata_cli_path(
            "/Applications/Strata.app/Contents/Resources/control/bin/strata"
        ));
        assert!(!is_managed_strata_cli_path(""));
    }

    #[test]
    fn test_evaluate_strata_update_decides_up_to_date_and_available_versions() {
        let not_installed = evaluate_strata_update(false, None, "0.1.96");
        assert!(!not_installed.installed_managed);
        assert!(!not_installed.update_available);

        let same = evaluate_strata_update(true, Some("0.1.96"), "0.1.96");
        assert!(same.installed_managed);
        assert!(!same.update_available, "same version is not an update");
        assert!(same.status_text.contains("Up to date"));

        let older = evaluate_strata_update(true, Some("0.1.97"), "0.1.96");
        assert!(
            !older.update_available,
            "older feed version never downgrades local install"
        );

        let newer = evaluate_strata_update(true, Some("0.1.96"), "0.1.100");
        assert!(
            newer.update_available,
            "numeric segment compare must treat 0.1.100 as newer than 0.1.96"
        );
        assert_eq!(newer.available_version, "0.1.100");
        assert!(newer.status_text.contains("0.1.96") && newer.status_text.contains("0.1.100"));

        let unknown_local = evaluate_strata_update(true, None, "0.1.96");
        assert!(
            unknown_local.update_available,
            "unknown local version on existing managed install may be refreshed"
        );
    }
}
