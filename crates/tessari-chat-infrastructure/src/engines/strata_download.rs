//! Strata full-set download stream over official `strata install` with JSONL progress.

use std::path::Path;

#[cfg(test)]
mod tests;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StrataProgressUpdate {
    Bytes { done: u64, total: u64 },
    Finished,
    Failed(String),
}

#[derive(Debug, Default)]
pub struct StrataProgressAggregator {
    expected_total: u64,
    per_label: std::collections::BTreeMap<String, (u64, u64)>,
    saw_done_ok: bool,
}

impl StrataProgressAggregator {
    pub fn new(expected_total: u64) -> Self {
        Self {
            expected_total,
            per_label: std::collections::BTreeMap::new(),
            saw_done_ok: false,
        }
    }

    pub fn handle_line(&mut self, line: &str) -> Option<StrataProgressUpdate> {
        #[derive(serde::Deserialize)]
        struct EventLine {
            event: String,
            #[serde(default)]
            label: Option<String>,
            #[serde(default)]
            done_bytes: Option<u64>,
            #[serde(default)]
            total_bytes: Option<u64>,
            #[serde(default)]
            message: Option<String>,
            #[serde(default)]
            exit_code: Option<i64>,
        }
        let parsed: EventLine = serde_json::from_str(line.trim()).ok()?;
        match parsed.event.as_str() {
            "progress" => {
                let label = parsed.label.unwrap_or_default();
                let done = parsed.done_bytes.unwrap_or(0);
                let total = parsed.total_bytes.unwrap_or(0);
                self.per_label.insert(label, (done, total));
                let mut sum_done = 0u64;
                let mut sum_total = 0u64;
                for (d, t) in self.per_label.values() {
                    sum_done = sum_done.saturating_add(*d);
                    sum_total = sum_total.saturating_add(*t);
                }
                Some(StrataProgressUpdate::Bytes {
                    done: sum_done,
                    total: sum_total.max(self.expected_total),
                })
            }
            "error" => {
                Some(StrataProgressUpdate::Failed(parsed.message.unwrap_or_else(
                    || "strata install reported an error".to_string(),
                )))
            }
            "done" => {
                if parsed.exit_code == Some(0) {
                    self.saw_done_ok = true;
                    Some(StrataProgressUpdate::Finished)
                } else {
                    Some(StrataProgressUpdate::Failed(format!(
                        "strata install exited with code {:?}",
                        parsed.exit_code
                    )))
                }
            }
            _ => None,
        }
    }

    pub fn saw_done_ok(&self) -> bool {
        self.saw_done_ok
    }
}

/// Target download folder for a UI Strata catalog row: `<effective_models_root>/strata/<safe folder>`.
pub fn strata_download_target_dir(
    effective_models_root: &Path,
    family: &str,
    model: &str,
    catalog_id: &str,
) -> std::path::PathBuf {
    let raw = if catalog_id.trim().is_empty() {
        format!("{family}-{model}")
    } else {
        catalog_id.trim().to_string()
    };
    let folder = super::strata_catalog::safe_model_folder_name(&raw);
    tessari_chat_constants::models_dir::scoped_models_dir(effective_models_root, "strata")
        .join(folder)
}

/// Official installer argv: never starts serving, emits JSONL progress, writes weights under `models_dir`.
pub fn strata_install_args(family: &str, model: &str, models_dir: &Path) -> Vec<String> {
    vec![
        "install".to_string(),
        "--".to_string(),
        "--family".to_string(),
        family.to_string(),
        "--model".to_string(),
        model.to_string(),
        "--models-dir".to_string(),
        models_dir.to_string_lossy().into_owned(),
        "--data-dir".to_string(),
        models_dir.to_string_lossy().into_owned(),
        "--yes".to_string(),
        "--no-start".to_string(),
        "--output".to_string(),
        "jsonl".to_string(),
    ]
}
