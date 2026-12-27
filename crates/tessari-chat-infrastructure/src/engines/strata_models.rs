//! Strata installed-model discovery: `strata models list` names ONE entry
//! per model (run config), while a model folder holds many files (main
//! weights, drafter, mmproj, PLE, `.done` markers). These helpers give the
//! app the same "one model" view the Strata app shows.

use std::path::PathBuf;

/// One installed Strata model (a run config).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StrataModel {
    /// Run-config name (`strata models list`), e.g. `qwen4-35b-a3b-compact`.
    pub name: String,
    /// The feed size token to launch it with (`strata launch --model X`),
    /// resolved lazily by trying the name and falling back to the CLI's own
    /// "Did you mean" suggestion (feed names move between generations).
    pub size: String,
    /// Absolute path of the install descriptor.
    pub descriptor: PathBuf,
}

/// True when a file in a model folder is a sidecar of a model set, not a
/// model itself: download markers and drafter/projector companions.
pub fn is_strata_sidecar(file_name: &str) -> bool {
    file_name.ends_with(".done")
        || file_name.ends_with(".part")
        || file_name.ends_with(".part.chunks")
        || file_name.ends_with(".part.src")
        || file_name.starts_with("dflash-")
        || file_name.starts_with("mmproj-")
        || file_name.contains("-MTP.")
        || file_name.contains("-Vision.")
        || file_name.contains("-PLE-")
        || file_name.eq_ignore_ascii_case("mtp.safetensors")
        || file_name.eq_ignore_ascii_case("dflash2.safetensors")
        || file_name
            .to_ascii_lowercase()
            .ends_with("-loop.safetensors")
}

/// Parses `strata models list` output: `name  present  name` per line.
pub fn parse_models_list(output: &str) -> Vec<StrataModel> {
    output
        .lines()
        .filter_map(|line| {
            let mut fields = line.split_whitespace();
            let name = fields.next()?;
            fields.next()?;
            Some(StrataModel {
                size: name.to_string(),
                name: name.to_string(),
                descriptor: PathBuf::new(),
            })
        })
        .collect()
}

/// Extracts the "Did you mean 'X'" suggestion from a launch refusal.
pub fn did_you_mean(error: &str) -> Option<String> {
    let tail = error.split("Did you mean '").nth(1)?;
    let end = tail.find('\'')?;
    (!tail[..end].is_empty()).then(|| tail[..end].to_string())
}

/// The install run-config of an installed model, e.g.
/// `~/.local/share/strata/install/strata-<name>.json`. Launching through this
/// file — the Strata app's own path (`serve/server.py --config ...`) — never
/// consults the feed, so a feed rename cannot redirect the launch at a
/// different model or start a multi-GB download (the did-you-mean token is
/// just a hint about a MOVING feed, not about what is on disk).
pub fn install_config(name: &str) -> Option<PathBuf> {
    let name = name.trim();
    if name.is_empty() || name.contains('/') || name.contains("..") {
        return None;
    }
    let home = std::env::var_os("HOME").map(PathBuf::from)?;
    let config = home
        .join(".local/share/strata/install")
        .join(format!("strata-{name}.json"));
    config.is_file().then_some(config)
}

/// Directories that hold Strata-managed model weights, read from every
/// install run-config's argument list. The library scan walks the same disk
/// and would list the main GGUFs as standalone llama.cpp models next to the
/// Strata run-config entries — these dirs let the caller drop the duplicates
/// (the run-config IS the model, like in the Strata app).
pub fn managed_model_dirs() -> Vec<PathBuf> {
    let Some(home) = std::env::var_os("HOME").map(PathBuf::from) else {
        return Vec::new();
    };
    let install = home.join(".local/share/strata/install");
    let Ok(entries) = std::fs::read_dir(&install) else {
        return Vec::new();
    };
    let mut dirs: Vec<PathBuf> = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|ext| ext.to_str()) != Some("json") {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue;
        };
        let Ok(value) = serde_json::from_str::<serde_json::Value>(&text) else {
            continue;
        };
        // The config's args name every weight/sidecar file; each file's
        // ancestors (capped — never the disk root) are Strata-managed.
        if let Some(args) = value.get("args").and_then(serde_json::Value::as_array) {
            for arg in args.iter().filter_map(serde_json::Value::as_str) {
                let file = PathBuf::from(arg);
                if !file.is_absolute() {
                    continue;
                }
                for ancestor in file.ancestors().take(4) {
                    if !dirs.contains(&ancestor.to_path_buf()) {
                        dirs.push(ancestor.to_path_buf());
                    }
                }
            }
        }
    }
    dirs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_models_list_lines() {
        let output = "glimmer-gsq-rco-iq3_s  present  glimmer-gsq-rco-iq3_s\nqwen4-35b-a3b-compact  present  qwen4-35b-a3b-compact\n";
        let models = parse_models_list(output);
        assert_eq!(models.len(), 2);
        assert_eq!(models[1].name, "qwen4-35b-a3b-compact");
    }

    #[test]
    fn sidecars_are_not_models() {
        for name in [
            "Qwen4-35B-A3B-Compact.strata.done",
            "dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf",
            "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf",
            "Qwen4-35B-A3B-MTP.strata",
            "Qwen4-35B-A3B-Vision.strata",
            "Qwen4-35B-A3B-PLE-Q4.gguf",
            "NemoChonk.strata.part",
        ] {
            assert!(is_strata_sidecar(name), "{name}");
        }
        assert!(!is_strata_sidecar(
            "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf"
        ));
        assert!(!is_strata_sidecar("Qwen4-35B-A3B-Compact.strata"));
    }

    #[test]
    fn test_is_strata_sidecar_safetensors_drafter_and_loop_files_returns_true() {
        for name in [
            "mtp.safetensors",
            "dflash2.safetensors",
            "Qwen4-35B-A3B-Loop.safetensors",
        ] {
            assert!(is_strata_sidecar(name), "{name} must be treated as sidecar");
        }
        for name in [
            "Qwen4-35B-A3B-Compact.strata",
            "Model-00001-of-00002.gguf",
            "Model-Q4_K_M.gguf",
        ] {
            assert!(!is_strata_sidecar(name), "{name} must stay a model weight");
        }
    }

    #[test]
    fn did_you_mean_extracts_the_suggestion() {
        let error = "strata: There is no model called 'qwen4-35b-a3b-compact'. Did you mean 'Compact'? Models: ...";
        assert_eq!(did_you_mean(error), Some("Compact".to_string()));
        assert_eq!(did_you_mean("no suggestion here"), None);
    }

    #[test]
    fn install_config_rejects_traversal_and_missing() {
        assert_eq!(install_config(""), None);
        assert_eq!(install_config("../secrets"), None);
        assert_eq!(install_config("a/b"), None);
        // A model that is not installed on this machine has no config.
        assert_eq!(install_config("definitely-not-installed-model-xyz"), None);
    }
}
