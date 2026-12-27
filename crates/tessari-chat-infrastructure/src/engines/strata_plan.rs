//! Read-only Strata launch/scan plan parsing and idempotence precheck.

use std::collections::BTreeSet;
use std::path::Path;
use std::process::Stdio;
use std::time::Duration;

use serde::Deserialize;

const CLI_TIMEOUT: Duration = Duration::from_secs(30);

/// One download part inside a `strata launch --plan` JSON response.
#[derive(Debug, Clone, PartialEq)]
pub struct StrataPlanPart {
    /// Part kind (`weights`, etc.).
    pub kind: String,
    /// Human label from the planner.
    pub label: String,
    /// Approximate download size of the part in GB.
    pub gb: f64,
}

/// Parsed summary of a `strata launch --plan --output json` dry run.
#[derive(Debug, Clone, PartialEq)]
pub struct StrataLaunchPlan {
    /// Model family name.
    pub family: String,
    /// Model size/variant name.
    pub model: String,
    /// Approximate total download size in GB from the planner.
    pub download_gb: f64,
    /// Remaining download parts.
    pub parts: Vec<StrataPlanPart>,
    /// True when parts remain or total GB is above zero.
    pub needs_download: bool,
    /// Planner human summary text.
    pub text: String,
    /// Resolved model folder when reported by the planner.
    pub model_folder: Option<String>,
}

/// Parsed summary of a `strata scan --output json` report.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StrataScanSummary {
    /// Top-level `ok` flag from scanner.
    pub ok: bool,
    /// Scanner's own confirmation it writes nothing.
    pub writes_nothing: bool,
    /// Number of build variants in `complete` state.
    pub builds_complete: usize,
    /// Total build variants reported.
    pub builds_total: usize,
    /// Names of missing non-optional files.
    pub missing_required_files: Vec<String>,
    /// Sum of bytes of missing non-optional files (saturating).
    pub missing_required_bytes: u64,
    /// Count of distinct optional missing entries.
    pub optional_missing_count: usize,
    /// Roles found on disk (`model`, `mtp`, `ple`, `vision`, ...), sorted unique.
    pub found_roles: Vec<String>,
}

#[derive(Deserialize)]
struct RawPlanPart {
    #[serde(default)]
    kind: String,
    #[serde(default)]
    label: String,
    #[serde(default)]
    gb: f64,
}

#[derive(Deserialize)]
struct RawPlanDownload {
    #[serde(default)]
    gb: f64,
    #[serde(default)]
    parts: Vec<RawPlanPart>,
    #[serde(default)]
    text: String,
}

#[derive(Deserialize)]
struct RawPlanSettings {
    #[serde(default)]
    family: String,
    #[serde(default)]
    model: String,
}

#[derive(Deserialize)]
struct RawPlanModelInfo {
    #[serde(default)]
    family: String,
    #[serde(default)]
    model: String,
    #[serde(default)]
    folder: Option<String>,
}

#[derive(Deserialize)]
struct RawPlanBody {
    #[serde(default)]
    settings: Option<RawPlanSettings>,
    #[serde(default)]
    model: Option<RawPlanModelInfo>,
    download: RawPlanDownload,
}

#[derive(Deserialize)]
struct RawPlanResponse {
    ok: bool,
    plan: Option<RawPlanBody>,
}

#[derive(Deserialize)]
struct RawScanFile {
    #[serde(default)]
    role: String,
}

#[derive(Deserialize)]
struct RawScanMissing {
    #[serde(default)]
    name: String,
    #[serde(default)]
    bytes: u64,
    #[serde(default)]
    optional: bool,
}

#[derive(Deserialize)]
struct RawScanBuild {
    #[serde(default)]
    state: String,
    #[serde(default)]
    missing: Vec<RawScanMissing>,
    #[serde(default)]
    optional_missing: Vec<RawScanMissing>,
}

#[derive(Deserialize)]
struct RawScanResponse {
    ok: bool,
    #[serde(default)]
    writes_nothing: bool,
    #[serde(default)]
    files: Vec<RawScanFile>,
    #[serde(default)]
    builds: Vec<RawScanBuild>,
}

/// Official CLI argv for non-mutating `strata launch --plan ... --output json`.
pub fn strata_launch_plan_args(family: &str, model: &str) -> Vec<String> {
    vec![
        "launch".to_string(),
        "--plan".to_string(),
        "--family".to_string(),
        family.to_string(),
        "--model".to_string(),
        model.to_string(),
        "--output".to_string(),
        "json".to_string(),
    ]
}

/// Official CLI argv for non-mutating `strata scan PATH --output json` (vision/draft included).
pub fn strata_scan_args(path: &Path) -> Vec<String> {
    vec![
        "scan".to_string(),
        path.to_string_lossy().into_owned(),
        "--output".to_string(),
        "json".to_string(),
    ]
}

/// Parses `strata launch --plan --output json` stdout into a typed plan summary.
pub fn parse_strata_launch_plan(json: &str) -> Result<StrataLaunchPlan, String> {
    let raw: RawPlanResponse =
        serde_json::from_str(json).map_err(|e| format!("strata plan parse: {e}"))?;
    if !raw.ok {
        return Err("strata launch plan returned ok=false".to_string());
    }
    let body = raw
        .plan
        .ok_or_else(|| "strata launch plan missing plan object".to_string())?;
    let family = body
        .settings
        .as_ref()
        .map(|s| s.family.clone())
        .filter(|s| !s.is_empty())
        .or_else(|| body.model.as_ref().map(|m| m.family.clone()))
        .unwrap_or_default();
    let model = body
        .settings
        .as_ref()
        .map(|s| s.model.clone())
        .filter(|s| !s.is_empty())
        .or_else(|| body.model.as_ref().map(|m| m.model.clone()))
        .unwrap_or_default();
    let parts: Vec<StrataPlanPart> = body
        .download
        .parts
        .into_iter()
        .map(|p| StrataPlanPart {
            kind: p.kind,
            label: p.label,
            gb: p.gb,
        })
        .collect();
    let needs_download = !parts.is_empty() || body.download.gb > 0.0;
    let model_folder = body.model.and_then(|m| m.folder);
    Ok(StrataLaunchPlan {
        family,
        model,
        download_gb: body.download.gb,
        parts,
        needs_download,
        text: body.download.text,
        model_folder,
    })
}

/// Parses `strata scan PATH --output json` stdout into a typed scan summary.
pub fn parse_strata_scan_json(json: &str) -> Result<StrataScanSummary, String> {
    let raw: RawScanResponse =
        serde_json::from_str(json).map_err(|e| format!("strata scan parse: {e}"))?;
    let builds_total = raw.builds.len();
    let builds_complete = raw.builds.iter().filter(|b| b.state == "complete").count();
    let mut missing_required_files = Vec::new();
    let mut missing_required_bytes = 0_u64;
    let mut optional_names: BTreeSet<String> = BTreeSet::new();
    for b in &raw.builds {
        for m in &b.missing {
            if m.optional {
                optional_names.insert(m.name.clone());
            } else {
                missing_required_files.push(m.name.clone());
                missing_required_bytes = missing_required_bytes.saturating_add(m.bytes);
            }
        }
        for m in &b.optional_missing {
            optional_names.insert(m.name.clone());
        }
    }
    let roles: BTreeSet<String> = raw
        .files
        .into_iter()
        .map(|f| f.role)
        .filter(|r| !r.is_empty())
        .collect();
    Ok(StrataScanSummary {
        ok: raw.ok,
        writes_nothing: raw.writes_nothing,
        builds_complete,
        builds_total,
        missing_required_files,
        missing_required_bytes,
        optional_missing_count: optional_names.len(),
        found_roles: roles.into_iter().collect(),
    })
}

/// True when a scan report confirms every detected build is complete with no required missing files.
pub fn scan_summary_already_complete(summary: &StrataScanSummary) -> bool {
    summary.ok
        && summary.writes_nothing
        && summary.builds_total > 0
        && summary.builds_complete == summary.builds_total
        && summary.missing_required_files.is_empty()
}

async fn run_cli_json(
    cli: &Path,
    args: &[String],
    extra_env: &std::collections::BTreeMap<String, String>,
) -> Option<String> {
    let fut = tokio::process::Command::new(cli)
        .args(args)
        .envs(extra_env)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .output();
    match tokio::time::timeout(CLI_TIMEOUT, fut).await {
        Ok(Ok(out)) if out.status.success() => String::from_utf8(out.stdout).ok(),
        _ => None,
    }
}

fn strata_launch_plan_args_in_dir(family: &str, model: &str, models_dir: &Path) -> Vec<String> {
    let mut args = strata_launch_plan_args(family, model);
    args.push("--data-dir".to_string());
    args.push(models_dir.to_string_lossy().into_owned());
    args
}

/// Checks idempotence read-only for OUR target folder: `launch --plan --data-dir` scoped to
/// `models_dir` and isolated `STRATA_SETTINGS_FILE` first; skips only when the complete model
/// is reported inside `models_dir` (or local `strata scan` of `models_dir` says complete).
/// Authoritative `needs_download=true` from `--plan` is never overridden by scan.
pub async fn precheck_already_downloaded(
    cli: &Path,
    family: &str,
    model: &str,
    models_dir: &Path,
) -> bool {
    let mut env = std::collections::BTreeMap::new();
    env.insert(
        "STRATA_SETTINGS_FILE".to_string(),
        models_dir
            .join(".strata-data-settings.json")
            .to_string_lossy()
            .into_owned(),
    );
    env.insert(
        "STRATA_DATA_DIR".to_string(),
        models_dir.to_string_lossy().into_owned(),
    );
    if let Some(out) = run_cli_json(
        cli,
        &strata_launch_plan_args_in_dir(family, model, models_dir),
        &env,
    )
    .await
    {
        if let Ok(plan) = parse_strata_launch_plan(&out) {
            if plan.needs_download {
                return false;
            }
            if let Some(folder) = plan.model_folder.as_deref() {
                if Path::new(folder).starts_with(models_dir) {
                    return true;
                }
            }
        }
    }
    if !models_dir.is_dir() {
        return false;
    }
    if let Some(out) = run_cli_json(cli, &strata_scan_args(models_dir), &env).await {
        if let Ok(summary) = parse_strata_scan_json(&out) {
            return scan_summary_already_complete(&summary);
        }
    }
    false
}

#[cfg(test)]
#[path = "strata_plan_tests.rs"]
mod tests;
