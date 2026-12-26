//! Durable DB open seam (no RAM fallback) and startup settings error reporting.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Duration;

use tessari_chat_storage::Storage;

#[cfg(test)]
mod shutdown_tests;
#[cfg(test)]
mod tests;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DbOpenFailure {
    pub db_dir: PathBuf,
    pub message: String,
}

impl std::fmt::Display for DbOpenFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "database unavailable at {}: {}",
            self.db_dir.display(),
            self.message
        )
    }
}

impl std::error::Error for DbOpenFailure {}

pub fn database_unavailable_message(db_dir: &Path, error_message: &str) -> String {
    format!(
        "Database unavailable at {}: {error_message}",
        db_dir.display()
    )
}

pub fn app_settings_fallback_warning(
    result: &tessari_chat_storage::Result<Option<tessari_chat_ui::AppSettings>>,
) -> Option<String> {
    match result {
        Ok(_) => None,
        Err(error) => Some(format!("app_settings read or decode failed: {error}")),
    }
}

fn append_startup_error_line(log_path: &Path, db_dir: &Path, message: &str) -> std::io::Result<()> {
    if let Some(parent) = log_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let clean_err = message.replace(['\r', '\n'], " ");
    let clean_path = db_dir.to_string_lossy().replace(['\r', '\n'], " ");
    let unix_secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let line = format!("{unix_secs} | db={clean_path} | error={clean_err}\n");

    let mut opts = std::fs::OpenOptions::new();
    opts.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut file = opts.open(log_path)?;
    file.write_all(line.as_bytes())?;
    file.flush()?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(log_path, std::fs::Permissions::from_mode(0o600))?;
    }
    Ok(())
}

pub async fn open_durable_storage_or_log<F, Fut>(
    db_dir: &Path,
    log_path: &Path,
    opener: F,
) -> Result<Storage, DbOpenFailure>
where
    F: FnOnce() -> Fut,
    Fut: std::future::Future<Output = tessari_chat_storage::Result<Storage>>,
{
    match opener().await {
        Ok(storage) => Ok(storage),
        Err(error) => {
            let message = error.to_string();
            eprintln!("storage open failed at {}: {message}", db_dir.display());
            let lp = log_path.to_path_buf();
            let dbp = db_dir.to_path_buf();
            let log_msg = message.clone();
            match tokio::task::spawn_blocking(move || {
                append_startup_error_line(&lp, &dbp, &log_msg)
            })
            .await
            {
                Ok(Ok(())) => {}
                Ok(Err(io_err)) => eprintln!(
                    "could not write startup-errors.log {}: {io_err}",
                    log_path.display()
                ),
                Err(join_err) => eprintln!("startup-errors.log write task failed: {join_err}"),
            }
            Err(DbOpenFailure {
                db_dir: db_dir.to_path_buf(),
                message,
            })
        }
    }
}

/// Runs store teardown and clean `Db::close` within one total budget on the caller's tokio runtime.
pub async fn shutdown_store_and_close_db<F>(
    upgrade_store: F,
    close_handle: tessari_chat_storage::lifecycle::DbCloseHandle,
    budget: Duration,
) -> std::result::Result<(), String>
where
    F: FnOnce() -> Option<std::sync::Arc<crate::StorageStore>>,
{
    let deadline = tokio::time::Instant::now() + budget;
    if let Some(store) = upgrade_store() {
        store.cancel_reply_impl();
        let store_budget = budget / 3;
        match tokio::time::timeout(store_budget, store.shutdown()).await {
            Ok(Ok(())) => {}
            Ok(Err(err)) => tracing::warn!(error = %err, "store.shutdown failed during quit"),
            Err(_) => tracing::warn!("store.shutdown timed out within budget slice during quit"),
        }
        drop(store);
    }
    let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
    close_handle
        .close_with_budget(remaining)
        .await
        .map_err(|error| error.to_string())
}
