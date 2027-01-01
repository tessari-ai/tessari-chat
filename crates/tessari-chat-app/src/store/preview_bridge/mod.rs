//! `StorageStore` bridge to the loopback HTML preview server.

use std::path::PathBuf;
use std::sync::Arc;
use tessari_chat_infrastructure::preview::PreviewServer;

use super::*;

impl StorageStore {
    /// Returns a loopback HTTP URL for an existing `.html`/`.htm` file.
    pub async fn preview_html_url(&self, file_path: &str) -> Result<String, String> {
        let trimmed = file_path.trim();
        if trimmed.is_empty() {
            return Err("Preview file path is empty".to_string());
        }
        let path = PathBuf::from(trimmed);
        self.ensure_preview_server_started().await?;
        let server = self
            .preview_server
            .get()
            .map(Arc::clone)
            .ok_or_else(|| "Preview server is not running".to_string())?;

        tokio::task::spawn_blocking(move || {
            let canon = std::fs::canonicalize(&path)
                .map_err(|_| "Preview file does not exist".to_string())?;
            let meta =
                std::fs::metadata(&canon).map_err(|e| format!("Cannot read preview file: {e}"))?;
            if !meta.is_file() {
                return Err("Preview target is not a regular file".to_string());
            }
            let is_html = canon
                .extension()
                .and_then(|ext| ext.to_str())
                .map(|ext| ext.eq_ignore_ascii_case("html") || ext.eq_ignore_ascii_case("htm"))
                .unwrap_or(false);
            if !is_html {
                return Err("Preview opens .html and .htm files only".to_string());
            }
            let parent = canon
                .parent()
                .ok_or_else(|| "Preview file has no parent folder".to_string())?;
            let name = canon
                .file_name()
                .ok_or_else(|| "Preview file has no name".to_string())?;
            Ok(server.url_for_entry(parent, std::path::Path::new(name)))
        })
        .await
        .map_err(|e| format!("Preview resolution task failed: {e}"))?
    }

    async fn ensure_preview_server_started(&self) -> Result<(), String> {
        if self.preview_server.get().is_some() {
            return Ok(());
        }
        let created = tokio::task::spawn_blocking(|| {
            PreviewServer::start()
                .map(Arc::new)
                .map_err(|e| format!("Cannot start loopback preview server: {e}"))
        })
        .await
        .map_err(|e| format!("Preview server task failed: {e}"))??;
        let _ = self.preview_server.set(created);
        Ok(())
    }
}

#[cfg(test)]
mod tests;
