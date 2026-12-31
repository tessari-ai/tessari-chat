//! Media model downloads routed through our HF download manager into typed sections.

use std::path::{Path, PathBuf};

use futures::stream::BoxStream;
use tessari_chat_types::media_models::{
    media_role_dir, safe_relative_model_path, MediaModelRole, MediaModelSection,
};
use tessari_chat_ui::views::DownloadEvent;

use super::StorageStore;

#[cfg(test)]
mod tests;

/// Pure download plan: validates relative file path and section/role placement,
/// returning `(dest_dir, relative_file)` to hand to our download manager.
pub fn media_download_plan(
    models_root: &Path,
    section: MediaModelSection,
    role: MediaModelRole,
    file: &str,
) -> Result<(PathBuf, String), String> {
    safe_relative_model_path(file)?;
    let dest_dir = media_role_dir(models_root, section, role)?;
    Ok((dest_dir, file.to_string()))
}

impl StorageStore {
    /// Downloads a media weight file from Hugging Face through our download manager
    /// (`stream_hf_download` -> `hf::download_file`) into `models/media/<section>/<role>`.
    /// Validation happens before any download task is spawned (refusal = no network).
    pub fn download_media_model(
        &self,
        repo_id: &str,
        file: &str,
        models_root: PathBuf,
        section: MediaModelSection,
        role: MediaModelRole,
    ) -> Result<BoxStream<'static, Result<DownloadEvent, String>>, String> {
        if repo_id.trim().is_empty() {
            return Err("media model repo id must not be empty".to_string());
        }
        let (dest_dir, rel_file) = media_download_plan(&models_root, section, role, file)?;
        Ok(self.stream_hf_download(repo_id, rel_file, dest_dir))
    }
}
