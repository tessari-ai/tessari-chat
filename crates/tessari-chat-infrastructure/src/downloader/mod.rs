//! Abstract downloader facade: pluggable download backends and sources (Hugging Face,
//! direct HTTP) and multi-file pack downloads over our resumable HTTP transfer engine.

mod pack;

pub use pack::is_complete_regular_file;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::hf::{
    download_url_stream, error_download_stream, hf_resolve_url, safe_relative_target,
    DownloadStream,
};

/// Origin of one file in the abstract downloader.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DownloadSource {
    /// Hugging Face repo and repo-relative file path.
    HuggingFace { repo: String, path: String },
    /// Direct HTTP/HTTPS URL handled by our segmented Range downloader.
    Http { url: String },
}

/// One pack file request: remote source, safe local relative path and exact byte size.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DownloadItem {
    pub source: DownloadSource,
    pub relative_path: String,
    pub size_bytes: u64,
}

/// Pluggable backend opening a byte stream for `source` that writes to exact `dest`.
pub trait DownloadBackend: Send + Sync {
    fn open(&self, source: &DownloadSource, dest: PathBuf) -> DownloadStream;
}

/// Built-in backend connecting Hugging Face and direct HTTP sources to our HTTP engine.
pub struct NativeDownloadBackend;

impl DownloadBackend for NativeDownloadBackend {
    fn open(&self, source: &DownloadSource, dest: PathBuf) -> DownloadStream {
        match source {
            DownloadSource::HuggingFace { repo, path } => match hf_resolve_url(repo, path) {
                Ok(url) => download_url_stream(&url, dest),
                Err(e) => error_download_stream(e),
            },
            DownloadSource::Http { url } => download_url_stream(url, dest),
        }
    }
}

/// Abstract downloader over an injected backend. `Arc<dyn DownloadBackend>` is explicit
/// user-requested pluggability (custom backends and deterministic fake backends in tests).
pub struct Downloader {
    backend: Arc<dyn DownloadBackend>,
}

impl Default for Downloader {
    fn default() -> Self {
        Self::native()
    }
}

impl Downloader {
    pub fn new(backend: Arc<dyn DownloadBackend>) -> Self {
        Self { backend }
    }

    pub fn native() -> Self {
        Self::new(Arc::new(NativeDownloadBackend))
    }

    /// Downloads one file from `source` into `<dest_dir>/<relative_file>` (safe relative path).
    pub fn download_file(
        &self,
        source: &DownloadSource,
        relative_file: &str,
        dest_dir: &Path,
    ) -> DownloadStream {
        match safe_relative_target(dest_dir, relative_file) {
            Ok(dest) => self.backend.open(source, dest),
            Err(e) => error_download_stream(e),
        }
    }

    /// Downloads a multi-file pack through one stream with aggregate progress, complete-file
    /// skipping, partial resume and cancel-on-drop. All paths validated before any network.
    pub fn download_pack(&self, items: Vec<DownloadItem>, dest_dir: PathBuf) -> DownloadStream {
        pack::download_pack_with(self.backend.clone(), items, dest_dir)
    }
}

#[cfg(test)]
mod loopback_tests;
#[cfg(test)]
mod test_server;
#[cfg(test)]
mod tests;
