//! StorageStore bridge implementations for qwen4_fast/Basalt engine status, install and pack downloads.

use futures::StreamExt;
use tessari_chat_infrastructure::engines::basalt::{
    self, install_basalt_with, installed_basalt_version, BasaltInstallOutcome,
};
use tessari_chat_infrastructure::engines::qwen4_fast::{
    check_q4fast_update_with, install_q4fast_with, installed_q4fast_version, q4fast_binary_in,
    q4fast_current_dir, q4fast_serve_py, release_tag_is_newer, Q4FastInstallOutcome,
    Q4FAST_DEFAULT_TAG, Q4FAST_LATEST_API, Q4FAST_RAW_BASE, Q4FAST_RELEASES_BASE,
};
use tessari_chat_infrastructure::engines::strata_engine::{RealStrataInstallIo, StrataInstallIo};
use tessari_chat_ui::views::DownloadEvent;

use crate::store::StorageStore;

fn one_err_stream(
    msg: String,
) -> futures::stream::BoxStream<'static, Result<DownloadEvent, String>> {
    futures::stream::once(async move { Err(msg) }).boxed()
}

async fn fetch_latest_tag(api_url: &str, fallback: &str) -> String {
    let io = RealStrataInstallIo;
    let tmp = std::env::temp_dir().join(format!("tessari-latest-tag-{}.json", std::process::id()));
    let fetched = io.fetch_to_file(api_url, &tmp, 1024 * 1024, 30).await;
    if fetched.is_err() {
        return fallback.to_string();
    }
    let text = tokio::fs::read_to_string(&tmp).await;
    let _ = tokio::fs::remove_file(&tmp).await;
    #[derive(serde::Deserialize)]
    struct TagDoc {
        tag_name: String,
    }
    text.ok()
        .and_then(|t| serde_json::from_str::<TagDoc>(&t).ok())
        .map(|d| d.tag_name)
        .filter(|t| {
            !t.is_empty()
                && !t.contains("..")
                && t.chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_'))
        })
        .unwrap_or_else(|| fallback.to_string())
}

impl StorageStore {
    pub(crate) async fn q4fast_status_impl(&self) -> Result<(bool, String), String> {
        let er = self.engines_root.clone();
        crate::runtime::bridge(async move {
            let current = q4fast_current_dir(&er);
            let mut bin_ok =
                tokio::fs::try_exists(q4fast_binary_in(&current, std::env::consts::OS))
                    .await
                    .unwrap_or(false);
            if !bin_ok && std::env::consts::OS != "macos" {
                bin_ok = tokio::fs::try_exists(current.join("qwen4_fast_iq"))
                    .await
                    .unwrap_or(false);
            }
            let serve_ok = tokio::fs::try_exists(q4fast_serve_py(&er))
                .await
                .unwrap_or(false);
            let installed = bin_ok && serve_ok;
            let ver = if installed {
                installed_q4fast_version(&er).unwrap_or_default()
            } else {
                String::new()
            };
            Ok((installed, ver))
        })
        .await
    }

    pub(crate) async fn install_q4fast_engine_impl(&self) -> Result<String, String> {
        let er = self.engines_root.clone();
        crate::runtime::bridge(async move {
            let tag = fetch_latest_tag(Q4FAST_LATEST_API, Q4FAST_DEFAULT_TAG).await;
            let io = RealStrataInstallIo;
            let out: Q4FastInstallOutcome = install_q4fast_with(
                &er,
                &tag,
                Q4FAST_RELEASES_BASE,
                Q4FAST_RAW_BASE,
                std::env::consts::OS,
                std::env::consts::ARCH,
                &io,
            )
            .await?;
            Ok(format!("qwen4_fast {} installed", out.version))
        })
        .await
    }

    pub(crate) async fn check_q4fast_engine_update_impl(
        &self,
    ) -> Result<(bool, String, String), String> {
        let er = self.engines_root.clone();
        crate::runtime::bridge(async move {
            let io = RealStrataInstallIo;
            let check = check_q4fast_update_with(&er, Q4FAST_LATEST_API, &io).await?;
            let cur_str = check.current_version.clone().unwrap_or_default();
            let update = check
                .current_version
                .as_deref()
                .map(|cur| release_tag_is_newer(cur, &check.available_version))
                .unwrap_or(false);
            Ok((update, cur_str, check.available_version))
        })
        .await
    }

    pub(crate) async fn basalt_status_impl(&self) -> Result<(bool, String, String), String> {
        let os = std::env::consts::OS;
        if !basalt::basalt_supported_platform(os) {
            return Ok((
                false,
                String::new(),
                "Basalt runs on NVIDIA Blackwell GPUs on Windows or Linux (not supported on macOS)"
                    .to_string(),
            ));
        }
        let er = self.engines_root.clone();
        crate::runtime::bridge(async move {
            let ver = installed_basalt_version(&er);
            let installed = ver.is_some()
                && tokio::fs::try_exists(basalt::basalt_binary(&er, os))
                    .await
                    .unwrap_or(false);
            let note = if installed {
                "Installed".to_string()
            } else {
                String::new()
            };
            Ok((installed, ver.unwrap_or_default(), note))
        })
        .await
    }

    pub(crate) async fn install_basalt_engine_impl(&self) -> Result<String, String> {
        let os = std::env::consts::OS;
        if !basalt::basalt_supported_platform(os) {
            return Err(
                "Basalt runs on NVIDIA Blackwell GPUs on Windows or Linux (not supported on macOS)"
                    .to_string(),
            );
        }
        let er = self.engines_root.clone();
        crate::runtime::bridge(async move {
            let uv = basalt::resolve_uv().ok_or_else(|| {
                "uv is required to install Basalt (install uv from https://docs.astral.sh/uv/ and reopen Tessari Chat)"
                    .to_string()
            })?;
            let tag = fetch_latest_tag(basalt::BASALT_LATEST_API, basalt::BASALT_DEFAULT_TAG).await;
            let io = RealStrataInstallIo;
            let out: BasaltInstallOutcome = install_basalt_with(
                &er,
                &tag,
                basalt::BASALT_RELEASES_BASE,
                os,
                std::env::consts::ARCH,
                &uv,
                &io,
            )
            .await?;
            Ok(format!("Basalt {} installed ({})", out.version, out.doctor_note))
        })
        .await
    }

    pub(crate) async fn check_basalt_engine_update_impl(
        &self,
    ) -> Result<(bool, String, String), String> {
        let os = std::env::consts::OS;
        if !basalt::basalt_supported_platform(os) {
            return Err("Basalt update check unavailable on macOS".to_string());
        }
        let er = self.engines_root.clone();
        crate::runtime::bridge(async move {
            let cur = installed_basalt_version(&er).unwrap_or_default();
            let avail =
                fetch_latest_tag(basalt::BASALT_LATEST_API, basalt::BASALT_DEFAULT_TAG).await;
            let update = !cur.is_empty() && release_tag_is_newer(&cur, &avail);
            Ok((update, cur, avail))
        })
        .await
    }

    pub(crate) fn download_engine_pack_impl(
        &self,
        repo_id: &str,
        files: Vec<(String, u64)>,
        dest_subdir: String,
    ) -> futures::stream::BoxStream<'static, Result<DownloadEvent, String>> {
        let is_basalt_dest = dest_subdir == "basalt" || dest_subdir.starts_with("basalt/");
        if is_basalt_dest && !basalt::basalt_supported_platform(std::env::consts::OS) {
            return one_err_stream(
                "Basalt packs can only be downloaded on Windows or Linux (NVIDIA Blackwell)"
                    .to_string(),
            );
        }
        let cached_setting = self
            .models_dir_setting
            .read()
            .map(|g| g.clone())
            .unwrap_or_default();
        let root = self.effective_models_root(&cached_setting);
        let dest_dir = match super::pack_download_dest_dir(&root, &dest_subdir) {
            Ok(d) => d,
            Err(e) => return one_err_stream(e),
        };
        use tessari_chat_infrastructure::downloader::{DownloadItem, DownloadSource, Downloader};
        let items: Vec<DownloadItem> = files
            .into_iter()
            .map(|(rel, size_bytes)| DownloadItem {
                source: DownloadSource::HuggingFace {
                    repo: repo_id.to_string(),
                    path: rel.clone(),
                },
                relative_path: rel,
                size_bytes,
            })
            .collect();
        let stream = {
            let _rt = crate::runtime::tokio_runtime().enter();
            Downloader::native().download_pack(items, dest_dir)
        };
        stream
            .map(|event| {
                event.map(|progress| match progress {
                    tessari_chat_infrastructure::hf::DownloadProgress::Total(total) => {
                        DownloadEvent::Total { total }
                    }
                    tessari_chat_infrastructure::hf::DownloadProgress::Bytes(downloaded) => {
                        DownloadEvent::Progress { downloaded }
                    }
                    tessari_chat_infrastructure::hf::DownloadProgress::Finished(_) => {
                        DownloadEvent::Finished
                    }
                })
            })
            .boxed()
    }
}
