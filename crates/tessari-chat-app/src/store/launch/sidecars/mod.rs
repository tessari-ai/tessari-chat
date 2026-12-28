//! Store sidecar launch and pack download helpers for `qwen4_fast` and `Basalt`.

mod basalt;
mod bridge;
mod download_history;
mod pack_pending;
mod q4fast;

use std::path::{Path, PathBuf};

pub(crate) use basalt::launch_basalt_pack;
pub(crate) use q4fast::launch_q4fast_pack;

pub(crate) fn engine_label_for_route(route: crate::store::LoadRoute) -> &'static str {
    match route {
        crate::store::LoadRoute::LlamaCpp => "llama.cpp",
        crate::store::LoadRoute::Mlx => "MLX",
        crate::store::LoadRoute::Strata => "Strata",
        crate::store::LoadRoute::Qwen4Fast => "qwen4_fast",
        crate::store::LoadRoute::Basalt => "Basalt",
    }
}

pub(crate) fn pack_download_dest_dir(root: &Path, dest_subdir: &str) -> Result<PathBuf, String> {
    if !tessari_chat_ui::model_packs::is_safe_relative_subpath(dest_subdir) {
        return Err(format!(
            "unsafe or non-relative pack dest_subdir: {dest_subdir}"
        ));
    }
    Ok(root.join(dest_subdir))
}

pub(crate) fn pick_free_loopback_port() -> Result<u16, String> {
    let listener = std::net::TcpListener::bind(("127.0.0.1", 0))
        .map_err(|e| format!("bind free loopback port: {e}"))?;
    listener
        .local_addr()
        .map(|a| a.port())
        .map_err(|e| format!("local_addr for free port: {e}"))
}

#[cfg(test)]
mod download_history_tests;
#[cfg(test)]
mod pack_pending_tests;
#[cfg(test)]
mod routing_tests;
#[cfg(test)]
mod store_tests;
