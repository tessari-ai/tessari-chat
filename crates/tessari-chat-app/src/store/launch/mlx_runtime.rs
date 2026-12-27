//! Store-level MLX engine list merge and bridged MLX runtime install helpers.

use tessari_chat_infrastructure::engines::mlx_installer::{
    install_mlx_runtime_with, resolve_mlx_runtime_with,
};
use tessari_chat_infrastructure::engines::MlxInstallDeps;
use tessari_chat_infrastructure::engines::MlxPythonInfo;

use super::launch_2::to_engine_item;
use crate::store::{bridge, StorageStore};
use tessari_chat_ui::EngineItem;

/// Pure merge: inserts or replaces the `"mlx"` row with the detected runtime's python path and version.
pub(crate) fn merge_mlx_engine_item(
    mut rows: Vec<EngineItem>,
    detected: Option<&MlxPythonInfo>,
) -> Vec<EngineItem> {
    let Some(info) = detected else {
        return rows;
    };
    let item = EngineItem {
        id: "mlx".to_string(),
        kind: "language".to_string(),
        version: format!("mlx-lm {}", info.version),
        install_path: info.python.to_string_lossy().into_owned(),
    };
    if let Some(pos) = rows.iter().position(|r| r.id == "mlx") {
        rows[pos] = item;
    } else {
        rows.push(item);
    }
    rows
}

impl StorageStore {
    /// Loads DB engine rows merged with the resolved on-machine MLX runtime (runs via `bridge`).
    pub(crate) async fn load_engines_with_mlx_deps(
        &self,
        deps: MlxInstallDeps,
    ) -> Result<Vec<EngineItem>, String> {
        self.load_engines_with_mlx_deps_for_home(
            deps,
            std::env::var_os("HOME").map(std::path::PathBuf::from),
        )
        .await
    }

    /// Installs or adopts an MLX Python runtime via shared bridge and registers non-empty python path.
    pub(crate) async fn load_engines_with_mlx_deps_for_home(
        &self,
        deps: MlxInstallDeps,
        home: Option<std::path::PathBuf>,
    ) -> Result<Vec<EngineItem>, String> {
        let engines = self.services.engines.clone();
        let engines_root = self.engines_root.clone();
        let path_env = std::env::var_os("PATH");
        let env_override = std::env::var_os("TESSARI_CHAT_PYTHON").map(std::path::PathBuf::from);
        bridge(async move {
            let rows = engines.list().await.map_err(|e| e.to_string())?;
            let items: Vec<EngineItem> = rows.into_iter().map(to_engine_item).collect();
            let detected = resolve_mlx_runtime_with(
                &engines_root,
                home.as_deref(),
                path_env.as_deref(),
                env_override,
                &*deps.probe,
            )
            .await;
            Ok(merge_mlx_engine_item(items, detected.as_ref()))
        })
        .await
    }

    pub(crate) async fn install_mlx_with_mlx_deps(
        &self,
        deps: MlxInstallDeps,
    ) -> Result<Vec<EngineItem>, String> {
        self.install_mlx_with_mlx_deps_for_home(deps, None).await
    }

    pub(crate) async fn install_mlx_with_mlx_deps_for_home(
        &self,
        deps: MlxInstallDeps,
        home: Option<std::path::PathBuf>,
    ) -> Result<Vec<EngineItem>, String> {
        let engines = self.services.engines.clone();
        let engines_root = self.engines_root.clone();
        let path_env = std::env::var_os("PATH");
        bridge(async move {
            let outcome = install_mlx_runtime_with(
                &engines_root,
                home.as_deref(),
                path_env.as_deref(),
                &deps,
            )
            .await?;
            engines
                .register(
                    "mlx".to_string(),
                    tessari_chat_storage::engines::EngineKind::Language,
                    format!("mlx-lm {}", outcome.info.version),
                    outcome.info.python.to_string_lossy().into_owned(),
                    outcome.source_label,
                )
                .await
                .map_err(|e| e.to_string())?;
            let rows = engines.list().await.map_err(|e| e.to_string())?;
            Ok(rows.into_iter().map(to_engine_item).collect())
        })
        .await
    }
}

#[cfg(test)]
#[path = "mlx_runtime_tests.rs"]
mod mlx_runtime_tests;
