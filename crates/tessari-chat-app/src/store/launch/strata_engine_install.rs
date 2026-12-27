//! Store bridge methods for standalone managed Strata engine install and update.

use std::sync::Arc;

use tessari_chat_infrastructure::engines::strata_engine::{
    check_managed_strata_update_with, install_managed_strata_engine_with, RealStrataInstallIo,
    StrataInstallIo, DEFAULT_STRATA_FEED,
};
use tessari_chat_ui::strata_update::{evaluate_strata_update, StrataUpdateCheck};

use crate::store::StorageStore;

impl StorageStore {
    pub(crate) async fn install_strata_engine_with_io(
        &self,
        io: Arc<dyn StrataInstallIo>,
    ) -> Result<String, String> {
        let engines_root = self.engines_root_path().to_path_buf();
        crate::runtime::bridge(async move {
            let out =
                install_managed_strata_engine_with(&engines_root, DEFAULT_STRATA_FEED, io.as_ref())
                    .await?;
            Ok(out.source_label)
        })
        .await
    }

    pub(crate) async fn install_strata_engine_impl(&self) -> Result<String, String> {
        self.install_strata_engine_with_io(Arc::new(RealStrataInstallIo))
            .await
    }

    pub(crate) async fn update_strata_engine_impl(&self) -> Result<String, String> {
        self.install_strata_engine_with_io(Arc::new(RealStrataInstallIo))
            .await
    }
}

impl StorageStore {
    pub(crate) async fn check_strata_engine_update_with_io(
        &self,
        io: Arc<dyn StrataInstallIo>,
    ) -> Result<StrataUpdateCheck, String> {
        let engines_root = self.engines_root_path().to_path_buf();
        crate::runtime::bridge(async move {
            let (managed_installed, current, available) =
                check_managed_strata_update_with(&engines_root, DEFAULT_STRATA_FEED, io.as_ref())
                    .await?;
            Ok(evaluate_strata_update(
                managed_installed,
                current.as_deref(),
                &available,
            ))
        })
        .await
    }

    pub(crate) async fn check_strata_engine_update_impl(
        &self,
    ) -> Result<StrataUpdateCheck, String> {
        self.check_strata_engine_update_with_io(Arc::new(RealStrataInstallIo))
            .await
    }
}
