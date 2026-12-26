//! Storage aggregate: the only public entry point of the crate.

use std::path::Path;
use std::sync::Arc;

use tessari_chat_constants::{
    CHATS_KEYSPACE, CLOUD_PROVIDERS_KEYSPACE, ENGINES_KEYSPACE, MCP_SERVERS_KEYSPACE,
    MESSAGES_KEYSPACE, MODEL_SETTINGS_KEYSPACE, PLUGINS_KEYSPACE, PROJECTS_KEYSPACE,
    SETTINGS_KEYSPACE, SKILLS_KEYSPACE, SSH_HOSTS_KEYSPACE,
};
use tessarikv::{Db, DbOptions};

use crate::chats::{keyspace_options, ChatRepository, ChatService, TessariKvChatRepository};
use crate::cloud_providers::{
    keyspace_options as cloud_providers_keyspace_options, CloudProvidersRepository,
    CloudProvidersService, TessariKvCloudProvidersRepository,
};
use crate::engines::{
    keyspace_options as engines_keyspace_options, EngineRepository, EnginesService,
    TessariKvEngineRepository,
};
use crate::lifecycle::DbCloseHandle;
use crate::mcp_servers::{
    keyspace_options as mcp_servers_keyspace_options, McpServersRepository, McpServersService,
    TessariKvMcpServersRepository,
};
use crate::model_settings::{
    keyspace_options as model_settings_keyspace_options, ModelSettingsRepository,
    ModelSettingsService, TessariKvModelSettingsRepository,
};
use crate::plugins::{
    keyspace_options as plugins_keyspace_options, PluginsRepository, PluginsService,
    TessariKvPluginsRepository,
};
use crate::settings::{SettingsRepository, SettingsService, TessariKvSettingsRepository};
use crate::skills::{
    keyspace_options as skills_keyspace_options, SkillRepository, SkillsService,
    TessariKvSkillRepository,
};
use crate::ssh_hosts::{
    keyspace_options as ssh_hosts_keyspace_options, SshHostService, SshHostsRepository,
    TessariKvSshHostsRepository,
};
use crate::Result;

#[cfg(unix)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct DbPermissionReport {
    pub hardened: usize,
    pub skipped_missing: usize,
    pub warnings: usize,
}

#[cfg(unix)]
pub(crate) fn harden_db_permissions_with<F, C>(
    path: &Path,
    before_chmod: F,
    set_perms: C,
) -> Result<DbPermissionReport>
where
    F: Fn(&Path),
    C: Fn(&Path, std::fs::Permissions) -> std::io::Result<()>,
{
    use std::os::unix::fs::PermissionsExt;
    let mut report = DbPermissionReport::default();
    // Root directory 0700 boundary stays strict before and after open.
    set_perms(path, std::fs::Permissions::from_mode(0o700))
        .map_err(|e| crate::Error::Engine(format!("chmod db dir {}: {e}", path.display())))?;
    let entries = std::fs::read_dir(path)
        .map_err(|e| crate::Error::Engine(format!("read db dir {}: {e}", path.display())))?;
    for entry in entries {
        let p = match entry {
            Ok(entry) => entry.path(),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                report.skipped_missing = report.skipped_missing.saturating_add(1);
                continue;
            }
            Err(e) => {
                report.warnings = report.warnings.saturating_add(1);
                eprintln!(
                    "warning: reading db dir entry under {} failed: {e}",
                    path.display()
                );
                continue;
            }
        };
        before_chmod(&p);
        let meta = match std::fs::symlink_metadata(&p) {
            Ok(meta) => meta,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                report.skipped_missing = report.skipped_missing.saturating_add(1);
                continue;
            }
            Err(e) => {
                report.warnings = report.warnings.saturating_add(1);
                eprintln!("warning: lstat db entry {} failed: {e}", p.display());
                continue;
            }
        };
        let mode = if meta.file_type().is_file() {
            Some(0o600)
        } else if meta.file_type().is_dir() {
            Some(0o700)
        } else {
            None
        };
        if let Some(m) = mode {
            match set_perms(&p, std::fs::Permissions::from_mode(m)) {
                Ok(()) => report.hardened = report.hardened.saturating_add(1),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    report.skipped_missing = report.skipped_missing.saturating_add(1);
                }
                Err(e) => {
                    report.warnings = report.warnings.saturating_add(1);
                    eprintln!("warning: chmod db entry {} failed: {e}", p.display());
                }
            }
        }
    }
    Ok(report)
}

/// Aggregate exposing only domain services.
#[derive(Clone)]
pub struct Storage {
    chats: ChatService,
    settings: SettingsService,
    skills: SkillsService,
    engines: EnginesService,
    model_settings: ModelSettingsService,
    mcp_servers: McpServersService,
    cloud_providers: CloudProvidersService,
    ssh_hosts: SshHostService,
    plugins: PluginsService,
    close_handle: DbCloseHandle,
}

#[cfg(unix)]
fn prepare_db_dir_permissions(path: &Path) -> Result<()> {
    use std::os::unix::fs::DirBuilderExt;
    let mut builder = std::fs::DirBuilder::new();
    builder.recursive(true).mode(0o700);
    builder
        .create(path)
        .map_err(|e| crate::Error::Engine(format!("create db dir {}: {e}", path.display())))?;
    Ok(())
}

#[cfg(unix)]
fn harden_db_permissions(path: &Path) -> Result<()> {
    let report = harden_db_permissions_with(path, |_| {}, |p, m| std::fs::set_permissions(p, m))?;
    if report.warnings > 0 || report.skipped_missing > 0 {
        eprintln!(
            "db permission hardening summary: hardened={} skipped_missing={} warnings={} (open kept healthy)",
            report.hardened, report.skipped_missing, report.warnings
        );
    }
    Ok(())
}

impl Storage {
    /// Opens an in-memory store (nothing survives the process; tests, ephemeral mode).
    pub async fn in_memory() -> Result<Self> {
        let options = Self::options()?
            .to_builder()
            .storage(tessarikv::StorageMode::Memory)
            .build()
            .map_err(|error| crate::Error::Engine(error.to_string()))?;
        let db = Db::open(":memory:", options).await?;
        Self::from_db(db).await
    }

    /// Opens a durable store rooted at `path` (the `db` directory of the data root).
    pub async fn open_tessarikv(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        #[cfg(unix)]
        prepare_db_dir_permissions(path)?;
        let options = Self::options()?;
        let db = Db::open(path, options).await?;
        let storage = Self::from_db(db).await?;
        #[cfg(unix)]
        harden_db_permissions(path)?;
        Ok(storage)
    }

    /// Every keyspace is named at every open (the engine refuses unnamed ones).
    fn options() -> Result<DbOptions> {
        DbOptions::builder()
            .create_if_missing(true)
            .create_missing_keyspaces(true)
            .keyspace(CHATS_KEYSPACE, keyspace_options())
            .keyspace(MESSAGES_KEYSPACE, keyspace_options())
            .keyspace(PROJECTS_KEYSPACE, keyspace_options())
            .keyspace(SETTINGS_KEYSPACE, keyspace_options())
            .keyspace(SKILLS_KEYSPACE, skills_keyspace_options())
            .keyspace(ENGINES_KEYSPACE, engines_keyspace_options())
            .keyspace(MODEL_SETTINGS_KEYSPACE, model_settings_keyspace_options())
            .keyspace(MCP_SERVERS_KEYSPACE, mcp_servers_keyspace_options())
            .keyspace(CLOUD_PROVIDERS_KEYSPACE, cloud_providers_keyspace_options())
            .keyspace(SSH_HOSTS_KEYSPACE, ssh_hosts_keyspace_options())
            .keyspace(PLUGINS_KEYSPACE, plugins_keyspace_options())
            .build()
            .map_err(|error| crate::Error::Engine(error.to_string()))
    }

    async fn from_db(db: Db) -> Result<Self> {
        let db = Arc::new(db);
        let chats: Arc<dyn ChatRepository> =
            Arc::new(TessariKvChatRepository::new(db.clone()).await?);
        let settings: Arc<dyn SettingsRepository> =
            Arc::new(TessariKvSettingsRepository::new(db.clone()).await?);
        let skills: Arc<dyn SkillRepository> =
            Arc::new(TessariKvSkillRepository::new(db.clone()).await?);
        let engines: Arc<dyn EngineRepository> =
            Arc::new(TessariKvEngineRepository::new(db.clone()).await?);
        let model_settings: Arc<dyn ModelSettingsRepository> =
            Arc::new(TessariKvModelSettingsRepository::new(db.clone()).await?);
        let cloud_providers: Arc<dyn CloudProvidersRepository> =
            Arc::new(TessariKvCloudProvidersRepository::new(db.clone()).await?);
        let mcp_servers: Arc<dyn McpServersRepository> =
            Arc::new(TessariKvMcpServersRepository::new(db.clone()).await?);
        let ssh_hosts: Arc<dyn SshHostsRepository> =
            Arc::new(TessariKvSshHostsRepository::new(db.clone()).await?);
        let db_arc_for_lifecycle = db.clone();
        let plugins: Arc<dyn PluginsRepository> =
            Arc::new(TessariKvPluginsRepository::new(db).await?);
        Ok(Self {
            chats: ChatService::new(chats),
            settings: SettingsService::new(settings),
            skills: SkillsService::new(skills),
            engines: EnginesService::new(engines),
            model_settings: ModelSettingsService::new(model_settings),
            mcp_servers: McpServersService::new(mcp_servers),
            cloud_providers: CloudProvidersService::new(cloud_providers),
            ssh_hosts: SshHostService::new(ssh_hosts),
            plugins: PluginsService::new(plugins),
            close_handle: DbCloseHandle::new(db_arc_for_lifecycle),
        })
    }

    /// Chat domain service.
    pub fn chats(&self) -> ChatService {
        self.chats.clone()
    }

    /// Settings domain service (all application settings live in the database).
    pub fn settings(&self) -> SettingsService {
        self.settings.clone()
    }

    /// Skills registry service.
    pub fn skills(&self) -> SkillsService {
        self.skills.clone()
    }

    /// Installed engines registry service.
    pub fn engines(&self) -> EnginesService {
        self.engines.clone()
    }

    /// Per-model launch-settings service.
    pub fn model_settings(&self) -> ModelSettingsService {
        self.model_settings.clone()
    }

    /// MCP servers domain service (CRUD over TessariKV).
    pub fn mcp_servers(&self) -> McpServersService {
        self.mcp_servers.clone()
    }

    /// Cloud providers domain service (CRUD and masked views over TessariKV).
    pub fn cloud_providers(&self) -> CloudProvidersService {
        self.cloud_providers.clone()
    }

    /// SSH hosts registry domain service.
    pub fn ssh_hosts(&self) -> SshHostService {
        self.ssh_hosts.clone()
    }

    /// Handle for bounded clean `Db::close` on shutdown (holds no service handles).
    pub fn close_handle(&self) -> DbCloseHandle {
        self.close_handle.clone()
    }

    /// Plugins registry domain service.
    pub fn plugins(&self) -> PluginsService {
        self.plugins.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn in_memory_storage_opens() {
        let storage = Storage::in_memory().await.unwrap();
        let chat = storage.chats().create_chat(None, None).await.unwrap();
        assert!(!chat.title().is_empty());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn open_tessarikv_enforces_private_dir_and_file_modes() {
        use std::os::unix::fs::PermissionsExt;
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let base =
            std::env::temp_dir().join(format!("tessari-db-perm-{}-{nonce}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let db_dir = base.join("db");
        std::fs::create_dir_all(&db_dir).unwrap();
        std::fs::set_permissions(&db_dir, std::fs::Permissions::from_mode(0o755)).unwrap();

        let storage = Storage::open_tessarikv(&db_dir).await.unwrap();
        let dir_mode = std::fs::metadata(&db_dir).unwrap().permissions().mode() & 0o777;
        assert_eq!(
            dir_mode, 0o700,
            "DB directory must be owner-only 0700, got {dir_mode:o}"
        );

        let mut file_count = 0_usize;
        for entry in std::fs::read_dir(&db_dir).unwrap() {
            let entry = entry.unwrap();
            let meta = std::fs::symlink_metadata(entry.path()).unwrap();
            if meta.file_type().is_file() {
                file_count += 1;
                let mode = meta.permissions().mode() & 0o777;
                assert_eq!(
                    mode & 0o077,
                    0,
                    "file {:?} must not be group/world accessible (mode {mode:o})",
                    entry.path()
                );
            }
        }
        assert!(
            file_count > 0,
            "expected engine files present right after open"
        );

        // After writes, the 0700 directory remains the POSIX DAC boundary protecting any
        // engine-rotated log files created under default process umask.
        storage.chats().create_chat(None, None).await.unwrap();
        let dir_mode_after = std::fs::metadata(&db_dir).unwrap().permissions().mode() & 0o777;
        assert_eq!(
            dir_mode_after, 0o700,
            "DB directory must stay 0700 after writes"
        );
        drop(storage);
        let _ = std::fs::remove_dir_all(&base);
    }
}
