//! Store remote units (pure code-motion split from store.rs).

use super::*;

impl StorageStore {
    /// Attaches the SSH host registry service for `Remote` chats.
    pub fn with_ssh_hosts(
        mut self,
        ssh_hosts: tessari_chat_storage::ssh_hosts::SshHostService,
    ) -> Self {
        self.ssh_hosts = Some(ssh_hosts);
        self
    }

    /// Overrides the `~/.ssh/config` path read on explicit preview requests.
    pub fn with_ssh_config_path(mut self, path: PathBuf) -> Self {
        self.ssh_config_path = Some(path);
        self
    }

    /// Injects the SSH transport implementation used by `Remote` chats.
    pub fn with_ssh_transport(
        mut self,
        transport: impl Into<
            std::sync::Arc<dyn tessari_chat_infrastructure::ssh_transport::SshTransport>,
        >,
    ) -> Self {
        self.ssh_transport = transport.into();
        self
    }

    pub(crate) async fn set_chat_worktree_binding_impl(
        &self,
        chat_id: ChatId,
        strategy: tessari_chat_core::chats::ExecutionStrategy,
        worktree_dir: Option<String>,
    ) -> std::result::Result<Chat, String> {
        self.services
            .chats
            .set_chat_worktree_binding(chat_id, strategy, worktree_dir)
            .await
            .map_err(|error| error.to_string())
    }

    pub(crate) async fn set_chat_mode_impl(
        &self,
        chat_id: ChatId,
        mode: tessari_chat_core::chats::ChatMode,
    ) -> std::result::Result<Chat, String> {
        let updated = self
            .services
            .chats
            .set_chat_mode(chat_id, mode)
            .await
            .map_err(|error| error.to_string())?;
        self.hook_handle
            .set_chat_hooks_allowed(chat_id, mode.hooks_enabled());
        Ok(updated)
    }

    pub(crate) async fn set_chat_remote_target_impl(
        &self,
        chat_id: ChatId,
        target: Option<tessari_chat_types::RemoteTarget>,
    ) -> std::result::Result<Chat, String> {
        self.services
            .chats
            .set_chat_remote_target(chat_id, target)
            .await
            .map_err(|error| error.to_string())
    }

    pub(crate) async fn list_ssh_hosts_impl(
        &self,
    ) -> std::result::Result<Vec<tessari_chat_types::SshHost>, String> {
        let svc = self
            .ssh_hosts
            .clone()
            .ok_or_else(|| "SSH host registry is unavailable".to_string())?;
        svc.list().await.map_err(|error| error.to_string())
    }

    pub(crate) async fn preview_ssh_config_hosts_impl(
        &self,
    ) -> std::result::Result<Vec<tessari_chat_types::SshConfigCandidate>, String> {
        let path = self
            .ssh_config_path
            .clone()
            .or_else(|| {
                std::env::var_os("HOME")
                    .map(PathBuf::from)
                    .map(|home| home.join(".ssh").join("config"))
            })
            .ok_or_else(|| "Home directory is not available to read ~/.ssh/config".to_string())?;
        bridge(async move {
            let joined = tokio::task::spawn_blocking(move || {
                tessari_chat_infrastructure::ssh_config::read_ssh_config_hosts(&path)
            })
            .await
            .map_err(|error| format!("ssh config read task failed: {error}"))?;
            joined.map_err(|error| format!("Could not read ~/.ssh/config: {error}"))
        })
        .await
    }

    pub(crate) async fn add_ssh_host_manual_impl(
        &self,
        draft: tessari_chat_types::SshHostDraft,
    ) -> std::result::Result<tessari_chat_types::SshHost, String> {
        let svc = self
            .ssh_hosts
            .clone()
            .ok_or_else(|| "SSH host registry is unavailable".to_string())?;
        svc.add_host(draft).await.map_err(|error| error.to_string())
    }

    pub(crate) async fn import_ssh_config_candidate_impl(
        &self,
        candidate: tessari_chat_types::SshConfigCandidate,
    ) -> std::result::Result<tessari_chat_types::SshHost, String> {
        let svc = self
            .ssh_hosts
            .clone()
            .ok_or_else(|| "SSH host registry is unavailable".to_string())?;
        svc.import_candidate(&candidate)
            .await
            .map_err(|error| error.to_string())
    }

    pub(crate) async fn delete_ssh_host_impl(&self, id: String) -> std::result::Result<(), String> {
        let svc = self
            .ssh_hosts
            .clone()
            .ok_or_else(|| "SSH host registry is unavailable".to_string())?;
        svc.delete_host(&id)
            .await
            .map_err(|error| error.to_string())
    }

    pub(crate) async fn test_ssh_host_connection_impl(
        &self,
        id: String,
    ) -> std::result::Result<(), String> {
        let svc = self
            .ssh_hosts
            .clone()
            .ok_or_else(|| "SSH host registry is unavailable".to_string())?;
        let host = svc
            .get(&id)
            .await
            .map_err(|error| error.to_string())?
            .ok_or_else(|| "SSH host not found in registry".to_string())?;
        let transport = self.ssh_transport.clone();
        bridge(async move {
            transport
                .run_ssh_command(&host, "/", "true")
                .await
                .map(|_| ())
                .map_err(|error| error.to_string())
        })
        .await
    }

    pub(crate) async fn list_remote_folder_entries_impl(
        &self,
        host_id: String,
        remote_dir: String,
    ) -> std::result::Result<Vec<String>, String> {
        tessari_chat_types::validate_remote_target_dir(&remote_dir).map_err(|e| e.to_string())?;
        let svc = self
            .ssh_hosts
            .clone()
            .ok_or_else(|| "SSH host registry is unavailable".to_string())?;
        let host = svc
            .get(&host_id)
            .await
            .map_err(|error| error.to_string())?
            .ok_or_else(|| "SSH host not found in registry".to_string())?;
        let transport = self.ssh_transport.clone();
        bridge(async move {
            transport
                .list_remote_dir(&host, &remote_dir)
                .await
                .map_err(|error| error.to_string())
        })
        .await
    }

    pub(crate) async fn inspect_chat_git_worktree_impl(
        &self,
        chat_id: ChatId,
    ) -> std::result::Result<bool, String> {
        let chats = self.services.chats.clone();
        bridge(async move {
            let chat = chats
                .get_chat(chat_id)
                .await
                .map_err(|error| error.to_string())?;
            let Some(dir) = chat.working_dir() else {
                return Ok(false);
            };
            let svc = tessari_chat_infrastructure::git_worktree::GitWorktreeService::new(
                std::path::PathBuf::from("worktrees"),
            );
            Ok(svc.is_git_work_tree(std::path::Path::new(dir)).await)
        })
        .await
    }

    pub(crate) async fn ensure_chat_worktree_impl(
        &self,
        chat_id: ChatId,
    ) -> std::result::Result<Chat, String> {
        let chats = self.services.chats.clone();
        let engines_root = self.engines_root.clone();
        bridge(async move {
            let chat = chats
                .get_chat(chat_id)
                .await
                .map_err(|error| error.to_string())?;
            let Some(project_dir) = chat.working_dir().map(std::path::PathBuf::from) else {
                return Err("Select a project folder before choosing Worktree. Use Working folder to pick a Git repository.".to_string());
            };
            let data_root = engines_root
                .parent()
                .map(std::path::Path::to_path_buf)
                .unwrap_or_else(|| engines_root.clone());
            let svc = tessari_chat_infrastructure::git_worktree::GitWorktreeService::new(
                data_root.join("worktrees"),
            );
            match svc.ensure_worktree(chat_id, &project_dir).await {
                Ok(outcome) => chats
                    .set_chat_worktree_binding(
                        chat_id,
                        tessari_chat_core::chats::ExecutionStrategy::Worktree,
                        Some(outcome.dir.to_string_lossy().into_owned()),
                    )
                    .await
                    .map_err(|error| error.to_string()),
                Err(err) => Err(format!(
                    "Could not create Git worktree: {err}. Check the project Git state and try again."
                )),
            }
        })
        .await
    }
}
