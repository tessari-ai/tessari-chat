//! Inherent scripted-mutation helpers for `PluginsWindowStore` (test support module).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard};

use tessari_chat_core::chats::Chat;

use super::plugins_window_store::PluginsWindowStore;
use super::test_store::FakeStore;
use crate::plugin_state::{PluginItem, PluginOverviewData};

impl PluginsWindowStore {
    pub(crate) fn new(chat: Chat, overview: PluginOverviewData) -> Self {
        Self {
            inner: FakeStore::with_chat_and_skills(chat, Vec::new()),
            overview: Mutex::new(overview),
            calls: Mutex::new(Vec::new()),
            fail_next: AtomicBool::new(false),
        }
    }

    pub(crate) fn ov(&self) -> MutexGuard<'_, PluginOverviewData> {
        self.overview
            .lock()
            .unwrap_or_else(|e| panic!("overview lock: {e}"))
    }

    pub(crate) fn calls_lock(&self) -> MutexGuard<'_, Vec<String>> {
        self.calls
            .lock()
            .unwrap_or_else(|e| panic!("calls lock: {e}"))
    }

    pub(crate) fn pre_call(&self, label: String) -> Option<Result<PluginOverviewData, String>> {
        self.calls_lock().push(label);
        if self.fail_next.load(Ordering::SeqCst) {
            return Some(Err("scripted plugin store failure".to_string()));
        }
        None
    }

    pub(crate) fn upsert_item(&self, item: PluginItem) -> Result<PluginOverviewData, String> {
        let mut ov = self.ov();
        if let Some(existing) = ov.plugins.iter_mut().find(|p| p.id == item.id) {
            *existing = item;
        } else {
            ov.plugins.push(item);
        }
        Ok(ov.clone())
    }

    pub(crate) fn apply_all_hooks_toggle(
        &self,
        id: &str,
        enabled: bool,
        log_label: String,
    ) -> Result<PluginOverviewData, String> {
        if let Some(r) = self.pre_call(log_label) {
            return r;
        }
        let mut ov = self.ov();
        for p in ov.plugins.iter_mut() {
            if p.id == id {
                for h in p.hook_rule_items.iter_mut() {
                    h.enabled = enabled;
                }
                for h in p.command_hook_items.iter_mut() {
                    h.enabled = enabled;
                }
            }
        }
        Ok(ov.clone())
    }

    pub(crate) fn apply_item_toggle(
        &self,
        kind: &str,
        id: &str,
        key: &str,
        enabled: bool,
        log_label: String,
    ) -> Result<PluginOverviewData, String> {
        if let Some(r) = self.pre_call(log_label) {
            return r;
        }
        let mut ov = self.ov();
        for p in ov.plugins.iter_mut() {
            if p.id == id {
                match kind {
                    "hook" => {
                        for h in p.hook_rule_items.iter_mut() {
                            if h.key == key {
                                h.enabled = enabled;
                            }
                        }
                    }
                    "cmd" => {
                        for h in p.command_hook_items.iter_mut() {
                            if h.key == key {
                                h.enabled = enabled;
                            }
                        }
                    }
                    _ => {
                        for m in p.mcp_items.iter_mut() {
                            if m.key == key {
                                m.enabled = enabled;
                            }
                        }
                    }
                }
            }
        }
        Ok(ov.clone())
    }
}
