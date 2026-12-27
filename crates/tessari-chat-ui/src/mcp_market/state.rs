//! Pure marketplace tab state, messages and page bridge (extracted from mcp_market.rs).

use std::collections::{BTreeMap, BTreeSet};

use super::MCP_CATALOG;
use crate::mcp_state::{McpPageState, McpServerRowData};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum McpMarketMsg {
    TabSelected(super::McpPageTab),
    QueryChanged(String),
    FieldEdited {
        entry_id: String,
        key: String,
        value: String,
    },
    AddStarted(String),
    AddSucceeded(String, Vec<McpServerRowData>),
    AddFailed(String, String),
    Notice(Option<String>),
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct McpMarketState {
    pub tab: super::McpPageTab,
    pub query: String,
    pub field_values: BTreeMap<String, String>,
    pub error: Option<String>,
    pub notice: Option<String>,
    pub adding: BTreeSet<String>,
}

impl McpMarketState {
    pub fn is_adding(&self, entry_id: &str) -> bool {
        self.adding.contains(entry_id)
    }

    pub fn apply(&mut self, msg: McpMarketMsg) {
        match msg {
            McpMarketMsg::TabSelected(tab) => self.tab = tab,
            McpMarketMsg::QueryChanged(q) => self.query = q,
            McpMarketMsg::FieldEdited {
                entry_id,
                key,
                value,
            } => {
                self.field_values
                    .insert(market_field_key(&entry_id, &key), value);
                self.error = None;
            }
            McpMarketMsg::AddStarted(entry_id) => {
                self.adding.insert(entry_id);
                self.error = None;
                self.notice = None;
            }
            McpMarketMsg::AddSucceeded(entry_id, _) => {
                self.adding.remove(&entry_id);
                let prefix = format!("{entry_id}/");
                self.field_values.retain(|k, _| !k.starts_with(&prefix));
                let name = MCP_CATALOG
                    .iter()
                    .find(|e| e.id == entry_id)
                    .map(|e| e.name)
                    .unwrap_or(entry_id.as_str());
                self.notice = Some(format!("Added and enabled '{name}'"));
                self.error = None;
            }
            McpMarketMsg::AddFailed(entry_id, err) => {
                self.adding.remove(&entry_id);
                self.error = Some(err);
            }
            McpMarketMsg::Notice(n) => self.notice = n,
        }
    }

    pub fn values_for_entry(&self, entry_id: &str) -> BTreeMap<String, String> {
        let prefix = format!("{entry_id}/");
        self.field_values
            .iter()
            .filter_map(|(k, v)| {
                k.strip_prefix(&prefix)
                    .map(|rest| (rest.to_string(), v.clone()))
            })
            .collect()
    }
}

pub fn market_field_key(entry_id: &str, field_key: &str) -> String {
    format!("{entry_id}/{field_key}")
}

pub fn market_add_button_label(entry_adding: bool) -> &'static str {
    if entry_adding {
        "Adding..."
    } else {
        "Add"
    }
}

pub(crate) fn apply_market_to_page(m: McpMarketMsg, page: &mut McpPageState) {
    if let McpMarketMsg::AddSucceeded(_, rows) = &m {
        page.servers = rows.clone();
    }
    page.market.apply(m);
}
