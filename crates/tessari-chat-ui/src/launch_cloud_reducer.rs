//! Pure deterministic reducer for Launch cloud tabs and Cloud providers management.

use tessari_chat_types::{default_cloud_model_id, ProtocolFamily, CLOUD_SECRET_MASK};

use crate::cloud_state::{
    CloudFetchResultData, CloudProviderFormDraft, CloudProviderRowData, CloudTestResultData,
};
use crate::launch_cloud_state::{
    CloudBusyKind, CloudField, FocusTarget, LaunchCloudState, LaunchTab,
};

pub(crate) use crate::launch_cloud_form_rules::{
    api_key_label, cleartext_warning_for, empty_state_copy, empty_state_kind, models_cached_label,
    region_options, validate_form_for_save,
};

/// Messages driving `LaunchCloudState` transitions.
#[derive(Debug, Clone)]
pub(crate) enum CloudUiMsg {
    RowsLoading {
        seq: u64,
    },
    RowsLoaded {
        seq: u64,
        result: Result<Vec<CloudProviderRowData>, String>,
    },
    SelectTab(LaunchTab),
    OpenAddForm(String),
    OpenEditForm(String),
    CloseForm,
    SelectRegion {
        base_url: String,
    },
    SelectProtocolFamily(ProtocolFamily),
    SelectRow(String),
    PickerModelChosen(String),
    FieldEdited(CloudField, String),
    FormDraftUpdated(CloudProviderFormDraft),
    ClearModelFilter,
    AskDelete(String),
    CancelDelete,
    LocalSaveInvalid(CloudField, String),
    SaveStarted {
        seq: u64,
    },
    SaveFinished {
        seq: u64,
        result: Result<(Vec<CloudProviderRowData>, Option<String>), String>,
    },
    TestStarted {
        seq: u64,
        target: String,
    },
    TestFinished {
        seq: u64,
        target: String,
        result: Result<CloudTestResultData, String>,
    },
    FetchStarted {
        seq: u64,
        row_id: String,
    },
    FetchFinished {
        seq: u64,
        row_id: String,
        result: Result<CloudFetchResultData, String>,
    },
    ConnectStarted {
        seq: u64,
    },
    ConnectFinished {
        seq: u64,
        result: Result<String, String>,
    },
    DeleteStarted {
        seq: u64,
        row_id: String,
    },
    DeleteFinished {
        seq: u64,
        row_id: String,
        result: Result<(Vec<CloudProviderRowData>, String), String>,
    },
}

fn push_busy(s: &mut LaunchCloudState, kind: CloudBusyKind, target: &str) {
    s.busy.retain(|(k, t)| !(*k == kind && t == target));
    s.busy.push((kind, target.to_string()));
}

fn drop_busy(s: &mut LaunchCloudState, kind: CloudBusyKind, target: &str) {
    s.busy.retain(|(k, t)| !(*k == kind && t == target));
}

fn form_from_row(row: &CloudProviderRowData) -> CloudProviderFormDraft {
    CloudProviderFormDraft {
        editing_id: Some(row.id.clone()),
        preset_id: row.preset_id.clone(),
        display_name: row.display_name.clone(),
        base_url: row.base_url.clone(),
        api_key: String::new(),
        enabled: row.enabled,
        protocol_family: row.protocol_family,
        supports_model_listing: row.supports_model_listing,
        custom_headers_text: row
            .custom_headers
            .keys()
            .map(|k| format!("{k}: {CLOUD_SECRET_MASK}"))
            .collect::<Vec<_>>()
            .join("\n"),
        settings_extra_text: row
            .settings_extra
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect::<Vec<_>>()
            .join("\n"),
    }
}

/// Applies one pure transition to `LaunchCloudState`.
pub(crate) fn reduce_cloud(s: &mut LaunchCloudState, msg: CloudUiMsg) {
    match msg {
        CloudUiMsg::RowsLoading { seq } => {
            s.op_seq = s.op_seq.max(seq);
            s.rows_loading = true;
            s.rows_error = None;
        }
        CloudUiMsg::RowsLoaded { seq, result } => {
            if seq < s.op_seq {
                return;
            }
            s.rows_loading = false;
            s.rows_loaded = true;
            match result {
                Ok(rows) => {
                    s.rows = rows;
                    s.rows_error = None;
                    if s.selected_row_id.is_none() {
                        s.selected_row_id = s.rows.first().map(|r| r.id.clone());
                    }
                }
                Err(e) => s.rows_error = Some(e),
            }
        }
        CloudUiMsg::SelectTab(tab) => {
            s.tab = tab;
            s.focus_request = None;
            s.confirm_delete_id = None;
        }
        CloudUiMsg::OpenAddForm(preset_id) => {
            s.op_seq = s.op_seq.wrapping_add(1);
            s.selected_preset_id = preset_id.clone();
            s.form = CloudProviderFormDraft::for_preset(&preset_id);
            s.form_open = true;
            s.form_error = None;
            s.api_key_error = None;
            s.base_url_error = None;
            s.test_status = None;
            s.confirm_delete_id = None;
            s.focus_request = Some(FocusTarget::ApiKey);
        }
        CloudUiMsg::OpenEditForm(row_id) => {
            s.op_seq = s.op_seq.wrapping_add(1);
            if let Some(r) = s.rows.iter().find(|r| r.id == row_id).cloned() {
                s.selected_preset_id = r.preset_id.clone();
                s.form = form_from_row(&r);
            } else {
                s.form.editing_id = Some(row_id);
                s.form.api_key = String::new();
            }
            s.form_open = true;
            s.form_error = None;
            s.api_key_error = None;
            s.base_url_error = None;
            s.test_status = None;
            s.confirm_delete_id = None;
            s.focus_request = Some(FocusTarget::ApiKey);
        }
        CloudUiMsg::CloseForm => {
            s.form_open = false;
            s.form_error = None;
            s.api_key_error = None;
            s.base_url_error = None;
            s.confirm_delete_id = None;
            s.focus_request = Some(FocusTarget::AddButton);
        }
        CloudUiMsg::SelectRegion { base_url } => {
            s.op_seq = s.op_seq.wrapping_add(1);
            s.form.base_url = base_url;
            s.base_url_error = None;
        }
        CloudUiMsg::SelectProtocolFamily(family) => {
            s.op_seq = s.op_seq.wrapping_add(1);
            s.form.base_url = tessari_chat_types::normalize_preset_base_url(
                &s.form.preset_id,
                family,
                &s.form.base_url,
            );
            s.form.protocol_family = family;
            s.form.supports_model_listing = true;
        }
        CloudUiMsg::SelectRow(id) => {
            s.selected_row_id = Some(id.clone());
            s.test_status = None;
            if let Some(r) = s.rows.iter().find(|r| r.id == id) {
                if let Some(def) = default_cloud_model_id(&r.preset_id) {
                    s.model_id = def;
                } else if let Some(first) = r.models.first() {
                    s.model_id = first.id.clone();
                }
            }
        }
        CloudUiMsg::PickerModelChosen(model_id) => {
            s.model_id = model_id;
            s.focus_request = None;
        }
        CloudUiMsg::FieldEdited(field, value) => match field {
            CloudField::DisplayName => s.form.display_name = value,
            CloudField::ApiKey => {
                s.form.api_key = value;
                if !s.form.api_key.trim().is_empty() {
                    s.api_key_error = None;
                }
            }
            CloudField::BaseUrl => {
                s.form.base_url = value;
                s.base_url_error = None;
            }
            CloudField::CustomHeaders => s.form.custom_headers_text = value,
            CloudField::ModelId => s.model_id = value,
            CloudField::ModelFilter => s.model_filter = value,
        },
        CloudUiMsg::FormDraftUpdated(f) => s.form = f,
        CloudUiMsg::ClearModelFilter => s.model_filter = String::new(),
        CloudUiMsg::AskDelete(id) => s.confirm_delete_id = Some(id),
        CloudUiMsg::CancelDelete => s.confirm_delete_id = None,
        CloudUiMsg::LocalSaveInvalid(field, msg) => {
            s.form_open = true;
            match field {
                CloudField::ApiKey => {
                    s.api_key_error = Some(msg);
                    s.focus_request = Some(FocusTarget::ApiKey);
                }
                CloudField::BaseUrl => {
                    s.base_url_error = Some(msg);
                    s.focus_request = Some(FocusTarget::BaseUrl);
                }
                _ => s.form_error = Some(msg),
            }
        }
        CloudUiMsg::SaveStarted { seq } => {
            s.op_seq = s.op_seq.max(seq);
            push_busy(s, CloudBusyKind::Save, "form");
            s.form_error = None;
            s.api_key_error = None;
            s.base_url_error = None;
            s.focus_request = None;
        }
        CloudUiMsg::SaveFinished { seq, result } => {
            if seq != s.op_seq {
                return;
            }
            drop_busy(s, CloudBusyKind::Save, "form");
            match result {
                Ok((rows, follow_id)) => {
                    s.rows = rows;
                    s.rows_loaded = true;
                    s.form_open = false;
                    if s.selected_row_id.is_none() {
                        s.selected_row_id =
                            follow_id.or_else(|| s.rows.first().map(|r| r.id.clone()));
                    }
                    s.status_line = Some("Saved locally. Key is stored in the database and shown masked; select a model and click Connect cloud model to use it.".to_string());
                }
                Err(e) => {
                    s.form_error = Some(format!(
                        "We couldn't save the provider: {e}. Your input is unchanged."
                    ));
                }
            }
        }
        CloudUiMsg::TestStarted { seq, target } => {
            s.op_seq = s.op_seq.max(seq);
            push_busy(s, CloudBusyKind::Test, &target);
            s.status_line = None;
        }
        CloudUiMsg::TestFinished {
            seq,
            target,
            result,
        } => {
            if seq != s.op_seq {
                return;
            }
            drop_busy(s, CloudBusyKind::Test, &target);
            match result {
                Ok(res) => {
                    if target != "form" {
                        s.row_test_status
                            .insert(target.clone(), res.status_text.clone());
                    }
                    s.test_status = Some(res);
                }
                Err(e) => {
                    s.status_line = Some(format!("We couldn't run connection test: {e}. Check Base URL and API key, then click Test again."));
                    if target == "form" {
                        s.form_error = Some(format!("Test failed: {e}"));
                    }
                }
            }
        }
        CloudUiMsg::FetchStarted { seq, row_id } => {
            s.op_seq = s.op_seq.max(seq);
            push_busy(s, CloudBusyKind::Fetch, &row_id);
            s.stale_models_rows.remove(&row_id);
        }
        CloudUiMsg::FetchFinished {
            seq,
            row_id,
            result,
        } => {
            if seq != s.op_seq {
                return;
            }
            drop_busy(s, CloudBusyKind::Fetch, &row_id);
            match result {
                Ok(res) => {
                    if !res.rows.is_empty() {
                        s.rows = res.rows;
                    }
                    s.stale_models_rows.remove(&row_id);
                    s.status_line = Some(res.status_text);
                }
                Err(e) => {
                    let has_cached = s
                        .rows
                        .iter()
                        .any(|r| r.id == row_id && !r.models.is_empty());
                    if has_cached {
                        s.stale_models_rows
                            .insert(row_id, "Showing previously cached models".to_string());
                    }
                    s.status_line = Some(format!("We couldn't load models from the provider ({e}). Check Base URL and API key, then try again. Your settings were not changed."));
                }
            }
        }
        CloudUiMsg::ConnectStarted { seq } => {
            s.op_seq = s.op_seq.max(seq);
            push_busy(s, CloudBusyKind::Connect, "connect");
            s.status_line = Some("Connecting cloud model...".to_string());
        }
        CloudUiMsg::ConnectFinished { seq, result } => {
            if seq != s.op_seq {
                return;
            }
            drop_busy(s, CloudBusyKind::Connect, "connect");
            match result {
                Ok(label) => s.status_line = Some(format!("Connected: {label}")),
                Err(e) => {
                    s.status_line = Some(format!("We couldn't connect this cloud model: {e}"))
                }
            }
        }
        CloudUiMsg::DeleteStarted { seq, row_id } => {
            s.op_seq = s.op_seq.max(seq);
            push_busy(s, CloudBusyKind::Delete, &row_id);
            s.confirm_delete_id = None;
        }
        CloudUiMsg::DeleteFinished {
            seq,
            row_id,
            result,
        } => {
            if seq != s.op_seq {
                return;
            }
            drop_busy(s, CloudBusyKind::Delete, &row_id);
            match result {
                Ok((rows, name)) => {
                    s.rows = rows;
                    s.last_deleted_name = Some(name.clone());
                    if s.selected_row_id.as_deref() == Some(row_id.as_str()) {
                        s.selected_row_id = s.rows.first().map(|r| r.id.clone());
                    }
                    s.status_line = Some(format!("Removed saved provider \"{name}\" locally."));
                }
                Err(e) => s.status_line = Some(format!("We couldn't delete the provider: {e}")),
            }
        }
    }
}
