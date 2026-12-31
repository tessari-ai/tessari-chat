//! Pure RED tests for Server page state transitions and validation.

use crate::app::{AppState, Message, NavSection};
use crate::server_state::{
    ActivityFilter, ActivityRowStatus, ActivityStatsData, ConnectTab, RequestRowData,
    ServerDraftField, ServerSettingsData, ServerSnippetsData, ServerTab,
};

fn row(
    seq: u64,
    status: ActivityRowStatus,
    model: &str,
    prompt: &str,
    err: Option<&str>,
) -> RequestRowData {
    RequestRowData {
        seq,
        endpoint: "chat/completions".to_string(),
        client: "local-cli".to_string(),
        model: model.to_string(),
        status,
        started_millis: 1000 + seq,
        latency_ms: 50 * seq,
        ttft_ms: Some(20),
        prompt_tokens: 5,
        completion_tokens: 7,
        prompt_preview: prompt.to_string(),
        reply_preview: "ok".to_string(),
        error: err.map(str::to_string),
    }
}

fn sample_snapshot() -> crate::server_state::ServerSnapshot {
    crate::server_state::ServerSnapshot {
        status: crate::server_state::ServerStatusData {
            running: true,
            port: 48731,
            bind_host: "127.0.0.1".to_string(),
            base_url: "http://127.0.0.1:48731/v1".to_string(),
            bare_url: "http://127.0.0.1:48731".to_string(),
            model_id: Some("alpha".to_string()),
            api_listening: true,
            model_ready: true,
        },
        settings: ServerSettingsData::default(),
        stats: ActivityStatsData {
            in_flight: 1,
            requests: 3,
            completed: 1,
            errors: 1,
            avg_latency_ms: 50.0,
            throughput_tps: 10.0,
        },
        rows: vec![
            row(3, ActivityRowStatus::Done, "alpha", "find foo", None),
            row(
                2,
                ActivityRowStatus::Error,
                "beta",
                "bad input",
                Some("boom failed"),
            ),
            row(1, ActivityRowStatus::Active, "gamma", "working", None),
        ],
        snippets: ServerSnippetsData {
            chat_completions: "curl-chat-snippet".to_string(),
            responses: "curl-resp-snippet".to_string(),
            anthropic: "curl-anth-snippet".to_string(),
        },
        context_window: Some(32768),
    }
}

#[test]
fn server_state_filters_search_and_selection_fallback() {
    let mut s = crate::server_state::ServerPageState::default();
    assert!(s.apply_snapshot(1, Box::new(sample_snapshot())));
    assert_eq!(s.filtered_rows().len(), 3);

    s.filter = ActivityFilter::Done;
    assert_eq!(
        s.filtered_rows().iter().map(|r| r.seq).collect::<Vec<_>>(),
        vec![3]
    );
    s.filter = ActivityFilter::Errors;
    assert_eq!(
        s.filtered_rows().iter().map(|r| r.seq).collect::<Vec<_>>(),
        vec![2]
    );
    s.filter = ActivityFilter::Active;
    assert_eq!(
        s.filtered_rows().iter().map(|r| r.seq).collect::<Vec<_>>(),
        vec![1]
    );

    s.filter = ActivityFilter::All;
    s.query = "BETA".to_string();
    assert_eq!(s.filtered_rows().len(), 1, "case-insensitive model search");
    s.query = "boom".to_string();
    assert_eq!(
        s.filtered_rows().iter().map(|r| r.seq).collect::<Vec<_>>(),
        vec![2],
        "search matches error text"
    );
    s.query = "2".to_string();
    assert_eq!(
        s.filtered_rows().iter().map(|r| r.seq).collect::<Vec<_>>(),
        vec![2],
        "search matches seq id"
    );
    s.query = "zzz-not-there".to_string();
    assert!(s.filtered_rows().is_empty());
    assert_eq!(
        s.effective_selected_seq(),
        None,
        "empty filtered list has no effective selection"
    );
    assert!(s.selected_record().is_none());

    s.query.clear();
    s.selected_seq = Some(2);
    assert_eq!(
        s.selected_record().map(|r| r.seq),
        Some(2),
        "selection 2 preserved while visible"
    );
    s.filter = ActivityFilter::Done;
    assert_eq!(
        s.selected_record().map(|r| r.seq),
        Some(3),
        "fallback to first filtered row when selected filtered out"
    );
}

#[test]
fn server_state_stale_snapshot_guard_and_dirty_draft_preservation() {
    let mut s = crate::server_state::ServerPageState::default();
    assert!(s.apply_snapshot(10, Box::new(sample_snapshot())));
    assert_eq!(s.draft_port, "48731");
    assert_eq!(
        s.selected_seq,
        Some(3),
        "initial selection picks newest row"
    );

    let mut stale = sample_snapshot();
    stale.stats.requests = 999;
    assert!(
        !s.apply_snapshot(5, Box::new(stale)),
        "stale older seq rejected"
    );
    assert_eq!(
        s.snapshot.stats.requests, 3,
        "stale response did not overwrite newer state"
    );

    s.update_draft_field(ServerDraftField::Port, "49999".to_string());
    assert!(s.dirty_config);
    assert_eq!(s.draft_port, "49999");
    let mut newer = sample_snapshot();
    newer.settings.port = 51234;
    newer.stats.requests = 4;
    assert!(s.apply_snapshot(11, Box::new(newer)));
    assert_eq!(s.snapshot.stats.requests, 4);
    assert_eq!(
        s.draft_port, "49999",
        "background refresh never clobbers dirty draft"
    );

    s.update_draft_field(ServerDraftField::Prefix, "/api/v2/".to_string());
    assert_eq!(s.draft_prefix, "/api/v2/");
    s.update_draft_field(ServerDraftField::ApiKey, "k".to_string());
    assert_eq!(s.draft_key, "k");
    s.update_draft_field(ServerDraftField::Cors, "https://x.test".to_string());
    assert_eq!(s.draft_cors, "https://x.test");
}

#[test]
fn server_config_draft_validation_errors() {
    let mut s = crate::server_state::ServerPageState::default();
    s.sync_drafts_from_settings();
    assert!(s.validate_draft().is_ok(), "defaults valid");

    for bad in ["", "0", "65536", "abc", "-1", "+80"] {
        s.update_draft_field(ServerDraftField::Port, bad.to_string());
        assert!(s.validate_draft().is_err(), "port {bad:?} must be rejected");
    }
    for ok in ["1", "65535", "48731"] {
        s.update_draft_field(ServerDraftField::Port, ok.to_string());
        assert!(s.validate_draft().is_ok(), "port {ok} valid");
    }

    s.update_draft_field(ServerDraftField::Port, "48731".to_string());
    for bad in ["", "v1", "/", "/a b", "/a?b"] {
        s.update_draft_field(ServerDraftField::Prefix, bad.to_string());
        assert!(
            s.validate_draft().is_err(),
            "prefix {bad:?} must be rejected"
        );
    }
    s.update_draft_field(ServerDraftField::Prefix, "/api/v1/".to_string());
    let valid = s.validate_draft().expect("normalized prefix valid");
    assert_eq!(valid.api_prefix, "/api/v1");
    assert_eq!(valid.port, 48731);

    s.update_draft_field(ServerDraftField::Prefix, "/v1".to_string());
    s.update_draft_field(ServerDraftField::Cors, "*".to_string());
    assert!(s.validate_draft().is_err(), "wildcard CORS refused");

    s.update_draft_field(ServerDraftField::Cors, "".to_string());
    s.draft_share_lan = true;
    assert!(
        s.validate_draft().is_err(),
        "LAN share without API key refused"
    );
    s.update_draft_field(ServerDraftField::ApiKey, "lan-key".to_string());
    let lan_ok = s.validate_draft().expect("LAN with key valid");
    assert!(lan_ok.share_lan && lan_ok.api_key == "lan-key");
}

#[test]
fn server_nav_more_entry_and_app_message_transitions() {
    let more = crate::app::sidebar_more_nav();
    assert_eq!(more.len(), 4);
    assert_eq!(more[2].0, NavSection::Server);
    assert_eq!(more[2].1, "Server");
    assert_eq!(more[3].0, crate::app::NavSection::CloudProviders);
    assert_eq!(more[3].1, "Providers");
    assert!(
        !more[2].2.is_empty() && !more[2].2.contains('\u{fe0f}'),
        "flat monochrome glyph without VS16"
    );

    let mut state = AppState::default();
    state.update(Message::ToggleSidebarMore);
    assert!(state.sidebar_more_open);
    state.update(Message::Nav(NavSection::Server));
    assert_eq!(state.nav, NavSection::Server);
    assert!(
        !state.sidebar_more_open,
        "More flyout closed on Nav(Server)"
    );

    state.update(Message::SelectServerTab(ServerTab::Activity));
    assert_eq!(state.server.tab, ServerTab::Activity);
    state.update(Message::ServerFilterChanged(ActivityFilter::Errors));
    assert_eq!(state.server.filter, ActivityFilter::Errors);
    state.update(Message::ServerSearchChanged("find".to_string()));
    assert_eq!(state.server.query, "find");
    state.update(Message::SetServerConnectModal(true));
    assert!(state.server.connect_modal_open);
    state.update(Message::ServerConnectTabChanged(ConnectTab::Anthropic));
    assert_eq!(state.server.connect_tab, ConnectTab::Anthropic);
    state.update(Message::ToggleServerAdvanced);
    assert!(state.server.advanced_open);
    state.update(Message::SetServerConnectModal(false));
    assert!(!state.server.connect_modal_open);
}

#[test]
fn active_snippet_follows_connect_tab() {
    let mut s = crate::server_state::ServerPageState::default();
    assert!(s.apply_snapshot(1, Box::new(sample_snapshot())));
    s.connect_tab = ConnectTab::ChatCompletions;
    assert_eq!(s.active_snippet(), "curl-chat-snippet");
    s.connect_tab = ConnectTab::Responses;
    assert_eq!(s.active_snippet(), "curl-resp-snippet");
    s.connect_tab = ConnectTab::Anthropic;
    assert_eq!(s.active_snippet(), "curl-anth-snippet");
}
