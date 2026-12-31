//! `SH4` pure reducer tests for SSH host registry, manual form and location picker.

use tessari_chat_types::{RemoteTarget, SshConfigCandidate, SshHost};

use crate::app::sidebar_more_nav;

use crate::ssh_state::{
    candidate_subtitle, location_chip_label, reduce_ssh_ui, AddHostMode, SshManualForm,
    SshUiEffect, SshUiMsg, SshUiState, EMPTY_HELPER, EMPTY_TITLE, TAB_CONFIG_LABEL,
    TAB_MANUAL_LABEL,
};

fn candidate(alias: &str) -> SshConfigCandidate {
    SshConfigCandidate {
        alias: alias.to_string(),
        hostname: format!("{alias}.example.com"),
        port: 2222,
        username: "dev".to_string(),
        identity_file: Some("~/.ssh/id_ed25519".to_string()),
    }
}

fn host(id: &str, name: &str) -> SshHost {
    SshHost {
        id: id.to_string(),
        name: name.to_string(),
        hostname: "10.1.1.9".to_string(),
        port: 22,
        username: "bob".to_string(),
        identity_file: None,
        added_from_config: false,
    }
}

fn valid_manual() -> SshManualForm {
    SshManualForm {
        name: "manual-1".to_string(),
        hostname: "10.0.0.8".to_string(),
        port: "2222".to_string(),
        username: "alice".to_string(),
        identity_file: String::new(),
    }
}

#[test]
fn sh4_reducer_defaults_and_copy_contract_match_screenshots_and_more_4() {
    let st = SshUiState::default();
    assert_eq!(st.add_mode, AddHostMode::FromConfig);
    assert!(!st.adding_view && !st.picker_open && !st.picker_remote);
    assert_eq!(st.manual.port, "22");
    assert_eq!(st.manual.port.parse::<u16>().unwrap_or(0), 22);
    assert_eq!(st.status_text("any"), "Not tested");
    assert_eq!(EMPTY_TITLE, "No SSH hosts yet");
    assert_eq!(
        EMPTY_HELPER,
        "Connect to a remote host over SSH to create and run projects on it"
    );
    assert_eq!(TAB_CONFIG_LABEL, "Add from ~/.ssh/config");
    assert_eq!(TAB_MANUAL_LABEL, "Add manually");

    let nav = sidebar_more_nav();
    assert_eq!(nav.len(), 4);
    let labels: Vec<&str> = nav.iter().map(|(_, l, _)| *l).collect();
    assert_eq!(labels, vec!["Engines", "Skills", "Server", "Providers"]);

    let c = candidate("github.com");
    assert_eq!(candidate_subtitle(&c), "dev@github.com.example.com");
}

#[test]
fn sh4_reducer_open_add_host_tab_switch_and_config_dedupe() {
    let mut st = SshUiState::default();
    let eff = reduce_ssh_ui(&mut st, SshUiMsg::OpenAddHost);
    assert!(st.adding_view, "OpenAddHost opens Add host page");
    assert_eq!(
        st.add_mode,
        AddHostMode::FromConfig,
        "FromConfig default active"
    );
    assert_eq!(eff, vec![SshUiEffect::LoadCandidates]);

    let eff_manual = reduce_ssh_ui(&mut st, SshUiMsg::SelectAddMode(AddHostMode::Manual));
    assert_eq!(st.add_mode, AddHostMode::Manual);
    assert!(eff_manual.is_empty());

    reduce_ssh_ui(&mut st, SshUiMsg::SelectAddMode(AddHostMode::FromConfig));
    reduce_ssh_ui(
        &mut st,
        SshUiMsg::CandidatesLoaded(vec![candidate("alpha"), candidate("beta")]),
    );

    let eff1 = reduce_ssh_ui(&mut st, SshUiMsg::ImportRequested("alpha".to_string()));
    assert_eq!(eff1, vec![SshUiEffect::ImportCandidate(candidate("alpha"))]);
    let eff_double = reduce_ssh_ui(&mut st, SshUiMsg::ImportRequested("alpha".to_string()));
    assert!(
        eff_double.is_empty(),
        "in-flight double click emits 0 duplicate effects"
    );

    reduce_ssh_ui(
        &mut st,
        SshUiMsg::ImportSucceeded(SshHost {
            name: "Alpha".to_string(),
            added_from_config: true,
            ..host("h1", "Alpha")
        }),
    );
    assert!(st.is_added("ALPHA"));
    assert!(
        st.pending_imports.is_empty(),
        "pending cleared on completion"
    );
    let eff_after = reduce_ssh_ui(&mut st, SshUiMsg::ImportRequested("alpha".to_string()));
    assert!(
        eff_after.is_empty(),
        "already-added alias emits 0 import effects"
    );

    let eff_unknown = reduce_ssh_ui(
        &mut st,
        SshUiMsg::ImportRequested("not-in-list".to_string()),
    );
    assert!(
        eff_unknown.is_empty(),
        "unknown alias not offered -> 0 effects"
    );

    reduce_ssh_ui(&mut st, SshUiMsg::CloseAddHost);
    assert!(!st.adding_view);
}

#[test]
fn sh4_reducer_manual_form_validation_port_hostname_and_preserves_input_on_error() {
    for bad_port in ["0", "70000", "abc", "", "-1", "65536"] {
        let mut f = valid_manual();
        f.port = bad_port.to_string();
        let err = f.to_draft().expect_err("invalid port must refuse");
        assert!(
            err.to_lowercase().contains("port"),
            "error names port: {err}"
        );
    }
    let mut boundary_hi = valid_manual();
    boundary_hi.port = "65535".to_string();
    assert_eq!(boundary_hi.to_draft().map(|d| d.port), Ok(65535));
    let mut boundary_lo = valid_manual();
    boundary_lo.port = "1".to_string();
    assert_eq!(boundary_lo.to_draft().map(|d| d.port), Ok(1));

    for bad_name in ["-oProxyCommand=x", "bad name", "", "a;id"] {
        let mut f = valid_manual();
        f.name = bad_name.to_string();
        assert!(f.to_draft().is_err(), "bad name accepted: {bad_name}");
    }
    for bad_host in ["-h", "-oProxyCommand=x", "host name", "host$(id)", ""] {
        let mut f = valid_manual();
        f.hostname = bad_host.to_string();
        assert!(f.to_draft().is_err(), "bad hostname accepted: {bad_host}");
    }

    let mut st = SshUiState {
        manual: SshManualForm {
            port: "70000".to_string(),
            ..valid_manual()
        },
        adding_view: true,
        add_mode: AddHostMode::Manual,
        ..Default::default()
    };
    let eff_bad = reduce_ssh_ui(&mut st, SshUiMsg::ManualSaveRequested);
    assert!(
        eff_bad.is_empty(),
        "invalid manual form emits 0 save effects"
    );
    assert!(st.manual_error.is_some(), "inline manual error set");
    assert_eq!(st.manual.port, "70000", "user input preserved after error");
    assert_eq!(st.manual.name, "manual-1");

    st.manual = valid_manual();
    let eff_ok = reduce_ssh_ui(&mut st, SshUiMsg::ManualSaveRequested);
    assert_eq!(eff_ok.len(), 1, "valid manual emits exactly 1 save effect");
    match &eff_ok[0] {
        SshUiEffect::AddManualHost(d) => {
            assert_eq!(d.port, 2222);
            assert_eq!(d.identity_file, None);
            assert!(!d.added_from_config);
        }
        other => panic!("expected AddManualHost, got {other:?}"),
    }
    assert!(st.manual_error.is_none());
    reduce_ssh_ui(
        &mut st,
        SshUiMsg::ManualSaveSucceeded(host("hm1", "manual-1")),
    );
    assert_eq!(st.hosts.len(), 1);
    assert!(
        !st.adding_view,
        "successful manual save returns to hosts page"
    );
}

#[test]
fn sh4_reducer_status_text_non_color_and_delete_confirmation_flow() {
    let mut st = SshUiState {
        hosts: vec![host("h1", "one")],
        ..Default::default()
    };
    assert_eq!(st.status_text("h1"), "Not tested");
    reduce_ssh_ui(&mut st, SshUiMsg::ProbeSucceeded("h1".to_string()));
    assert_eq!(st.status_text("h1"), "Connected");
    reduce_ssh_ui(
        &mut st,
        SshUiMsg::ProbeFailed {
            id: "h1".to_string(),
            error: "Permission denied (publickey)".to_string(),
        },
    );
    assert!(
        st.status_text("h1").starts_with("Error: ")
            && st.status_text("h1").contains("Permission denied"),
        "non-color error status: {}",
        st.status_text("h1")
    );

    let req = reduce_ssh_ui(&mut st, SshUiMsg::DeleteRequested("h1".to_string()));
    assert!(req.is_empty() && st.confirm_delete_id.as_deref() == Some("h1"));
    assert_eq!(st.hosts.len(), 1, "host still listed before confirm");
    let cancel = reduce_ssh_ui(&mut st, SshUiMsg::CancelDelete);
    assert!(cancel.is_empty() && st.confirm_delete_id.is_none());

    reduce_ssh_ui(&mut st, SshUiMsg::DeleteRequested("h1".to_string()));
    let confirm = reduce_ssh_ui(&mut st, SshUiMsg::ConfirmDelete);
    assert_eq!(confirm, vec![SshUiEffect::DeleteHost("h1".to_string())]);
    assert_eq!(
        st.hosts.len(),
        1,
        "list updates only after store confirms delete"
    );
    reduce_ssh_ui(&mut st, SshUiMsg::DeleteSucceeded("h1".to_string()));
    assert!(st.hosts.is_empty());
    assert_eq!(st.status_text("h1"), "Not tested");
}

#[test]
fn sh4_reducer_location_picker_validates_absolute_dir_and_emits_exact_effects() {
    let mut st = SshUiState::default();
    assert_eq!(location_chip_label(None, &st.hosts), "Local machine");

    assert_eq!(
        reduce_ssh_ui(&mut st, SshUiMsg::PickerSetOpen(true)),
        vec![SshUiEffect::LoadHosts]
    );
    assert!(st.picker_open);
    assert_eq!(
        reduce_ssh_ui(&mut st, SshUiMsg::PickerChooseRemote),
        vec![SshUiEffect::LoadHosts]
    );
    assert!(st.picker_remote);

    assert!(
        reduce_ssh_ui(&mut st, SshUiMsg::PickerApplyRemote).is_empty(),
        "no host -> 0 effects"
    );
    assert!(st.picker_error.is_some());

    reduce_ssh_ui(&mut st, SshUiMsg::PickerSelectHost("h1".to_string()));
    for bad_dir in ["~/app", "relative", "", "/a/../b"] {
        reduce_ssh_ui(
            &mut st,
            SshUiMsg::PickerRemoteDirEdited(bad_dir.to_string()),
        );
        let eff = reduce_ssh_ui(&mut st, SshUiMsg::PickerApplyRemote);
        assert!(
            eff.is_empty(),
            "invalid remote_dir emitted effects: {bad_dir}"
        );
        assert!(st.picker_error.is_some());
        assert!(st.picker_open, "panel stays open on invalid input");
    }

    reduce_ssh_ui(
        &mut st,
        SshUiMsg::PickerRemoteDirEdited("/srv/app".to_string()),
    );
    let eff = reduce_ssh_ui(&mut st, SshUiMsg::PickerApplyRemote);
    let expected_rt = RemoteTarget::new("h1", "/srv/app").unwrap_or_else(|e| panic!("rt: {e}"));
    assert_eq!(
        eff,
        vec![SshUiEffect::SetChatRemote(Some(expected_rt.clone()))]
    );
    assert!(!st.picker_open);

    st.picker_open = true;
    let local_eff = reduce_ssh_ui(&mut st, SshUiMsg::PickerChooseLocal);
    assert_eq!(local_eff, vec![SshUiEffect::SetChatRemote(None)]);
    assert!(!st.picker_remote && !st.picker_open);

    let label = location_chip_label(Some(&expected_rt), &[host("h1", "devbox")]);
    assert_eq!(label, "Remote: devbox");

    reduce_ssh_ui(&mut st, SshUiMsg::PickerChooseRemote);
    reduce_ssh_ui(&mut st, SshUiMsg::PickerRemoteDirEdited("/srv".to_string()));
    let browse = reduce_ssh_ui(&mut st, SshUiMsg::PickerBrowseRequested);
    assert_eq!(
        browse,
        vec![SshUiEffect::ListRemoteDir {
            host_id: "h1".to_string(),
            remote_dir: "/srv".to_string()
        }]
    );
    reduce_ssh_ui(
        &mut st,
        SshUiMsg::PickerBrowseLoaded(vec!["src".to_string(), "docs".to_string()]),
    );
    assert_eq!(st.picker_entries, vec!["src", "docs"]);
}
