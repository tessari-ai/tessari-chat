use std::collections::BTreeMap;

use tessari_chat_types::{McpAuthMode, McpTransport};

use crate::mcp_market::{
    catalog_entry_draft, filter_mcp_catalog, market_field_key, McpCatalogEntry, McpCatalogSecret,
    McpMarketMsg, McpMarketState, McpPageTab, MCP_CATALOG, MCP_PATH_ARG_KEY,
};

fn find_entry(id: &str) -> &'static McpCatalogEntry {
    MCP_CATALOG
        .iter()
        .find(|e| e.id == id)
        .unwrap_or_else(|| panic!("catalog entry '{id}' missing"))
}

fn valid_values_for(entry: &McpCatalogEntry) -> BTreeMap<String, String> {
    let mut v = BTreeMap::new();
    for s in entry.env_secrets {
        v.insert(s.key.to_string(), "test-secret-value-123".to_string());
    }
    if entry.path_arg_label.is_some() {
        v.insert(MCP_PATH_ARG_KEY.to_string(), "/tmp/allowed".to_string());
    }
    v
}

#[test]
fn mcp_catalog_has_15_verified_entries_with_exact_primary_contracts() {
    assert_eq!(
        MCP_CATALOG.len(),
        15,
        "catalog has 15 curated external popular servers"
    );
    let mut ids = std::collections::HashSet::new();
    let mut names = std::collections::HashSet::new();
    let pw = find_entry("playwright");
    assert_eq!(pw.name, "playwright");
    assert_eq!(pw.transport, McpTransport::Stdio);
    assert_eq!(pw.command, Some("npx"));
    assert_eq!(pw.args, &["-y", "@playwright/mcp@latest"]);
    assert_eq!(pw.publisher, "Microsoft");
    assert_eq!(pw.source_url, "https://github.com/microsoft/playwright-mcp");
    assert_eq!(pw.auth_mode, McpAuthMode::None);

    for e in MCP_CATALOG {
        assert!(ids.insert(e.id), "duplicate catalog id {}", e.id);
        assert!(
            names.insert(e.name),
            "duplicate catalog server name {}",
            e.name
        );
        assert!(
            e.source_url.starts_with("https://"),
            "source_url https: {e:?}"
        );
        assert!(!e.title.is_empty() && !e.description.is_empty() && !e.publisher.is_empty());
        assert!(!e.tags.is_empty());
    }

    // 8 primary-verified popular remote vendor servers (notion and peers).
    let remote_expect: &[(&str, &str, &str, McpAuthMode, &str)] = &[
        ("notion", "https://mcp.notion.com/mcp", "https://developers.notion.com/docs/get-started-with-mcp", McpAuthMode::OAuth, "Notion"),
        ("linear", "https://mcp.linear.app/mcp", "https://linear.app/docs/mcp", McpAuthMode::OAuth, "Linear"),
        ("sentry", "https://mcp.sentry.dev/mcp", "https://github.com/getsentry/sentry-mcp", McpAuthMode::OAuth, "Sentry"),
        ("atlassian", "https://mcp.atlassian.com/v2/mcp", "https://support.atlassian.com/atlassian-rovo-mcp-server/docs/getting-started-with-the-atlassian-remote-mcp-server/", McpAuthMode::OAuth, "Atlassian"),
        ("supabase", "https://mcp.supabase.com/mcp", "https://supabase.com/docs/guides/getting-started/mcp", McpAuthMode::OAuth, "Supabase"),
        ("stripe", "https://mcp.stripe.com", "https://docs.stripe.com/mcp", McpAuthMode::OAuth, "Stripe"),
        ("cloudflare-docs", "https://docs.mcp.cloudflare.com/mcp", "https://developers.cloudflare.com/agents/model-context-protocol/mcp-servers-for-cloudflare/", McpAuthMode::None, "Cloudflare"),
        ("exa", "https://mcp.exa.ai/mcp", "https://github.com/exa-labs/exa-mcp-server", McpAuthMode::OAuth, "Exa"),
    ];
    for (id, url, src, auth, pub_name) in remote_expect {
        let e = find_entry(id);
        assert_eq!(e.name, *id);
        assert_eq!(e.transport, McpTransport::Http);
        assert_eq!(e.url, Some(*url), "exact verified remote url for {id}");
        assert_eq!(e.auth_mode, *auth, "verified auth_mode for {id}");
        assert_eq!(e.source_url, *src);
        assert_eq!(e.publisher, *pub_name);
        assert!(e.command.is_none() && e.env_secrets.is_empty());
    }

    let mem = find_entry("memory");
    assert_eq!(mem.name, "memory");
    assert_eq!(mem.transport, McpTransport::Stdio);
    assert_eq!(mem.command, Some("npx"));
    assert_eq!(mem.args, &["-y", "@modelcontextprotocol/server-memory"]);
    assert_eq!(mem.auth_mode, McpAuthMode::None);
    assert!(mem.env_secrets.is_empty() && mem.path_arg_label.is_none());

    let st = find_entry("sequential-thinking");
    assert_eq!(st.command, Some("npx"));
    assert_eq!(
        st.args,
        &["-y", "@modelcontextprotocol/server-sequential-thinking"]
    );
    assert_eq!(st.auth_mode, McpAuthMode::None);

    let fs = find_entry("filesystem");
    assert_eq!(fs.command, Some("npx"));
    assert_eq!(fs.args, &["-y", "@modelcontextprotocol/server-filesystem"]);
    assert!(
        fs.path_arg_label.is_some(),
        "filesystem requires allowed dir"
    );
    let fs_draft =
        catalog_entry_draft(fs, &valid_values_for(fs)).unwrap_or_else(|e| panic!("fs draft: {e}"));
    assert!(fs_draft.enabled);
    assert_eq!(
        fs_draft.args_text.lines().collect::<Vec<_>>(),
        vec![
            "-y",
            "@modelcontextprotocol/server-filesystem",
            "/tmp/allowed"
        ]
    );

    let fetch = find_entry("fetch");
    assert_eq!(fetch.command, Some("uvx"));
    assert_eq!(fetch.args, &["mcp-server-fetch"]);
    assert!(fetch.requirement_note.unwrap_or("").contains("uvx"));

    let brave = find_entry("brave-search");
    assert_eq!(brave.command, Some("npx"));
    assert_eq!(
        brave.args,
        &[
            "-y",
            "@brave/brave-search-mcp-server",
            "--transport",
            "stdio"
        ]
    );
    assert_eq!(brave.env_secrets.len(), 1);
    assert_eq!(brave.env_secrets[0].key, "BRAVE_API_KEY");
    let mut bvals = BTreeMap::new();
    bvals.insert(
        "BRAVE_API_KEY".to_string(),
        "brave-test-secret-XYZ".to_string(),
    );
    let b_draft = catalog_entry_draft(brave, &bvals).unwrap_or_else(|e| panic!("brave draft: {e}"));
    assert!(b_draft.enabled);
    assert_eq!(b_draft.env_text, "BRAVE_API_KEY=brave-test-secret-XYZ");
    assert!(!b_draft.env_text.contains("****"));

    let gh = find_entry("github");
    assert_eq!(gh.transport, McpTransport::Http);
    assert_eq!(gh.url, Some("https://api.githubcopilot.com/mcp/"));
    assert_eq!(gh.auth_mode, McpAuthMode::OAuth);
    assert!(gh.env_secrets.is_empty());
    let gh_draft = catalog_entry_draft(gh, &BTreeMap::new()).unwrap_or_else(|e| panic!("gh: {e}"));
    assert!(gh_draft.enabled && gh_draft.auth_mode == McpAuthMode::OAuth);
    assert!(gh_draft.client_id.is_empty() && gh_draft.command.is_empty());

    // 8 primary-verified popular remote vendor servers (notion and peers).
    let remote_expect: &[(&str, &str, &str, McpAuthMode, &str)] = &[
        ("notion", "https://mcp.notion.com/mcp", "https://developers.notion.com/docs/get-started-with-mcp", McpAuthMode::OAuth, "Notion"),
        ("linear", "https://mcp.linear.app/mcp", "https://linear.app/docs/mcp", McpAuthMode::OAuth, "Linear"),
        ("sentry", "https://mcp.sentry.dev/mcp", "https://github.com/getsentry/sentry-mcp", McpAuthMode::OAuth, "Sentry"),
        ("atlassian", "https://mcp.atlassian.com/v2/mcp", "https://support.atlassian.com/atlassian-rovo-mcp-server/docs/getting-started-with-the-atlassian-remote-mcp-server/", McpAuthMode::OAuth, "Atlassian"),
        ("supabase", "https://mcp.supabase.com/mcp", "https://supabase.com/docs/guides/getting-started/mcp", McpAuthMode::OAuth, "Supabase"),
        ("stripe", "https://mcp.stripe.com", "https://docs.stripe.com/mcp", McpAuthMode::OAuth, "Stripe"),
        ("cloudflare-docs", "https://docs.mcp.cloudflare.com/mcp", "https://developers.cloudflare.com/agents/model-context-protocol/mcp-servers-for-cloudflare/", McpAuthMode::None, "Cloudflare"),
        ("exa", "https://mcp.exa.ai/mcp", "https://github.com/exa-labs/exa-mcp-server", McpAuthMode::OAuth, "Exa"),
    ];
    for (id, url, src, auth, pub_name) in remote_expect {
        let e = find_entry(id);
        assert_eq!(e.name, *id);
        assert_eq!(e.transport, McpTransport::Http);
        assert_eq!(e.url, Some(*url), "exact verified remote url for {id}");
        assert_eq!(e.auth_mode, *auth, "verified auth_mode for {id}");
        assert_eq!(e.source_url, *src);
        assert_eq!(e.publisher, *pub_name);
        assert!(e.command.is_none() && e.env_secrets.is_empty());
    }

    for e in MCP_CATALOG {
        let d = catalog_entry_draft(e, &valid_values_for(e))
            .unwrap_or_else(|err| panic!("draft {} failed: {err}", e.id));
        assert!(
            d.enabled,
            "catalog draft enables immediately on one-click Market Add ({})",
            e.id
        );
        assert_eq!(d.protocol, "auto");
    }
}

#[test]
fn mcp_catalog_filter_matches_name_tags_description_and_empty_or_nonsense_queries() {
    let entries = &MCP_CATALOG;
    assert_eq!(filter_mcp_catalog(entries, "").len(), entries.len());
    assert_eq!(filter_mcp_catalog(entries, "   ").len(), entries.len());
    assert_eq!(filter_mcp_catalog(entries, "brave").len(), 1);
    assert_eq!(filter_mcp_catalog(entries, "brave")[0].id, "brave-search");
    assert_eq!(filter_mcp_catalog(entries, "  MEMORY  ")[0].id, "memory");
    assert!(filter_mcp_catalog(entries, "graph")
        .iter()
        .any(|e| e.id == "memory"));
    assert!(filter_mcp_catalog(entries, "UVX")
        .iter()
        .any(|e| e.id == "fetch"));
    assert_eq!(filter_mcp_catalog(entries, "zzzznotfoundzzz").len(), 0);
}

#[test]
fn mcp_catalog_filter_pure_slice_control_arm() {
    const S: &[McpCatalogEntry] = &[
        McpCatalogEntry {
            id: "a",
            name: "alpha",
            title: "Alpha tools",
            description: "Filesystem helper",
            publisher: "p",
            source_url: "https://example.com/a",
            transport: McpTransport::Stdio,
            command: Some("npx"),
            args: &["-y", "alpha"],
            url: None,
            auth_mode: McpAuthMode::None,
            env_secrets: &[],
            path_arg_label: None,
            requirement_note: None,
            tags: &["files"],
        },
        McpCatalogEntry {
            id: "b",
            name: "beta",
            title: "Beta web",
            description: "Web search",
            publisher: "p",
            source_url: "https://example.com/b",
            transport: McpTransport::Http,
            command: None,
            args: &[],
            url: Some("https://example.com/mcp"),
            auth_mode: McpAuthMode::OAuth,
            env_secrets: &[McpCatalogSecret {
                key: "X",
                label: "X",
            }],
            path_arg_label: None,
            requirement_note: None,
            tags: &["search"],
        },
    ];
    assert_eq!(filter_mcp_catalog(S, "alpha").len(), 1);
    assert_eq!(filter_mcp_catalog(S, "FILES").len(), 1);
    assert_eq!(filter_mcp_catalog(S, "search")[0].id, "b");
    assert_eq!(filter_mcp_catalog(S, "beta")[0].id, "b");
}

#[test]
fn mcp_market_reducer_tab_query_fields_and_add_lifecycle() {
    let mut s = McpMarketState::default();
    assert_eq!(s.tab, McpPageTab::Servers);
    assert!(s.query.is_empty() && s.field_values.is_empty());

    s.apply(McpMarketMsg::TabSelected(McpPageTab::Market));
    assert_eq!(s.tab, McpPageTab::Market);
    s.apply(McpMarketMsg::QueryChanged("brave".to_string()));
    assert_eq!(s.query, "brave");

    s.apply(McpMarketMsg::FieldEdited {
        entry_id: "brave-search".to_string(),
        key: "BRAVE_API_KEY".to_string(),
        value: "secret-aaa".to_string(),
    });
    s.apply(McpMarketMsg::FieldEdited {
        entry_id: "filesystem".to_string(),
        key: MCP_PATH_ARG_KEY.to_string(),
        value: "/tmp/work".to_string(),
    });
    let bv = s.values_for_entry("brave-search");
    assert_eq!(
        bv.get("BRAVE_API_KEY").map(String::as_str),
        Some("secret-aaa")
    );
    assert_eq!(bv.len(), 1, "values_for_entry only returns matching entry");
    let fv = s.values_for_entry("filesystem");
    assert_eq!(
        fv.get(MCP_PATH_ARG_KEY).map(String::as_str),
        Some("/tmp/work")
    );

    s.apply(McpMarketMsg::AddStarted("brave-search".to_string()));
    assert!(s.error.is_none());
    s.apply(McpMarketMsg::AddFailed(
        "brave-search".to_string(),
        "duplicate refused".to_string(),
    ));
    assert_eq!(s.error.as_deref(), Some("duplicate refused"));
    assert_eq!(
        s.values_for_entry("brave-search")
            .get("BRAVE_API_KEY")
            .map(String::as_str),
        Some("secret-aaa"),
        "failed add preserves typed input"
    );

    s.apply(McpMarketMsg::AddSucceeded(
        "brave-search".to_string(),
        Vec::new(),
    ));
    assert_eq!(s.error, None);
    assert!(
        s.values_for_entry("brave-search").is_empty(),
        "success clears secrets"
    );
    assert_eq!(
        s.values_for_entry("filesystem")
            .get(MCP_PATH_ARG_KEY)
            .map(String::as_str),
        Some("/tmp/work"),
        "other entry fields untouched"
    );
    assert!(s.notice.as_deref().unwrap_or("").contains("brave-search"));
    assert!(
        s.tab == McpPageTab::Market,
        "successful add keeps user on Market tab"
    );

    assert_eq!(
        market_field_key("brave-search", "BRAVE_API_KEY"),
        "brave-search/BRAVE_API_KEY"
    );
}

#[test]
fn mcp_catalog_draft_refuses_blank_newline_and_literal_mask_secret_values() {
    let brave = find_entry("brave-search");
    for bad in ["", "   ", "****", "TOPSECRET\nINJECT=1", "TOPSECRET\r\nX=1"] {
        let mut v = BTreeMap::new();
        v.insert("BRAVE_API_KEY".to_string(), bad.to_string());
        let err = catalog_entry_draft(brave, &v)
            .expect_err("bad secret must be refused by catalog_entry_draft");
        assert!(
            !err.contains("TOPSECRET"),
            "error must never echo typed secret value: {err}"
        );
        assert!(!err.contains("****") || err.contains("placeholder") || err.contains("secret"));
    }

    let fs = find_entry("filesystem");
    for bad in ["", "  ", "/tmp\nother", "****"] {
        let mut v = BTreeMap::new();
        v.insert(MCP_PATH_ARG_KEY.to_string(), bad.to_string());
        assert!(
            catalog_entry_draft(fs, &v).is_err(),
            "bad path must be refused"
        );
    }
    let mut v = BTreeMap::new();
    v.insert(
        MCP_PATH_ARG_KEY.to_string(),
        "/tmp/dir with spaces".to_string(),
    );
    let d = catalog_entry_draft(fs, &v).unwrap_or_else(|e| panic!("valid path: {e}"));
    assert_eq!(
        d.args_text.lines().last(),
        Some("/tmp/dir with spaces"),
        "path with spaces stays one argument"
    );
}

#[test]
fn mcp_catalog_excludes_atomic_internal_servers_external_only() {
    let forbidden_names = ["atomicmail", "atomic mail", "jan browser mcp", "browsermcp"];
    for e in MCP_CATALOG {
        let n = e.name.to_ascii_lowercase();
        let t = e.title.to_ascii_lowercase();
        let p = e.publisher.to_ascii_lowercase();
        assert!(
            !forbidden_names.contains(&n.as_str()),
            "atomic internal name excluded: {n}"
        );
        assert!(
            !forbidden_names.contains(&t.as_str()),
            "atomic internal title excluded: {t}"
        );
        assert!(
            !p.contains("atomic") && !p.starts_with("jan "),
            "publisher must be external: {}",
            e.publisher
        );
        assert!(
            !e.source_url.contains("Atomic-Chat") && !e.source_url.contains("jan-ai"),
            "source is external vendor or MCP reference repo: {}",
            e.source_url
        );
        assert!(
            !e.args.iter().any(|a| {
                *a == "search-mcp-server"
                    || a.starts_with("search-mcp-server@")
                    || a.starts_with("@browsermcp/")
            }),
            "no Atomic browser bridge package"
        );
        assert!(
            e.url.unwrap_or("").is_empty() || !e.url.unwrap_or("").contains("atomic"),
            "no Atomic-hosted MCP url"
        );
    }
}

#[test]
fn mcp_market_add_draft_enables_immediately_and_copy_matches_one_click() {
    let docs = find_entry("cloudflare-docs");
    let docs_draft = catalog_entry_draft(docs, &BTreeMap::new())
        .unwrap_or_else(|e| panic!("docs draft failed: {e}"));
    assert!(
        docs_draft.enabled,
        "Market Add for no-auth server must save enabled=true for immediate activation"
    );
    let fs = find_entry("filesystem");
    let fs_draft = catalog_entry_draft(fs, &valid_values_for(fs))
        .unwrap_or_else(|e| panic!("fs draft failed: {e}"));
    assert!(
        fs_draft.enabled,
        "Market Add with valid fields must save enabled=true"
    );

    let intro = crate::mcp_market::MCP_MARKET_INTRO_TEXT;
    assert!(
        intro.contains("Add saves and enables"),
        "Market intro must state Add saves and enables immediately: {intro}"
    );

    let mut state = McpMarketState::default();
    state.apply(McpMarketMsg::AddSucceeded(
        "cloudflare-docs".to_string(),
        Vec::new(),
    ));
    let notice = state.notice.unwrap_or_default();
    assert!(
        notice.contains("Added and enabled") && !notice.contains("Click Enable"),
        "notice must confirm immediate activation without second click, got: {notice}"
    );
}
