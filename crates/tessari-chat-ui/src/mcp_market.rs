//! Pure popular MCP catalog, search filter and marketplace tab state (no GPUI/storage deps).

use std::collections::BTreeMap;

use tessari_chat_types::{McpAuthMode, McpTransport};

use crate::mcp_state::McpFormDraft;

pub const MCP_PATH_ARG_KEY: &str = "__allowed_dir";
pub const MCP_MARKET_NO_RESULTS_TEXT: &str =
    "No marketplace servers match this search. Clear the search to browse popular MCP servers.";
pub const MCP_MARKET_INTRO_TEXT: &str =
    "Curated popular MCP servers. Add saves and enables the server right away and starts connecting; packages download via npx or uvx during that connection. OAuth servers still need Sign in for authorization.";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum McpPageTab {
    #[default]
    Servers,
    Market,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct McpCatalogSecret {
    pub key: &'static str,
    pub label: &'static str,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct McpCatalogEntry {
    pub id: &'static str,
    pub name: &'static str,
    pub title: &'static str,
    pub description: &'static str,
    pub publisher: &'static str,
    pub source_url: &'static str,
    pub transport: McpTransport,
    pub command: Option<&'static str>,
    pub args: &'static [&'static str],
    pub url: Option<&'static str>,
    pub auth_mode: McpAuthMode,
    pub env_secrets: &'static [McpCatalogSecret],
    pub path_arg_label: Option<&'static str>,
    pub requirement_note: Option<&'static str>,
    pub tags: &'static [&'static str],
}

const BRAVE_SECRETS: &[McpCatalogSecret] = &[McpCatalogSecret {
    key: "BRAVE_API_KEY",
    label: "Brave Search API key",
}];

pub static MCP_CATALOG: &[McpCatalogEntry] = &[
    McpCatalogEntry {
        id: "memory",
        name: "memory",
        title: "Memory",
        description: "Knowledge graph memory for persistent context across chats.",
        publisher: "Model Context Protocol",
        source_url: "https://github.com/modelcontextprotocol/servers/tree/main/src/memory",
        transport: McpTransport::Stdio,
        command: Some("npx"),
        args: &["-y", "@modelcontextprotocol/server-memory"],
        url: None,
        auth_mode: McpAuthMode::None,
        env_secrets: &[],
        path_arg_label: None,
        requirement_note: Some(
            "Requires Node.js and npx. Optional MEMORY_FILE_PATH can be set in Edit.",
        ),
        tags: &["memory", "knowledge", "graph"],
    },
    McpCatalogEntry {
        id: "sequential-thinking",
        name: "sequential-thinking",
        title: "Sequential Thinking",
        description: "Structured step-by-step reasoning through a sequence of thoughts.",
        publisher: "Model Context Protocol",
        source_url:
            "https://github.com/modelcontextprotocol/servers/tree/main/src/sequentialthinking",
        transport: McpTransport::Stdio,
        command: Some("npx"),
        args: &["-y", "@modelcontextprotocol/server-sequential-thinking"],
        url: None,
        auth_mode: McpAuthMode::None,
        env_secrets: &[],
        path_arg_label: None,
        requirement_note: Some("Requires Node.js and npx."),
        tags: &["thinking", "reasoning", "planning"],
    },
    McpCatalogEntry {
        id: "filesystem",
        name: "filesystem",
        title: "Filesystem",
        description: "Read, search and edit files inside directories you explicitly allow.",
        publisher: "Model Context Protocol",
        source_url: "https://github.com/modelcontextprotocol/servers/tree/main/src/filesystem",
        transport: McpTransport::Stdio,
        command: Some("npx"),
        args: &["-y", "@modelcontextprotocol/server-filesystem"],
        url: None,
        auth_mode: McpAuthMode::None,
        env_secrets: &[],
        path_arg_label: Some("Allowed directory"),
        requirement_note: Some(
            "Requires Node.js and npx. Only the allowed directory you enter is exposed.",
        ),
        tags: &["files", "filesystem", "workspace"],
    },
    McpCatalogEntry {
        id: "fetch",
        name: "fetch",
        title: "Fetch",
        description: "Fetch web pages and convert HTML content into clean markdown.",
        publisher: "Model Context Protocol",
        source_url: "https://github.com/modelcontextprotocol/servers/tree/main/src/fetch",
        transport: McpTransport::Stdio,
        command: Some("uvx"),
        args: &["mcp-server-fetch"],
        url: None,
        auth_mode: McpAuthMode::None,
        env_secrets: &[],
        path_arg_label: None,
        requirement_note: Some("Requires uv/uvx installed (Python 3.11.5+)."),
        tags: &["web", "fetch", "http", "markdown"],
    },
    McpCatalogEntry {
        id: "brave-search",
        name: "brave-search",
        title: "Brave Search",
        description: "Web and local search through the Brave Search API.",
        publisher: "Brave",
        source_url: "https://github.com/brave/brave-search-mcp-server",
        transport: McpTransport::Stdio,
        command: Some("npx"),
        args: &[
            "-y",
            "@brave/brave-search-mcp-server",
            "--transport",
            "stdio",
        ],
        url: None,
        auth_mode: McpAuthMode::None,
        env_secrets: BRAVE_SECRETS,
        path_arg_label: None,
        requirement_note: Some("Requires Node.js/npx and a Brave Search API key."),
        tags: &["search", "web", "brave"],
    },
    McpCatalogEntry {
        id: "github",
        name: "github",
        title: "GitHub",
        description: "Official GitHub remote server for repositories, issues and pull requests.",
        publisher: "GitHub",
        source_url: "https://github.com/github/github-mcp-server",
        transport: McpTransport::Http,
        command: None,
        args: &[],
        url: Some("https://api.githubcopilot.com/mcp/"),
        auth_mode: McpAuthMode::OAuth,
        env_secrets: &[],
        path_arg_label: None,
        requirement_note: Some(
            "Remote server. After Add, use Sign in (OAuth) to authorize your GitHub account.",
        ),
        tags: &["github", "git", "issues", "pull-requests"],
    },
    McpCatalogEntry {
        id: "notion",
        name: "notion",
        title: "Notion",
        description: "Search, read and update pages and databases in your Notion workspace.",
        publisher: "Notion",
        source_url: "https://developers.notion.com/docs/get-started-with-mcp",
        transport: McpTransport::Http,
        command: None,
        args: &[],
        url: Some("https://mcp.notion.com/mcp"),
        auth_mode: McpAuthMode::OAuth,
        env_secrets: &[],
        path_arg_label: None,
        requirement_note: Some("Remote OAuth server. Add first, then click Sign in (OAuth) on the Added card."),
        tags: &["notion", "docs", "notes", "wiki", "workspace"],
    },
    McpCatalogEntry {
        id: "linear",
        name: "linear",
        title: "Linear",
        description: "Find, create and update Linear issues, projects and comments.",
        publisher: "Linear",
        source_url: "https://linear.app/docs/mcp",
        transport: McpTransport::Http,
        command: None,
        args: &[],
        url: Some("https://mcp.linear.app/mcp"),
        auth_mode: McpAuthMode::OAuth,
        env_secrets: &[],
        path_arg_label: None,
        requirement_note: Some("OAuth 2.1 sign-in after Add. Read-only endpoint https://mcp.linear.app/mcp/readonly can be set via Edit URL."),
        tags: &["linear", "issues", "tickets", "projects"],
    },
    McpCatalogEntry {
        id: "sentry",
        name: "sentry",
        title: "Sentry",
        description: "Investigate errors, traces and application performance in Sentry.",
        publisher: "Sentry",
        source_url: "https://github.com/getsentry/sentry-mcp",
        transport: McpTransport::Http,
        command: None,
        args: &[],
        url: Some("https://mcp.sentry.dev/mcp"),
        auth_mode: McpAuthMode::OAuth,
        env_secrets: &[],
        path_arg_label: None,
        requirement_note: Some("Remote OAuth server. Add first, then click Sign in (OAuth) on the Added card."),
        tags: &["sentry", "errors", "debugging", "tracing"],
    },
    McpCatalogEntry {
        id: "atlassian",
        name: "atlassian",
        title: "Atlassian (Jira & Confluence)",
        description: "Work with Jira issues, Confluence pages and team knowledge.",
        publisher: "Atlassian",
        source_url: "https://support.atlassian.com/atlassian-rovo-mcp-server/docs/getting-started-with-the-atlassian-remote-mcp-server/",
        transport: McpTransport::Http,
        command: None,
        args: &[],
        url: Some("https://mcp.atlassian.com/v2/mcp"),
        auth_mode: McpAuthMode::OAuth,
        env_secrets: &[],
        path_arg_label: None,
        requirement_note: Some("OAuth 2.1 sign-in after Add. Uses Atlassian current v2 MCP endpoint."),
        tags: &["atlassian", "jira", "confluence", "tickets"],
    },
    McpCatalogEntry {
        id: "supabase",
        name: "supabase",
        title: "Supabase",
        description: "Query your database, manage projects and read Supabase docs.",
        publisher: "Supabase",
        source_url: "https://supabase.com/docs/guides/getting-started/mcp",
        transport: McpTransport::Http,
        command: None,
        args: &[],
        url: Some("https://mcp.supabase.com/mcp"),
        auth_mode: McpAuthMode::OAuth,
        env_secrets: &[],
        path_arg_label: None,
        requirement_note: Some("OAuth sign-in to Supabase during setup after Add; choose the target organization."),
        tags: &["supabase", "database", "postgres", "sql"],
    },
    McpCatalogEntry {
        id: "stripe",
        name: "stripe",
        title: "Stripe",
        description: "Read and manage customers, payments, subscriptions and invoices.",
        publisher: "Stripe",
        source_url: "https://docs.stripe.com/mcp",
        transport: McpTransport::Http,
        command: None,
        args: &[],
        url: Some("https://mcp.stripe.com"),
        auth_mode: McpAuthMode::OAuth,
        env_secrets: &[],
        path_arg_label: None,
        requirement_note: Some("Uses OAuth. For restricted agent API key auth set an Authorization header via Edit instead."),
        tags: &["stripe", "payments", "billing", "invoices"],
    },
    McpCatalogEntry {
        id: "cloudflare-docs",
        name: "cloudflare-docs",
        title: "Cloudflare Documentation",
        description: "Search up-to-date official Cloudflare developer documentation.",
        publisher: "Cloudflare",
        source_url: "https://developers.cloudflare.com/agents/model-context-protocol/mcp-servers-for-cloudflare/",
        transport: McpTransport::Http,
        command: None,
        args: &[],
        url: Some("https://docs.mcp.cloudflare.com/mcp"),
        auth_mode: McpAuthMode::None,
        env_secrets: &[],
        path_arg_label: None,
        requirement_note: Some("Public docs server - no API key and no sign-in needed. Click Enable after Add to connect."),
        tags: &["cloudflare", "docs", "workers", "documentation"],
    },
    McpCatalogEntry {
        id: "exa",
        name: "exa",
        title: "Exa Search",
        description: "AI-native web search and page crawling built for LLM agents.",
        publisher: "Exa",
        source_url: "https://github.com/exa-labs/exa-mcp-server",
        transport: McpTransport::Http,
        command: None,
        args: &[],
        url: Some("https://mcp.exa.ai/mcp"),
        auth_mode: McpAuthMode::OAuth,
        env_secrets: &[],
        path_arg_label: None,
        requirement_note: Some("Works anonymously with rate limits; Sign in (OAuth) after Add unlocks higher limits."),
        tags: &["exa", "search", "web", "crawl"],
    },
    McpCatalogEntry {
        id: "playwright",
        name: "playwright",
        title: "Playwright (Browser)",
        description: "Open a browser to navigate pages, click, fill forms, screenshot and test web apps.",
        publisher: "Microsoft",
        source_url: "https://github.com/microsoft/playwright-mcp",
        transport: McpTransport::Stdio,
        command: Some("npx"),
        args: &["-y", "@playwright/mcp@latest"],
        url: None,
        auth_mode: McpAuthMode::None,
        env_secrets: &[],
        path_arg_label: None,
        requirement_note: Some("Requires Node.js/npx. Opens a browser (headed by default; add --headless to args in Edit for headless)."),
        tags: &["playwright", "browser", "testing", "e2e"],
    },
];

mod state;
pub(crate) use state::apply_market_to_page;
pub use state::{market_add_button_label, market_field_key, McpMarketMsg, McpMarketState};

pub fn filter_mcp_catalog<'a>(
    entries: &'a [McpCatalogEntry],
    query: &str,
) -> Vec<&'a McpCatalogEntry> {
    let q = query.trim().to_lowercase();
    if q.is_empty() {
        return entries.iter().collect();
    }
    entries
        .iter()
        .filter(|e| {
            e.name.to_lowercase().contains(&q)
                || e.title.to_lowercase().contains(&q)
                || e.description.to_lowercase().contains(&q)
                || e.command.unwrap_or("").to_lowercase().contains(&q)
                || e.url.unwrap_or("").to_lowercase().contains(&q)
                || e.tags.iter().any(|t| t.to_lowercase().contains(&q))
        })
        .collect()
}

fn clean_single_value(
    values: &BTreeMap<String, String>,
    key: &str,
    label: &str,
) -> Result<String, String> {
    let raw = values.get(key).map(String::as_str).unwrap_or("").trim();
    if raw.is_empty() {
        return Err(format!(
            "{label} is required: enter a value before clicking Add"
        ));
    }
    if raw == "****" || raw.chars().any(char::is_control) {
        return Err(format!(
            "{label} must be a single-line value (placeholders are not accepted)"
        ));
    }
    Ok(raw.to_string())
}

pub fn catalog_entry_draft(
    entry: &McpCatalogEntry,
    values: &BTreeMap<String, String>,
) -> Result<McpFormDraft, String> {
    let mut args: Vec<String> = entry.args.iter().map(|a| (*a).to_string()).collect();
    if entry.path_arg_label.is_some() {
        let dir = clean_single_value(values, MCP_PATH_ARG_KEY, "Allowed directory")?;
        args.push(dir);
    }

    let mut env_lines = Vec::new();
    for s in entry.env_secrets {
        let val = clean_single_value(values, s.key, s.label)?;
        env_lines.push(format!("{}={val}", s.key));
    }

    let draft = McpFormDraft {
        editing_id: None,
        name: entry.name.to_string(),
        transport: entry.transport,
        command: entry.command.unwrap_or("").to_string(),
        args_text: args.join("\n"),
        env_text: env_lines.join("\n"),
        url: entry.url.unwrap_or("").to_string(),
        headers_text: String::new(),
        enabled: true,
        auth_mode: entry.auth_mode,
        client_id: String::new(),
        client_secret: String::new(),
        has_client_secret: false,
        scope: String::new(),
        callback_port: String::new(),
        protocol: "auto".to_string(),
        timeout_ms: String::new(),
        secret_unchanged: false,
    };
    draft.validate()?;
    Ok(draft)
}
