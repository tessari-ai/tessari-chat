# Plugins and Hooks Guide

This guide documents what Tessari Chat actually loads and runs for plugins in the current release (`GOAL-014`). It covers supported manifest fields, ignored Claude fields, install methods, `<plugin>:<name>` naming, marketplaces, the declarative Variant A hook engine with tested JSON examples, external command hook trust and residual boundaries.

## 1. Where plugins live and how folders are structured

Plugins are stored in two ways:

- **Managed plugins** live under `<data root>/plugins/` (default `~/.tessari.ai/tessari-chat/plugins/`). A folder placed there is scanned into the registry (unless it was previously removed/archived or its path collides with a different origin policy).
- **External plugins** are linked by directory in place anywhere on disk (for example `/opt/work/code/ai-agent-framework`) via `Link existing plugin folder (no copy)`. Their files stay at that exact path; the registry row records `origin = external` and `plugin_dir` pointing at the real folder. Linking never moves or copies the folder and never runs `git pull` in it.

### Plugin folder layout

```text
my-plugin/
  .claude-plugin/
    plugin.json              # optional Claude manifest (base layer)
    marketplace.json         # optional when folder itself is a marketplace catalog
  .tessari-plugin/
    plugin.json              # optional Tessari overlay manifest (wins field-by-field over Claude base)
  skills/
    my-skill/
      SKILL.md               # folder skill with YAML frontmatter name/description
  commands/
    build.md                 # slash command markdown (subfolders -> colon names)
  .mcp.json                  # optional MCP server map ({"mcpServers": {...}} or direct map)
  hooks/
    hooks.json               # external command hooks (Claude format; only inventoried on pure Claude plugins, never on native-source plugins)
    tessari-hooks.json       # declarative JSON hook rules (auto-loaded when present)
```

### `.tessari-plugin/plugin.json` overlay rule

Both `.claude-plugin/plugin.json` and `.tessari-plugin/plugin.json` are read if present. Field-by-field, a non-null value in `.tessari-plugin/plugin.json` overrides the base value; otherwise the base value is kept. Manifest `name` becomes the plugin namespace. Names must be 1..=64 chars, start with an ASCII letter or digit and contain only ASCII letters, digits, `.`, `_`, `-`. Relative manifest paths must start with `./` (`.` is accepted only for skill containers where `allow_dot_root` applies) and are canonicalized and checked to stay inside the plugin root (symlink escapes and `..` are rejected).

### Supported `plugin.json` fields (subset read by Tessari Chat)

| Field | Type | Default / merge behavior | What it does |
|---|---|---|---|
| `name` | string | Fallback derived from folder name when absent | Plugin namespace for `<plugin>:<name>` identifiers and rule attribution |
| `version` | string | `""` when absent | Version label shown in Plugins UI |
| `description` | string | `""` when absent | Description shown in Plugins cards and detail page |
| `defaultEnabled` | bool | `true` when absent | Whether plugin starts enabled on first registration when no user choice is saved |
| `skills` | path string or array of `./` path strings | Default `skills/` scanned automatically; explicit `skills` is additive to default `skills/` and deduplicated by local name | Each entry may point to one skill folder containing `SKILL.md` or a container directory of skill folders |
| `commands` | path string/array, or object map | Default `commands/` used when `commands` is absent; setting `commands` replaces the default directory source with the listed sources | Array/string entries are `./` `.md` files or directories (recursive `.md` scan). Object map values need exactly one of `source` (`./` file path) or `content` (inline markdown), plus optional `description` and `argumentHint` (or `argument-hint`) |
| `mcpServers` | object map | Empty unless set; merged with root `.mcp.json` (manifest keys merge into `.mcp.json` map) | MCP server definitions owned by the plugin; auto-connected only while plugin is enabled, not awaiting capability review and linked in plugin link map |
| `hooks` | object map, inline object, or `./` file path string | Pure Claude plugins (no `.tessari-plugin/plugin.json` and no `tessariHooks`): merged with `hooks/hooks.json`. Native-source plugins: ignored and not inventoried | External command hooks inventory (`PreToolUse`, `PostToolUse`, etc. groups with `matcher` and `hooks` arrays) for pure Claude plugins only |
| `tessariHooks` | `./` path string, inline array of rules, or inline `{"hooks":[...]}` object | Additive to auto-discovered `hooks/tessari-hooks.json`; declaring `tessariHooks` (or having `.tessari-plugin/plugin.json`) suppresses Claude command hooks | Declarative hook rules loaded into the generic Rust hook engine |

### Native-source vs pure Claude hook source rule

A plugin is treated as **native-source** when `tessariHooks` is set in the effective merged manifest OR `.tessari-plugin/plugin.json` exists on disk. For native-source plugins Tessari Chat never reads or inventories Claude command hooks (`hooks/hooks.json` or manifest `hooks`): `command_hooks` is empty, `command_hooks_raw` is `{}`, so Claude script hooks never appear in the Plugins UI list, never enter the active hook snapshot and never affect the plugin capability fingerprint (editing root `hooks/hooks.json` cannot reset trust or trigger capability review on a native plugin). Declarative native rules still load exactly once per `parse_plugin_dir` pass from `hooks/tessari-hooks.json` and `tessariHooks`. Pure Claude plugins (neither `tessariHooks` nor `.tessari-plugin/plugin.json`) keep the full Claude command-hook inventory and the per-plugin `trust_command_hooks` gate. A marketplace file (`marketplace.json`) is not needed when linking a plugin folder in place (`Link folder`, `origin: External`).

Unknown fields in `plugin.json` are ignored by the serde reader without failing the plugin.

### Claude plugin fields NOT implemented or NOT loaded in v1

The loader reads only the fields listed above. The following Claude Code plugin features are **not implemented** by the v1 loader and are ignored rather than simulated:

| Claude feature / field | v1 status |
|---|---|
| `agents/` subagent definition files | **not_implemented** - plugin `agents/*.md` files are NOT registered as subagents and are not launched by our `subagent` delegation tools. Only `skills/` and `commands/` are surfaced. |
| `outputStyles` / `output-styles` | Ignored - output styles are not loaded into chat responses. |
| `lspServers` | Ignored - plugin-provided language servers are not spawned or configured by Tessari Chat in v1 (the built-in opt-in post-edit LSP diagnostics in `Settings` -> `LSP` do not read this manifest field). |
| `channels` | Ignored - channel definitions are not read. |
| `bin/` executable PATH injection | Ignored - plugin `bin/` folders are NOT added to tool subprocess `PATH`. |
| `userConfig` prompts/options schema | Ignored as configuration UI schema; no per-plugin `userConfig` settings form is generated. `CLAUDE_PLUGIN_ROOT` in supported command/path fields is resolved to the plugin directory, and per-plugin data directory paths are provided to command expansion where supported. |

## 2. Install methods, Plugins page controls and detail view

The `Settings` -> `Plugins` page has `All` / tabs via the shared Server-style `page_tab_button` tabs and unified 28px button styling.

### Three folder/git install methods plus marketplace (3 + 1)

1. **Install folder copy** (card 1): click `Choose folder...` (opens native directory picker - paths are selected by dialog, not typed into a text field), review the selected folder path shown in the fixed row, then click `Install copy`. Copies the folder into `<data root>/plugins/<name>` and registers it as managed.
2. **Clone from git** (card 2): type a git URL (and optional branch/tag ref) and click `Clone & install`. Clone uses `-c protocol.ext.allow=never -c core.hooksPath=/dev/null` (never executes repo git hooks or `ext::` helpers), `GIT_TERMINAL_PROMPT=0`, `kill_on_drop` with bounded timeout and userinfo credential redaction, into a managed git checkout folder.
3. **Link existing folder in place** (card 3 `3. Link existing plugin folder (no copy)`): click `Choose folder...`, then `Link folder` (`plugins-link-external-btn`). Registers the exact chosen directory with `PluginOrigin::External` without copying or modifying it. If no folder has been chosen, confirm refuses with an error notice (`Choose a plugin folder to install/link first`) instead of reading an empty text field.
4. **Marketplace tab** (+1 way): add a marketplace catalog (from a local folder or git URL) and install entries from it. Catalog lookup in a directory checks `.tessari-plugin/marketplace.json` first, then `.claude-plugin/marketplace.json`, then root `marketplace.json` (direct `.json` file paths still load that exact file). Below the catalog list the tab also renders the same shared three source forms as `Add` (copy from chosen folder, clone Git repository, link existing folder) using the identical store actions and selectors, and all action buttons on Plugins pages use the same dark `gpui_component::Button` default style and 32px height as MCP / Models default-folder buttons (while on/off switches remain iOS switches).

### Enable, disable, per-item toggles, drill-in detail and Remove

- **Enable / disable** master switch toggles `enabled`. A disabled plugin's skills are removed from active offers and prompts, its MCP servers are disconnected and their tools removed from tool offers, and its hooks unload (0 active rules).
- **Detail drill-in** (`PG8`): clicking a plugin card opens its detail view with a `Back to plugins` button, showing that plugin's skills, hooks and MCP servers. Each skill, declarative hook rule, command hook entry and MCP server item has its own iOS-style enable/disable toggle, persisted per plugin (`disabled_hook_ids`, `disabled_command_hook_keys`, `disabled_mcp_keys` and skill registry state). The Hooks card also has per-plugin `Disable all hooks` (`plugin-detail-disable-all-hooks`) and `Enable all hooks` (`plugin-detail-enable-all-hooks`) buttons backed by `ChatStore::set_all_plugin_hooks_enabled`: one persisted update sets `disabled_hook_ids` (all declarative rule keys of that plugin) and `disabled_command_hook_keys` (all command hook keys) on disable or clears both lists on enable, refreshes `PluginOverviewData` and `refresh_hook_runtime()`, and touches no other plugin — so disabling all and then flipping one item's switch re-enables only that item. Command hooks also have a separate master per-plugin trust control (`trust_command_hooks`). At the top of `Settings` -> `Plugins` (above all tabs) a global master toggle (`plugins-hooks-master-toggle`, iOS switch with status label) enables or disables ALL plugin hooks at once (declarative and any enabled command hooks via `HookRuntimeHandle::fire` returning an empty outcome while off) without disabling plugins or their skills and slash commands; state persists under settings key `plugins.hooks_enabled` (default `true`) and is applied to the runtime handle on toggle and at the start of every stream.
- **Remove** archives the registry entry (`archived = true`, `enabled = false`) and disconnects its linked MCP sessions/tools, **but never deletes any plugin files on disk** - neither for external linked folders nor for managed clones/copies. Archiving prevents automatic home-folder re-scan from resurrecting a removed plugin.

### Restart and session behavior

- Registry rows, `enabled`, `archived`, per-item disabled sets, `trust_command_hooks` and `pending_capability_review` are persisted in the local TessariKV database and survive app restart.
- Startup refreshes skill rows from the database and skill folders (`refresh_skills`); opening the Plugins view loads/synchronizes plugin components.
- Active declarative and command hook snapshots are rebuilt from current `enabled && !archived` registry rows at the **start of every model turn** (`stream_reply` worker) and before manual `compact_chat` runs. Enable/disable and per-rule toggle changes therefore take effect on the very next turn or compact without restarting the app.
- Toggling a plugin's own folder files while the app is running (editing `hooks.json` or `plugin.json` on disk without pressing UI update/sync) is picked up on the next plugin sync and next turn hook refresh (`parse_plugin_dir` re-reads folder files during hook refresh).

## 3. `<plugin>:<name>` namespacing everywhere

Active plugin components always carry the plugin prefix so two plugins never collide:

- **Skills**: `bgv-ai-agent-framework:bgv-rust-developer` - shown in `<available_skills>`, in the slash palette, on the Skills page `Plugin skills` tab (and `All` tab with `Plugin: <name>` badge), and on plugin detail views. `skill` tool loads them by that exact namespaced name; `read_skill_ref` also takes plugin-prefixed skill names. Bare unprefixed names do not resolve to plugin skills.
- **Commands**: `bgv-ai-agent-framework:bgv-autopilot` (typed as `/bgv-ai-agent-framework:bgv-autopilot` in chat). Commands inside subfolders use colon segments (`<plugin>:<sub>:<name>`). `Tab` inserts the command text into composer for editing; `Enter` expands the command template and sends the expanded body as your prompt. Template variables: `$ARGUMENTS` (raw args string), `$ARGUMENTS[i]` and `$0`, `$1`, ... (0-based whitespace-quoted tokens; `$0` is first argument), `\$` escapes a literal dollar, `${CLAUDE_PLUGIN_ROOT}` / `${extensionPath}` / `${CLAUDE_PLUGIN_DATA}` expanded; when template uses no placeholder and args are non-empty, `

ARGUMENTS: <args>` is appended.
- **MCP servers**: plugin MCP servers are registered and displayed under `<plugin>:<server>` keys so server badges and tools stay attributable to the owning plugin.

## 4. Marketplace catalog format and supported `source` kinds

A marketplace folder or git repository carries `marketplace.json` at `.tessari-plugin/marketplace.json` (preferred when present), `.claude-plugin/marketplace.json` or the folder root (in that precedence order) with `name` (catalog name) and `plugins` array of entries. When added by manifest file path inside `.tessari-plugin/` or `.claude-plugin/`, `market_root` resolves to the parent of that metadata folder (repository root) rather than the subfolder itself, so `source: "."` resolves to the repository root inside canonical containment. Each entry reads `name`, `description`, `version` and `source`.

Supported `source` values (`supported = true` in catalog):

| `source` form | Meaning | How installed |
|---|---|---|
| `"."` | Marketplace root directory itself is one plugin folder | Uses marketplace local root as plugin source (or git checkout of entry) |
| `"./sub/dir"` or plain contained relative path `"sub/dir"` without `..` and not starting with `/` | Relative plugin subfolder inside marketplace root | Registered from contained directory (path containment enforced) |
| `{"source":"github","repo":"owner/repo","ref":"...","sha":"..."}` | GitHub repository (`ref` and `sha` optional) | Cloned via git with the same safe git argv policy (`core.hooksPath=/dev/null`, `protocol.ext.allow=never`) |
| `{"source":"url","url":"https://...","ref":"...","sha":"..."}` or `{"source":"git-subdir","url":"...","path":"sub","ref":"..."}` | Explicit git URL (`git-subdir` supports `path` subfolder inside repo) | Cloned via git and subfolder source selected when `path` given |

Unsupported `source` values are parsed into entries with `supported = false` and an explicit `unsupported_reason`; they are never cloned, downloaded or executed:

- `"npm"`, `"archive"` (zip/tar download), `"command"` (shell command installer) and any other unrecognized `source` object kind.
- String sources containing `..` traversal or absolute paths (`/...`).

## 5. Git updates and capability re-consent

For git-installed or git-marketplace plugins, `Update` (`update_plugin_git`) runs a bounded `git pull --ff-only` with `core.hooksPath=/dev/null` and `protocol.ext.allow=never` and re-parses the plugin directory.

The plugin computes a **capability fingerprint** over its merged MCP server map and raw command hooks JSON. If an update changes MCP definitions or command hooks:

- `pending_capability_review` is set to `true`.
- `trust_command_hooks` is reset to `false` (prior trust is NOT carried across capability changes).
- Plugin MCP auto-connect pauses and command hooks remain blocked until the user reviews and applies the capability review in Plugins UI.
- Declarative hooks follow their own rules state (`enabled`, `disabled_hook_ids`) and are also bounded and sandboxed (below).

## 6. Declarative hook engine (Variant A)

Architectural rule: **in Rust there is only a generic hook engine; all plugin policy lives as JSON rules in the plugin**. No BGV-specific scanners, gate enums, commit-evidence heuristics or hardcoded rule IDs exist in Rust.

### Where rules come from and when they run

- Sources merged per plugin directory: `hooks/tessari-hooks.json` (if present) plus manifest `tessariHooks` (`./` path or inline array/object). The `hooks` field in a declarative file **must be a JSON Array** (unlike Claude `hooks/hooks.json`, where `hooks` is an object keyed by event names). Top-level file shape: `{"version": 1, "hooks": [...]}`.
- Rules load only for registry rows with `enabled == true && archived == false`, skipping rules with `enabled: false` in the file or whose rule `id` is in `disabled_hook_ids`. Unregistered or disabled plugins yield zero active rules (`HookRuntimeHandle::is_empty()` short-circuits with zero effects).

### Events and where they fire

All 6 events are wired on the real `StorageStore` worker (`stream_reply` turn and compact paths):

| Event | When fired in Tessari Chat | `deny` behavior on this event |
|---|---|---|
| `SessionStart` | Once per chat session (first model turn of session), plus resume semantics for existing sessions | Downgraded to context note (cannot block a prompt that has not run yet) |
| `UserPromptSubmit` | Once per user prompt before calling model | Blocks model call cleanly: prompt context note / system explanation persisted, stream ends cleanly without hanging composer |
| `PreToolUse` | Before executing a tool call (and before interactive approval prompt on `AskFirst`) | Blocks that tool execution through gate denial path, emits `ToolFinished` with `failed = true` and a visible `blocked:` hook row |
| `PostToolUse` | After tool result, before next model round | Downgraded to context note injected into next round |
| `PreCompact` | Before history compaction - both manual (`trigger: "manual"`) and auto threshold (`trigger: "auto"`) | Downgraded to context note |
| `Stop` | At end of turn loop | Can request bounded continuation per engine policy; never loops unbounded |

Hook chat visibility: `notify` (`fired`) and `blocked` outcomes emit a stored `[tool plugin_hook <plugin>:<rule_id>] ...` row, and non-`SessionStart` `inject_context` notes also persist rows as before, while `SessionStart` `inject_context` notes are delivered only to model context and never persisted as chat rows (preventing a 12-card startup burst); `notify` status notices to the UI are deduplicated and capped at 3 per outcome. Stop continuations send only the hook `deny_reason` to the next round (no unrelated Stop context notes). Rows are rendered as a normal collapsible tool card with verb `Hook fired`, `fired:` or `blocked:` status text (non-color label text, status `blocked` when failed) and live `PluginHookNotice` status line updates. Rule condition evaluations treat missing `file_contains` targets as `false` (never a condition error), `context_pct_gte` as `false` when `context_window_tokens` is unknown (`0`), and record successful `read`/`read_skill_ref` reference loads; BGV framing/pre-code Edit/Write hard blocks only engage inside a folder containing `.bgv/05_project_profile.md` and exempt relative `.bgv/` paths as well as absolute ones.

### Rule fields (strict allowed keys)

Unknown keys on a rule, condition or action cause that rule to be rejected with a warning rather than silently ignored.

| Key | Type / allowed values | Notes |
|---|---|---|
| `id` | string, 1..=128 chars, no control chars | Stable rule identifier for per-rule toggles and `<plugin>:<id>` chat labels (defaults to `rule-<index>` if omitted) |
| `event` | one of the 6 event names | Alias `on` also accepted |
| `matcher` | optional regex string, max 512 chars | Anchored `^(?:...)$`, case-insensitive, linear-time regex engine (1 MiB compile size limit); Claude tool name aliases map to Tessari lowercase names |
| `when` | condition object | Alias `condition` accepted |
| `then` | array of 1..=4 action objects | Alias `actions` accepted |
| `enabled` | bool | Default `true`; `false` disables rule in file |
| `onFailure` | `"continue"` (default) or `"block"` | Controls internal check error behavior: `continue` logs warning and continues (fail-open with audit), `block` produces a deny on `PreToolUse` internal check error only |

### Condition kinds

Each condition object has **exactly one** of `type`, `all`, `any`, `not`. Combinator objects may contain only that one key.

| Condition `type` (or combinator) | Keys | Semantics |
|---|---|---|
| `text_matches` | `field`, `pattern`, optional `mode` (alias `op`), `ignore_case` (bool), `min_chars` (int) | `field` in `prompt`, `tool_input`, `tool_output`, `context`, `cwd`, `file_path`, `command`, `last_assistant_message`. `mode` in `contains` (default), `equals`, `prefix`, `suffix`, `regex`, `wildcard`. `pattern` <=512 chars. First 64 KiB matched for most fields (last 64 KiB for output/context/last message) |
| `tool_is` | `names` (string array, 1..=64) | Case-insensitive tool name match with Claude alias families mapped to Tessari tools |
| `skill_loaded` | `name` | True when skill with `name` (bare tail matches `<plugin>:<name>` tail) was loaded in session |
| `skill_ref_loaded` | `skill`, `ref` | True when reference file `ref` of skill `skill` was read via `read_skill_ref` |
| `file_exists` | `path` | Sandboxed regular file existence check (directories not reported as files; allows `${CLAUDE_PLUGIN_ROOT}` prefix). Refuses `.git`, `.ssh`, `.aws`, `.gnupg`, `.env`, `.pem`, `.key`, `.p12`, `.pfx`, `..` and symlink escapes outside allowed roots (`cwd`, `plugin_root`, `cwd/.bgv` target) |
| `file_contains` | `path`, `pattern`, optional `ignore_case`, `regex` (bool) | Reads up to 256 KiB of a sandboxed non-secret file and matches substring (case option) or linear-time regex (pattern <=512 chars) |
| `env_is_set` | `name` | Env var is set and non-empty. Names containing `KEY`, `TOKEN`, `SECRET`, `PASSWORD`, `CREDENTIAL` (case-insensitive) are refused at parse time |
| `env_equals` | `name`, `value` | Env var equals `value` (exact string); same secret env name refusal |
| `mode_is` | `mode` | Matches composer mode string case-insensitively: `chat_only`, `ask_first`, `read_only` or `auto` |
| `context_pct_gte` | `percent` (int 0..=1000, normally 0..100) | True when context fill percentage >= `percent` and context token count is known (false when unknown) |
| `flag_set` | `flag` | Session flag set earlier by `set_flag`. Flag names: 1..=64 chars of ASCII letters, digits, `_`, `-`, `.`, `:` |
| `all` (combinator key `"all"`) | non-empty array of conditions | Logical AND over child conditions (child nesting depth <=4 from root depth 1) |
| `any` (combinator key `"any"`) | non-empty array of conditions | Logical OR over child conditions |
| `not` (combinator key `"not"`) | one condition object (not array) | Logical NOT; e.g. `{"not": {"type": "flag_set", "flag": "x"}}` |

### Action kinds

Action strings are **literal**: there is no environment/template variable interpolation inside hook action text.

| Action `type` | Keys | Semantics and caps |
|---|---|---|
| `inject_context` | `text` | Injects context text into model turn context (capped at 10,000 chars per injection budget) |
| `deny` | `reason` | Denies according to event table above (blocks prompt on `UserPromptSubmit` or tool on `PreToolUse`; downgraded to context note on `SessionStart`/`PostToolUse`/`PreCompact`) |
| `notify` | `text` | Emits visible hook notice/message without blocking |
| `set_flag` | `flag` | Sets session flag (`flag` naming rule above; max 256 flags per session) |
| `clear_flag` | `flag` | Clears session flag |

### Budgets and sandbox summary

- Max **128** rules per plugin file snapshot load budget; condition depth <= **4** (root at depth 1); condition AST nodes <= **32** per rule; **1..=4** actions per rule.
- Pattern strings <= **512** chars; regex compile size limit **1 MiB** with Rust `regex` crate (linear-time matching, no backtracking ReDoS).
- Match input text capped at **65,536** chars; `inject_context` text capped at **10,000** chars; `file_contains` read capped at **256 KiB**.
- Secret files and secret env var names are refused by construction; external command hooks never run unless explicitly trusted (next section).

### Copy-paste tested declarative examples

Every JSON block marked below is extracted from this file and parsed by a Rust test through the real `parse_rules_json` parser with zero warnings (`docs` example freshness test in `tessari_first_plugin_tests.rs`).

`text_matches` + `inject_context` on `UserPromptSubmit`:

<!-- hook-example -->
```json
{"version":1,"hooks":[{"id":"example-prompt-note","event":"UserPromptSubmit","when":{"type":"text_matches","field":"prompt","pattern":"architecture","mode":"contains","ignore_case":true,"min_chars":12},"then":[{"type":"inject_context","text":"Prefer checking the module structure before proposing new crates."}]}]}
```

`tool_is` + `text_matches` regex on `tool_input` + `deny` on `PreToolUse`:

<!-- hook-example -->
```json
{"version":1,"hooks":[{"id":"example-block-force-push","event":"PreToolUse","matcher":"bash","onFailure":"continue","when":{"all":[{"type":"tool_is","names":["bash"]},{"type":"text_matches","field":"tool_input","pattern":"git\\s+push\\s+.*--force","mode":"regex","ignore_case":true}]},"then":[{"type":"deny","reason":"Force push is refused by project hook rule."}]}]}
```

`file_contains` + `notify` on `PostToolUse`:

<!-- hook-example -->
```json
{"version":1,"hooks":[{"id":"example-post-edit-note","event":"PostToolUse","matcher":"write|edit","when":{"type":"file_contains","path":".bgv/06_repo_policy.yaml","pattern":"behavior_changes_required","ignore_case":true,"regex":false},"then":[{"type":"notify","text":"Policy file present after write; remember tests for behavior changes."}]}]}
```

`file_exists` + `mode_is` + `context_pct_gte` via `all` + `set_flag` on `SessionStart`:

<!-- hook-example -->
```json
{"version":1,"hooks":[{"id":"example-session-context-flag","event":"SessionStart","when":{"all":[{"type":"file_exists","path":".bgv/06_repo_policy.yaml"},{"type":"mode_is","mode":"auto"},{"type":"context_pct_gte","percent":1}]},"then":[{"type":"set_flag","flag":"session.policy_seen"},{"type":"notify","text":"Project policy marker found in auto mode."}]}]}
```

`skill_loaded` + `skill_ref_loaded` via `any` + `not` + `clear_flag` on `PostToolUse`:

<!-- hook-example -->
```json
{"version":1,"hooks":[{"id":"example-skill-tracker","event":"PostToolUse","when":{"all":[{"any":[{"type":"skill_loaded","name":"bgv-rust-developer"},{"type":"skill_ref_loaded","skill":"bgv-rust-developer","ref":"rust-tooling-and-checks.md"}]},{"not":{"type":"flag_set","flag":"session.skill_noted"}}]},"then":[{"type":"set_flag","flag":"session.skill_noted"},{"type":"inject_context","text":"Rust skill references are in context; keep fmt and clippy gates strict."}]}]}
```

`env_is_set` + `env_equals` via `all` + `inject_context` on `UserPromptSubmit`:

<!-- hook-example -->
```json
{"version":1,"hooks":[{"id":"example-env-guard","event":"UserPromptSubmit","when":{"all":[{"type":"env_is_set","name":"TERM"},{"type":"env_equals","name":"RUST_BACKTRACE","value":"1"}]},"then":[{"type":"inject_context","text":"Backtrace env is enabled for Rust runs."}]}]}
```

`PreCompact` rule with `flag_set` + `clear_flag` + `notify`:

<!-- hook-example -->
```json
{"version":1,"hooks":[{"id":"example-precompact-flag","event":"PreCompact","when":{"type":"flag_set","flag":"session.skill_noted"},"then":[{"type":"clear_flag","flag":"session.skill_noted"},{"type":"notify","text":"Compaction started after tracked skill work; hook state flag cleared."}]}]}
```

`Stop` event example:

<!-- hook-example -->
```json
{"version":1,"hooks":[{"id":"example-stop-check","event":"Stop","when":{"type":"flag_set","flag":"session.needs_check"},"then":[{"type":"notify","text":"Stop reached with pending check flag still set."}]}]}
```

## 7. External command hooks (Claude `hooks/hooks.json`) and trust model

External command hooks use the Claude `hooks/hooks.json` format: top-level `"hooks"` object mapping event names (`PreToolUse`, `PostToolUse`, `SessionStart`, `UserPromptSubmit`, `Stop`, etc.) to arrays of `{ "matcher": "...", "hooks": [ { "type": "command", "command": "...", "args": [...], "timeout": 5 } ] }` groups. Non-`command` hook entries (such as Claude `"prompt"` hooks) are skipped in inventory. **Scope**: external command hooks are inventoried only for pure Claude plugins; plugins with native hooks (`.tessari-plugin/plugin.json` or `tessariHooks`) do not pull in Claude command hooks at all.

Security posture - all enforced in runtime:

- **Default OFF**: `trust_command_hooks` defaults to `false` for every plugin, including external linked folders. On pure Claude plugins, command hooks are inventoried and shown on the plugin page with a visible untrusted/skipped state, but are **never spawned** while untrusted. Native-source plugins have no external command hooks in inventory or runtime.
- **Per-plugin explicit trust + capability review**: command hooks enter the active snapshot only when `entry.runnable` AND `row.trust_command_hooks == true` AND `row.pending_capability_review == false` AND `entry.key` is NOT in `row.disabled_command_hook_keys`. Disabling trust stops future runs immediately.
- **Process spawn form**: when entry has `args` array, spawned as `Command::new(command).args(args)` (exec form, no shell). When `args` is omitted, spawned via `/bin/sh` (`-c` command string).
- **Timeouts and cancellation**: bounded `timeout` clamped to **1..=15 s** (default **5 s** when invalid or 0), `kill_on_drop` so dropped tasks terminate child process, never executed on UI thread (async tokio process on runtime).
- **Minimal scrubbed environment**: child process starts with `env_clear()` and an explicit allowlist of only `PATH`, `HOME`, `LANG`, `TMPDIR` from parent env plus explicit `CLAUDE_PLUGIN_ROOT` (plugin dir), `CLAUDE_PLUGIN_DATA` (per-plugin data dir) and `CLAUDE_PROJECT_DIR` (working dir) - never arbitrary parent env dump. API keys, tokens and secrets from host env are not forwarded.
- **Output protocol**: exit code `2` produces a deny/block decision; non-zero non-0 exit or non-JSON-object stdout sets an error status and produces a deny reason only when the command entry has `"onFailure": "block"` (default is `"continue"` / non-blocking). Empty stdout on exit 0 is a clean no-op. JSON decisions read top-level or `hookSpecificOutput` fields: `permissionDecision: "deny"` (or `decision: "block"`) with `permissionDecisionReason`/`reason` denies, `additionalContext` injects context notes and `systemMessage` emits a user notice.

### Known `.mjs` / BGV script caveats

The BGV framework's original `hooks/hooks.json` command entries point at `hooks/scripts/*.mjs` Node scripts written for the Claude Code host hook protocol (host-specific stdin JSON payload shapes, transcript file paths, `.claude` settings paths and `CLAUDE_PLUGIN_ROOT` conventions). Tessari Chat does not emulate Claude's host transcript files for external scripts:

- Native-source linking (any plugin with `.tessari-plugin/plugin.json` or `tessariHooks`, such as BGV linked by `Link folder`) now suppresses Claude `hooks/hooks.json` inventory entirely: only the native declarative rules run (in pure Rust, no Node runtime needed), and the Claude script hooks no longer appear in the Plugins UI.
- **Per-chat `Chat` / `Coding` mode gating**: each chat stores a `chat_mode` field (`Chat` default, `Coding`). The `Chat` | `Coding` segmented switch in the chat UI (in the chat's own header row for chats with messages, centered in the message area for new or empty chats) changes it via `ChatStore::set_chat_mode` without clearing composer draft or attachments. In `Chat` mode ALL plugin hooks are blocked and never run — declarative rules are not evaluated, trusted external command-hook scripts are never spawned, no context notes or notices are delivered, no skill/ref tracking is recorded and no `plugin_hook` rows are persisted (tools still run according to `ComposerMode`). Hooks run only in `Coding` mode (and still require plugin `enabled` and the global `plugins.hooks_enabled` master switch ON). Chats carry independent modes, so toggling one chat never changes another chat's hooks.
- **iOS-style on/off switches**: enable/disable and trust toggles (global hooks master switch, plugin cards and detail items, skills and plugin skill blocks, LSP diagnostics, Server LAN/autostart, MCP server/form/per-tool/market toggles) render as a shared iOS-style switch (`Role::Switch`, ARIA toggled state, sliding knob left/right as non-color position cue) instead of text buttons; adjacent non-color status text is kept.
- **Lean BGV native ruleset**: the native BGV overlay `.tessari-plugin/hooks.json` ships 4 rules instead of the former 81 (one `SessionStart` bootstrap recommendation when `.bgv` baseline markers are missing, one once-per-session `UserPromptSubmit` governor + `workflow-governance.md` recommendation, `bgv-sleep-guard`, and a 3-reference `.rs` gate requiring `concurrency-primitives.md`, `project-structure-canon.md` and `async-patterns.md`). Conditions combine inside one rule with `all` / `any` / `not` and `then` lists up to 4 actions so a single decision emits one combined message rather than many simultaneous hook outputs.
- For a **pure Claude** plugin where a user explicitly enables command-hook trust, external `node .../*.mjs` scripts require `node` on PATH and only receive the environment and stdin schema Tessari's command runner provides - they may no-op or report their own fallback guidance rather than Claude-host-specific transcript checks. This is a documented boundary, not silent compatibility.

## 8. Residual boundaries and not-verified items

- **Child subagent loops not hooked in v1**: hooks fire on the main interactive `StorageStore` worker turn (`stream_reply`) and `compact_chat` paths. Nested child agent turn loops (`subagent`/`workflow` delegation internals in `child_agent.rs` / `delegation_loop.rs`) do not invoke the plugin hook runtime per child tool call in v1.
- **Plugin `agents/` not loaded**: as stated in section 1, plugin `agents/` definitions are not registered into subagent roster in v1.
- **Plugin MCP OAuth**: plugin MCP servers use the same `McpManager` connection lifecycle and MCP settings OAuth flow as manual servers. Linking a plugin does not add a separate silent OAuth auto-authorization step for remote servers requiring interactive browser OAuth.
- **Live paid cloud calls**: all cloud provider behavior in this feature set was verified with scripted loopback HTTP/SSE fixtures and tests without a user key. Paid live API calls are `not_verified` unless run by the user with their own key and spend authorization.
- **External script parity approximations**: Variant A declarative rules use documented approximations (linear regex instead of JS AST parsing, marker files instead of directory stat, presence checks instead of file mtime age math, session flags instead of live DB queries) recorded per unit in the hook parity matrix.
