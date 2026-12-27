<p align="center">
  <img src="docs/brand/logo.svg" width="96" alt="Tessari Chat logo">
</p>

<h1 align="center">Tessari Chat</h1>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue.svg" alt="License: Apache-2.0"></a>
  <a href="rust-toolchain.toml"><img src="https://img.shields.io/badge/rust-1.100.1-orange.svg" alt="Rust 1.100.1"></a>
</p>

<p align="center">Native desktop chat for local LLMs and cloud providers, with agent tools in your working folder, skills and an optional local API server.</p>

<p align="center">Version <code>0.0.1</code> &middot; Apache-2.0 &middot; active development on branch <code>dev</code> &middot; <a href="docs/chat-and-engines-guide.md">Руководство на русском</a>.</p>

## Features

- **Local inference:** runs local models through llama.cpp, TurboQuant, Prism (Bonsai GGUF), MLX and Strata sidecars and detects Ollama endpoints. Context size and KV-cache settings are saved per model, and a built-in installer manages TurboQuant binaries. On `Active model` (`Local model` tab), an `Engine` row of chips offers only installed engines compatible with the selected model (llama.cpp-family builds for GGUF, MLX for MLX, Strata for Strata) and pre-selects the best match (for GGUF, the configured preferred engine when installed); picking a different model auto-resets to its best match, a manual chip choice is kept for that model and passed to launch without silently falling back to another engine (and without auto-installing a different provider), and `atomic` (`strata-poly`) is not offered because its launch/serve protocol is not implemented yet. The MLX row on the `Engines` page and MLX model launches share one Python runtime resolver that requires Python >=3.11 with `mlx-lm` (so a system Python 3.9 is never picked by mistake): status shows an already-working Python with `mlx-lm` (such as pyenv) even before registration, and `Install` adopts that working runtime or installs/updates `mlx-lm` inside a managed venv `<data root>/engines/mlx-venv` (never `--user`), with pip stderr shown on failure. Strata's control/engine CLI installs and updates standalone without `Strata.app`: the Engines page Strata card has `Install` and `Update` buttons that fetch the official `Niko1221/Strata` release `install-manifest.txt` and Terminal archive, verify its SHA-256 before unpack and Strata's own signed-feed check (`strata update --check --no-engine`) with isolated settings, and publish it into `<engines root>/strata-engine` (`current/bin/strata` symlink swapped atomically after verification). `strata` resolution prefers an explicit `TESSARI_CHAT_STRATA` override, then that managed binary, ahead of `Strata.app` or `~/.local/bin`. In-app Strata downloads pass `<effective models root>/strata/<folder>` as both `--models-dir` and `--data-dir` plus isolated `STRATA_SETTINGS_FILE`/`STRATA_DATA_DIR` so derived packs, native metal files and MTP layers also land in our folder (never in Strata's configured `data_dir`), and the `--plan` idempotence precheck only skips a download when the model is already complete in our target folder (never merely in a foreign Strata folder). Downloaded Strata folder rows launch in place via `strata launch --model-path <folder>` using our managed CLI.
- **Model search and library:** downloads GGUF and MLX files from Hugging Face (`All` and `Tessari.AI` tabs) and installs Strata families from grouped cards (`Strata` tab), showing real installed sizes on disk. Companion weight files (`mmproj` image readers, MTP/draft layers and Strata sidecars) are never listed as standalone models: in Library they appear inside the main model's row when you expand it (`Also installed with this model:` with role, file name and size), and on GGUF loads with llama.cpp a sibling `mmproj` is passed automatically via `--mmproj` so image inputs work. Downloaded Strata folders under `<models root>/strata/<model folder>/` collapse into one model row (incomplete `.part`-only folders stay hidden; installed run-config `strata://` rows pair with their folder and show the same companion list). Library discovery scans **both** the default `<data root>/models` folder and an overridden download folder when they differ (deduplicated by canonical path), and every row shows a plain-language origin label (`Tessari download`, `Strata run-config entry`, `External folder`, `LM Studio`, `Ollama`) plus the model's folder/file path at all times so you can tell where each model lives. In Model Search, expanding an HF repo separates main model variants from an `Additional files in this repo` section offering companion files (such as `mmproj`) with their own `Download` buttons and per-file progress (saving next to the model). The `Downloads` modal (top-bar `↓` badge) is a bounded, centered opaque dialog with a title and top-right `✕` close button; each active row shows its name/engine, stats and `Cancel` button above a full-width progress track with proportional accent fill (completed rows show `Downloaded`), sized from the window viewport so resizing never pushes rows or bars off screen.
- **Agent tools in the working folder:** each chat has a working folder for file and shell tools, with 39 tool schemas in the catalog (file edits, shell with background jobs, persistent PTY terminals, web fetch/search, session goals, subagents and Node.js workflows). In `Auto` the model starts with the 9 core tools plus a few prompt-relevant extras and can load any missing tool on demand with `tool_search`.
- **Fail-closed database startup and graceful database shutdown:** startup never silently falls back to an empty in-memory store when the durable TessariKV database fails to open. Errors go to stderr and append-only `<app_base>/logs/startup-errors.log` (`0600`), and a native `Database unavailable` window shows `Database unavailable at <path>: <error>` with `Retry` (re-opens on the tokio runtime, relocates legacy folders and opens the normal main window on success, or updates the error text in place on failure) and `Quit` (also closing the error window quits). Post-open file permission hardening ignores transient `NotFound` races with engine file rotation while keeping the `0700` directory boundary strict. On app quit (`Cmd+Q`, tray Quit) the quit observer stays registered for the app's lifetime (stored as a GPUI global subscription), aborts active reply streams, bounds engine/MCP teardown and runs `tessarikv` `Db::close()` within a bounded budget on the tokio runtime inside GPUI's 200 ms quit window. Settings read/decode errors log `tracing` warnings before using defaults, and UI `save_app_settings` failures surface a non-destructive status notice (`Settings were not saved: ...`) instead of being swallowed.
- **Autonomous agent loops without fixed round caps:** main and subagent tool loops have no fixed round ceiling, no no-progress step cap and no output-cutoff or unread-retry cap (tool-schema focus budget `AUTO_TURN_TOOL_BUDGET` and per-tool sandbox/resource limits are unchanged); a loop stops itself only on a tight repeat of the exact same tool with identical canonical arguments at least 16 times inside a 60 s sliding window (gentle reminders at consecutive repeats 3, 5 and 8 first; goal `max_goal_rounds` still bounds explicit goal continuation rounds).
- **Project default working folder:** each project in the sidebar has a compact folder row with a native directory picker and `Clear` button; new chats created in the project inherit its default folder at creation (`ChatService::create_chat`), while chats created earlier and per-chat folder overrides are never retroactively changed.
- **Four composer modes:** `Chat only` (no tools), `Read only` (read-only tools), `Ask first` (per-call approval cards with `Allow` / `Always in chat` / `Deny`) and `Auto` (tools run without per-call prompts; **Stop** always cancels).
- **Skills and command palette:** `/` slash palette for skills and commands, plus per-skill enable/disable toggles persisted in the local database. Up/Down moves the highlight and scrolls the list to keep the selected row visible (wrapping at both ends); changing the search or reopening the palette starts back at the top. Disabled skills are hidden from prompts and palette and refused by tools.
- **Plugin system and marketplaces:** `Settings` -> `Plugins` manages plugins under `<data root>/plugins/` using Claude Code style plugin folders (`skills/`, `commands/`, `.mcp.json`, optional `.claude-plugin/plugin.json` and optional `.tessari-plugin/plugin.json` overlay) and `marketplace.json` marketplaces. Install by dropping a folder into the plugins home and scanning, copying a folder in, cloning a git repository (with `git pull` updates and git hooks disabled for git operations), or linking an existing folder in place. On the Add plugin tab local folders are chosen with the system folder dialog and confirmed with Install copy or Link folder. Action buttons on Plugins pages and LSP card action buttons share one dark `gpui_component::Button` style matching MCP and Models default-folder buttons (uniform 32px height), while on/off switches stay iOS switches. The Marketplaces tab also offers the same three plugin source forms as Add (copy from folder, clone from Git, link existing folder) alongside its marketplace catalog input, and marketplace discovery checks `.tessari-plugin/marketplace.json` before `.claude-plugin/marketplace.json` and root `marketplace.json` (for `source: "."` the marketplace root is the repository root even when a manifest file inside `.tessari-plugin` is added directly). Enable/disable is saved, Remove archives the row without deleting files, external command-hook trust is off by default and resets if capabilities change on update, and a per-plugin detail view shows skills, hook declarations and MCP servers with per-item toggles, plus `Disable all hooks` and `Enable all hooks` buttons scoped to that one plugin (so all its hooks can be disabled and then just one re-enabled, leaving other plugins untouched). A master control at the top of `Settings` -> `Plugins` (an iOS-style switch with adjacent status text, selector `plugins-hooks-master-toggle`) switches every plugin hook on or off at once while keeping plugin skills, slash commands and the plugins themselves enabled; the choice is saved in local settings (`plugins.hooks_enabled`, default on) and restored at stream start.
- **Plugin skills, commands and MCP in chat:** active plugins contribute `<plugin>:<name>` skills (in `<available_skills>`, callable via the `skill` tool and `read_skill_ref` and shown in the slash palette) and `/<plugin>:<name>` commands (palette Enter expands arguments and sends the expanded body as your prompt; Tab inserts the command for editing). Plugin MCP servers are named `<plugin>:<server>` and auto-connect while enabled and not awaiting capability review, closing and removing their sessions and tools on disable. `Skills` has `All` and `Plugin skills` tabs with `Plugin: <name>` provenance badges.
- **Plugin hooks:** declarative JSON rules declared by a plugin run in a pure-Rust generic engine only while that plugin is enabled and non-archived (per-rule toggles apply). Rules match prompts, tools, loaded skills/refs, sandboxed files, mode and context budget across `SessionStart`, `UserPromptSubmit`, `PreToolUse`, `PostToolUse`, `PreCompact` and `Stop`, and inject context, notify or deny (`SessionStart`, `PostToolUse` and `PreCompact` denials become context notes). External command hooks are inventoried and run only on pure Claude plugins (never when native `tessariHooks` or `.tessari-plugin/plugin.json` is present) with per-plugin command-hook trust enabled (bounded timeouts, scrubbed environment, strict JSON decisions). `notify` and `blocked` outcomes appear in chat as `plugin_hook` rows (`fired` / `blocked` non-color labels) and `SessionStart` `inject_context` notes go only to model context without creating a startup batch of hook cards; notices shown to the user are deduplicated and capped per event. In the BGV rule fixture, `file_contains` on a missing target is `false`, context-budget checks require a known window, skill reference reads via `read` are tracked, framing/pre-code hard blocks require a `.bgv` scope profile (and relative `.bgv/` paths are exempt), and session reminders fire once per chat rather than every prompt.
- **Per-chat `Chat` / `Coding` hook switch and iOS toggles:** a segmented `Chat` | `Coding` switch (left `Chat` default, right `Coding`) sits in the chat's own header row for chats with messages and centered in the message area for new or empty chats. It is saved per chat in chat settings and switches immediately without clearing the draft or staged attachments. Plugin hooks run only in `Coding` mode; in `Chat` mode no declarative or command hook fires or spawns. Prompt assembly follows the same per-chat mode: `Chat` omits the built-in agent/coding system prompt while keeping tool information for the current composer mode, `Coding` includes the built-in prompt, and your custom system prompt from Settings is always sent in both modes. The BGV native overlay ships a lean 4-rule hook set (bootstrap recommendation when baseline files are missing, a once-per-session skill/workflow-ref recommendation, macOS shell `sleep` ban and Rust reference-loading gate). On/off controls across Plugins, Skills, MCP, LSP and Server settings use a shared iOS-style switch (44x26 px track, sliding knob) with adjacent status text where present.
- **Global bar, status meters and chat popups:** the app-wide top bar shows technical info (app version and working folder) instead of a chat title (the chat title stays in the conversation's own header), and the active model label is a button opening `Active model` with clear spacing before the token rate and context meter. The top-bar `tok/s` shows live generation speed and drops to `0.0 tok/s` after 1.5 s without tokens or when the turn ends. Reasoning effort, permission mode, attach, execution strategy and SSH location popups paint on an opaque elevated surface above cards, the slash palette gives command names a 420 px column before truncation, and only the `Thinking` block currently being written breathes between its base text color and red (static under reduced motion, with an `(in progress)` non-color label cue).
- **Appearance chat text size:** `Settings` -> `Appearance` -> `Chat` sets message body text to `Small` (11 px), `Normal` (12 px, default), `Large` (14 px) or `Extra Large` (16 px), saved in app settings and applied live to chat bubbles and tool body text.
- **Readable, collapsible agent chat:** messages use the full chat width at 12 px default body text, and both live and finished turns render one `Thinking` / `Text` / `ToolGroup` tree (only the last group opens by default, older groups fold into summary lines, real per-call completion states, no `0 KB` draft cards). A status and context meter bar stays pinned below the message list for both local and cloud models. Context window and occupancy labels use shared clean K/M graduation (`1,048,576` -> `1.05M`, `1,000,000` -> `1M`, `999,999` -> `1M` rather than `1000K`) across the header meter, Active model sidebar context line, monitor `Context fill` pair, status `Context:` line and context preset labels (`1024` -> `1M`, `1536` -> `1.5M`, no integer truncation to `1M`); download/like and per-message token counts keep their existing compact formatter.
- **Send queue and `/compact`:** messages sent while a reply is running queue per chat in FIFO order (visible queue card with `Send now`, `Send all`, up-to and delete actions). `/compact` (typed or from the `/` palette) also enters that queue instead of compacting out from under an active turn: it runs once after the running turn finishes, before any user message queued behind it, and never sends `/compact` as prompt text; if compaction fails, remaining queued messages stay visible and paused. When idle, `/compact` runs promptly through the same queue launch path.
- **Persistent and repeatable history compaction:** conversation compaction checkpoints (summary and kept-tail boundary) are saved per chat in local settings and re-applied on the next stream after an app restart, and `/compact` can run again to update an earlier summary. Automatic compaction reports the `compacted into a summary` notice only when a summary was actually produced (otherwise a plain `Context is X% full` notice), a non-applicable `/compact` shows a quiet status notice without clearing staged attachments or raising the error banner, and `Expand window` is offered only when a local model file is loaded (never as a dead button on cloud/remote connections).
- **Execution strategy and location per chat:** icon-led auto-width chips select `Local dir` / `Worktree` and `Local machine` / remote SSH folder (`Settings` -> `SSH` host registry with read-only `~/.ssh/config` import or manual entry) with compact popovers anchored to their own chip. On remote chats `bash` runs over non-interactive SSH with no silent local fallback.
- **Cloud providers:** dedicated management page under `More` -> `Providers` (25 presets plus `custom`, monochrome logos, masked API keys, `Test` / `Fetch` / `Edit` / `Delete`) and a `Cloud provider` launch tab on `Active model` that only selects a saved provider and model and connects it. OpenRouter and both Kimi modes are built in (`k3.2-flash` default for Kimi Subscription). Cloud chat has no fixed 300 s total timeout (20 s connect and 300 s per-read timeouts), and partial replies plus completed tool rounds stay visible after a network error. Live `tok/s` measures total generated output tokens (including reasoning) per second of active model generation excluding tool-execution pauses, and the context meters compare the latest prompt size against the resolved cloud context window.
- **Startup engine restore:** a successful cloud connect remembers the selected provider id and model id in a separate `last_cloud_selection` setting (without modifying `app_settings` or `last_model_path`). On next startup the app reconnects to that same cloud provider and model with stored credentials and context window settings, then updates the engine label and context meter; if reconnect fails (e.g. provider missing or offline), a non-destructive status notice shows the reason, the saved selection is kept and the engine is not replaced with another model. When a local model was used last, or no cloud selection exists, startup never auto-loads a local model into memory — `ModelsLoaded` only restores `last_model_path` and launch parameters — and a later successful local `load_model` clears the saved cloud selection (a failed local load does not).
- **Cloud image and file attachments:** files attached in the composer reach OpenAI-compatible and Anthropic cloud models on vision-capable routes as real `image_url` / base64 `image` blocks (prepared once per turn off the async runtime from persisted attachment paths, so existing chats heal without migration), and non-image UTF-8 text files inline bounded text (128 KiB per file, 256 KiB per batch, secret-like `.env`/`.ssh`/key paths never inlined). Text-only cloud models receive the attachment path manifest without image blocks so the route never fails with HTTP 400; attachment-only sends without caption text work. Cloud `read_image` also works on vision-declared models (route support resolved from live `input_modalities`/`capabilities` metadata first, then known model families, `custom` endpoints defaulting to vision unless declared false).
- **MCP client:** stdio and Streamable HTTP MCP servers with OAuth 2.1 PKCE under `Settings` -> `MCP` (`Servers` and `Market` tabs, `/mcp`). `Add` in `Market` saves and activates a server in one click, and enabled servers stay installed and reconnect after app restart. Market `Adding...` busy state is per catalog entry (`mcp-market-add-*` disables only the entry currently being added, so other entries keep `Add` and stay clickable during an add or after a failure), and completing an MCP delete (`Loaded` reducer) clears page busy so other Market buttons never stay stuck in `Adding...`. stdio MCP launches (Market, manual form, JSON import and startup reconnect) resolve bare commands like `npx` against PATH plus `/opt/homebrew/bin`, `/usr/local/bin` and `~/.local/bin` and pass that augmented `PATH` to the child process so `npx` scripts find `node` even when launched from the Finder/Dock GUI; Playwright Market entry uses non-interactive `npx -y @playwright/mcp@latest`. OAuth sign-in starts only when you click `Sign in (OAuth)`.
- **Opt-in post-edit LSP diagnostics:** dedicated `Settings` -> `LSP` tab -> `Post-edit LSP diagnostics` (after `MCP` in the left rail, separate from `Defaults`) runs `rust-analyzer`, `typescript-language-server` and `pyright` only after a successful `write` or `edit` in explicitly trusted local folders (`enabled` is off by default; never on remote SSH chats). Findings go back to the agent as a compact capped summary (up to 8 lines and 2,000 characters with 1-based positions, never claiming clean while indexing is unconfirmed); clean edits add no message and missing/indexing status notes appear once per turn. The card lists each language server with its install status and an explicit `Install` button that downloads or installs into `<data root>/lsp` only when clicked (npm installs disable package lifecycle scripts), with no background auto-download during edits; install status and post-edit server lookup resolve that same `<data root>/lsp` folder (after an explicit override path and `PATH`, override failing closed if set). The card prints the exact server install folder path (`Server install folder (app data root + lsp): <path>`) and distinguishes project trusted folders from that install location. Clicking `Install` runs the download/install work on the app shared tokio runtime through the store bridge (`bridge`), never directly on the GPUI executor, so tokio timers/HTTP/subprocesses never panic with a missing reactor.
- **Local HTTP server:** `More` -> `Server` exposes the loaded model over OpenAI-compatible and Anthropic endpoints with API-key, `Host` and rate-limit guards, live activity stats and assisted local connector setup (with explicit confirmation before writing client configs).
- **Calm, compact sidebar:** single-line chat rows with hover title marquee and a context card, an animated two-color dot between the title and age label on the chat whose turn is currently running (static accent dot under reduced motion, hidden when idle), a 32 px bottom bar and a vertically centered `More` flyout with 5 items (`Chats`, `Engines`, `Skills`, `Server`, `Providers`). Bounded inner lists and popovers scroll independently without dragging the page behind them.
- **macOS status-bar tray icon:** monochrome template icon combining the brand T/mesh center mark with the closed wavy outer ring from `docs/brand/logo.svg` (pure black RGB plus alpha only, so macOS template tinting adapts to light and dark menu bars; corners and outer border stay transparent, never a rounded-square badge). Embedded as 32x32 RLE alpha bytes matching the committed `tray-template.png` asset.

## Prerequisites

- macOS on Apple Silicon (first supported platform; other operating systems are planned).
- Rust toolchain `1.100.1`, pinned in [`rust-toolchain.toml`](rust-toolchain.toml) (install via `rustup` if missing).
- Optional: Strata app/CLI at `/Applications/Strata.app/...` with models on disk, only if you run `.strata` models.
- Optional: Node.js on `PATH` (or `/opt/homebrew/bin/node` / `/usr/local/bin/node`), only for the `workflow` tool.

## Quick start

Installation from source uses Cargo (no published prebuilt release binary or Homebrew package yet):

```sh
cargo build -p tessari-chat-app
cargo run -p tessari-chat-app
```

To produce the macOS app bundle `target/Tessari Chat.app` (app name `Tessari Chat`, bundle id `ai.tessari.macos.chat`):

```sh
sh deploy/macos/build-app-bundle.sh
```

To build a local installer disk image `target/Tessari-Chat-<version>.dmg` from source (the recipe rebuilds the release binary and `Tessari Chat.app` first):

```sh
just dmg
# or directly after building the bundle:
sh deploy/macos/build-dmg.sh
```

To copy the freshly built `Tessari Chat.app` straight into `/Applications` (macOS, builds the release bundle first, verifies its signature before replacing an older copy and never launches or kills the app itself), run:

```sh
just to_apps
# or install into a different folder:
just to_apps "/path/to/Applications"
```

Open the `.dmg` and drag `Tessari Chat` into `Applications`. The local bundle is ad-hoc signed and **not** Apple-notarized; if macOS quarantines it, open it once via right-click **Open** in Finder.

After pulling new commits, quit and reopen the app (or run `cargo run -p tessari-chat-app` again) so the window runs the freshly built binary. Full build notes are in [Development and data locations](docs/development.md).

## Usage

1. Open **Search** or **Library** to find and download a model, or **More** -> `Engines` to inspect installed engines and sidecars.
2. Select and launch a model from **Active model** (or an engine entry on **Engines**); context and KV-cache chips stay saved for that model, and the `Engine` chip row lets you keep the auto-selected best compatible installed engine or override it.
3. Open a chat and check its working folder and location in the composer bar: choose the folder, `Local dir`/`Worktree` strategy and `Local machine`/remote SSH location as needed.
4. Choose a composer mode (`Chat only`, `Read only`, `Ask first` or `Auto`) and type a message. In `Ask first`, approve or deny tool calls in the approval card; press **Stop** to cancel a turn.
5. Type `/` at the start of the composer for commands and skills, or open **More** -> `Server` to serve the loaded model over HTTP. For MCP tools, open **Settings** -> `MCP` -> `Market` and click `Add` (activates immediately; OAuth servers additionally need `Sign in (OAuth)`).
6. For a cloud model, open **More** -> `Providers` to create and save a provider profile (`Save` also pulls models; `Test connection` checks the key). Then open **Active model** -> `Cloud provider`, pick the saved provider and a model (or type `Model ID`) and click **Connect cloud model**.

Tool behavior and limits per mode are documented in [Chat, tools and skills](docs/chat-tools-and-skills.md).

## Configuration

- **Data root:** `~/.tessari.ai/tessari-chat/` by default. Override with the `TESSARI_CHAT_DATA_ROOT` environment variable before launching the app.
- **Subdirectories:** `db/` holds only TessariKV database files. Beside `db/` sit `models/`, `engines/`, `skills/`, `system-skills/`, `plugins/` and `logs/`.
- **Legacy cleanup on startup:** misplaced `engines/` or `logs/` folders inside `db/` from older builds are moved beside `db/` by atomic renames and engine paths updated.
- **Models download folder:** `Settings` -> `Models` sets `models_dir` for new downloads without moving the database, skills or engines.
- **Local server settings:** port, API prefix, API key and CORS origin live on `More` -> `Server` -> `Configuration`; non-loopback binds require a non-empty API key.

See the [data locations table](docs/development.md#data-locations) and [local server reference](docs/cloud-and-local-server.md) for details.

## Cloud providers

Cloud profiles are created and managed on their own page, **More** -> `Providers`, and selected for launch on **Active model** -> `Cloud provider` (plus `custom` for any OpenAI-compatible or Anthropic Messages endpoint). Keys are stored locally and masked as `****`; non-loopback `http://` base URLs show a cleartext warning, and a persistent data-egress notice reminds you prompts leave this machine.

Built-in presets include OpenRouter (key check via `/key`) and both Kimi modes: Kimi Subscription (`https://api.kimi.ai/coding/v1` OpenAI-compatible default with selectable Anthropic family, default model `k3.2-flash`) and Kimi Platform (`api.moonshot.ai` / `moonshot.cn`, whose keys are domain-bound and not interchangeable). Providers whose `/models` list is public and does not check the key report `Not verified: public model catalog` in `Test connection` instead of a false `Key verified`. For the full list see the [25-preset table and exclusions](docs/cloud-and-local-server.md#cloud-provider-presets).

Live checks against paid provider APIs require your own API key and were not run without one (`not_verified`).

## Documentation

| Page | Contents |
|---|---|
| [Documentation index](docs/README.md) | All documentation pages with descriptions |
| [Chat and engines guide (Russian)](docs/chat-and-engines-guide.md) | Full Russian user guide, including MCP setup |
| [Engines and models](docs/engines-and-models.md) | Local engines, TurboQuant KV cache, Strata options, model search and download folder |
| [Chat, tools and skills](docs/chat-tools-and-skills.md) | Tool contracts, modes, terminals, subagents, workflows, skills and tool cards |
| [Plugins and hooks](docs/plugins-and-hooks.md) | Plugin folders and install ways, `<plugin>:<name>` naming, marketplaces, declarative JSON hook rules and command-hook trust |
| [Cloud providers and local server](docs/cloud-and-local-server.md) | Cloud providers page vs Launch selection, preset table, Kimi modes, storage/Test/Fetch, cloud engine and local HTTP server |
| [Architecture](docs/architecture.md) | Crate layout and module responsibilities |
| [Development and data locations](docs/development.md) | Build commands, quality gates and on-disk data layout |
| [Roadmap](docs/roadmap.md) | Big product directions and verification notes |

## Architecture

Tessari Chat is a Rust workspace of nine crates under `crates/`: `constants`, `types`, `core` (domain types and the `Engine` trait), `storage` (domain services over TessariKV), `infrastructure` (HTTP/SSE engines, sidecars, tools, local server, MCP runtimes), `daemons`, `observability`, `ui` (GPUI views and typed `AppState` messages) and `app` (composition root and `ChatStore` bridge between the UI, storage and engines). See [Architecture](docs/architecture.md) for the crate-by-crate breakdown.

## Development

Run from the repository root:

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace
cargo build -p tessari-chat-app
```

All four commands must exit `0`. See [Development and data locations](docs/development.md#quality-gates-and-code-checks) for the full check list.

## Roadmap

Large product directions:

- Desktop support beyond macOS on additional operating systems.
- Image, video, audio and speech generation models alongside text models.
- Remote access and tunnel sharing for local models and the local HTTP server.

Details are in [Roadmap and planning notes](docs/roadmap.md).

## Contributing

Contributions and bug reports are welcome while the app is in early development on `dev`. Open a GitHub issue to discuss larger changes before starting a pull request.

1. Branch off `dev`.
2. Keep commits small and focused; use commit subjects in the form `type(scope): summary` (72 characters or fewer).
3. Run `cargo fmt --all --check`, `cargo clippy --workspace --all-targets --all-features -- -D warnings` and `cargo test --workspace` before opening a pull request. Tests must use temporary directories and loopback `127.0.0.1` fixtures rather than real API keys or paid endpoints.
4. Include reproduction steps in bug reports and attach relevant lines from `logs/events.log` after removing API keys and private paths.

## Security

- Provider API keys are stored locally in the app's TessariKV database and masked as `****` in views and `Debug` output. Never commit real API keys or tokens to the repository.
- The local HTTP server binds `127.0.0.1` by default, requires an API key before binding to a non-loopback address, and checks `Host` headers. `web_fetch` blocks credentialed URLs and private addresses and refuses cross-origin redirects.
- **Local data, sandbox and import hardening:** the TessariKV `db/` directory is restricted to owner-only permissions (`0700`) and regular files present on open are tightened to `0600`. Write tools refuse dangling-symlink escapes outside the working folder, engine archives extract inside their install directories without following symlinks on file writes, and skill archives are checked for byte and entry limits in fresh staging before a `SKILL.md` is accepted. Engine and Hugging Face downloads apply connect and idle-read timeouts, and timed-out command hooks terminate their process group.
- To report a vulnerability, open a GitHub issue or contact the maintainer privately **without** pasting API keys, tokens or other secrets into the issue text.

## License

Licensed under the Apache License 2.0. See [LICENSE](LICENSE).
