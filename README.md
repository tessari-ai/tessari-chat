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

- **Resizable left sidebar:** drag the sidebar right edge to widen or narrow it between 220 and 480 px (double-click resets to 276 px, Escape or pointer exit cancels), or use the compact -, + and Reset buttons or Left/Right arrow keys on the handle; your chosen width is saved and restored on launch.
- **Right workspace panel everywhere:** open the side panel from any main route (chat, Media Studio, Models, Settings, Server and more) to browse workspace files with syntax-colored code preview, image zoom and metadata, media player controls and download/save, switch or close multiple consoles from its list menu, and choose which app console sources feed it in Settings.
- **Floating queue and glass panels:** queued messages open in a wider, translucent floating card above the chat that no longer pushes messages upward, and the message-search and task-list popovers now share the frosted glass surface in every theme.
- **Header, sidebar and tasklist polish:** show or hide the left sidebar from a matching icon beside the window controls; crisp white and black transparent logo variants for dark and light themes; a steady-width tokens/sec counter with a larger model name; a cleaner top bar (message search stays in the sidebar and on its keyboard shortcut); a general Chats list with only chats that are not in a project; and local task creation under `/tasklist-add`.
- **Media Studio and `New media` menu:** `New media` sits directly below `New chat` and opens a keyboard-accessible menu (`Photo`, `Video`, `Music`, `Voice`, `Sound effects`) into a native Media Studio workspace with modality tabs (`Images`, `Videos`, `Audios`), capability-filtered modes, prompt builder/templates, model picker with fit badges and explicit Download or local-import choices, and memory/idle-unload settings. Its gallery pages results with series/seed header, `Download all (.zip)`, `All`/`Pinned`/`Archived` filters with persisted pin/archive flags, classified empty state and step-honest progress (with ETA only from measured steps and an explicit phase note when steps are unknown), plus item details with `Reuse settings` (restoring `batch_seed`), `Use as reference`, `Edit this image`, `Save as…`, `Reveal in folder`, confirmed manifest-only delete, audio play/loop and video scrub controls, and `Retry` on errors. Generation runs through the app's own pure-Rust media engine and background media worker into a local gallery manifest with recipe sidecars; what loads depends on local weight files and available memory.
- **Media Studio model groups and weights layout:** Media Studio groups picker models into clear photo, video, audio and speech sections and checkpoint roles with the active mode's group first and accessible labels, keeps chat model lists separate from media weights, and routes catalog downloads into typed media folders. Details: [Media Studio](docs/media-studio.md).
- **Side-by-side site and game preview:** when the model builds a site or HTML game and presents an `.html` file, a browser panel opens right beside the chat to show it live — with Back, Forward, Reload, an address bar for `localhost` dev servers and "Open in system browser". Toggle it anytime from the rightmost top-bar icon (`×` or `Esc` closes it back to chat input); only `http`/`https` pages load in an isolated view with no access to app data. Details: [Chat, tools and skills](docs/chat-tools-and-skills.md).
- **Fast long-chat input and cleaner message detail:** typing and deleting stay responsive in long conversations, tool details and timers use one compact text size below message text, Markdown tables size numeric and status columns to fit their content, and error banners are readable over any background with one-click `Copy`.
- **Consistent chat actions, settings and light glass:** message actions (`Copy`, `Retry`, `Fork`) share matching monochrome icons with hover tooltips, attached images wrap left to right, `Settings` has Back navigation, live search, icons and grouped controls across Appearance and model, tool and connection pages, and Liquid Glass Light surfaces and tool headers stay readable over bright wallpapers. Details: [Chat, tools and skills](docs/chat-tools-and-skills.md).

- **Collapsed rail and quick search polish:** clean indigo brand mark clear of window buttons, larger rail icons with bottom active-model badge and chat/project dropdown menus that open beside the rail, sidebar search that runs on `Enter`, and a well-spaced search dialog with clear input and scope fields.
- **Reliable chat history and stable navigation:** message timestamps are fixed on write (never shifted on read, and the first message after restart is not lost), explicitly chosen chats stay selected while background updates arrive, Up/Down recalls prompt history in the input, and Markdown tables and text selection work in agent turns with tool calls.
- **Finer Liquid Glass control:** adjustable main background opacity (from clear `0%` to solid `100%`) alongside Glass strength down to `5%`, subtly visible hairline borders and calmer corner radii, plus a cleaner brand mark and borderless message input field.
- **Local inference:** run models on llama.cpp-family builds, MLX, Strata, `qwen4_fast` (Apple Silicon Metal packs) or Basalt (NVIDIA Blackwell on Windows/Linux), with built-in engine installers and standalone Strata updates. Pick any installed compatible engine at model start, or let the best match start automatically. On `qwen4_fast`, the context size you pick is applied to the model server and shown in the sidebar and context meter. Long local model thinking runs without a fixed stream timeout, and transport errors report their cause. Details: [Engines and models](docs/engines-and-models.md).
- **Model search and library:** find and download GGUF, MLX, Strata, `qwen4_fast` and Basalt model packs straight into your chosen folder via dedicated `All` / `Tessari.AI` / `Strata` / `qwen4_fast` / `Basalt` tabs. Pack downloads run in the shared downloads popup with live progress and `Resume` on interruption, never as clutter above cards, and automatically resume unfinished packs when you reopen the app. `Settings` -> `Downloads` manages current downloads and keeps a local database history you can clean up entry by entry with confirmation - deleting a history record never deletes downloaded files. Both default and custom folders are always found, and clear origin labels and visible paths make it easy to tell which model lives where. Details: [Engines and models](docs/engines-and-models.md).
- **Agent tools in the working folder:** each chat has a working folder for file and shell tools, with 39 tool schemas in the catalog (file edits, shell with background jobs, persistent PTY terminals, web fetch/search, session goals, subagents and Node.js workflows). In `Auto` web fetch and web search are ready in the initial tool pack alongside core file tools, failed edits guide the model to re-read before retrying, and runaway web searches stop early. Larger tool outputs save their full text to a local file with a readable excerpt so nothing is lost, Coding chats pick up `AGENTS.md` (or `CLAUDE.md`) conventions automatically, and `tool_search` finds extra tool schemas without disrupting the model's prompt cache. Details: [Chat, tools and skills](docs/chat-tools-and-skills.md).
- **Fail-closed database startup and graceful database shutdown:** startup never silently falls back to an empty in-memory store when the durable TessariKV database fails to open. Errors go to stderr and append-only `<app_base>/logs/startup-errors.log` (`0600`), and a native `Database unavailable` window shows `Database unavailable at <path>: <error>` with `Retry` (re-opens on the tokio runtime, relocates legacy folders and opens the normal main window on success, or updates the error text in place on failure) and `Quit` (also closing the error window quits). Post-open file permission hardening ignores transient `NotFound` races with engine file rotation while keeping the `0700` directory boundary strict. On app quit (`Cmd+Q`, tray Quit) the quit observer stays registered for the app's lifetime (stored as a GPUI global subscription), aborts active reply streams, bounds engine/MCP teardown and runs `tessarikv` `Db::close()` within a bounded budget on the tokio runtime inside GPUI's 200 ms quit window. Settings read/decode errors log `tracing` warnings before using defaults, and UI `save_app_settings` failures surface a non-destructive status notice (`Settings were not saved: ...`) instead of being swallowed.
- **Autonomous agent loops without fixed round caps:** main and subagent tool loops have no fixed round ceiling, no no-progress step cap and no output-cutoff or unread-retry cap (tool-schema focus budget `AUTO_TURN_TOOL_BUDGET` and per-tool sandbox/resource limits are unchanged); a loop stops itself only on a tight repeat of the exact same tool with identical canonical arguments at least 16 times inside a 60 s sliding window (gentle reminders at consecutive repeats 3, 5 and 8 first; goal `max_goal_rounds` still bounds explicit goal continuation rounds).
- **Project settings without sidebar clutter:** a `⚙` button on each sidebar project row opens a compact settings window (like the Downloads popup) to choose or clear the default folder and pick `Chat` or `Coding` as the default mode for new chats in that project. The folder path no longer takes up a row in the sidebar; new chats inherit both folder and mode at creation, while existing chats keep their own settings.
- **Four composer modes:** `Chat only` (no tools), `Read only` (read-only tools), `Ask first` (per-call approval cards with `Allow` / `Always in chat` / `Deny`) and `Auto` (tools run without per-call prompts; **Stop** always cancels).
- **Skills and command palette:** `/` slash palette for skills and commands, plus per-skill enable/disable toggles persisted in the local database. Up/Down moves the highlight and scrolls the list to keep the selected row visible (wrapping at both ends); changing the search or reopening the palette starts back at the top. Disabled skills are hidden from prompts and palette and refused by tools.
- **Plugin system and marketplaces:** `Settings` -> `Plugins` manages plugins under `<data root>/plugins/` using Claude Code style plugin folders (`skills/`, `commands/`, `.mcp.json`, optional `.claude-plugin/plugin.json` and optional `.tessari-plugin/plugin.json` overlay) and `marketplace.json` marketplaces. Install by dropping a folder into the plugins home and scanning, copying a folder in, cloning a git repository (with `git pull` updates and git hooks disabled for git operations), or linking an existing folder in place. On the Add plugin tab local folders are chosen with the system folder dialog and confirmed with Install copy or Link folder. Action buttons on Plugins pages and LSP card action buttons share one dark `gpui_component::Button` style matching MCP and Models default-folder buttons (uniform 32px height), while on/off switches stay iOS switches. The Marketplaces tab also offers the same three plugin source forms as Add (copy from folder, clone from Git, link existing folder) alongside its marketplace catalog input, and marketplace discovery checks `.tessari-plugin/marketplace.json` before `.claude-plugin/marketplace.json` and root `marketplace.json` (for `source: "."` the marketplace root is the repository root even when a manifest file inside `.tessari-plugin` is added directly). Enable/disable is saved, Remove archives the row without deleting files, external command-hook trust is off by default and resets if capabilities change on update, and a per-plugin detail view shows skills, hook declarations and MCP servers with per-item toggles, plus `Disable all hooks` and `Enable all hooks` buttons scoped to that one plugin (so all its hooks can be disabled and then just one re-enabled, leaving other plugins untouched). A master control at the top of `Settings` -> `Plugins` (an iOS-style switch with adjacent status text, selector `plugins-hooks-master-toggle`) switches every plugin hook on or off at once while keeping plugin skills, slash commands and the plugins themselves enabled; the choice is saved in local settings (`plugins.hooks_enabled`, default on) and restored at stream start.
- **Plugin skills, commands and MCP in chat:** active plugins contribute `<plugin>:<name>` skills (in `<available_skills>`, callable via the `skill` tool and `read_skill_ref` and shown in the slash palette) and `/<plugin>:<name>` commands (Enter sends or queues the raw `/command args` as your visible message while the expanded body goes to the model as instructions; Tab inserts the command for editing). Plugin MCP servers are named `<plugin>:<server>` and auto-connect while enabled and not awaiting capability review, closing and removing their sessions and tools on disable. `Skills` has `All` and `Plugin skills` tabs with `Plugin: <name>` provenance badges.
- **Plugin hooks:** declarative JSON rules declared by a plugin run in a pure-Rust generic engine only while that plugin is enabled and non-archived (per-rule toggles apply). Rules match prompts, tools, loaded skills/refs, sandboxed files, mode and context budget across `SessionStart`, `UserPromptSubmit`, `PreToolUse`, `PostToolUse`, `PreCompact` and `Stop`, and inject context, notify or deny (`SessionStart`, `PostToolUse` and `PreCompact` denials become context notes). External command hooks are inventoried and run only on pure Claude plugins (never when native `tessariHooks` or `.tessari-plugin/plugin.json` is present) with per-plugin command-hook trust enabled (bounded timeouts, scrubbed environment, strict JSON decisions). `notify` and `blocked` outcomes appear in chat as `plugin_hook` rows (`fired` / `blocked` non-color labels) and `SessionStart` `inject_context` notes go only to model context without creating a startup batch of hook cards; notices shown to the user are deduplicated and capped per event. In the BGV rule fixture, `file_contains` on a missing target is `false`, context-budget checks require a known window, skill reference reads via `read` are tracked, framing/pre-code hard blocks require a `.bgv` scope profile (and relative `.bgv/` paths are exempt), and session reminders fire once per chat rather than every prompt.
- **Per-chat `Chat` / `Coding` hook switch and iOS toggles:** a segmented `Chat` | `Coding` switch (left `Chat` default, right `Coding`) sits in the chat's own header row for chats with messages and centered in the message area for new or empty chats. It is saved per chat in chat settings and switches immediately without clearing the draft or staged attachments. Plugin hooks run only in `Coding` mode; in `Chat` mode no declarative or command hook fires or spawns. Prompt assembly follows the same per-chat mode: `Chat` omits the built-in agent/coding system prompt while keeping tool information for the current composer mode, `Coding` includes the built-in prompt, and your custom system prompt from Settings is always sent in both modes. The BGV native overlay ships a lean 4-rule hook set (bootstrap recommendation when baseline files are missing, a once-per-session skill/workflow-ref recommendation, macOS shell `sleep` ban and Rust reference-loading gate). On/off controls across Plugins, Skills, MCP, LSP and Server settings use a shared iOS-style switch (44x26 px track, sliding knob) with adjacent status text where present.
- **Global bar, status meters and chat popups:** the app-wide top bar keeps only the active model button (opens `Active model`) and the live `tok/s` rate (plus an active-download badge when needed) - no repeated app name, version, path or duplicate context meter. The chat title stays in its own header and the context meter stays above the message input, twice as close to it. The top-bar `tok/s` shows live generation speed and drops to `0.0 tok/s` after 1.5 s without tokens or when the turn ends. Reasoning effort, permission mode, attach, execution strategy and SSH location popups paint on an opaque elevated surface above cards, the slash palette gives command names a 420 px column before truncation, and only the `Thinking` block currently being written breathes between its base text color and red (static under reduced motion, with an `(in progress)` non-color label cue).
- **Appearance chat text size:** `Settings` -> `Appearance` -> `Chat` sets message body text size (`Small` 12 px, `Normal` 14 px by default, `Large` 16 px, `Extra Large` 18 px), saved in app settings and applied immediately to chat bubbles.
- **Liquid Glass themes and accent presets:** `Settings` -> `Appearance` adds frosted `Glass Dark` and `Glass Light` palettes (alongside the classic themes), a `Glass opacity` control (25%–100%, clamped so text stays readable) and six accent presets (`Liquid Blue` default, `Glass Lime`, `Electric Mint`, `Warm Yellow`, `Green`, `Violet`) with a double-ring active swatch. Chosen palette, accent, glass density and custom font apply immediately and persist after restart, and buttons, fields and component accents follow the selected theme without stale dark/light mismatches. On Glass palettes the native window uses blurred desktop vibrancy behind a single readable glass tint and a transparent titlebar band instead of an opaque grey bar and flat solid backing, while Classic themes stay fully opaque.
- **Collapsible Liquid Glass sidebar and glass field backings:** the sidebar floats as a rounded frosted glass card with a lime brand badge and comfortable spacing around pill rows, a `Search` shortcut pill (`⌘K` or click opens chat message search), a `Night mode` switch below navigation and a frosted backing card for the active model. A circular `<` button collapses it into a slim full-height glass icon rail with an expand `>` bubble, hover tooltips and quick New chat / More access, and the composer input sits inside its own soft frosted glass plate with a brighter rim on focus.
- **Project drill-in navigation in the sidebar:** clicking a project's main row opens a dedicated project view inside the glass sidebar card with a circular `<` Back button at the top-left, the project name and chat count, clearly labelled project actions (`+ New chat` creates a chat directly in that project, plus `Rename`, `Settings` and `Delete` wired to the real project actions) and a clean list of only that project's chats. Back returns to the previous projects overview without losing the selected chat, and the project row's small action buttons still run their own actions without accidentally opening the project view.
- **Tasks checklist popover and island pill polish:** when the `Todo list` popover holds a long checklist, its header and `×` close button stay pinned at the top while only the task rows scroll, and Escape, `×` or an outside click still close it. Above the input bar the collapsed `Tasks · done/total` counter now sits on a frosted glass pill with a hairline border that matches the height and style of the queue pill beside it, while keeping its exact label and one-click toggle. During agent work the app also periodically nudges the model to reconcile the checklist with finished steps and use it to choose the next task, without adding reminder clutter to the chat.
- **Local `/tasklist-*` commands (no model tokens):** you can manage the current chat's task checklist without sending anything to the model — `/task-list-add <text> [position]` (or alias `/tasklist-add`) appends or inserts a task at a 1-based position, `/tasklist-update <pos> done|open|toggle|<new text>` updates or renames a task (and a bare `/tasklist-update` reloads the list from storage), and `/tasklist-show` always opens the checklist (even when empty, with a visible hint). The commands appear in the slash palette, save through chat task storage, update the list and counter pill right away, and show brief non-intrusive status notices for invalid arguments instead of raising error banners.
- **Readable, collapsible agent chat:** messages use the full chat width at 12 px default body text, and both live and finished turns render one `Thinking` / `Text` / `ToolGroup` tree (only the last group opens by default, older groups fold into summary lines, real per-call completion states, no `0 KB` draft cards). A status and context meter bar stays pinned below the message list for both local and cloud models. Context window and occupancy labels use shared clean K/M graduation (`1,048,576` -> `1.05M`, `1,000,000` -> `1M`, `999,999` -> `1M` rather than `1000K`) across the in-chat context meter, Active model sidebar context line, monitor `Context fill` pair, status `Context:` line and context preset labels (`1024` -> `1M`, `1536` -> `1.5M`, no integer truncation to `1M`); download/like and per-message token counts keep their existing compact formatter.
- **Send queue and `/compact`:** messages and `/` commands sent while a reply runs queue per chat, showing only raw `/command args` or plain text while expanded command instructions go only to the model. Plain text runs ahead of slash commands (explicit `Now` still jumps first), each queued item has `Edit` (modal with prefilled text or command), `Del` and existing send controls, and failed commands pause the remaining queue instead of breaking it. A sent message now appears in the chat immediately (as a queued bubble while waiting its turn), stays safe across app restarts without stale pre-restart items overwriting what you just typed, and background chat updates never erase your pending message bubble. Details: [guide](docs/chat-and-engines-guide.md).
- **Persistent and repeatable history compaction:** conversation compaction checkpoints (summary and kept-tail boundary) are saved per chat in local settings and re-applied on the next stream after an app restart, and `/compact` can run again to update an earlier summary. Automatic compaction reports the `compacted into a summary` notice only when a summary was actually produced (otherwise a plain `Context is X% full` notice), a non-applicable `/compact` shows a quiet status notice without clearing staged attachments or raising the error banner, and `Expand window` is offered only when a local model file is loaded (never as a dead button on cloud/remote connections).
- **Execution strategy and location per chat:** icon-led auto-width chips select `Local dir` / `Worktree` and `Local machine` / remote SSH folder (`Settings` -> `SSH` host registry with read-only `~/.ssh/config` import or manual entry) with compact popovers anchored to their own chip. On remote chats `bash` runs over non-interactive SSH with no silent local fallback.
- **Cloud providers:** dedicated management page under `More` -> `Providers` (29 presets including key-based subscription plans plus `custom`, monochrome logos, masked API keys, `Test` / `Fetch` / `Edit` / `Delete`) and a `Cloud provider` launch tab on `Active model` that only selects a saved provider and model and connects it. OpenRouter, both Kimi modes (`k3.2-flash` default for Kimi Subscription) and subscription presets for MiniMax M Plan, Qwen Coding Plan, Volcengine Ark Coding Plan and Xiaomi MiMo Token Plan are built in. Cloud chat has no fixed 300 s total timeout (20 s connect and 300 s per-read timeouts), and partial replies plus completed tool rounds stay visible after a network error. Live `tok/s` measures total generated output tokens (including reasoning) per second of active model generation excluding tool-execution pauses, and the context meters compare the latest prompt size against the resolved cloud context window.
- **Startup engine restore:** a successful cloud connect remembers the selected provider id and model id in a separate `last_cloud_selection` setting (without modifying `app_settings` or `last_model_path`). On next startup the app reconnects to that same cloud provider and model with stored credentials and context window settings, then updates the engine label and context meter; if reconnect fails (e.g. provider missing or offline), a non-destructive status notice shows the reason, the saved selection is kept and the engine is not replaced with another model. When a local model was used last, or no cloud selection exists, startup never auto-loads a local model into memory — `ModelsLoaded` only restores `last_model_path` and launch parameters — and a later successful local `load_model` clears the saved cloud selection (a failed local load does not).
- **Cloud image and file attachments:** files attached in the composer reach OpenAI-compatible and Anthropic cloud models on vision-capable routes as real `image_url` / base64 `image` blocks (prepared once per turn off the async runtime from persisted attachment paths, so existing chats heal without migration), and non-image UTF-8 text files inline bounded text (128 KiB per file, 256 KiB per batch, secret-like `.env`/`.ssh`/key paths never inlined). Text-only cloud models receive the attachment path manifest without image blocks so the route never fails with HTTP 400; attachment-only sends without caption text work. Cloud `read_image` also works on vision models (explicit route metadata `input_modalities`/`capabilities` and Kimi's `supports_image_in` flag win first, then known vision families including Kimi K3 `k3*`/`kimi-k3*`, `custom` endpoints defaulting to vision unless declared false). In the chat history, images you attach to a sent message appear as bounded thumbnails right in the bubble; click a thumbnail to open a large preview overlay (close with `x` or click outside).
- **MCP client:** connect external tools and services over stdio or HTTP with OAuth, fine-grained tool toggles and a one-click Market. Market installs never block or stick other entries, and `npx`-based servers such as Playwright work reliably from the desktop app. Details: [MCP guide](docs/chat-and-engines-guide.md).
- **Opt-in post-edit LSP diagnostics:** catch code errors right after agent edits in your trusted local folders when you opt in. Rust, TypeScript and Python servers install with one click into the app folder and run reliably from the desktop app, with no downloads during editing. Details: [LSP guide](docs/chat-and-engines-guide.md).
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

Built-in presets include OpenRouter (key check via `/key`) and both Kimi modes: Kimi Subscription (`https://api.kimi.ai/coding/v1` OpenAI-compatible default with selectable Anthropic family, default model `k3.2-flash`) and Kimi Platform (`api.moonshot.ai` / `moonshot.cn`, whose keys are domain-bound and not interchangeable). Providers whose `/models` list is public and does not check the key report `Not verified: public model catalog` in `Test connection` instead of a false `Key verified`. Subscription plans (`kimi-subscription`, `minimax-subscription`, `qwen-subscription`, `volcengine-coding-subscription`, `mimo-subscription`) are separate presets with dedicated subscription base URLs and non-interchangeable plan keys (with region options and terms-of-use notes in each preset hint). Presets without model listing report `Not verified` honestly in `Test connection` instead of probing an unsupported `/models` endpoint. Anthropic Claude subscription OAuth is intentionally not supported because Anthropic restricts subscription OAuth to its own clients; pay-per-token Anthropic API keys work via `anthropic`. For the full list see the [29-preset table and subscription guide](docs/cloud-and-local-server.md#cloud-provider-presets).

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
