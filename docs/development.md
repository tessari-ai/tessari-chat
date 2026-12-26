# Development and data locations

Build requirements, run commands, quality gates and on-disk data layout (procedural + reference). Back to the [documentation index](README.md) or the [project README](../README.md).

## Build and run (macOS)

Requirements:
- macOS on Apple Silicon (primary target; other operating systems are future work).
- Rust toolchain `1.100.1` (pinned in `rust-toolchain.toml`).
- For `.strata` models: Strata app/CLI installed at the standard location (`/Applications/Strata.app/...`) and models present on disk.

Commands (run from this repository root):

```sh
cargo build -p tessari-chat-app        # builds target/debug/tessari-chat-app
cargo run -p tessari-chat-app          # launches the desktop app
cargo test --workspace --all-features  # runs the workspace test suites
cargo fmt --all --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
```

After pulling new commits, **quit and reopen the app** (or re-run `cargo run -p tessari-chat-app`) so the running window loads the freshly built binary. Both `target/debug/tessari-chat-app` and the release bundle `target/Tessari Chat.app` (`just open`) are refreshed from source builds.

## Data locations

Default data root: `~/.tessari.ai/tessari-chat/` (override with the environment variable `TESSARI_CHAT_DATA_ROOT`).

| Path under data root | Contents |
|---|---|
| `db/` | TessariKV database (chats, messages, projects, settings, skills, engine registry, MCP server configurations) |
| `models/` | Default download folder for models (`strata/<model>/` and `tessari.ai/<model>/`); replaced for new downloads and Tessari scan by the optional `Settings` -> `Models` override (`models_dir` in `app_settings` — DB/skills/engines stay under data root) |
| `engines/` | Installed llama.cpp / TurboQuant / Prism engine binaries |
| `skills/` | User-installed skills loaded by `skill` and `/{skill}` |
| `logs/events.log` | App event log (engine events, tool activity and diagnostics) |
| `system-skills/` | System skills folder scanned by the skill loader |

Logs and events are appended to `<data root>/logs/events.log`.

`db/` contains only TessariKV database files. Engine binaries, event logs, downloaded models and skill folders all live one level higher, directly under the data root. If an older build created `<data root>/db/engines` or `<data root>/db/logs`, startup relocates their entries into `<data root>/engines` and `<data root>/logs` using `fs::rename` merges that never overwrite existing destination files, updates `EnginesService` `install_path` rows for folders that fully moved, and removes a legacy subdirectory only when it is empty (`fs::remove_dir`, never recursive deletion).

## Quality gates and code checks

These commands run from the repository root and were last verified on 2026-12-25:

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo check --workspace --all-targets
cargo test --workspace
```

Expected result: every command exits with code `0`; `clippy` fails on any warning, and the test run finishes with zero failed test binaries. To build a macOS `.app` bundle, run `sh deploy/macos/build-app-bundle.sh` (output: `target/Tessari Chat.app`, bundle identifier `ai.tessari.macos.chat`; refuses stale release binaries and removes the legacy `target/tessari-chat.app`).

To build a local installer `.dmg` (contains `Tessari Chat.app` and an `Applications` symlink for drag-and-drop install), run `just dmg` (builds the release binary and bundle first) or `sh deploy/macos/build-dmg.sh` when the bundle is already fresh. Output is `target/Tessari-Chat-<version>.dmg` (volume name `Tessari Chat`, UDZO compressed). Verify locally with `hdiutil verify target/Tessari-Chat-<version>.dmg`. To build the fresh bundle and copy it straight into `/Applications` (or into a folder passed as `just to_apps "<dir>"`), run `just to_apps` (macOS; verifies codesign before replacing an existing copy, never launches or kills the app). The bundle uses an ad-hoc signature (`codesign --sign -`), not Apple Developer ID signing or notarization; on first launch from a downloaded DMG use Finder right-click **Open**. Publishing or uploading the DMG is outside the build script's scope.
