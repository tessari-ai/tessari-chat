# tessari-chat — daily commands (run from the workspace root)

# Debug build
build:
    cargo build

# Release build (needed before bundling)
release:
    cargo build --release

# Run the app from cargo (debug)
run: build
    cargo run -p tessari-chat-app

# Build the macOS .app bundle (implies release; refuses stale binaries)
bundle: release
    sh deploy/macos/build-app-bundle.sh

# Build the macOS bundle and install (copy) it into Applications (default /Applications, or pass a folder)
to_apps dest="/Applications": bundle
    #!/bin/sh
    set -eu
    if [ "$(uname -s)" != "Darwin" ]; then
        echo "to_apps is supported on macOS only" >&2
        exit 1
    fi
    dest="{{dest}}"
    src="target/Tessari Chat.app"
    mkdir -p "$dest"
    tmp="$dest/.Tessari Chat.app.installing"
    trap 'rm -rf "$tmp"' EXIT
    rm -rf "$tmp"
    ditto "$src" "$tmp"
    codesign --verify --deep --strict "$tmp"
    rm -rf "$dest/Tessari Chat.app"
    mv "$tmp" "$dest/Tessari Chat.app"
    echo "installed: $dest/Tessari Chat.app"

# Build the local installable DMG image (implies release + bundle)
dmg: bundle
    sh deploy/macos/build-dmg.sh

# Build the bundle and open it
launch: bundle
    open "target/Tessari Chat.app"

# Just open it without rebuilding
open:
    open "target/Tessari Chat.app"

# Stop the app and any embedded llama-server it spawned
stop:
    -pkill -f "Tessari Chat.app"
    -pkill -f "llama-server"

# Full quality gate: format, lint with warnings denied, all tests
check: fmt
    cargo clippy --workspace --all-targets --all-features -- -D warnings
    cargo test --workspace

# Format check only
fmt:
    cargo fmt --all --check

# Apply formatting
fmt-fix:
    cargo fmt --all

# Clean build artifacts
clean:
    cargo clean

# Push dev
push:
    git push origin dev
