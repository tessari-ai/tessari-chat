# Roadmap and planning notes

Forward-looking notes on branch `dev` as of 2026-12-26. Roadmap tracks big product directions only, not button, label or menu tweaks. Capabilities already shipped (MCP client with `Market` and OAuth, per-chat `Local`/`Worktree` strategy, SSH host registry and remote folders, standalone Cloud providers page and 29 presets, local HTTP `Server` page, compact centered sidebar) are described in the [project README](../README.md) and linked topic docs rather than repeated here as pending work.

## Big product directions (not yet shipped)

- **Desktop platforms beyond macOS.** macOS is the first supported target; additional desktop operating systems are planned from the project vision.
- **Generation models beyond text.** Image, video, audio and speech generation models alongside the existing text chat models.
- **Remote access and tunnel sharing.** Secure remote access and tunnel sharing for local models and the local HTTP server without manual port forwarding.

## Open verification gaps (verification caveats, not roadmap items)

These behaviors are implemented on `dev` and covered by automated tests, but full live environment checks have not been run and remain `not_verified` until executed with real inputs:

- Live model-driven multi-turn spawning of `subagent`/`subagent_fork`/`workflow` children on running local inference engines (VM unit/integration tests pass).
- Live end-to-end download of a multi-GB Strata model variant through the desktop progress UI and live desktop screenshot/manual click-through passes of `Server`, `Providers` and MCP screens.
- Live cloud provider calls with a user-supplied API key (tests use loopback mocks and never real keys or paid endpoints).
