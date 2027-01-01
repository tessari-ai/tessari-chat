# Media Studio

Media Studio is Tessari Chat's built-in workspace for local media generation inside the native app. Generation runs in-process in the pure-Rust media engine crate (`tessari-chat-engine`) on Metal on macOS: it does not start or talk to ComfyUI, does not launch Python/Diffusers or external C++ inference servers, and uses your local weight files read-only.

Use this page together with the short overview in [README.md](../README.md). Other guides: [Engines and models](engines-and-models.md), [Chat, tools and skills](chat-tools-and-skills.md), [Development and data locations](development.md), and the [documentation index](README.md).

## Opening Media Studio (`New media` menu)

- `New media` sits directly below `New chat` in the left sidebar (below the primary chat action, separate from navigation destinations).
- Clicking `New media` opens a keyboard-accessible menu with five items:
  - **Photo** — images and photoshoots (opens `Images` -> `Create images`).
  - **Video** — text-to-video and VACE edit entry (opens `Videos` -> `Create videos`).
  - **Music** — music with lyrics and style entry (opens `Audios` -> `Music`).
  - **Voice** — speech and voice cloning (opens `Audios` -> `Text to speech`).
  - **Sound effects** — short sound effects (opens `Audios` -> `Sound effects`).
- Menu keyboard support: Up/Down moves between items, Enter chooses an item, Escape closes the menu and returns focus to the `New media` trigger. Choosing an item selects its modality tab and studio mode and opens the studio.

## Modality tabs and studio modes

The three modality tabs (`Images`, `Videos`, `Audios`) use the shared `page_tab_button` component from the Server page style (`R-009`), with semantic theme tokens and non-color active weight.

The mode dropdown lists studio modes for the current tab and narrows them to modes supported by the selected model's declared tasks (when a model is selected):

| Tab | Modes on the tab | Modes offered for the built-in Qwen-Image-2.1 photo row | Modes offered when speech / SFX rows are selected |
|---|---|---|---|
| `Images` | `Create images`, `Photoshoot (varied shots)`, `Scene series`, `2×2 collage`, `Edit image`, `Batch photo edit` | All six images modes (`TextToImage` and `ImageEdit` tasks cover them in `StudioMode::task_kind()`) | — |
| `Videos` | `Create videos`, `Edit video` | — | — |
| `Audios` | `Text to speech`, `Music`, `Sound effects` | — | Speech models offering `TextToSpeech` -> `Text to speech`; SFX model (`SoundEffect`) -> `Sound effects` |

Studio modes map to engine tasks as follows (`StudioMode::task_kind`): the first four image modes map to `TextToImage`, `Edit image` and `Batch photo edit` map to `ImageEdit`, `Create videos` maps to `TextToVideo`, `Edit video` maps to `VideoEdit`, `Text to speech` maps to `TextToSpeech`, `Music` maps to `TextToMusic`, and `Sound effects` maps to `SoundEffect`.

## Model picker and typed groups

The model picker appears under the `AVAILABLE` heading on the studio page and offers:

- **Typed section groups:** models are grouped by `MediaModelSection` (`Photo` on `Images`, `Video` on `Videos`, and `Audio` plus `Speech` on `Audios`). The section of the currently selected mode is placed first within the tab's sections, so choosing `Voice` (`Text to speech`) surfaces `Speech` first, while `Music` or `Sound effects` surfaces `Audio` first.
- **Checkpoint role subgroups:** inside each non-empty section, rows are grouped by primary checkpoint role (`Diffusion model`, `Speech weights`, `Music model`, `Sound effects model`) in deterministic role order. Only non-empty groups are rendered — there are never empty section headers or repeated role subheaders in a section.
- **All tab rows stay reachable:** grouping does not hide other local models on the same modality tab; sections other than the active mode's section appear below it.
- **Accessible structure without color-only meaning:** each section group exposes a semantic group role (`Role::Group`) with an accessible section label, and each role subheader exposes a heading role (`Role::Heading`) with visible text.
- **Cards and local actions:** model cards reuse the shared card builder with fit badges, quant choices, Download action for remote-downloadable quants (or local-use state), and model license/attribution metadata. Local-only quants have no internet download URL and are never offered as remote downloads. At the bottom of the picker are two buttons: **Import local model…** and **Add local folder…**.

### Current built-in picker catalog scope (verified from code)

The runtime catalog shown in the picker is built by `build_catalog` (`app/src/media/host.rs`) from `ModelCatalogRegistry::builtin().descriptors()`. Today `builtin_plugins()` registers **six** native family plugins:

| Catalog family ID | Section / checkpoint role in picker | Tasks declared on descriptor | Picker group |
|---|---|---|---|
| `qwen-image-2.1-photo` (Qwen-Image-2.1) | `Photo` / `DiffusionModel` | `TextToImage`, `ImageEdit`, `ImageReference` | Photo -> Diffusion model |
| `chatterbox-multilingual` (Chatterbox multilingual) | `Speech` / `SpeechWeights` | `TextToSpeech` | Speech -> Speech weights |
| `qwen3-tts-customvoice` (Qwen3-TTS CustomVoice) | `Speech` / `SpeechWeights` | `TextToSpeech` | Speech -> Speech weights |
| `qwen3-tts-base` (Qwen3-TTS Base) | `Speech` / `SpeechWeights` | `TextToSpeech`, `VoiceClone` | Speech -> Speech weights |
| `qwen3-tts-voicedesign` (Qwen3-TTS VoiceDesign) | `Speech` / `SpeechWeights` | `VoiceDesign`` | Speech -> Speech weights |
| `stable-audio-3-small-sfx` (Stable Audio 3 Small SFX) | `Audio` / `SfxCheckpoint` | `SoundEffect` | Audio -> Sound effects model |

Honest boundary between engine families and the runtime picker catalog:

- Native engine implementations also exist and are tested at engine unit/integration and real-weight smoke level for **ACE-Step music**, **Wan 2.1 text-to-video** and **Wan VACE edit**, and additional Qwen-Image checkpoint variants. `New media` items `Video` and `Music` and the `Videos` tab / `Music` mode open their studio screens as designed.
- However, **the current `build_catalog` helper only enumerates the six built-in descriptors above**, so video diffusion rows and `MusicCheckpoint` rows are **not yet auto-populated as built-in cards in the runtime picker**. On `Videos` or `Music` with no matching rows in the catalog, the picker displays its honest empty state (`No local models indexed for this modality yet. Download or import weights.`), and the typed `Video`/`MusicCheckpoint` grouping logic itself is implemented and verified by unit and window tests on catalog rows.
- Built-in plugin registration (`builtin_plugins()`) and `build_catalog` are intentionally left unchanged in `GOAL-021` (protected by plan invariants); expanding the runtime picker registry to surface video/music plugins into built-in cards is a separate follow-up integration item, recorded transparently in project notes rather than claimed as already shipped.

## Local media weight folders and discovery separation

Media weight files live in typed folders under `<models_root>/media/<section>/<role-subdir>`:

| Section | Allowed checkpoint roles (`fits_section`) | Folder layout under `<models_root>/media` |
|---|---|---|
| `photo` | DiffusionModel, TextEncoder, VAE, LoRA | `media/photo/diffusion_models`, `media/photo/text_encoders`, `media/photo/vae`, `media/photo/loras` |
| `video` | DiffusionModel, TextEncoder, VAE, LoRA | `media/video/diffusion_models`, `media/video/text_encoders`, `media/video/vae`, `media/video/loras` |
| `audio` | MusicCheckpoint, SfxCheckpoint | `media/audio/music`, `media/audio/sfx` |
| `speech` | SpeechWeights | `media/speech/weights` |

- `media_role_dir` validates every `(section, role)` pair before constructing a path — for example, a music checkpoint in `speech` is refused with a typed error.
- Catalog model downloads run through the app's own download manager (`stream_hf_download` / `hf::download_file` via `StorageStore::download_media_model`) into the target `media_role_dir` directory, with safe relative-path checks and refusal of unsafe paths before network use. `LocalOnly` quants never download from the internet.
- **Chat model discovery never mixes in media weights:** `ModelDiscovery` skips the top-level `media` directory at the models root (`R-007`), while the media scanner (`scan_media_weights_dir`) scans the `media` tree and skips symbolic links. The existing search/library tabs (`All`, `Tessari.AI`, `Strata`) and Strata folder grouping are unchanged. Both directions were verified by two-way discovery tests and fault injection (`T-042`/`T-045`).
- Typed local media models are surfaced into the picker through catalog descriptors; use **Import local model…** / **Add local folder…** for local model import workflows, and place manual weights inside the matching section/role folder for the role you intend.

## Prompt, aspect ratios and memory controls

Verified controls on the studio screen include:

- Prompt input with placeholder `Describe what to create`, **Prompt builder** button and builder/templates drawer, batch seed handling and prompt templates.
- Aspect ratio presets: `Square 1:1`, `Photo 4:3`, `Landscape 3:2`, `Ultrawide 21:9`, `Instagram 4:5`, `Story 9:16`, plus `Swap W/H`.
- Acceleration/offload controls: `Turbo` switch, offload policy choices (`Full GPU`, `Group offload`, `Model offload`) and keep-loaded/idle-unload policies (`Only if needed`, `Always`, `Never` and TTL presets from `5 min` through longer durations). On unified memory, CPU-offload labels do not claim to free physical RAM when they do not — status explains placement truthfully.

## Jobs, cancellation and cross-engine memory arbitration

- Media jobs run through a serial media worker and a cross-engine unified-memory gate (`ChatMemoryGate`) before loading heavy media models. The gate estimates required bytes (resident weights + activation estimate scaled by output area + VAE) against a coexistence budget and evicts non-embedding chat sessions under the configured policy (`Only if needed` vs `Always`), keeping embedding sessions.
- The host allows a bounded session set that fits unified-memory policy, supports `load`, `unload`, `keep_loaded`, `idle_unload` TTL (`Never` or timed TTL with deterministic timer/shutdown priority tests), and bounded job queues returning a typed `QueueFull` error when full.
- **Cancellation:** cancelling a job sets cancellation checked at diffusion step boundaries and TTS token/code steps, returns `Cancelled` (distinct from `Failed` and `Completed`) and does not raise a false error alarm for a user-requested stop.
- **Multi-run and series:** multi-run loops follow `should_continue` stop rules; series generation continues remaining scenes on a non-cancel per-frame failure while surfacing the per-frame error list, and stops cleanly on cancel.

## Progress, gallery and recipes

- **Step-honest progress:** determinate fill and ETA are shown only when measured step totals are available; when steps are unknown an explicit phase note is shown instead of a fabricated percentage. Failed runs surface an inline error with a `Retry` action.
- **Gallery:** paged results with series/seed header, **Download all (.zip)** export, `All` / `Pinned` / `Archived` filters with pin/archive flags persisted through the runtime port into the manifest, classified empty states and per-item cards.
- **Item details and actions:** `Reuse settings` (restores the item's `batch_seed` into fixed seed mode), `Use as reference`, `Edit this image`, `Save as…`, `Reveal in folder`, audio play/loop controls and video scrub controls, plus a **confirmed** delete dialog.
- **Delete safety:** deletion is manifest-only and ID-bound: items not in the gallery manifest are refused, symlinks are never deleted (refused with reason and target bytes preserved), parent containment must stay inside the canonical gallery root, and companion recipe/meta/thumb files are removed only when regular non-symlink files inside root.
- **Recipes and thumbnails:** generated PNGs embed a `tEXt` recipe JSON chunk (`tessari`, schema version 1 — containing prompt, `batch_seed`, per-image `seed`, model/quant/lora info, settings and `duration_ms`) and a `parameters` text chunk, write a `.thumb.png` thumbnail (`256` px max edge) and write via atomic temporary-file rename. Zip export includes completed items only with sanitized ASCII entry names.

## Measured smoke reference timings on this machine (not performance guarantees)

The numbers below are **read directly from validation sidecar JSON files produced by real-weight smoke runs on this 32 GiB macOS host** (Metal backend, local weights, offline). They are reference data points from those runs — model load, quant, thermal state and concurrent apps on your machine will change timings:

| Scenario | Settings (from sidecar) | Output check recorded | Measured wall (s) | Peak RSS recorded |
|---|---|---|---|---|
| Chatterbox Russian default TTS (`chatterbox_smoke_ru_default`) | 24 kHz mono | WAV `4.12` s, rms `0.093`, non-clip `100.00%` | 74.3 | footprint ~3.13 GiB |
| ACE-Step English short track (`ace_step_smoke_en_synthpop`) | Turbo local AIO weights | local WAV written (native model rate) | 101.4 | max RSS ~4.82 GiB |
| Qwen-Image non-Turbo negative prompt smoke (`smoke_qwen21_nonturbo_negative`) | 512×512 smoke | PNG stddev `61.6`, 256 px thumb | 105.2 | max RSS ~5.96 GiB |
| Qwen-Image Q4_K_M alternate checkpoint smoke (`smoke_qwen21_alt_checkpoint_q4km`) | 512×512, Q4_K_M checkpoint | PNG stddev `80.3`, 256 px thumb | 92.1 | max RSS ~5.97 GiB |
| Qwen-Image 1024×1280 create smoke (`smoke_qwen21_create_1024x1280`) | 1024×1280 | PNG `1024×1280`, stddev `81.4` | 718.8 | max RSS ~6.61 GiB |
| Stable Audio 3 Small SFX chime (`smoke_sfx_chime_5s`) | 5.0 s requested duration @ 44100 Hz | WAVs duration `5.0` s, non-silent (`all_pass=True`) | 3 passes: 13.4, 13.5, 13.3 s each | recorded per run in metrics JSON |
| Qwen3-TTS CustomVoice Vivian smoke (`smoke_qwen3_tts_customvoice_vivian`) | Metal, sha256-verified GGUF | clips + repeat correlation `1.000` | ~561.9 s (runner wall) | recorded in runner summary |
| Wan T2V 2-step smoke (`wan_smoke_t2v_mechanical_2steps`) | 512×512, 33 frames @ 16 fps, 2 steps | exact 33 frames, frame diff `44.7` grey levels | pipeline ~866 s | recorded per run |
| Wan T2V FastWan 8-step smoke (`wan_smoke_t2v_fastwan_8steps`) | 512×512, 33 frames @ 16 fps, 8 steps | exact 33 frames, frame diff `61.2` grey levels | pipeline ~2497 s | recorded per run |
| Wan VACE edit with reference (`vace_smoke_edit_with_reference_image`) | 512×512, 33 frames @ 16 fps, 4 steps | stddev `80.2`, diff from source `65.8` | pipeline ~3546 s | recorded per run |

Practical takeaway: audio generation and smaller image smoke runs complete in seconds to a couple of minutes, whereas 14B-parameter video diffusion runs on 32 GiB unified memory take **tens of minutes per clip** even at 512×512 / 33 frames. Plan video jobs when your Mac has free memory headroom and leave time for them to finish.

## Local HTTP `Server` page boundary

The local OpenAI/Anthropic-compatible **Server** page serves LLM endpoints only: `GET /v1/models` and `POST` chat/completions, responses, messages and token-count routes (`/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/v1/messages/count_tokens`). It does **not** expose `/v1/images/generations`; media generation is run from Media Studio inside the app. This boundary is intentional in `GOAL-021` (recorded in the goal's task tree notes).

## Troubleshooting

- **Picker says no local models indexed for this modality yet:** on `Images`/`Audios` check whether your model is among the built-in catalog families above and whether its weights are in the expected typed folder; use `Import local model…` / `Add local folder…`. On `Videos`/`Music`, see the current built-in picker catalog boundary section above.
- **Download button unavailable:** the selected quant is `LocalOnly` (no download URL) or already installed locally — supply weights locally via typed media folders or import.
- **Queue full or model loading limited by memory:** jobs run through a bounded queue and unified-memory budget; wait for running media work or chat sessions to free memory, or adjust memory/offload policy in the studio.
- **Settings file corrupted:** unreadable settings are moved to a `.corrupt-*` backup preserving the original bytes and defaults are loaded with a recovery notice; settings newer than the supported schema version or larger than 1 MiB are left byte-identical and refused safely.

## Developer architecture pointers (for contributors)

- Pure state machine and views: `crates/tessari-chat-ui/src/views/media/` (`modes.rs`, `navtypes.rs`, `model.rs`, `sections.rs` typed section/role helpers, `picker.rs` picker, `rowcard.rs` shared cards, `manifest.rs`/`store.rs`/`zipbuild.rs` guarded persistence/export, `page.rs` tabs and layout).
- Runtime bridge and host catalog: `crates/tessari-chat-app/src/media/` (`host.rs` `build_catalog`, `download.rs` typed download placement, `weights.rs` local candidate files).
- Taxonomy and path rules: `crates/tessari-chat-types/src/media_models/mod.rs` (`MediaModelSection`, `MediaModelRole`, `fits_section`, `media_role_dir`).
- Engine families and native sessions: `crates/tessari-chat-engine/src/families/`, session host and cross-engine memory arbiter in `daemons/src/media/`.

Related pages: [Engines and models](engines-and-models.md) (chat model folders and library tabs), [Development and data locations](development.md) (data roots and build gates), [Cloud providers and local server](cloud-and-local-server.md) (the LLM HTTP Server page).
