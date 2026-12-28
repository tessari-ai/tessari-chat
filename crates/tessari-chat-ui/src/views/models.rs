//! Model views: the Library (discovered models — inspect, remove) and the
//! Active model page (choose, launch, watch, stop).

use gpui::{
    div, px, AppContext, Context, FontWeight, InteractiveElement, IntoElement, ParentElement, Role,
    SharedString, StatefulInteractiveElement, Styled,
};
use gpui_component::button::Button;
use gpui_component::input::Input;
use gpui_component::{h_flex, v_flex};

use crate::app::{DeleteSubject, Message};
use tessari_chat_core::engines::{CacheType, GpuLayers};

use super::RootView;

/// One companion file installed with a model, shown when the row is expanded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelCompanionItem {
    /// Role label (image reader, draft layer, PLE table, ...).
    pub label: String,
    /// File name on disk.
    pub file_name: String,
    /// Exact size in bytes.
    pub size_bytes: u64,
}

/// A model discovered on this machine.
#[derive(Debug, Clone)]
pub struct ModelListItem {
    /// Display name.
    pub name: String,
    /// Absolute path.
    pub path: String,
    /// Exact size in bytes (0 only when size cannot be determined).
    pub size_bytes: u64,
    /// Which program's layout it came from.
    pub source: &'static str,
    /// Publisher from the GGUF header, when known.
    pub publisher: Option<String>,
    /// Which engine serves this model (llama.cpp / MLX / Strata).
    pub engine: &'static str,
    /// Companion files kept with this model (mmproj, drafter, sidecars).
    pub companions: Vec<ModelCompanionItem>,
}

/// Our own models directory counts as "downloaded", everything else is
/// "found on this computer".
const DOWNLOADED_SOURCE: &str = "tessari";

/// Memory placement presets offered by the models UI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LoadPreset {
    /// GPU all layers, SSD spill allowed.
    Balanced,
    /// GPU + pinned RAM, no SSD paging.
    FullPerformance,
    /// Fewer threads, smaller context.
    LeaveRoom,
}

/// Explicit accelerator choices for the next load (W-X2): GPU offload,
/// CPU threads and RAM pinning, on top of the placement preset. W-X1 adds
/// the optional speculative-decoding drafter; W-X4 the KV-cache type and
/// flash attention.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Accelerators {
    /// Layers on the GPU (`--n-gpu-layers`).
    pub gpu_layers: tessari_chat_core::engines::GpuLayers,
    /// CPU threads (`-t`); 0 leaves the server default.
    pub threads: u32,
    /// Pin the mapped model in RAM (`--mlock`).
    pub mlock: bool,
    /// Speculative-decoding draft model; None disables it.
    pub drafter: Option<tessari_chat_core::engines::DrafterSpec>,
    /// Draft tokens per verify window (also used by Strata MTP which needs no external draft GGUF).
    pub draft_tokens: u8,
    /// KV-cache quantization for keys and values (`--cache-type-k/v`).
    pub kv_cache: tessari_chat_core::engines::CacheType,
    /// Flash attention (`--flash-attn`).
    pub flash_attn: bool,
    /// Untouched model pages may stay on the SSD (memory-map); false keeps
    /// the whole model resident in RAM (`--no-mmap`); W-X4 tiering.
    pub ssd_spill: bool,
    /// GPU cache in MiB for MoE experts kept in CPU RAM (`--moe-cache-mib`).
    pub moe_cache_mib: u32,
    /// Keep MoE expert tensors in the CPU buffer (`--override-tensor`).
    pub experts_in_ram: bool,
    /// Strata drafter kind: DFlash2 block-diffusion instead of MTP
    /// (Strata loads only; llama.cpp ignores it).
    pub dflash2: bool,
}

impl Default for Accelerators {
    fn default() -> Self {
        Self {
            gpu_layers: tessari_chat_core::engines::GpuLayers::All,
            threads: 0,
            mlock: false,
            drafter: None,
            draft_tokens: 3,
            kv_cache: tessari_chat_core::engines::CacheType::F16,
            flash_attn: false,
            ssd_spill: true,
            moe_cache_mib: 0,
            experts_in_ram: false,
            dflash2: false,
        }
    }
}

impl Accelerators {
    /// Current choices from the view state.
    pub(super) fn from_view(this: &RootView) -> Self {
        Self {
            gpu_layers: this.gpu_layers,
            threads: this.threads,
            mlock: this.mlock,
            drafter: this.draft_model_path.clone().map(|model| {
                tessari_chat_core::engines::DrafterSpec {
                    model,
                    draft_tokens: this.draft_max_tokens,
                }
            }),
            draft_tokens: this.draft_max_tokens,
            kv_cache: this.kv_cache,
            flash_attn: this.flash_attn,
            ssd_spill: this.ssd_spill,
            moe_cache_mib: this.moe_cache_mib,
            experts_in_ram: this.experts_in_ram,
            dflash2: this.dflash2,
        }
    }
}

impl RootView {
    /// Restores the launch settings saved for a picked model, when present.
    pub(super) fn apply_model_settings(&mut self, path: String, cx: &mut Context<Self>) {
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let Ok(Some(settings)) = store.load_model_settings(path.clone()).await else {
                return;
            };
            let expected_path = path.clone();
            let _ = this.update(&mut *cx, |this, cx| {
                if this.selected_model_path.as_deref() != Some(expected_path.as_str()) {
                    return;
                }
                this.preset = settings.preset;
                this.context_k = settings.context_k;
                this.state.context_custom_mode = false;
                this.gpu_layers = settings.gpu_layers;
                this.threads = settings.threads;
                this.mlock = settings.mlock;
                this.draft_model_path = settings.draft_model_path;
                this.draft_max_tokens = settings.draft_max_tokens;
                this.kv_cache = settings.kv_cache;
                this.flash_attn = settings.flash_attn;
                this.ssd_spill = settings.ssd_spill;
                this.moe_cache_mib = settings.moe_cache_mib;
                this.experts_in_ram = settings.experts_in_ram;
                this.dflash2 = settings.dflash2;
                cx.notify();
            });
        })
        .detach();
    }

    /// Saves the current launch choices under the selected model. Every
    /// control change persists immediately — without this the settings only
    /// survived a load, and a restart reset the context size and
    /// accelerators to defaults.
    pub(super) fn persist_launch_settings(this: &mut RootView, cx: &mut Context<Self>) {
        let Some(path) = this.selected_model_path.clone() else {
            return;
        };
        let settings = crate::app::ModelLoadSettings {
            preset: this.preset,
            context_k: effective_context_k(this, cx),
            gpu_layers: this.gpu_layers,
            threads: this.threads,
            mlock: this.mlock,
            draft_model_path: this.draft_model_path.clone(),
            draft_max_tokens: this.draft_max_tokens,
            kv_cache: this.kv_cache,
            flash_attn: this.flash_attn,
            ssd_spill: this.ssd_spill,
            moe_cache_mib: this.moe_cache_mib,
            experts_in_ram: this.experts_in_ram,
            dflash2: this.dflash2,
        };
        let store = this.store.clone();
        cx.spawn(async move |_this, _cx| {
            let _ = store.save_model_settings(path, settings).await;
        })
        .detach();
    }

    pub(super) fn load_model(
        &mut self,
        path: String,
        preset: LoadPreset,
        engine_choice: Option<String>,
        cx: &mut Context<Self>,
    ) {
        // Remember the launch choices under this model; picking it again
        // restores them (apply_model_settings below).
        let settings = crate::app::ModelLoadSettings {
            preset,
            context_k: effective_context_k(self, cx),
            gpu_layers: self.gpu_layers,
            threads: self.threads,
            mlock: self.mlock,
            draft_model_path: self.draft_model_path.clone(),
            draft_max_tokens: self.draft_max_tokens,
            kv_cache: self.kv_cache,
            flash_attn: self.flash_attn,
            ssd_spill: self.ssd_spill,
            moe_cache_mib: self.moe_cache_mib,
            experts_in_ram: self.experts_in_ram,
            dflash2: self.dflash2,
        };
        let store = self.store.clone();
        let save_path = path.clone();
        cx.spawn(async move |_this, _cx| {
            let _ = store.save_model_settings(save_path, settings).await;
        })
        .detach();
        self.dispatch(Message::ModelLoadStarted(path.clone()), cx);
        let store = self.store.clone();
        let context_tokens = u64::from(effective_context_k(self, cx)) * 1024;
        let accelerators = Accelerators::from_view(self);
        cx.spawn(async move |this, cx| {
            let message = match store
                .load_model_with_engine(path, preset, context_tokens, accelerators, engine_choice)
                .await
            {
                Ok(label) => Message::ModelLoadFinished(label),
                Err(error) => Message::Error(error),
            };
            let _ = this.update(&mut *cx, |this, cx| this.dispatch(message, cx));
            let window = store.context_window().await;
            let _ = this.update(&mut *cx, |this, cx| {
                this.dispatch(Message::ContextWindow(window), cx)
            });
        })
        .detach();
    }

    pub(super) fn unload_model(&mut self, cx: &mut Context<Self>) {
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let message = match store.unload_model().await {
                Ok(()) => Message::ModelUnloaded,
                Err(error) => Message::Error(error),
            };
            let _ = this.update(&mut *cx, |this, cx| this.dispatch(message, cx));
        })
        .detach();
    }

    /// Re-runs model discovery (the Library refresh button): picks up models
    /// installed or removed since the page last loaded.
    pub(super) fn refresh_models(&mut self, cx: &mut Context<Self>) {
        let store = self.store.clone();
        cx.spawn(async move |this, cx| {
            let message = match store.discover_models().await {
                Ok(models) => Message::ModelsLoaded(models),
                Err(error) => Message::Error(error),
            };
            let _ = this.update(&mut *cx, |this, cx| this.dispatch(message, cx));
        })
        .detach();
    }

    /// Removes a model file from disk, then refreshes the discovered list.
    pub(super) fn delete_model(&mut self, path: String, cx: &mut Context<Self>) {
        let store = self.store.clone();
        let deleted = path.clone();
        cx.spawn(async move |this, cx| {
            let message = match store.delete_model(path).await {
                Ok(()) => match store.discover_models().await {
                    Ok(models) => Message::ModelsLoaded(models),
                    Err(error) => Message::Error(error),
                },
                Err(error) => Message::Error(error),
            };
            let _ = this.update(&mut *cx, |this, cx| {
                // A deleted model must not stay selected for loading.
                if matches!(message, Message::ModelsLoaded(_))
                    && this.selected_model_path.as_deref() == Some(deleted.as_str())
                {
                    this.selected_model_path = None;
                }
                this.dispatch(message, cx);
            });
        })
        .detach();
    }
}

/// Effective context size in thousands of tokens: a valid custom value from
/// the "Custom" input wins over the selected chip.
pub(super) fn effective_context_k(this: &RootView, cx: &gpui::App) -> u32 {
    let text = this.context_custom.read(cx).value().to_string();
    crate::app::effective_context_k_value(this.state.context_custom_mode, &text, this.context_k)
}

/// The library page: discovered models with expandable details and a
/// per-row delete button. Nothing loads from here.
pub(super) fn library_panel(
    this: &RootView,
    theme: &crate::theme::Theme,
    cx: &mut Context<RootView>,
) -> impl IntoElement {
    let t = theme.colors;
    let mut panel = v_flex()
        .id("library-scroll")
        .flex_1()
        .h_full()
        .overflow_y_scroll()
        .p_6()
        .gap(px(theme.space_4))
        .child(
            h_flex()
                .items_center()
                .justify_between()
                .child(
                    div()
                        .text_base()
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(t.text_primary)
                        .child("Library"),
                )
                .child(
                    div()
                        .id("library-refresh")
                        .role(gpui::Role::Button)
                        .cursor_pointer()
                        .text_sm()
                        .text_color(t.text_secondary)
                        .child("\u{21bb} Refresh")
                        .on_click(cx.listener(|this, _event, _window, cx| {
                            this.refresh_models(cx);
                        })),
                ),
        );

    panel = panel.child(super::model_tab_views::model_tab_chips(
        this,
        this.state.library_tab,
        true,
        theme,
        cx,
    ));
    match this.state.library_tab {
        crate::model_tabs::ModelTab::All => {
            let (downloaded, found): (Vec<&ModelListItem>, Vec<&ModelListItem>) = this
                .state
                .models
                .iter()
                .partition(|model| model.source == DOWNLOADED_SOURCE);
            panel = panel
                .child(model_section_label("Downloaded", downloaded.len(), theme))
                .children(
                    downloaded
                        .iter()
                        .map(|model| library_row(this, model, theme, cx)),
                );
            panel = panel
                .child(model_section_label(
                    "Found on this computer",
                    found.len(),
                    theme,
                ))
                .children(
                    found
                        .iter()
                        .map(|model| library_row(this, model, theme, cx)),
                );
        }
        tab => {
            let matching: Vec<&ModelListItem> = this
                .state
                .models
                .iter()
                .filter(|model| {
                    crate::model_tabs::library_tab_matches(
                        tab,
                        model.source,
                        model.engine,
                        model.publisher.as_deref(),
                        &model.path,
                    )
                })
                .collect();
            if matching.is_empty() {
                let hint = crate::model_tabs::library_empty_hint(tab);
                panel = panel.child(
                    div()
                        .id("library-empty-hint")
                        .debug_selector(|| "library-empty-hint".to_string())
                        .text_sm()
                        .text_color(t.text_secondary)
                        .child(hint),
                );
            } else {
                panel = panel
                    .child(model_section_label(tab.label(), matching.len(), theme))
                    .children(
                        matching
                            .iter()
                            .map(|model| library_row(this, model, theme, cx)),
                    );
            }
        }
    }
    panel
}

/// The active-model page: current model status with stop, the model select
/// dropdown, context size, placement presets and the launch button.
pub(super) fn active_model_panel(
    this: &RootView,
    theme: &crate::theme::Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    let t = theme.colors;
    let loading = this.state.loading_model.clone();
    let loaded = this.state.engine_label.is_some();
    let status = if this.state.streaming.is_some() {
        "Generating a reply"
    } else if loaded {
        "Idle"
    } else {
        "No model loaded"
    };
    // Publisher of the loaded model, from the GGUF header via discovery.
    let loaded_publisher = this
        .state
        .models
        .iter()
        .find(|model| this.state.engine_label.as_deref() == Some(model.name.as_str()))
        .and_then(|model| model.publisher.clone());

    let mut panel = v_flex()
        .id("active-model-scroll")
        .flex_1()
        .h_full()
        .overflow_y_scroll()
        .track_scroll(&this.active_model_scroll)
        .p_6()
        .gap(px(theme.space_4))
        .child(
            div()
                .text_base()
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(t.text_primary)
                .child("Active model"),
        )
        .child(
            h_flex()
                .w_full()
                .items_center()
                .gap(px(theme.space_3))
                .rounded(px(theme.radius_card))
                .bg(t.surface_raised)
                .border_1()
                .border_color(t.border)
                .px_4()
                .py_3()
                .child(
                    v_flex()
                        .flex_1()
                        .gap(px(2.0))
                        .child(
                            div()
                                .text_sm()
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(t.text_primary)
                                .child(
                                    this.state
                                        .engine_label
                                        .clone()
                                        .unwrap_or_else(|| "No model loaded".to_string()),
                                ),
                        )
                        .child(div().text_xs().text_color(t.text_secondary).child(
                            match &loaded_publisher {
                                Some(publisher) => {
                                    format!("{publisher} · {status}")
                                }
                                None => status.to_string(),
                            },
                        )),
                )
                .child(if loaded {
                    Button::new("stop-model")
                        .outline()
                        .child(super::icon_lead("\u{23fb}", "Stop"))
                        .on_click(cx.listener(|this, _event, _window, cx| {
                            super::RootView::unload_model(this, cx);
                        }))
                        .into_any_element()
                } else {
                    div().into_any_element()
                }),
        );

    if let Some(name) = loading {
        panel = panel.child(
            div()
                .text_xs()
                .text_color(t.text_secondary)
                .child(format!("Loading {name}…")),
        );
    }

    let panel = panel.child(super::launch_cloud_tab::launch_tab_strip(this, theme, cx));
    match this.cloud_ui.tab {
        crate::launch_cloud_state::LaunchTab::LocalModel => {
            local_controls_body(panel, this, theme, cx)
        }
        crate::launch_cloud_state::LaunchTab::CloudProvider => panel
            .child(super::launch_cloud_tab::launch_cloud_body(this, theme, cx))
            .into_any_element(),
    }
}

/// Computes installed compatible engine choices and effective selection for the current model.
pub(crate) fn resolved_local_engine_selection(
    this: &RootView,
) -> (Vec<crate::engine_choice::EngineChoice>, Option<String>) {
    use crate::engine_choice::{
        engine_choices_for_family, model_family_for, normalize_engine_selection,
    };
    let Some(path) = this.selected_model_path.as_deref() else {
        return (Vec::new(), None);
    };
    let hint = this
        .state
        .models
        .iter()
        .find(|m| m.path == path)
        .map(|m| m.engine)
        .unwrap_or("");
    let family = model_family_for(path, hint);
    let mut installed_ids: Vec<String> = this
        .state
        .engines
        .iter()
        .filter(|item| item.kind == "language")
        .map(|item| item.id.clone())
        .collect();
    if this.state.strata_status.as_ref().is_some_and(|s| s.0)
        && !installed_ids.iter().any(|id| id == "strata")
    {
        installed_ids.push("strata".to_string());
    }
    if this.state.q4fast_installed && !installed_ids.iter().any(|id| id == "qwen4_fast") {
        installed_ids.push("qwen4_fast".to_string());
    }
    if this.state.basalt_installed && !installed_ids.iter().any(|id| id == "basalt") {
        installed_ids.push("basalt".to_string());
    }
    let choices =
        engine_choices_for_family(family, &installed_ids, &this.state.app_settings.gguf_engine);
    let eff = normalize_engine_selection(&choices, this.selected_engine_id.as_deref());
    (choices, eff)
}

fn local_controls_body(
    mut panel: gpui::Stateful<gpui::Div>,
    this: &RootView,
    theme: &crate::theme::Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    let t = theme.colors;
    let custom_valid = this
        .context_custom
        .read(cx)
        .value()
        .trim()
        .parse::<u32>()
        .is_ok();
    // The select row is a positioning context: its menu drops upward as an
    // overlay above the rows that follow.
    let mut model_row = div()
        .id("model-select-wrap")
        .debug_selector(|| "model-select-wrap".to_string())
        .relative()
        .child(
            h_flex()
                .gap(px(theme.space_2))
                .items_center()
                .child(caption(
                    "Model",
                    "Which model file to load. Picking a model restores its saved launch settings.",
                    theme,
                ))
                .child(model_select_button(this, theme, cx)),
        );
    if this.state.model_menu_open {
        model_row = model_row.child(model_menu(this, theme, cx));
    }
    let (engine_choices, effective_engine) = resolved_local_engine_selection(this);
    let mut engine_inner = h_flex()
        .gap(px(theme.space_2))
        .items_center()
        .flex_wrap()
        .child(caption(
            "Engine",
            "Installed engines compatible with this model. Best match is pre-selected; pick another to override.",
            theme,
        ));
    if engine_choices.is_empty() {
        engine_inner = engine_inner.child(
            div()
                .debug_selector(|| "engine-choice-empty".to_string())
                .text_xs()
                .text_color(t.text_secondary)
                .child("No compatible installed engine detected - install on Engines page"),
        );
    } else {
        for choice in &engine_choices {
            let is_sel = effective_engine.as_deref() == Some(choice.id.as_str());
            let eid = choice.id.clone();
            let sel_id = format!("engine-choice-{}", choice.id);
            let label = choice.label.clone();
            engine_inner = engine_inner.child(
                div()
                    .id(SharedString::from(sel_id.clone()))
                    .debug_selector(move || sel_id.clone())
                    .role(Role::Button)
                    .aria_label(format!("Run with {label}"))
                    .rounded(px(theme.radius_interactive))
                    .px_3()
                    .py_1p5()
                    .cursor_pointer()
                    .text_sm()
                    .font_weight(if is_sel {
                        FontWeight::SEMIBOLD
                    } else {
                        FontWeight::NORMAL
                    })
                    .bg(if is_sel { t.accent } else { t.surface_raised })
                    .text_color(if is_sel {
                        t.text_on_accent
                    } else {
                        t.text_primary
                    })
                    .child(choice.label.clone())
                    .on_click(cx.listener(move |this, _event, _window, cx| {
                        this.selected_engine_id = Some(eid.clone());
                        cx.notify();
                    })),
            );
        }
    }
    let engine_row = div()
        .id("engine-select-wrap")
        .debug_selector(|| "engine-select-wrap".to_string())
        .child(engine_inner);
    let mut context_row = div()
        .id("context-select-wrap")
        .debug_selector(|| "context-select-wrap".to_string())
        .relative()
        .child(
            h_flex()
                .gap(px(theme.space_2))
                .items_center()
                .child(caption(
                    "Context",
                    "How many tokens the model remembers at once -- its working memory.",
                    theme,
                ))
                .child(context_select_button(this, theme, cx)),
        );
    if this.state.context_menu_open {
        context_row = context_row.child(context_menu(this, theme, cx));
    }
    panel = panel
        .child(model_row)
        .child(engine_row)
        .child(
            h_flex()
                .gap(px(theme.space_2))
                .items_center()
                .child(caption(
                    "Placement",
                    "Preset bundles of the knobs below: Balanced (default), Full performance (pinned in RAM, fastest), Leave room (fewer resources for other apps).",
                    theme,
                ))
                .child(preset_button(
                    this,
                    "preset-balanced",
                    "Balanced",
                    LoadPreset::Balanced,
                    theme,
                    cx,
                ))
                .child(preset_button(
                    this,
                    "preset-full",
                    "Full performance",
                    LoadPreset::FullPerformance,
                    theme,
                    cx,
                ))
                .child(preset_button(
                    this,
                    "preset-room",
                    "Leave room",
                    LoadPreset::LeaveRoom,
                    theme,
                    cx,
                )),
        )
        .child(context_row)
        .child(
            h_flex()
                .gap(px(theme.space_2))
                .items_center()
                .child(caption(
                    "GPU",
                    "How many model layers run on the GPU. Auto = all layers; CPU = no GPU offload (slow).",
                    theme,
                ))
                .child(accelerator_chip(
                    this,
                    "gpu-auto",
                    "Auto",
                    GpuLayers::All == this.gpu_layers,
                    theme,
                    cx,
                    |this| this.gpu_layers = GpuLayers::All,
                ))
                .child(accelerator_chip(
                    this,
                    "gpu-cpu",
                    "CPU",
                    GpuLayers::None == this.gpu_layers,
                    theme,
                    cx,
                    |this| this.gpu_layers = GpuLayers::None,
                ))
                .child(accelerator_chip(
                    this,
                    "gpu-20",
                    "20",
                    matches!(this.gpu_layers, GpuLayers::Count(20)),
                    theme,
                    cx,
                    |this| this.gpu_layers = GpuLayers::Count(20),
                ))
                .child(accelerator_chip(
                    this,
                    "gpu-33",
                    "33",
                    matches!(this.gpu_layers, GpuLayers::Count(33)),
                    theme,
                    cx,
                    |this| this.gpu_layers = GpuLayers::Count(33),
                ))
                .child(accelerator_chip(
                    this,
                    "gpu-50",
                    "50",
                    matches!(this.gpu_layers, GpuLayers::Count(50)),
                    theme,
                    cx,
                    |this| this.gpu_layers = GpuLayers::Count(50),
                ))
                .child(caption_inline(
                    "Threads",
                    "CPU threads used for generation. Auto lets the engine pick.",
                    theme,
                ))
                .child(accelerator_chip(
                    this,
                    "thr-auto",
                    "Auto",
                    this.threads == 0,
                    theme,
                    cx,
                    |this| this.threads = 0,
                ))
                .child(accelerator_chip(
                    this,
                    "thr-4",
                    "4",
                    this.threads == 4,
                    theme,
                    cx,
                    |this| this.threads = 4,
                ))
                .child(accelerator_chip(
                    this,
                    "thr-8",
                    "8",
                    this.threads == 8,
                    theme,
                    cx,
                    |this| this.threads = 8,
                ))
                .child(accelerator_chip(
                    this,
                    "thr-16",
                    "16",
                    this.threads == 16,
                    theme,
                    cx,
                    |this| this.threads = 16,
                ))
                .child(accelerator_chip(
                    this,
                    "mlock-chip",
                    "Pin RAM",
                    this.mlock,
                    theme,
                    cx,
                    |this| this.mlock = !this.mlock,
                )),
        );
    // Speculative decoding row: draft model select + tokens-per-step chips.
    let mut draft_controls = h_flex()
        .gap(px(theme.space_2))
        .items_center()
        .child(caption(
            "Draft",
            "Speculative decoding: a small draft model guesses ahead so answers come faster. Chips = how many tokens it proposes per step (shown when a draft is picked).",
            theme,
        ))
        .child(draft_select_button(this, theme, cx));
    if this.draft_model_path.is_some() {
        draft_controls = draft_controls
            .child(accelerator_chip(
                this,
                "draft-n-2",
                "2",
                this.draft_max_tokens == 2,
                theme,
                cx,
                |this| this.draft_max_tokens = 2,
            ))
            .child(accelerator_chip(
                this,
                "draft-n-3",
                "3",
                this.draft_max_tokens == 3,
                theme,
                cx,
                |this| this.draft_max_tokens = 3,
            ))
            .child(accelerator_chip(
                this,
                "draft-n-4",
                "4",
                this.draft_max_tokens == 4,
                theme,
                cx,
                |this| this.draft_max_tokens = 4,
            ))
            .child(accelerator_chip(
                this,
                "draft-n-8",
                "8",
                this.draft_max_tokens == 8,
                theme,
                cx,
                |this| this.draft_max_tokens = 8,
            ))
            .child(accelerator_chip(
                this,
                "draft-dflash2",
                "DFlash2",
                this.dflash2,
                theme,
                cx,
                |this| this.dflash2 = !this.dflash2,
            ));
    }
    let mut draft_row = div()
        .id("draft-select-wrap")
        .relative()
        .child(draft_controls);
    if this.state.draft_menu_open {
        draft_row = draft_row.child(draft_menu(this, theme, cx));
    }
    panel = panel.child(draft_row).child(
        h_flex()
            .gap(px(theme.space_2))
            .items_center()
            .flex_wrap()
            .child(caption(
                "KV",
                "Conversation memory (KV cache) format: Q8/Q4 store it smaller at a small quality cost; turbo3/turbo4 use the TurboQuant engine. Flash = faster attention; Full RAM = whole model resident in RAM.",
                theme,
            ))
            .child(accelerator_chip(
                this,
                "kv-f16",
                "F16",
                this.kv_cache == CacheType::F16,
                theme,
                cx,
                |this| this.kv_cache = CacheType::F16,
            ))
            .child(accelerator_chip(
                this,
                "kv-q8",
                "Q8",
                this.kv_cache == CacheType::Q8_0,
                theme,
                cx,
                |this| this.kv_cache = CacheType::Q8_0,
            ))
            .child(accelerator_chip(
                this,
                "kv-q4",
                "Q4",
                this.kv_cache == CacheType::Q4_0,
                theme,
                cx,
                |this| this.kv_cache = CacheType::Q4_0,
            ))
            .child(accelerator_chip(
                this,
                "kv-turbo3",
                "turbo3",
                this.kv_cache == CacheType::Turbo3,
                theme,
                cx,
                |this| this.kv_cache = CacheType::Turbo3,
            ))
            .child(accelerator_chip(
                this,
                "kv-turbo4",
                "turbo4",
                this.kv_cache == CacheType::Turbo4,
                theme,
                cx,
                |this| this.kv_cache = CacheType::Turbo4,
            ))
            .child(accelerator_chip(
                this,
                "flash-chip",
                "Flash",
                this.flash_attn,
                theme,
                cx,
                |this| this.flash_attn = !this.flash_attn,
            ))
            .child(accelerator_chip(
                this,
                "full-ram-chip",
                "Full RAM",
                !this.ssd_spill,
                theme,
                cx,
                |this| this.ssd_spill = !this.ssd_spill,
            )),
    );
    // MoE expert cache: GPU-side cache fed from CPU-resident experts
    // (--moe-cache-mib); 0 keeps the llama.cpp default (disabled).
    let moe_chips = [
        (0, "moe-off", "Off"),
        (1024, "moe-1g", "1G"),
        (2048, "moe-2g", "2G"),
        (4096, "moe-4g", "4G"),
    ];
    let mut moe_row = h_flex()
        .gap(px(theme.space_2))
        .items_center()
        .child(caption(
            "MoE",
            "Mixture-of-Experts cache: how much GPU memory caches experts that live in CPU RAM. Experts→CPU keeps expert tensors in the CPU buffer entirely — slower answers, much less GPU memory.",
            theme,
        ));
    for (mib, id, label) in moe_chips {
        let selected = this.moe_cache_mib == mib;
        moe_row = moe_row.child(accelerator_chip(
            this,
            id,
            label,
            selected,
            theme,
            cx,
            move |this| this.moe_cache_mib = mib,
        ));
    }
    panel = panel.child(moe_row.child(accelerator_chip(
        this,
        "experts-ram-chip",
        "Experts→CPU",
        this.experts_in_ram,
        theme,
        cx,
        |this| this.experts_in_ram = !this.experts_in_ram,
    )));
    if this.state.context_custom_mode {
        panel = panel.child(
            h_flex()
                .gap(px(theme.space_2))
                .items_center()
                .child(
                    Input::new(&this.context_custom)
                        .appearance(false)
                        .text_color(t.text_primary)
                        .w(px(110.0)),
                )
                .child(
                    div()
                        .text_xs()
                        .text_color(if custom_valid {
                            t.text_secondary
                        } else {
                            t.error
                        })
                        .child("Custom (K tokens)"),
                ),
        );
    }
    panel = panel.child(
        h_flex().justify_start().py(px(theme.space_1)).child(
            div()
                .id("load-selected")
                .debug_selector(|| "load-selected".to_string())
                .role(gpui::Role::Button)
                .cursor_pointer()
                .flex()
                .items_center()
                .gap(px(theme.space_2))
                .rounded(px(theme.radius_interactive))
                .bg(t.accent)
                .text_color(t.text_on_accent)
                .px_5()
                .py_3()
                .text_sm()
                .font_weight(FontWeight::SEMIBOLD)
                .child("\u{25b6}")
                .child("Load selected model")
                .on_click(cx.listener(|this, _event, _window, cx| {
                    if this.state.loading_model.is_some() {
                        return;
                    }
                    if let Some(path) = this.selected_model_path.clone() {
                        let chosen = resolved_local_engine_selection(this).1;
                        super::RootView::load_model(this, path, this.preset, chosen, cx);
                    }
                })),
        ),
    );
    panel.into_any_element()
}

/// The model select: a chip showing the chosen model (or a placeholder);
/// clicking it opens the menu of every discovered model.
fn model_select_button(
    this: &RootView,
    theme: &crate::theme::Theme,
    cx: &mut Context<RootView>,
) -> impl IntoElement {
    let t = theme.colors;
    let label = this.selected_model_path.as_deref().map_or_else(
        || "Select a model".to_string(),
        |path| {
            this.state
                .models
                .iter()
                .find(|model| model.path == path)
                .map_or_else(|| path.to_string(), |model| model.name.clone())
        },
    );
    div()
        .id("model-select")
        .role(Role::Button)
        .cursor_pointer()
        .rounded(px(theme.radius_interactive))
        .px_3()
        .py_1p5()
        .text_sm()
        .bg(t.surface_raised)
        .border_1()
        .border_color(t.border)
        .text_color(t.text_primary)
        .child(label)
        .on_click(cx.listener(|this, _event, _window, cx| {
            this.state.model_menu_open = !this.state.model_menu_open;
            cx.notify();
        }))
}

/// The dropdown of the model select: every discovered model, click to choose.
/// Bounded to ~5 rows; the rest scrolls inside the menu.
fn model_menu(
    this: &RootView,
    theme: &crate::theme::Theme,
    cx: &mut Context<RootView>,
) -> impl IntoElement {
    let t = theme.colors;
    v_flex()
        .id("model-menu")
        // Inline expansion under the select (bounded, scrollable): an
        // upward overlay ran off the window when the select sat high.
        .track_scroll(&this.model_menu_scroll)
        .on_scroll(
            |_: &gpui::ScrollEvent, _: &mut gpui::Window, cx: &mut gpui::App| {
                cx.stop_propagation();
            },
        )
        .max_h(px(190.0))
        .overflow_y_scroll()
        .rounded(px(theme.radius_card))
        .border_1()
        .border_color(t.border)
        .bg(t.surface_raised)
        .p_1()
        .gap(px(2.0))
        .children(this.state.models.iter().map(|model| {
            let path = model.path.clone();
            let selected = this.selected_model_path.as_deref() == Some(model.path.as_str());
            div()
                .id(SharedString::from(format!("menu-model-{}", model.path)))
                .role(Role::Button)
                .cursor_pointer()
                .rounded(px(theme.radius_interactive))
                .px_2p5()
                .py_1p5()
                .text_sm()
                .bg(if selected {
                    t.surface_hover
                } else {
                    gpui::transparent_black()
                })
                .text_color(t.text_primary)
                .child(
                    h_flex()
                        .gap(px(theme.space_2))
                        .items_center()
                        .child(model.name.clone())
                        .child(
                            div()
                                .text_xs()
                                .text_color(t.text_secondary)
                                .child(model.engine),
                        ),
                )
                .on_click(cx.listener(move |this, _event, _window, cx| {
                    this.selected_model_path = Some(path.clone());
                    this.selected_engine_id = None;
                    this.state.model_menu_open = false;
                    // Remember the selection across restarts (the settings
                    // restore below picks up its saved launch choices).
                    if this.state.app_settings.last_model_path != path {
                        let mut settings = this.state.app_settings.clone();
                        settings.last_model_path = path.clone();
                        this.dispatch(Message::AppSettingsChanged(settings), cx);
                    }
                    super::RootView::apply_model_settings(this, path.clone(), cx);
                    cx.notify();
                }))
        }))
}

/// The draft select: a chip showing the chosen draft model (or "Off");
/// clicking it opens the menu of every discovered model plus "Off".
fn draft_select_button(
    this: &RootView,
    theme: &crate::theme::Theme,
    cx: &mut Context<RootView>,
) -> impl IntoElement {
    let t = theme.colors;
    let label = this.draft_model_path.as_deref().map_or_else(
        || "Off".to_string(),
        |path| {
            this.state
                .models
                .iter()
                .find(|model| model.path == path)
                .map_or_else(|| path.to_string(), |model| model.name.clone())
        },
    );
    div()
        .id("draft-select")
        .role(Role::Button)
        .cursor_pointer()
        .rounded(px(theme.radius_interactive))
        .px_3()
        .py_1p5()
        .text_sm()
        .bg(t.surface_raised)
        .border_1()
        .border_color(t.border)
        .text_color(t.text_primary)
        .child(label)
        .on_click(cx.listener(|this, _event, _window, cx| {
            this.state.draft_menu_open = !this.state.draft_menu_open;
            cx.notify();
        }))
}

/// The dropdown of the draft select: "Off" plus every discovered model.
/// Bounded like the model menu; the overlay drops upward.
fn draft_menu(
    this: &RootView,
    theme: &crate::theme::Theme,
    cx: &mut Context<RootView>,
) -> impl IntoElement {
    let t = theme.colors;
    let off_selected = this.draft_model_path.is_none();
    v_flex()
        .id("draft-menu")
        // Inline expansion under the select (bounded, scrollable).
        .track_scroll(&this.draft_menu_scroll)
        .on_scroll(
            |_: &gpui::ScrollEvent, _: &mut gpui::Window, cx: &mut gpui::App| {
                cx.stop_propagation();
            },
        )
        .max_h(px(190.0))
        .overflow_y_scroll()
        .rounded(px(theme.radius_card))
        .border_1()
        .border_color(t.border)
        .bg(t.surface_raised)
        .p_1()
        .gap(px(2.0))
        .child(
            div()
                .id("menu-draft-off")
                .role(Role::Button)
                .cursor_pointer()
                .rounded(px(theme.radius_interactive))
                .px_2p5()
                .py_1p5()
                .text_sm()
                .bg(if off_selected {
                    t.surface_hover
                } else {
                    gpui::transparent_black()
                })
                .text_color(t.text_primary)
                .child("Off")
                .on_click(cx.listener(|this, _event, _window, cx| {
                    this.draft_model_path = None;
                    this.state.draft_menu_open = false;
                    cx.notify();
                })),
        )
        .children(this.state.models.iter().map(|model| {
            let path = model.path.clone();
            let selected = this.draft_model_path.as_deref() == Some(model.path.as_str());
            div()
                .id(SharedString::from(format!("menu-draft-{}", model.path)))
                .role(Role::Button)
                .cursor_pointer()
                .rounded(px(theme.radius_interactive))
                .px_2p5()
                .py_1p5()
                .text_sm()
                .bg(if selected {
                    t.surface_hover
                } else {
                    gpui::transparent_black()
                })
                .text_color(t.text_primary)
                .child(model.name.clone())
                .on_click(cx.listener(move |this, _event, _window, cx| {
                    this.draft_model_path = Some(path.clone());
                    this.state.draft_menu_open = false;
                    cx.notify();
                }))
        }))
}

/// One library row: the info area expands on click; the trailing icon
/// button deletes the model file. No click handler on the row itself —
/// the two children own their clicks (no bubbling between them).
fn library_row(
    this: &RootView,
    model: &ModelListItem,
    theme: &crate::theme::Theme,
    cx: &mut Context<RootView>,
) -> impl IntoElement {
    let t = theme.colors;
    let expanded = this.state.expanded_models.contains(&model.path);
    let path = model.path.clone();
    let size_label = crate::model_tabs::download_size_label(model.size_bytes);

    let mut info = v_flex()
        .id(SharedString::from(format!("model-row-{}", model.path)))
        .role(Role::Button)
        .cursor_pointer()
        .flex_1()
        .min_w(px(0.0))
        .gap(px(2.0))
        .child(
            div()
                .text_sm()
                .font_weight(FontWeight::MEDIUM)
                .text_color(t.text_primary)
                .child(model.name.clone()),
        )
        .child({
            let origin = crate::model_tabs::model_source_origin_label(model.source, &model.path);
            let mut subtitle = format!("{} · {} · {}", model.engine, origin, size_label);
            if let Some(publisher) = &model.publisher {
                subtitle = format!("{publisher} · {subtitle}");
            }
            div().text_xs().text_color(t.text_secondary).child(subtitle)
        })
        .child(
            div()
                .text_xs()
                .text_color(t.text_secondary)
                .child(model.path.clone()),
        );
    if expanded {
        let mut details = v_flex().w_full().gap(px(2.0));
        if !model.companions.is_empty() {
            let mut list = v_flex()
                .w_full()
                .gap(px(2.0))
                .debug_selector(|| "model-companions-list".to_string())
                .child(
                    div()
                        .text_xs()
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(t.text_secondary)
                        .child("Also installed with this model:"),
                );
            for (idx, comp) in model.companions.iter().enumerate() {
                let line = format!(
                    "{} · {} · {}",
                    comp.label,
                    comp.file_name,
                    crate::model_tabs::format_byte_size(comp.size_bytes)
                );
                list = list.child(
                    div()
                        .text_xs()
                        .text_color(t.text_secondary)
                        .debug_selector(move || format!("model-companion-{idx}"))
                        .child(line),
                );
            }
            details = details.child(list);
        }
        info = info.child(details);
    }
    let info_path = path.clone();
    info = info.on_click(cx.listener(move |this, _event, _window, cx| {
        if !this.state.expanded_models.remove(&info_path) {
            this.state.expanded_models.insert(info_path.clone());
        }
        cx.notify();
    }));

    let delete = Button::new(SharedString::from(format!("model-delete-{}", model.path)))
        .outline()
        .child(div().text_xl().flex_none().child("\u{232b}"))
        .on_click(cx.listener(move |this, _event, _window, cx| {
            // Deletion goes through the same confirmation dialog as chats.
            this.dispatch(
                Message::ConfirmDelete(DeleteSubject::Model(path.clone())),
                cx,
            );
        }));

    h_flex()
        .w_full()
        .items_center()
        .gap(px(theme.space_3))
        .rounded(px(theme.radius_card))
        .border_1()
        .border_color(t.border)
        .px_4()
        .py_3()
        .bg(t.surface_raised)
        .child(info)
        .child(delete)
}

pub(super) fn model_section_label(
    title: &'static str,
    count: usize,
    theme: &crate::theme::Theme,
) -> impl IntoElement {
    let t = theme.colors;
    h_flex().items_center().gap(px(theme.space_2)).child(
        div()
            .text_xs()
            .text_color(t.text_secondary)
            .child(format!("{title} · {count}")),
    )
}

/// Display label of a context size in thousands of tokens.
/// The context-size select: a chip showing the current size (or "Custom");
/// clicking it opens the preset dropdown.
fn context_select_button(
    this: &RootView,
    theme: &crate::theme::Theme,
    cx: &mut Context<RootView>,
) -> impl IntoElement {
    let t = theme.colors;
    let label = if this.state.context_custom_mode {
        "Custom".to_string()
    } else {
        super::stats::context_label(this.context_k)
    };
    div()
        .id("context-select")
        .role(Role::Button)
        .cursor_pointer()
        .rounded(px(theme.radius_interactive))
        .px_3()
        .py_1p5()
        .text_sm()
        .bg(t.surface_raised)
        .border_1()
        .border_color(t.border)
        .text_color(t.text_primary)
        .child(label)
        .on_click(cx.listener(|this, _event, _window, cx| {
            this.state.context_menu_open = !this.state.context_menu_open;
            cx.notify();
        }))
}

/// The context-size dropdown: the preset ladder plus Custom.
fn context_menu(
    this: &RootView,
    theme: &crate::theme::Theme,
    cx: &mut Context<RootView>,
) -> impl IntoElement {
    let t = theme.colors;
    const PRESETS: [u32; 8] = [16, 32, 64, 128, 256, 384, 512, 1024];
    let mut menu = v_flex()
        .id("context-menu")
        // Inline expansion under the select (bounded, scrollable).
        .track_scroll(&this.context_menu_scroll)
        .on_scroll(
            |_: &gpui::ScrollEvent, _: &mut gpui::Window, cx: &mut gpui::App| {
                cx.stop_propagation();
            },
        )
        .max_h(px(190.0))
        .overflow_y_scroll()
        .rounded(px(theme.radius_card))
        .border_1()
        .border_color(t.border)
        .bg(t.surface_raised)
        .p_1()
        .gap(px(2.0))
        .children(PRESETS.into_iter().map(|k| {
            let selected = !this.state.context_custom_mode && this.context_k == k;
            div()
                .id(SharedString::from(format!("menu-context-{k}")))
                .role(Role::Button)
                .cursor_pointer()
                .rounded(px(theme.radius_interactive))
                .px_2p5()
                .py_1p5()
                .text_sm()
                .bg(if selected {
                    t.surface_hover
                } else {
                    gpui::transparent_black()
                })
                .text_color(t.text_primary)
                .child(super::stats::context_label(k))
                .on_click(cx.listener(move |this, _event, window, cx| {
                    this.context_k = k;
                    this.state.context_custom_mode = false;
                    // A preset choice overrides the custom input.
                    this.context_custom
                        .update(cx, |input, cx| input.set_value("", window, cx));
                    this.state.context_menu_open = false;
                    RootView::persist_launch_settings(this, cx);
                    cx.notify();
                }))
        }));
    menu = menu.child(
        div()
            .id("menu-context-custom")
            .role(Role::Button)
            .cursor_pointer()
            .rounded(px(theme.radius_interactive))
            .px_2p5()
            .py_1p5()
            .text_sm()
            .bg(if this.state.context_custom_mode {
                t.surface_hover
            } else {
                gpui::transparent_black()
            })
            .text_color(t.text_primary)
            .child("Custom")
            .on_click(cx.listener(|this, _event, _window, cx| {
                this.state.context_custom_mode = true;
                this.state.context_menu_open = false;
                RootView::persist_launch_settings(this, cx);
                cx.notify();
            })),
    );
    menu
}

fn preset_button(
    this: &RootView,
    id: &'static str,
    label: &'static str,
    preset: LoadPreset,
    theme: &crate::theme::Theme,
    cx: &mut Context<RootView>,
) -> impl IntoElement {
    let t = theme.colors;
    let selected = this.preset == preset;
    div()
        .id(id)
        .role(Role::Button)
        .rounded(px(theme.radius_interactive))
        .px_3()
        .py_1p5()
        .cursor_pointer()
        .text_sm()
        .bg(if selected { t.accent } else { t.surface_raised })
        .text_color(if selected {
            t.text_on_accent
        } else {
            t.text_primary
        })
        .child(label)
        .on_click(cx.listener(move |this, _event, _window, cx| {
            this.preset = preset;
            RootView::persist_launch_settings(this, cx);
            cx.notify();
        }))
}

/// One accelerator chip (GPU layers / threads / mlock); `apply` mutates the
/// view choice on click.
/// Row caption with a "?" glyph whose tooltip explains the parameter.
fn caption(text: &'static str, tip: &'static str, theme: &crate::theme::Theme) -> impl IntoElement {
    let t = theme.colors;
    // Fixed-width right-aligned label column: every control row lines up,
    // and the hint is a bordered circle icon — visible, not a bare "?" that
    // blends into the background.
    h_flex()
        .gap(px(theme.space_2))
        .items_center()
        .flex_none()
        .w(px(96.0))
        .justify_end()
        .child(div().text_xs().text_color(t.text_secondary).child(text))
        .child(
            div()
                .id(SharedString::from(format!("tip-{text}")))
                .w(px(14.0))
                .h(px(14.0))
                .flex()
                .items_center()
                .justify_center()
                .rounded(px(7.0))
                .border_1()
                .border_color(t.border)
                .text_xs()
                .text_color(t.text_secondary)
                .cursor_pointer()
                .child("?")
                .tooltip(move |_, cx| {
                    cx.new(|_| gpui_component::tooltip::Tooltip::new(tip))
                        .into()
                }),
        )
}

/// Mid-row variant of [`caption`] (e.g. Threads inside the GPU row): the
/// same hint-circle icon, but no fixed label column.
fn caption_inline(
    text: &'static str,
    tip: &'static str,
    theme: &crate::theme::Theme,
) -> impl IntoElement {
    let t = theme.colors;
    h_flex()
        .gap(px(theme.space_2))
        .items_center()
        .flex_none()
        .ml(px(theme.space_3))
        .child(div().text_xs().text_color(t.text_secondary).child(text))
        .child(
            div()
                .id(SharedString::from(format!("tip-{text}")))
                .w(px(14.0))
                .h(px(14.0))
                .flex()
                .items_center()
                .justify_center()
                .rounded(px(7.0))
                .border_1()
                .border_color(t.border)
                .text_xs()
                .text_color(t.text_secondary)
                .cursor_pointer()
                .child("?")
                .tooltip(move |_, cx| {
                    cx.new(|_| gpui_component::tooltip::Tooltip::new(tip))
                        .into()
                }),
        )
}

fn accelerator_chip(
    _this: &RootView,
    id: &'static str,
    label: &'static str,
    selected: bool,
    theme: &crate::theme::Theme,
    cx: &mut Context<RootView>,
    apply: impl Fn(&mut RootView) + 'static,
) -> impl IntoElement {
    let t = theme.colors;
    div()
        .id(id)
        .debug_selector(move || id.to_string())
        .role(Role::Button)
        .rounded(px(theme.radius_interactive))
        .px_2p5()
        .py_1()
        .cursor_pointer()
        .text_xs()
        .bg(if selected { t.accent } else { t.surface_raised })
        .text_color(if selected {
            t.text_on_accent
        } else {
            t.text_primary
        })
        .child(label)
        .on_click(cx.listener(move |this, _event, _window, cx| {
            apply(this);
            RootView::persist_launch_settings(this, cx);
            cx.notify();
        }))
}

#[cfg(test)]
#[path = "models_kv_window_tests.rs"]
mod kv_window_tests;
