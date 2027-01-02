//! C05 `appearance_settings` persistence tests on the real `StorageStore` bridge.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use futures::stream::{self, BoxStream};
use tessari_chat_core::engines::{ChatRequest, Engine, EngineEvent};
use tessari_chat_storage::Storage;
use tessari_chat_types::EngineId;
use tessari_chat_ui::theme::{AccentPreset, CodeFontPreset, FontFamilyPreset, ThemePalette};
use tessari_chat_ui::views::ChatStore;
use tessari_chat_ui::{AppSettings, AppearanceSettings, ChatFontSize};

use crate::store::{StorageServices, StorageStore};

struct AppearanceNoopEngine;

impl Engine for AppearanceNoopEngine {
    fn stream_chat(
        &self,
        _request: ChatRequest,
    ) -> BoxStream<'_, tessari_chat_core::Result<EngineEvent>> {
        Box::pin(stream::iter(vec![Ok(EngineEvent::Done)]))
    }

    fn context_window(&self) -> Option<u64> {
        Some(4096)
    }
}

fn build_store(storage: &Storage, base: &Path) -> StorageStore {
    let services = StorageServices {
        chats: storage.chats(),
        skills: storage.skills(),
        engines: storage.engines(),
        model_settings: storage.model_settings(),
        settings: storage.settings(),
        mcp_servers: storage.mcp_servers(),
        cloud_providers: storage.cloud_providers(),
    };
    StorageStore::new(
        services,
        base.join("engines"),
        vec![("installed", base.join("skills"))],
        Arc::new(AppearanceNoopEngine),
        EngineId::new("fake-appearance"),
        "fake-appearance".to_string(),
        tessari_chat_infrastructure::models_discovery::ModelDiscovery::default(),
    )
}

async fn open_disk_with_retry(dir: &Path) -> Storage {
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(6);
    let mut tick = tokio::time::interval(std::time::Duration::from_millis(20));
    loop {
        tick.tick().await;
        match Storage::open_tessarikv(dir).await {
            Ok(s) => return s,
            Err(e) => {
                let locked = e.to_string().contains("locked");
                if !locked || tokio::time::Instant::now() >= deadline {
                    panic!("open disk storage failed (locked={locked}): {e}");
                }
            }
        }
    }
}

async fn temp_dir(label: &str) -> PathBuf {
    let base = std::env::temp_dir().join(format!(
        "tessari-appearance-{label}-{}-{}",
        std::process::id(),
        tessari_chat_types::ChatId::new()
    ));
    let _ = std::fs::create_dir_all(&base);
    base
}

#[test]
fn appearance_settings_save_load_roundtrip_and_defaults_on_real_store() {
    crate::runtime::tokio_runtime().block_on(async {
        let base = temp_dir("roundtrip").await;
        let storage = open_disk_with_retry(&base.join("db")).await;
        let store = build_store(&storage, &base);

        let custom = AppearanceSettings {
            theme_palette: ThemePalette::GlassLight,
            accent_preset: AccentPreset::ElectricMint,
            glass_opacity_pct: 62,
            main_bg_opacity_pct: 36,
            font_preset: FontFamilyPreset::Inter,
            ui_font_family: String::new(),
            code_font: CodeFontPreset::Monaco,
            ui_font_scale_pct: 112,
            sidebar_width_px: 276.0,
        };
        let s = AppSettings {
            appearance: custom.clone(),
            ..Default::default()
        };
        store
            .save_app_settings(&s)
            .await
            .unwrap_or_else(|e| panic!("save settings: {e}"));
        let loaded = store.load_app_settings().await;
        assert_eq!(
            loaded.appearance, custom,
            "saved appearance round-trips exactly through store KV"
        );

        let default_s = AppSettings::default();
        store
            .save_app_settings(&default_s)
            .await
            .unwrap_or_else(|e| panic!("save default settings: {e}"));
        let loaded_def = store.load_app_settings().await;
        assert_eq!(
            loaded_def.appearance.glass_opacity_pct, 78,
            "default opacity 78 persists and reloads"
        );
        assert_eq!(
            loaded_def.appearance.accent_preset,
            AccentPreset::LiquidBlue,
            "default accent Liquid Blue persists"
        );

        drop(store);
        drop(storage);
        let _ = std::fs::remove_dir_all(&base);
    });
}

#[test]
fn appearance_settings_legacy_raw_json_missing_appearance_loads_defaults() {
    crate::runtime::tokio_runtime().block_on(async {
        let base = temp_dir("legacy").await;
        let storage = open_disk_with_retry(&base.join("db")).await;
        let store = build_store(&storage, &base);

        let legacy = serde_json::json!({
            "system_prompt": "Legacy system prompt",
            "chat_font_size": "extra_large",
            "models_dir": "/tmp/legacy-models"
        });
        storage
            .settings()
            .set("app_settings", &legacy)
            .await
            .unwrap_or_else(|e| panic!("seed legacy json: {e}"));

        let loaded = store.load_app_settings().await;
        assert_eq!(
            loaded.system_prompt, "Legacy system prompt",
            "existing legacy field preserved"
        );
        assert_eq!(
            loaded.chat_font_size,
            ChatFontSize::ExtraLarge,
            "existing chat font preset preserved"
        );
        assert_eq!(loaded.models_dir, "/tmp/legacy-models");
        assert_eq!(
            loaded.appearance.glass_opacity_pct, 78,
            "missing appearance opacity defaults to 78"
        );
        assert_eq!(
            loaded.appearance.theme_palette,
            ThemePalette::GlassDark,
            "missing appearance palette defaults to Glass Dark"
        );
        assert_eq!(
            loaded.appearance.accent_preset,
            AccentPreset::LiquidBlue,
            "missing accent defaults to Liquid Blue"
        );

        drop(store);
        drop(storage);
        let _ = std::fs::remove_dir_all(&base);
    });
}

#[test]
fn appearance_settings_disk_reopen_after_restart_restores_and_applies_theme() {
    crate::runtime::tokio_runtime().block_on(async {
        let base = temp_dir("reopen").await;
        let db_dir = base.join("db");
        let custom = AppearanceSettings {
            theme_palette: ThemePalette::GlassLight,
            accent_preset: AccentPreset::WarmYellow,
            glass_opacity_pct: 64,
            main_bg_opacity_pct: 38,
            font_preset: FontFamilyPreset::AvenirNext,
            ui_font_family: String::new(),
            code_font: CodeFontPreset::SfMono,
            ui_font_scale_pct: 105,
            sidebar_width_px: 276.0,
        };
        {
            let storage = open_disk_with_retry(&db_dir).await;
            let store = build_store(&storage, &base);
            let s = AppSettings {
                appearance: custom.clone(),
                ..Default::default()
            };
            store
                .save_app_settings(&s)
                .await
                .unwrap_or_else(|e| panic!("save before restart: {e}"));
            drop(store);
            drop(storage);
        }
        {
            let storage2 = open_disk_with_retry(&db_dir).await;
            let store2 = build_store(&storage2, &base);
            let loaded = store2.load_app_settings().await;
            assert_eq!(
                loaded.appearance, custom,
                "reopen after simulated restart restores exact appearance fields"
            );
            let applied = loaded.appearance.to_theme();
            assert_eq!(
                applied.palette,
                ThemePalette::GlassLight,
                "reloaded appearance applies Glass Light theme"
            );
            assert_eq!(
                applied.colors.accent, applied.glass.accent,
                "theme accent bound to selected preset"
            );
            drop(store2);
            drop(storage2);
        }
        let _ = std::fs::remove_dir_all(&base);
    });
}

#[test]
fn appearance_settings_out_of_range_transparency_clamped_on_store_load() {
    crate::runtime::tokio_runtime().block_on(async {
        let base = temp_dir("clamp").await;
        let storage = open_disk_with_retry(&base.join("db")).await;
        let store = build_store(&storage, &base);

        let raw = serde_json::json!({
            "appearance": {
                "glass_opacity_pct": 5,
                "ui_font_scale_pct": 250
            }
        });
        storage
            .settings()
            .set("app_settings", &raw)
            .await
            .unwrap_or_else(|e| panic!("seed out-of-range json: {e}"));
        let loaded = store.load_app_settings().await;
        assert_eq!(
            loaded.appearance.glass_opacity_pct, 5,
            "store load keeps 5 at new floor 5"
        );
        assert_eq!(
            loaded.appearance.ui_font_scale_pct, 125,
            "store load clamps scale 250 -> 125"
        );

        drop(store);
        drop(storage);
        let _ = std::fs::remove_dir_all(&base);
    });
}

mod presets;
