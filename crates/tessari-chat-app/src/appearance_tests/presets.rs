//! C09 app `appearance_settings` test: all six accent presets persist on the real disk store.

use tessari_chat_ui::theme::AccentPreset;
use tessari_chat_ui::views::ChatStore;
use tessari_chat_ui::AppSettings;

use super::{build_store, open_disk_with_retry, temp_dir};

#[test]
fn appearance_settings_all_six_accent_presets_persist_real_store() {
    crate::runtime::tokio_runtime().block_on(async {
        let base = temp_dir("accent-presets").await;
        let storage = open_disk_with_retry(&base.join("db")).await;
        let store = build_store(&storage, &base);

        for preset in AccentPreset::all() {
            let mut settings = AppSettings::default();
            settings.appearance.accent_preset = preset;
            settings.appearance.glass_opacity_pct = 55;
            store
                .save_app_settings(&settings)
                .await
                .unwrap_or_else(|e| panic!("save preset {} failed: {e}", preset.label()));
            let loaded = store.load_app_settings().await;
            assert_eq!(
                loaded.appearance.accent_preset,
                preset,
                "real store must persist exact accent preset {}, got {}",
                preset.label(),
                loaded.appearance.accent_preset.label()
            );
            assert_eq!(
                loaded.appearance,
                settings.appearance,
                "appearance struct must reload identically after overwrite with {}",
                preset.label()
            );
        }

        drop(store);
        drop(storage);
        let _ = std::fs::remove_dir_all(&base);
    });
}
