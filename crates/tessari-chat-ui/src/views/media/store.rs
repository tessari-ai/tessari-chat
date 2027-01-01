//! Versioned Media Studio settings persistence (schema_version 1, atomic tmp+rename, quarantine).

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use super::draft::DraftForm;
use super::model::{MediaStudioModel, ModalityTab, StudioMode};

pub const SETTINGS_SCHEMA_VERSION: u32 = 1;
pub const MAX_SETTINGS_BYTES: u64 = 1_048_576;

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StudioPersistedSettings {
    pub image: DraftForm,
    pub video: DraftForm,
    pub audio: DraftForm,
    pub last_modality: ModalityTab,
    pub last_image_mode: StudioMode,
    pub last_video_mode: StudioMode,
    pub last_audio_mode: StudioMode,
}

impl Default for StudioPersistedSettings {
    fn default() -> Self {
        Self::from_model(&MediaStudioModel::default())
    }
}

impl StudioPersistedSettings {
    pub fn from_model(m: &MediaStudioModel) -> Self {
        Self {
            image: m.drafts[0].clone(),
            video: m.drafts[1].clone(),
            audio: m.drafts[2].clone(),
            last_modality: m.modality,
            last_image_mode: m.last_modes[0],
            last_video_mode: m.last_modes[1],
            last_audio_mode: m.last_modes[2],
        }
    }

    pub fn apply_to_model(&self, m: &mut MediaStudioModel) {
        m.drafts[0] = self.image.clone().sanitize();
        m.drafts[1] = self.video.clone().sanitize();
        m.drafts[2] = self.audio.clone().sanitize();
        m.modality = self.last_modality;
        m.last_modes = [
            self.last_image_mode,
            self.last_video_mode,
            self.last_audio_mode,
        ];
        m.mode = match m.modality {
            ModalityTab::Images => m.last_modes[0],
            ModalityTab::Videos => m.last_modes[1],
            ModalityTab::Audios => m.last_modes[2],
        };
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SettingsLoadKind {
    FreshDefault,
    LoadedV1,
    MigratedV0,
    DefaultsFromCorruptQuarantined,
    RefusedNewerVersion,
    RefusedOversized,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SettingsLoadResult {
    pub settings: StudioPersistedSettings,
    pub kind: SettingsLoadKind,
    pub notice: Option<String>,
    pub quarantine_path: Option<PathBuf>,
}

#[derive(Deserialize)]
struct VersionProbe {
    schema_version: Option<u64>,
}

#[derive(Deserialize)]
struct LegacyV0 {
    prompt: String,
    width: u32,
    height: u32,
}

#[derive(Serialize, Deserialize)]
struct SettingsEnvelope {
    schema_version: u32,
    settings: StudioPersistedSettings,
}

fn ok_result(
    settings: StudioPersistedSettings,
    kind: SettingsLoadKind,
    notice: Option<String>,
) -> SettingsLoadResult {
    SettingsLoadResult {
        settings,
        kind,
        notice,
        quarantine_path: None,
    }
}

fn quarantine_corrupt(path: &Path) -> SettingsLoadResult {
    let fname = path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "settings.json".to_string());
    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let qname = format!("{fname}.corrupt-{millis}-{seq}");
    let qpath = path
        .parent()
        .map(|p| p.join(&qname))
        .unwrap_or_else(|| PathBuf::from(qname));
    match std::fs::rename(path, &qpath) {
        Ok(()) => SettingsLoadResult {
            settings: StudioPersistedSettings::default(),
            kind: SettingsLoadKind::DefaultsFromCorruptQuarantined,
            notice: Some("settings_recovered: unreadable settings moved to a backup file; defaults restored.".to_string()),
            quarantine_path: Some(qpath),
        },
        Err(e) => ok_result(
            StudioPersistedSettings::default(),
            SettingsLoadKind::DefaultsFromCorruptQuarantined,
            Some(format!("settings_recovered: unreadable settings kept in place ({e}); defaults used.")),
        ),
    }
}

pub fn load_settings(path: &Path) -> SettingsLoadResult {
    match std::fs::metadata(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return ok_result(
                StudioPersistedSettings::default(),
                SettingsLoadKind::FreshDefault,
                None,
            );
        }
        Err(e) => {
            return ok_result(
                StudioPersistedSettings::default(),
                SettingsLoadKind::FreshDefault,
                Some(format!(
                    "Settings metadata unreadable ({e}); defaults used."
                )),
            );
        }
        Ok(md) => {
            if md.len() > MAX_SETTINGS_BYTES {
                return ok_result(
                    StudioPersistedSettings::default(),
                    SettingsLoadKind::RefusedOversized,
                    Some("Settings file exceeds 1 MiB limit and was not read; existing file untouched.".to_string()),
                );
            }
        }
    }
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) => {
            return ok_result(
                StudioPersistedSettings::default(),
                SettingsLoadKind::FreshDefault,
                Some(format!("Settings read failed ({e}); defaults used.")),
            );
        }
    };
    let version = match serde_json::from_slice::<VersionProbe>(&bytes) {
        Ok(p) => p.schema_version,
        Err(_) => None,
    };
    let Some(v) = version else {
        return quarantine_corrupt(path);
    };
    if v > u64::from(SETTINGS_SCHEMA_VERSION) {
        return ok_result(
            StudioPersistedSettings::default(),
            SettingsLoadKind::RefusedNewerVersion,
            Some(format!("Settings schema_version {v} is newer than supported {SETTINGS_SCHEMA_VERSION}; file left byte-identical.")),
        );
    }
    if v == 0 {
        return match serde_json::from_slice::<LegacyV0>(&bytes) {
            Ok(old) => {
                let mut s = StudioPersistedSettings::default();
                s.image.prompt = old.prompt;
                s.image.width = old.width;
                s.image.height = old.height;
                ok_result(
                    s,
                    SettingsLoadKind::MigratedV0,
                    Some(
                        "settings_recovered: settings migrated from schema_version 0 to 1."
                            .to_string(),
                    ),
                )
            }
            Err(_) => quarantine_corrupt(path),
        };
    }
    match serde_json::from_slice::<SettingsEnvelope>(&bytes) {
        Ok(env) if env.schema_version == 1 => {
            ok_result(env.settings, SettingsLoadKind::LoadedV1, None)
        }
        _ => quarantine_corrupt(path),
    }
}

pub fn save_settings(path: &Path, settings: &StudioPersistedSettings) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let bytes = serde_json::to_vec_pretty(&SettingsEnvelope {
        schema_version: SETTINGS_SCHEMA_VERSION,
        settings: settings.clone(),
    })
    .map_err(|e| e.to_string())?;
    let fname = path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "settings.json".to_string());
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = path
        .parent()
        .map(|p| p.join(format!(".{fname}.tmp-{}-{seq}", std::process::id())))
        .ok_or_else(|| "settings path has no parent directory".to_string())?;
    std::fs::write(&tmp, &bytes).map_err(|e| e.to_string())?;
    if let Err(e) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e.to_string());
    }
    Ok(())
}
