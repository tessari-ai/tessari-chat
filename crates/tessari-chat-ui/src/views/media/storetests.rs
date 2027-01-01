//! Media Studio pure unit tests (storetests).

use super::manifest::delete_items_safe;
use super::manifest::save_manifest;
use super::manifest::GalleryManifest;
use super::model::*;
use super::ports::mirror_notice_for;
use super::ports::GalleryMirrorPort;
use super::store::load_settings;
use super::store::save_settings;
use super::store::SettingsLoadKind;
use super::store::StudioPersistedSettings;
use super::store::MAX_SETTINGS_BYTES;
use super::testsupport as ts;

struct UnavailableMirror;
impl GalleryMirrorPort for UnavailableMirror {
    fn mirror_upsert(&self, _items: &[super::manifest::GalleryItem]) -> Result<(), String> {
        Err("DbUnavailable: database locked".to_string())
    }
}

#[test]
fn settings_v1_roundtrip() -> Result<(), Box<dyn std::error::Error>> {
    let dir = ts::temp_dir("settings-v1");
    let p = dir.join("settings.json");
    let mut m = MediaStudioModel::default();
    m.drafts[0].prompt = "roundtrip lighthouse".into();
    m.drafts[0].steps = 28;
    m.drafts[0].cfg = 2.5;
    m.drafts[0].keep_loaded = true;
    m.modality = ModalityTab::Images;
    m.last_modes[0] = StudioMode::Photoshoot;
    save_settings(&p, &StudioPersistedSettings::from_model(&m))?;
    let r = load_settings(&p);
    assert_eq!(r.kind, SettingsLoadKind::LoadedV1);
    let mut m2 = MediaStudioModel::default();
    r.settings.apply_to_model(&mut m2);
    assert_eq!(m2.drafts[0].prompt, "roundtrip lighthouse");
    assert_eq!(m2.drafts[0].steps, 28);
    assert!(m2.drafts[0].keep_loaded);
    assert_eq!(m2.mode, StudioMode::Photoshoot);
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn settings_atomic_tmp_no_temp_file_left_behind() -> Result<(), Box<dyn std::error::Error>> {
    let dir = ts::temp_dir("settings-atomic");
    let p = dir.join("settings.json");
    save_settings(&p, &StudioPersistedSettings::default())?;
    let entries: Vec<_> = std::fs::read_dir(&dir)?.collect();
    assert_eq!(
        entries.len(),
        1,
        "atomic save must leave only final settings file"
    );
    assert!(p.is_file());
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn settings_corrupted_quarantines_backup_and_reports_recovery() {
    let dir = ts::temp_dir("settings-corrupt");
    let p = dir.join("settings.json");
    let bad = b"{ this is not valid json : [";
    std::fs::write(&p, bad).expect("write corrupt fixture");
    let r = load_settings(&p);
    assert_eq!(r.kind, SettingsLoadKind::DefaultsFromCorruptQuarantined);
    assert!(
        r.notice.is_some(),
        "corrupt recovery surfaces non-fatal notice"
    );
    let qp = r.quarantine_path.expect("quarantine backup path reported");
    assert_eq!(std::fs::read(&qp).expect("read quarantine backup"), bad);
    assert!(
        !p.exists(),
        "corrupt original moved aside rather than silently overwritten"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn settings_newer_version_refuses_without_overwriting_file() {
    let dir = ts::temp_dir("settings-newer");
    let p = dir.join("settings.json");
    let newer = br#"{"schema_version":999,"settings":{}}"#;
    std::fs::write(&p, newer).expect("write newer fixture");
    let before = std::fs::read(&p).expect("bytes before");
    let r = load_settings(&p);
    assert_eq!(r.kind, SettingsLoadKind::RefusedNewerVersion);
    assert!(r.notice.is_some());
    assert_eq!(
        std::fs::read(&p).expect("bytes after"),
        before,
        "newer version file bytes must remain byte-identical"
    );
    assert_eq!(before, newer);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn settings_v0_migrates_to_v1() {
    let dir = ts::temp_dir("settings-v0");
    let p = dir.join("settings.json");
    std::fs::write(
        &p,
        br#"{"schema_version":0,"prompt":"legacy prompt","width":1152,"height":768}"#,
    )
    .expect("v0 write");
    let r = load_settings(&p);
    assert_eq!(r.kind, SettingsLoadKind::MigratedV0);
    assert_eq!(r.settings.image.prompt, "legacy prompt");
    assert_eq!(r.settings.image.width, 1152);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn settings_oversized_file_refused_before_read() {
    let dir = ts::temp_dir("settings-big");
    let p = dir.join("settings.json");
    let size = (MAX_SETTINGS_BYTES + 1) as usize;
    std::fs::write(&p, vec![b'a'; size]).expect("big file write");
    let r = load_settings(&p);
    assert_eq!(r.kind, SettingsLoadKind::RefusedOversized);
    assert_eq!(
        std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0),
        MAX_SETTINGS_BYTES + 1
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn db_unavailable_mirror_does_not_block_studio() -> Result<(), Box<dyn std::error::Error>> {
    let dir = ts::temp_dir("db-unavail");
    let item = ts::write_sample_artifact(&dir, "local-1");
    let mut manifest = GalleryManifest {
        schema_version: 1,
        items: vec![item],
    };
    save_manifest(&dir, &manifest)?;
    let mirror = UnavailableMirror;
    let res = mirror.mirror_upsert(&manifest.items);
    let notice = mirror_notice_for(&res);
    assert!(
        notice.is_some(),
        "DB-unavailable mirror produces non-fatal notice, not silent fake sync"
    );
    delete_items_safe(&dir, &mut manifest, &["missing-id".to_string()]);
    assert!(
        dir.join("local-1.png").exists(),
        "local gallery file still intact when mirror unavailable"
    );
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}
