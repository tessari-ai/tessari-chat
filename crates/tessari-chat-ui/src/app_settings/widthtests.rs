//! Unit tests for `AppearanceSettings.sidebar_width_px` and width clamp (GOAL-024 `C18` `T-23`).

use super::{
    clamp_sidebar_width_bounds as clamp_width, AppSettings, AppearanceSettings, SIDEBAR_DEFAULT_PX,
    SIDEBAR_MAX_PX, SIDEBAR_MIN_PX,
};

#[test]
fn clamp_sidebar_width_bounds() {
    assert!(
        (clamp_width(219.9) - SIDEBAR_MIN_PX).abs() < f32::EPSILON,
        "clamp bounds unit must map 219.9 to 220.0"
    );
    assert!((clamp_width(-50.0) - SIDEBAR_MIN_PX).abs() < f32::EPSILON);
    assert!((clamp_width(SIDEBAR_MIN_PX) - 220.0).abs() < f32::EPSILON);
    assert!((clamp_width(SIDEBAR_DEFAULT_PX) - 276.0).abs() < f32::EPSILON);
    assert!((clamp_width(SIDEBAR_MAX_PX) - 480.0).abs() < f32::EPSILON);
    assert!(
        (clamp_width(480.1) - SIDEBAR_MAX_PX).abs() < f32::EPSILON,
        "clamp bounds unit must map 480.1 to 480.0"
    );
    assert!((clamp_width(9999.0) - 480.0).abs() < f32::EPSILON);
    assert!((clamp_width(f32::NAN) - SIDEBAR_DEFAULT_PX).abs() < f32::EPSILON);
    assert!((clamp_width(f32::INFINITY) - SIDEBAR_DEFAULT_PX).abs() < f32::EPSILON);
    assert!((clamp_width(f32::NEG_INFINITY) - SIDEBAR_DEFAULT_PX).abs() < f32::EPSILON);
}

#[test]
fn sidebar_width_settings_roundtrip_clamped_and_default_for_old_json() {
    let legacy_empty: AppearanceSettings =
        serde_json::from_str("{}").expect("legacy empty appearance JSON must deserialize");
    assert!(
        (legacy_empty.sidebar_width_px - SIDEBAR_DEFAULT_PX).abs() < f32::EPSILON,
        "legacy appearance JSON missing width must default to 276.0"
    );
    let legacy_app: AppSettings =
        serde_json::from_str("{}").expect("legacy empty app settings JSON must deserialize");
    assert!((legacy_app.appearance.sidebar_width_px - 276.0).abs() < f32::EPSILON);

    let hi: AppearanceSettings =
        serde_json::from_str(r#"{"sidebar_width_px":9999}"#).expect("parse 9999 width");
    assert!(
        (hi.sidebar_width_px - SIDEBAR_MAX_PX).abs() < f32::EPSILON,
        "legacy 9999 sidebar_width_px must clamp to 480 on load"
    );
    let lo: AppearanceSettings =
        serde_json::from_str(r#"{"sidebar_width_px":-50}"#).expect("parse -50 width");
    assert!(
        (lo.sidebar_width_px - SIDEBAR_MIN_PX).abs() < f32::EPSILON,
        "negative -50 sidebar_width_px must clamp to 220 on load"
    );
    let exact_min: AppearanceSettings =
        serde_json::from_str(r#"{"sidebar_width_px":220}"#).expect("parse 220 width");
    assert!((exact_min.sidebar_width_px - 220.0).abs() < f32::EPSILON);

    let custom = AppearanceSettings {
        sidebar_width_px: 345.5,
        ..Default::default()
    };
    let encoded = serde_json::to_string(&custom).expect("serialize custom width");
    let decoded: AppearanceSettings =
        serde_json::from_str(&encoded).expect("deserialize custom width");
    assert!((decoded.sidebar_width_px - 345.5).abs() < f32::EPSILON);
    let val = serde_json::to_value(&custom).expect("to_value custom appearance");
    assert_eq!(
        val.get("sidebar_width_px").and_then(|v| v.as_f64()),
        Some(345.5)
    );

    let mut app = AppSettings::default();
    app.appearance.sidebar_width_px = 390.0;
    let app_ser = serde_json::to_string(&app).expect("serialize AppSettings");
    let app_back: AppSettings = serde_json::from_str(&app_ser).expect("deserialize AppSettings");
    assert!((app_back.appearance.sidebar_width_px - 390.0).abs() < f32::EPSILON);
}
