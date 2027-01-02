//! Pure pointer-delta drag math tests for sidebar resize (`C18`).

use super::state::drag_width_for_pointer;

#[test]
fn sidebar_drag_pointer_math_bounds() {
    assert!(
        (drag_width_for_pointer(276.0, 400.0) - 480.0).abs() < f32::EPSILON,
        "drag pointer math must clamp +400px delta to 480"
    );
    assert!((drag_width_for_pointer(276.0, -400.0) - 220.0).abs() < f32::EPSILON);
    assert!((drag_width_for_pointer(276.0, 0.0) - 276.0).abs() < f32::EPSILON);
    assert!((drag_width_for_pointer(276.0, 80.0) - 356.0).abs() < f32::EPSILON);
    assert!((drag_width_for_pointer(480.0, 0.1) - 480.0).abs() < f32::EPSILON);
    assert!((drag_width_for_pointer(220.0, -0.1) - 220.0).abs() < f32::EPSILON);
}
