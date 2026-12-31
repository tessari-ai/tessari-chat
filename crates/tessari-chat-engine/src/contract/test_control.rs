//! Tests extracted from `contract/control.rs` to keep module files <=300 lines.

use super::*;

#[test]
fn range_controls_reject_bad_default_step_and_nonfinite_values() {
    assert!(ControlType::IntRange {
        default: 8,
        min: 1,
        max: 50,
        step: 1
    }
    .validate()
    .is_ok());
    assert!(
        ControlType::IntRange {
            default: 0,
            min: 1,
            max: 50,
            step: 1
        }
        .validate()
        .is_err(),
        "default below min"
    );
    assert!(
        ControlType::IntRange {
            default: 51,
            min: 1,
            max: 50,
            step: 1
        }
        .validate()
        .is_err(),
        "default above max"
    );
    assert!(
        ControlType::IntRange {
            default: 8,
            min: 1,
            max: 50,
            step: 0
        }
        .validate()
        .is_err(),
        "zero step"
    );
    assert!(
        ControlType::FloatRange {
            default: 1.0,
            min: 1.0,
            max: 5.0,
            step: f64::NAN
        }
        .validate()
        .is_err(),
        "NaN step"
    );
    assert!(
        ControlType::FloatRange {
            default: f64::INFINITY,
            min: 1.0,
            max: 5.0,
            step: 0.5
        }
        .validate()
        .is_err(),
        "infinite default"
    );
    assert!(
        ControlType::FloatRange {
            default: 2.0,
            min: 5.0,
            max: 1.0,
            step: 1.0
        }
        .validate()
        .is_err(),
        "min > max"
    );
}

#[test]
fn choice_text_and_file_controls_validate_contract() {
    let choice = ControlType::Choice {
        default: "vivian".into(),
        options: vec![EnumOption {
            value: "vivian".into(),
            label: "Vivian (default)".into(),
        }],
    };
    assert!(choice.validate().is_ok());
    let missing_default = ControlType::Choice {
        default: "unknown".into(),
        options: vec![EnumOption {
            value: "vivian".into(),
            label: "Vivian".into(),
        }],
    };
    assert!(missing_default.validate().is_err());
    assert!(ControlType::Choice {
        default: String::new(),
        options: vec![]
    }
    .validate()
    .is_err());

    assert!(ControlType::Text {
        default: "hi".into(),
        max_len: 0,
        multiline: false
    }
    .validate()
    .is_err());
    assert!(ControlType::Text {
        default: "long text".into(),
        max_len: 4,
        multiline: false
    }
    .validate()
    .is_err());

    assert!(ControlType::FileInput {
        role: InputRole::ReferenceImage,
        min_count: 1,
        max_count: 3
    }
    .validate()
    .is_ok());
    assert!(ControlType::FileInput {
        role: InputRole::SourceVideo,
        min_count: 3,
        max_count: 1
    }
    .validate()
    .is_err());
}

#[test]
fn control_spec_requires_nonempty_key_and_label() {
    let good = ControlSpec {
        key: "steps".into(),
        label: "Steps".into(),
        group: ControlGroup::Sampling,
        control: ControlType::IntRange {
            default: 8,
            min: 1,
            max: 50,
            step: 1,
        },
    };
    assert!(good.validate().is_ok());
    let mut bad = good;
    bad.key.clear();
    assert!(bad.validate().is_err());
}
