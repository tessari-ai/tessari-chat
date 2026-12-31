//! Declarative UI control descriptors so forms render from model metadata.

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ControlGroup {
    Prompt,
    Shape,
    Sampling,
    Voice,
    Music,
    Advanced,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnumOption {
    pub value: String,
    pub label: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InputRole {
    SourceImage,
    ReferenceImage,
    SourceVideo,
    ReferenceAudio,
}

/// Typed control kinds covering numeric sliders, enum choices, text and media inputs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ControlType {
    Text {
        default: String,
        max_len: u32,
        multiline: bool,
    },
    IntRange {
        default: i64,
        min: i64,
        max: i64,
        step: i64,
    },
    FloatRange {
        default: f64,
        min: f64,
        max: f64,
        step: f64,
    },
    Choice {
        default: String,
        options: Vec<EnumOption>,
    },
    Toggle {
        default: bool,
    },
    FileInput {
        role: InputRole,
        min_count: u32,
        max_count: u32,
    },
}

impl ControlType {
    /// Validate internal consistency of defaults, ranges and option lists.
    pub fn validate(&self) -> Result<()> {
        use std::collections::BTreeSet;
        match self {
            Self::Text {
                default, max_len, ..
            } => {
                if *max_len == 0 {
                    return Err(Error::validation("text max_len must be positive"));
                }
                let max_chars = usize::try_from(*max_len)
                    .map_err(|_| Error::validation("max_len out of range"))?;
                if default.chars().count() > max_chars {
                    return Err(Error::validation("text default exceeds max_len"));
                }
            }
            Self::IntRange {
                default,
                min,
                max,
                step,
            } => {
                if min > max || *step <= 0 || default < min || default > max {
                    return Err(Error::validation(
                        "int range bounds, step or default invalid",
                    ));
                }
            }
            Self::FloatRange {
                default,
                min,
                max,
                step,
            } => {
                let finite =
                    default.is_finite() && min.is_finite() && max.is_finite() && step.is_finite();
                if !finite || min > max || *step <= 0.0 || default < min || default > max {
                    return Err(Error::validation(
                        "float range bounds, step or default invalid",
                    ));
                }
            }
            Self::Choice { default, options } => {
                if options.is_empty() {
                    return Err(Error::validation("choice options must not be empty"));
                }
                let mut seen = BTreeSet::new();
                for opt in options {
                    if opt.value.is_empty() || !seen.insert(&opt.value) {
                        return Err(Error::validation(
                            "choice option values must be non-empty and unique",
                        ));
                    }
                }
                if !seen.contains(default) {
                    return Err(Error::validation(
                        "choice default must be one of option values",
                    ));
                }
            }
            Self::Toggle { .. } => {}
            Self::FileInput {
                min_count,
                max_count,
                ..
            } => {
                if min_count > max_count {
                    return Err(Error::validation(
                        "file input min_count must not exceed max_count",
                    ));
                }
            }
        }
        Ok(())
    }
}

/// One labelled control with stable field key and UI group.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ControlSpec {
    pub key: String,
    pub label: String,
    pub group: ControlGroup,
    pub control: ControlType,
}

impl ControlSpec {
    pub fn validate(&self) -> Result<()> {
        if self.key.trim().is_empty() || self.label.trim().is_empty() {
            return Err(Error::validation("control key and label must not be empty"));
        }
        self.control.validate()
    }
}
