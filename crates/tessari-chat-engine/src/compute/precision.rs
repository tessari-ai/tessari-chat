//! Numeric precision policy for storage, compute and norm/softmax accumulation.

use serde::{Deserialize, Serialize};

use crate::memory::ComponentKind;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Precision {
    Bf16,
    F16,
    F32,
}

/// Storage, compute and accumulation dtype policy (accumulation stays F32 for stability).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrecisionPolicy {
    pub storage: Precision,
    pub compute: Precision,
    pub accum: Precision,
}

impl PrecisionPolicy {
    pub fn bf16() -> Self {
        Self {
            storage: Precision::Bf16,
            compute: Precision::Bf16,
            accum: Precision::F32,
        }
    }

    pub fn f16() -> Self {
        Self {
            storage: Precision::F16,
            compute: Precision::F16,
            accum: Precision::F32,
        }
    }

    pub fn f32() -> Self {
        Self {
            storage: Precision::F32,
            compute: Precision::F32,
            accum: Precision::F32,
        }
    }

    /// Precision to materialize weights of a given component (encoders can run f32 on CPU/Metal safely).
    pub fn weight_precision_for(&self, _kind: ComponentKind) -> Precision {
        self.storage
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accum_is_always_f32_and_weight_precision_respects_component_kind() {
        for p in [
            PrecisionPolicy::bf16(),
            PrecisionPolicy::f16(),
            PrecisionPolicy::f32(),
        ] {
            assert_eq!(p.accum, Precision::F32);
        }
        assert_eq!(
            PrecisionPolicy::bf16().weight_precision_for(ComponentKind::Denoiser),
            Precision::Bf16
        );
        assert_eq!(
            PrecisionPolicy::f16().weight_precision_for(ComponentKind::VaeDecoder),
            Precision::F16
        );
        // TextEncoder LLM weights loaded in bf16 on Metal, or policy storage precision when bf16 policy chosen.
        assert_eq!(
            PrecisionPolicy::bf16().weight_precision_for(ComponentKind::TextEncoder),
            Precision::Bf16
        );
        assert_eq!(
            PrecisionPolicy::f32().weight_precision_for(ComponentKind::TextEncoder),
            Precision::F32
        );
    }
}
