//! Backend capability descriptors derived from compute device and hardware limits.

use candle_core::Device;

use crate::device::{device_kind, DeviceKind};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendKind {
    Metal,
    Cpu,
    Other,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BackendCaps {
    pub kind: BackendKind,
    pub preferred_bf16_compute: bool,
    pub gpu_quantized_matmul: bool,
    pub working_set_ceiling_bytes: Option<u64>,
}

/// Report capabilities of a candle device; GPU quantized matmul and preferred BF16 are Metal features here.
pub fn caps_for_device(device: &Device, working_set_ceiling_bytes: Option<u64>) -> BackendCaps {
    match device_kind(device) {
        DeviceKind::Metal => BackendCaps {
            kind: BackendKind::Metal,
            preferred_bf16_compute: true,
            gpu_quantized_matmul: true,
            working_set_ceiling_bytes,
        },
        DeviceKind::Cpu => BackendCaps {
            kind: BackendKind::Cpu,
            preferred_bf16_compute: false,
            gpu_quantized_matmul: false,
            working_set_ceiling_bytes,
        },
        DeviceKind::Other => BackendCaps {
            kind: BackendKind::Other,
            preferred_bf16_compute: false,
            gpu_quantized_matmul: false,
            working_set_ceiling_bytes,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_caps_report_bf16_and_quant_matmul_with_ceiling_passthrough() {
        let dev = crate::device::metal_device(0).expect("metal device");
        let caps = caps_for_device(&dev, Some(28_000_000_000));
        assert_eq!(caps.kind, BackendKind::Metal);
        assert!(caps.preferred_bf16_compute);
        assert!(caps.gpu_quantized_matmul);
        assert_eq!(caps.working_set_ceiling_bytes, Some(28_000_000_000));
    }

    #[test]
    fn cpu_caps_report_cpu_policy_with_ceiling_passthrough() {
        let caps = caps_for_device(&Device::Cpu, None);
        assert_eq!(caps.kind, BackendKind::Cpu);
        assert!(!caps.preferred_bf16_compute);
        assert!(!caps.gpu_quantized_matmul);
        assert_eq!(caps.working_set_ceiling_bytes, None);
        let caps2 = caps_for_device(&Device::Cpu, Some(10));
        assert_eq!(caps2.working_set_ceiling_bytes, Some(10));
    }
}
