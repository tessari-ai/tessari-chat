//! Compute device selection helpers (Metal primary on macOS, CPU explicit).
//!
//! Safety note: `candle` `0.11.1` `MetalDevice::new` calls `Device::all().swap_remove(ordinal)`
//! which panics on out-of-range ordinal. We check `Device::all().len()` via public safe
//! `candle-metal-kernels` API first so out-of-range requests return a typed `Error` instead.

use candle_core::Device;

use crate::error::{Error, Result};

/// Compute backend kind selected for a device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceKind {
    Metal,
    Cpu,
    Other,
}

/// Number of Metal GPU devices currently visible on the machine.
pub fn metal_device_count() -> usize {
    candle_metal_kernels::metal::Device::all().len()
}

/// Open the Metal GPU device with the given ordinal without panicking on bad ordinals.
pub fn metal_device(ordinal: usize) -> Result<Device> {
    let count = metal_device_count();
    if ordinal >= count {
        return Err(Error::validation(format!(
            "metal device ordinal {ordinal} out of range ({count} device(s) available)"
        )));
    }
    Device::new_metal(ordinal).map_err(Error::from)
}

/// CPU fallback device handle (explicit caller choice only).
pub fn cpu_device() -> Device {
    Device::Cpu
}

/// Classify a candle device into our domain backend kind.
pub fn device_kind(device: &Device) -> DeviceKind {
    match device {
        Device::Metal(_) => DeviceKind::Metal,
        Device::Cpu => DeviceKind::Cpu,
        _ => DeviceKind::Other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Tensor;

    #[test]
    fn invalid_metal_ordinal_never_panics_and_returns_validation_error() {
        let count = metal_device_count();
        let res = metal_device(count);
        assert!(
            matches!(res, Err(Error::Validation { .. })),
            "expected Validation error, got {res:?}"
        );
        let huge = metal_device(99_999);
        assert_eq!(
            huge.expect_err("huge ordinal must error").code(),
            "validation"
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_device_zero_creates_metal_and_runs_square() {
        assert!(
            metal_device_count() >= 1,
            "at least one Metal GPU expected on macOS host"
        );
        let dev = metal_device(0).expect("metal device 0 opens");
        assert_eq!(device_kind(&dev), DeviceKind::Metal);
        let t = Tensor::from_vec(vec![2.0_f32, 3.0_f32], (2,), &dev).expect("tensor on metal");
        let sq = t
            .sqr()
            .expect("square on metal")
            .to_vec1::<f32>()
            .expect("vec");
        assert_eq!(sq, vec![4.0_f32, 9.0_f32]);
        assert_eq!(device_kind(&cpu_device()), DeviceKind::Cpu);
    }
}
