//! Memory budget value object (total pool minus OS/app reserve).

use crate::error::Result;

/// Non-negative memory budget after subtracting a reserve for OS and host app.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryBudget {
    pub total_bytes: u64,
    pub reserve_bytes: u64,
    pub usable_bytes: u64,
}

impl MemoryBudget {
    pub fn from_total_and_reserve(total_bytes: u64, reserve_bytes: u64) -> Result<Self> {
        Ok(Self {
            total_bytes,
            reserve_bytes,
            usable_bytes: total_bytes.saturating_sub(reserve_bytes),
        })
    }

    /// Check whether `footprint` fits within usable budget.
    pub fn fits(&self, footprint: u64) -> bool {
        footprint <= self.usable_bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_subtracts_reserve_and_fits_inclusively() {
        let b = MemoryBudget::from_total_and_reserve(100, 20).unwrap();
        assert_eq!(b.usable_bytes, 80);
        assert!(b.fits(80));
        assert!(!b.fits(81));
        let clamped = MemoryBudget::from_total_and_reserve(10, 50).unwrap();
        assert_eq!(
            clamped.usable_bytes, 0,
            "reserve larger than total yields 0, never underflow"
        );
    }
}
