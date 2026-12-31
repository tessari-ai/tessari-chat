//! Memory budgets, component residency and execution phase planning.

pub mod budget;
pub mod phase;
pub mod residency;

pub use budget::MemoryBudget;
pub use phase::{plan_phases, PhasePlan, PhaseStep, PlanStage, WarmPolicy};
pub use residency::{ComponentKind, ComponentSpec};

#[cfg(test)]
mod test_phase;
