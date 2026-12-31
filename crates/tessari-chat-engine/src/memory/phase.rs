//! Deterministic execution phase planner for memory-bounded model pipelines.
//!
//! Given a sequence of execution stages (each needing a set of resident components)
//! and a memory budget, produces a step list of `Load` / `Evict` / `RunStage` actions.
//! Evictions always execute before loads in the same stage. Peak resident bytes after
//! every stage's loads are tracked and never allowed to exceed budget.

use std::collections::BTreeMap;

use crate::error::{Error, Result};
use crate::progress::Stage;

use super::residency::{ComponentKind, ComponentSpec};

/// Whether components not needed by the next stage may stay loaded when RAM allows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WarmPolicy {
    EvictUnusedImmediately,
    KeepWarmIfFits,
}

/// One planned stage: human/model label, components required during it and progress stage kind.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanStage {
    pub label: String,
    pub stage: Stage,
    pub components: Vec<ComponentSpec>,
}

impl PlanStage {
    pub fn new(label: impl Into<String>, stage: Stage, components: Vec<ComponentSpec>) -> Self {
        Self {
            label: label.into(),
            stage,
            components,
        }
    }
}

/// Action in a phase execution plan; runner executes steps in listed order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PhaseStep {
    Load(ComponentSpec),
    Evict(ComponentKind),
    RunStage { label: String, stage: Stage },
}

/// Planned schedule with deterministic `peak_simultaneous_bytes` (<= budget).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhasePlan {
    pub steps: Vec<PhaseStep>,
    pub peak_simultaneous_bytes: u64,
}

fn collect_needed(items: &[ComponentSpec]) -> Result<BTreeMap<ComponentKind, u64>> {
    let mut map = BTreeMap::new();
    for item in items {
        if let Some(prev) = map.insert(item.kind, item.bytes) {
            if prev != item.bytes {
                return Err(Error::validation(
                    "conflicting byte sizes for the same component kind",
                ));
            }
        }
    }
    Ok(map)
}

fn load_map_entries(
    map: &BTreeMap<ComponentKind, u64>,
    resident: &mut BTreeMap<ComponentKind, u64>,
    steps: &mut Vec<PhaseStep>,
) {
    for (kind, bytes) in map {
        if !resident.contains_key(kind) {
            steps.push(PhaseStep::Load(ComponentSpec {
                kind: *kind,
                bytes: *bytes,
            }));
            resident.insert(*kind, *bytes);
        }
    }
}

/// Compute a deterministic load/evict/run schedule respecting `budget_bytes`.
pub fn plan_phases(budget_bytes: u64, stages: &[PlanStage], warm: WarmPolicy) -> Result<PhasePlan> {
    let mut resident: BTreeMap<ComponentKind, u64> = BTreeMap::new();
    let mut steps: Vec<PhaseStep> = Vec::new();
    let mut peak: u64 = 0;

    for stage in stages {
        let needed = collect_needed(&stage.components)?;
        let required_live = map_total_bytes(&needed)?;
        if required_live > budget_bytes {
            return Err(Error::OutOfMemory {
                detail: format!(
                    "stage '{}' requires {required_live} resident bytes but budget is {budget_bytes} bytes",
                    stage.label
                ),
            });
        }

        let mut unused: Vec<(ComponentKind, u64)> = resident
            .iter()
            .filter(|(k, _)| !needed.contains_key(k))
            .map(|(k, v)| (*k, *v))
            .collect();
        unused.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        if warm == WarmPolicy::EvictUnusedImmediately {
            for (kind, _) in &unused {
                steps.push(PhaseStep::Evict(*kind));
                resident.remove(kind);
            }
        } else {
            let extra_new = needed.iter().try_fold(0_u64, |acc, (k, v)| {
                if resident.contains_key(k) {
                    Ok(acc)
                } else {
                    acc.checked_add(*v).ok_or_else(|| Error::OutOfMemory {
                        detail: "projected phase byte sum overflow".into(),
                    })
                }
            })?;
            let mut projected = map_total_bytes(&resident)?
                .checked_add(extra_new)
                .ok_or_else(|| Error::OutOfMemory {
                    detail: "projected byte sum overflow".into(),
                })?;
            if projected > budget_bytes {
                for (kind, bytes) in &unused {
                    if projected <= budget_bytes {
                        break;
                    }
                    steps.push(PhaseStep::Evict(*kind));
                    resident.remove(kind);
                    projected =
                        projected
                            .checked_sub(*bytes)
                            .ok_or_else(|| Error::OutOfMemory {
                                detail: "phase eviction accounting underflow".into(),
                            })?;
                }
            }
        }

        load_map_entries(&needed, &mut resident, &mut steps);
        let cur = map_total_bytes(&resident)?;
        if cur > budget_bytes {
            return Err(Error::OutOfMemory {
                detail: format!(
                    "stage '{}' working set {cur} exceeds budget {budget_bytes}",
                    stage.label
                ),
            });
        }
        peak = peak.max(cur);
        steps.push(PhaseStep::RunStage {
            label: stage.label.clone(),
            stage: stage.stage,
        });
    }

    Ok(PhasePlan {
        steps,
        peak_simultaneous_bytes: peak,
    })
}

/// Helper retained for internal step math (used by planner implementation).
pub(crate) fn map_total_bytes(map: &BTreeMap<ComponentKind, u64>) -> Result<u64> {
    map.values()
        .try_fold(0_u64, |acc, v| acc.checked_add(*v))
        .ok_or_else(|| Error::validation("component byte sum overflow"))
}
