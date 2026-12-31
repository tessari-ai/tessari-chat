//! Photoshoot auto-shot rotation (20 varied shots) and composition rule rotation (10 rules).

use super::data;

/// Shot text for 0-based slot (`PHOTOSHOOT_SHOTS[index % 20]`).
pub fn shot_for_slot(index: usize) -> &'static str {
    let len = data::PHOTOSHOOT_SHOTS.len();
    data::PHOTOSHOOT_SHOTS
        .get(index % len)
        .copied()
        .unwrap_or("")
}

/// Strict composition rule for 0-based slot (`COMPOSITION_RULES[index % 10]`).
pub fn composition_rule_for_slot(index: usize) -> &'static str {
    let len = data::COMPOSITION_RULES.len();
    data::COMPOSITION_RULES
        .get(index % len)
        .copied()
        .unwrap_or("")
}
