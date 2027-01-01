//! Model family implementations, organized per modality and gated by cargo features.
//!
//! Adding a new model family requires only:
//! 1. a new subdirectory `src/families/<modality>/<family>/` implementing `FamilyPlugin`;
//! 2. one `pub mod <family>;` line in the modality's `mod.rs`;
//! 3. one entry appended to `builtin_plugins()`.
//!
//! Existing families and the registry need no behavioral edits.

use std::sync::Arc;

use crate::error::Result;
use crate::registry::{FamilyPlugin, FamilyRegistry};

#[cfg(feature = "audio")]
pub mod audio;
#[cfg(feature = "image")]
pub mod image;
#[cfg(feature = "video")]
pub mod video;

/// Built-in family plugins compiled into this build (deterministic family-id order via registry).
pub fn builtin_plugins() -> Vec<Arc<dyn FamilyPlugin>> {
    let mut plugins: Vec<Arc<dyn FamilyPlugin>> = Vec::new();
    #[cfg(feature = "image")]
    if let Ok(p) = crate::families::image::photo::Qwen21FamilyPlugin::new() {
        let plugin: Arc<dyn FamilyPlugin> = Arc::new(p);
        plugins.push(plugin);
    }
    #[cfg(feature = "audio")]
    if let Ok(p) = crate::families::audio::chatterbox::plugin::ChatterboxFamilyPlugin::new() {
        plugins.push(Arc::new(p));
    }
    #[cfg(feature = "audio")]
    if let Ok(p) = crate::families::audio::sfx::SfxFamilyPlugin::new() {
        plugins.push(Arc::new(p));
    }
    #[cfg(feature = "audio")]
    {
        use crate::families::audio::qwen3_tts::Qwen3FamilyPlugin;
        if let Ok(p) = Qwen3FamilyPlugin::custom_voice() {
            plugins.push(Arc::new(p));
        }
        if let Ok(p) = Qwen3FamilyPlugin::base() {
            plugins.push(Arc::new(p));
        }
        if let Ok(p) = Qwen3FamilyPlugin::voice_design() {
            plugins.push(Arc::new(p));
        }
    }
    plugins
}

/// Register all built-in family plugins into `registry`.
pub fn register_builtin(registry: &mut FamilyRegistry) -> Result<usize> {
    let plugins = builtin_plugins();
    let count = plugins.len();
    for plugin in plugins {
        registry.register(plugin)?;
    }
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_registration_matches_plugin_list_and_is_idempotent_free_of_duplicates() {
        let mut reg = FamilyRegistry::new();
        let n = register_builtin(&mut reg).unwrap();
        assert_eq!(n, builtin_plugins().len());
        assert_eq!(reg.len(), n);
    }
}
