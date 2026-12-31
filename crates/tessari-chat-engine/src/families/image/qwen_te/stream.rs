//! Ownership-enforced phase-separated streaming TE orchestration (`vision -> drop -> layers drop-each`).

use super::config::TeLoadEvent;
use crate::error::Result;

type LoadVisionFn<'a, C, V> = dyn FnOnce(&mut C) -> Result<V> + 'a;
type RunVisionFn<'a, C, V> = dyn FnOnce(V, &mut C) -> Result<()> + 'a;
type PrepareEmbeddingsFn<'a, C> = dyn FnOnce(&mut C) -> Result<()> + 'a;
type LoadLayerFn<'a, C, L> = dyn FnMut(usize, &mut C) -> Result<L> + 'a;
type RunLayerFn<'a, C, L> = dyn FnMut(usize, L, &mut C) -> Result<()> + 'a;

/// Typed closure bundle for the 5 TE streaming phases (keeps `run_te_phases` argument count small).
pub(crate) struct TePhaseCallbacks<'a, C, V, L> {
    pub(crate) load_vision: Box<LoadVisionFn<'a, C, V>>,
    pub(crate) run_vision: Box<RunVisionFn<'a, C, V>>,
    pub(crate) prepare_embeddings: Box<PrepareEmbeddingsFn<'a, C>>,
    pub(crate) load_layer: Box<LoadLayerFn<'a, C, L>>,
    pub(crate) run_layer: Box<RunLayerFn<'a, C, L>>,
}

/// Run TE phases with type-level drop guarantees:
/// - when `has_vision` is true, `V` moves into `run_vision` returning `()`, so vision drops before
///   `VisionDrop` is emitted and before `load_layer(0)` runs; when false, vision is never loaded;
/// - each `L` moves into `run_layer` returning `()`, so layer weights drop before `LayerDrop(i)` is
///   emitted and before `load_layer(i + 1)` loads the next layer (also via RAII on `Err` unwind).
pub(crate) fn run_te_phases<C, V, L>(
    num_layers: usize,
    has_vision: bool,
    on_event: &mut dyn FnMut(TeLoadEvent),
    ctx: &mut C,
    mut cb: TePhaseCallbacks<'_, C, V, L>,
) -> Result<()> {
    if has_vision {
        let vision = (cb.load_vision)(ctx)?;
        on_event(TeLoadEvent::VisionLoad);
        (cb.run_vision)(vision, ctx)?;
        on_event(TeLoadEvent::VisionDrop);
    }

    (cb.prepare_embeddings)(ctx)?;

    for i in 0..num_layers {
        let layer = (cb.load_layer)(i, ctx)?;
        on_event(TeLoadEvent::LayerLoad(i));
        (cb.run_layer)(i, layer, ctx)?;
        on_event(TeLoadEvent::LayerDrop(i));
    }
    Ok(())
}
