//! Streaming TE phase/layer drop-order tests against the production `run_te_phases` orchestrator.

use std::cell::Cell;
use std::rc::Rc;

use super::config::TeLoadEvent;
use super::stream::{run_te_phases, TePhaseCallbacks};
use crate::error::{Error, Result};

type ProbeRunResult = (
    Result<()>,
    Vec<TeLoadEvent>,
    Rc<Cell<usize>>,
    Rc<Cell<usize>>,
);

struct Guard {
    live: Rc<Cell<usize>>,
}

impl Guard {
    fn new(live: &Rc<Cell<usize>>) -> Self {
        live.set(live.get() + 1);
        Self {
            live: Rc::clone(live),
        }
    }
}

impl Drop for Guard {
    fn drop(&mut self) {
        self.live.set(self.live.get().saturating_sub(1));
    }
}

struct VGuard {
    live: Rc<Cell<usize>>,
    flag: Rc<Cell<bool>>,
}

impl Drop for VGuard {
    fn drop(&mut self) {
        self.live.set(self.live.get().saturating_sub(1));
        self.flag.set(true);
    }
}

fn run_probe(fail_at: Option<usize>) -> ProbeRunResult {
    let num_layers = 36usize;
    let mut events = Vec::new();
    let live_vision = Rc::new(Cell::new(0usize));
    let live_layers = Rc::new(Cell::new(0usize));
    let vision_dropped = Rc::new(Cell::new(false));

    let lv = Rc::clone(&live_vision);
    let ll_load = Rc::clone(&live_layers);
    let ll_run = Rc::clone(&live_layers);
    let vd_flag = Rc::clone(&vision_dropped);

    let cb = TePhaseCallbacks {
        load_vision: Box::new(move |_| {
            lv.set(lv.get() + 1);
            Ok(VGuard {
                live: lv,
                flag: vd_flag,
            })
        }),
        run_vision: Box::new(|v: VGuard, _| {
            assert_eq!(v.live.get(), 1);
            drop(v);
            Ok(())
        }),
        prepare_embeddings: Box::new(|_| Ok(())),
        load_layer: Box::new(move |_i, _| {
            assert!(vision_dropped.get(), "vision dropped before layers");
            Ok(Guard::new(&ll_load))
        }),
        run_layer: Box::new(move |i, g, _| {
            if i == fail_at.unwrap_or(usize::MAX) {
                return Err(Error::Cancelled);
            }
            drop(g);
            assert_eq!(ll_run.get(), 0, "layer dropped before LayerDrop event");
            Ok(())
        }),
    };

    let res = run_te_phases(num_layers, true, &mut |e| events.push(e), &mut (), cb);
    (res, events, live_vision, live_layers)
}

#[test]
fn te_stream_phases_exact_74_events_and_zero_overlap() -> Result<()> {
    let (res, events, live_vision, live_layers) = run_probe(None);
    res?;
    assert_eq!(events.len(), 74);
    let mut expected = vec![TeLoadEvent::VisionLoad, TeLoadEvent::VisionDrop];
    for i in 0..36 {
        expected.push(TeLoadEvent::LayerLoad(i));
        expected.push(TeLoadEvent::LayerDrop(i));
    }
    assert_eq!(events, expected);
    assert_eq!(live_vision.get(), 0);
    assert_eq!(live_layers.get(), 0);
    Ok(())
}

#[test]
fn te_stream_phases_raii_cleanup_on_error_at_layer_7() -> Result<()> {
    let (res, events, live_vision, live_layers) = run_probe(Some(7));
    assert!(matches!(res, Err(Error::Cancelled)), "got {res:?}");
    assert_eq!(live_vision.get(), 0);
    assert_eq!(live_layers.get(), 0, "layer 7 weights freed on Err unwind");
    assert!(events.contains(&TeLoadEvent::LayerLoad(7)));
    assert!(!events.contains(&TeLoadEvent::LayerLoad(8)));
    Ok(())
}

#[test]
fn te_stream_no_vision_skips_vision_load_and_events() -> Result<()> {
    let vision_called = Cell::new(false);
    let mut events = Vec::new();
    let cb = TePhaseCallbacks {
        load_vision: Box::new(|_: &mut ()| {
            vision_called.set(true);
            Ok(0usize)
        }),
        run_vision: Box::new(|_, _| Ok(())),
        prepare_embeddings: Box::new(|_| Ok(())),
        load_layer: Box::new(|i, _| Ok(i)),
        run_layer: Box::new(|i, v, _| {
            assert_eq!(v, i);
            Ok(())
        }),
    };
    run_te_phases(4, false, &mut |e| events.push(e), &mut (), cb)?;
    assert!(!vision_called.get(), "vision loader must not run for T2I");
    let mut expected = Vec::new();
    for i in 0..4 {
        expected.push(TeLoadEvent::LayerLoad(i));
        expected.push(TeLoadEvent::LayerDrop(i));
    }
    assert_eq!(events, expected);
    Ok(())
}
