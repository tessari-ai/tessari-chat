//! Typed text input entities for Media Studio (created once, never per render frame).

use gpui::{AppContext, Context, Entity, Window};
use gpui_component::input::{InputEvent, InputState, TextareaState};

use super::messages::MediaMsg;
use super::model::MediaStudioModel;
use crate::views::RootView;

pub(crate) struct MediaInputs {
    pub(crate) prompt: Entity<TextareaState>,
    pub(crate) negative: Entity<TextareaState>,
    pub(crate) idea: Entity<InputState>,
    pub(crate) voice: Entity<InputState>,
    pub(crate) style: Entity<InputState>,
    pub(crate) scenes: Vec<Entity<InputState>>,
    synced_prompt: String,
    synced_negative: String,
    synced_idea: String,
    synced_voice: String,
    synced_style: String,
    synced_scenes: Vec<String>,
}

fn sub_input(
    placeholder: &str,
    window: &mut Window,
    cx: &mut Context<RootView>,
    to_msg: fn(String) -> MediaMsg,
    track: fn(&mut MediaInputs, &str),
) -> Entity<InputState> {
    let e = cx.new(|cx| InputState::new(window, cx).placeholder(placeholder.to_string()));
    cx.subscribe(&e, move |this, ent, ev: &InputEvent, cx| {
        if matches!(ev, InputEvent::Change) {
            let text = ent.read(cx).value().to_string();
            track(&mut this.media.inputs, &text);
            this.apply_media_quiet(to_msg(text), cx);
        }
    })
    .detach();
    e
}

fn sub_area(
    placeholder: &str,
    window: &mut Window,
    cx: &mut Context<RootView>,
    to_msg: fn(String) -> MediaMsg,
    track: fn(&mut MediaInputs, &str),
) -> Entity<TextareaState> {
    let e = cx.new(|cx| TextareaState::new(window, cx).placeholder(placeholder.to_string()));
    cx.subscribe(&e, move |this, ent, ev: &InputEvent, cx| {
        if matches!(ev, InputEvent::Change) {
            let text = ent.read(cx).value().to_string();
            track(&mut this.media.inputs, &text);
            this.apply_media_quiet(to_msg(text), cx);
        }
    })
    .detach();
    e
}

impl MediaInputs {
    pub(crate) fn new(window: &mut Window, cx: &mut Context<RootView>) -> Self {
        let mut scenes = Vec::with_capacity(20);
        for idx in 0..20usize {
            let ph = format!("Scene box {}", idx + 1);
            let e = cx.new(|cx| InputState::new(window, cx).placeholder(ph));
            cx.subscribe(&e, move |this, ent, ev: &InputEvent, cx| {
                if matches!(ev, InputEvent::Change) {
                    let text = ent.read(cx).value().to_string();
                    if let Some(s) = this.media.inputs.synced_scenes.get_mut(idx) {
                        *s = text.clone();
                    }
                    this.apply_media_quiet(MediaMsg::SceneBoxEdited { index: idx, text }, cx);
                }
            })
            .detach();
            scenes.push(e);
        }
        Self {
            prompt: sub_area(
                "Describe what to create",
                window,
                cx,
                MediaMsg::PromptEdited,
                |i, t| i.synced_prompt = t.to_string(),
            ),
            negative: sub_area(
                "What to avoid (optional)",
                window,
                cx,
                MediaMsg::NegativeEdited,
                |i, t| i.synced_negative = t.to_string(),
            ),
            idea: sub_input(
                "Idea for the prompt guide",
                window,
                cx,
                MediaMsg::IdeaEdited,
                |i, t| i.synced_idea = t.to_string(),
            ),
            voice: sub_input(
                "Voice preset",
                window,
                cx,
                MediaMsg::VoiceSelected,
                |i, t| i.synced_voice = t.to_string(),
            ),
            style: sub_input(
                "Style, lens or film stock",
                window,
                cx,
                MediaMsg::StyleEdited,
                |i, t| i.synced_style = t.to_string(),
            ),
            scenes,
            synced_prompt: String::new(),
            synced_negative: String::new(),
            synced_idea: String::new(),
            synced_voice: String::new(),
            synced_style: String::new(),
            synced_scenes: vec![String::new(); 20],
        }
    }
}

fn sync_area_tracked(
    e: &Entity<TextareaState>,
    want: &str,
    synced: &mut String,
    window: &mut Window,
    cx: &mut Context<RootView>,
) {
    if synced.as_str() != want {
        if e.read(cx).value().as_ref() != want {
            e.update(cx, |s, cx| s.set_value(want.to_string(), window, cx));
        }
        *synced = want.to_string();
    }
}

fn sync_line_tracked(
    e: &Entity<InputState>,
    want: &str,
    synced: &mut String,
    window: &mut Window,
    cx: &mut Context<RootView>,
) {
    if synced.as_str() != want {
        if e.read(cx).value().as_ref() != want {
            e.update(cx, |s, cx| s.set_value(want.to_string(), window, cx));
        }
        *synced = want.to_string();
    }
}

pub(crate) fn sync_media_inputs(
    inputs: &mut MediaInputs,
    model: &MediaStudioModel,
    window: &mut Window,
    cx: &mut Context<RootView>,
) {
    let prompt = model.draft().prompt.as_str();
    let neg = model.draft().negative_prompt.as_str();
    let idea = model.idea.as_str();
    let voice = model.draft().voice.as_str();
    let style = model.draft().style.as_str();
    let scene_snapshot: Vec<String> = model.draft().scenes.clone();
    sync_area_tracked(
        &inputs.prompt,
        prompt,
        &mut inputs.synced_prompt,
        window,
        cx,
    );
    sync_area_tracked(
        &inputs.negative,
        neg,
        &mut inputs.synced_negative,
        window,
        cx,
    );
    sync_line_tracked(&inputs.idea, idea, &mut inputs.synced_idea, window, cx);
    sync_line_tracked(&inputs.voice, voice, &mut inputs.synced_voice, window, cx);
    sync_line_tracked(&inputs.style, style, &mut inputs.synced_style, window, cx);
    for idx in 0..inputs.scenes.len() {
        let want = scene_snapshot.get(idx).map(String::as_str).unwrap_or("");
        if let Some((ent, s)) = inputs
            .scenes
            .get(idx)
            .zip(inputs.synced_scenes.get_mut(idx))
        {
            sync_line_tracked(ent, want, s, window, cx);
        }
    }
}
