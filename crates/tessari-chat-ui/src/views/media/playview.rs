//! Audio and video playback / scrub controls and duration helpers.

use gpui::prelude::StyledImage;
use gpui::{div, px, Context, InteractiveElement, IntoElement, ObjectFit, ParentElement, Styled};
use gpui_component::{h_flex, v_flex};

use super::gallery::{is_regular_file, thumb_path_for};
use super::manifest::GalleryItem;
use super::menus::action_button;
use super::messages::MediaMsg;
use super::model::MediaStudioModel;
use crate::theme::Theme;
use crate::views::RootView;

pub fn max_scrub_ms(duration_sec: f64) -> u32 {
    if !duration_sec.is_finite() || duration_sec <= 0.0 {
        return 0;
    }
    let ms = (duration_sec * 1000.0)
        .clamp(0.0, f64::from(u32::MAX))
        .round();
    format!("{ms:.0}").parse::<u32>().unwrap_or(u32::MAX)
}

pub(crate) fn audio_controls(
    model: &MediaStudioModel,
    item: &GalleryItem,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    let playing = model.audio_playing_id.as_deref() == Some(item.id.as_str());
    let sr = item
        .sample_rate
        .map(|r| format!("{r} Hz"))
        .unwrap_or_else(|| "sample rate not recorded".to_string());
    let ch = item
        .channels
        .map(|c| format!("{c} ch"))
        .unwrap_or_else(|| "channels not recorded".to_string());
    v_flex()
        .w_full()
        .gap(px(8.0))
        .child(
            div()
                .id("media-audio-meta")
                .debug_selector(|| "media-audio-meta".to_string())
                .text_xs()
                .text_color(theme.colors.text_secondary)
                .child(format!("Duration {:.2}s · {sr} · {ch}", item.duration_sec)),
        )
        .child(
            h_flex()
                .w_full()
                .flex_wrap()
                .gap(px(8.0))
                .child(action_button(
                    "media-audio-play",
                    if playing { "Stop" } else { "Play" },
                    playing,
                    false,
                    theme,
                    {
                        let id = item.id.clone();
                        move |this, window, cx| {
                            this.dispatch_media(
                                MediaMsg::AudioPlayTogglePressed {
                                    item_id: id.clone(),
                                },
                                window,
                                cx,
                            );
                        }
                    },
                    cx,
                ))
                .child(action_button(
                    "media-audio-loop",
                    "Loop",
                    model.audio_loop,
                    true,
                    theme,
                    |this, window, cx| {
                        let next = !this.media.model.audio_loop;
                        this.dispatch_media(MediaMsg::AudioLoopToggled(next), window, cx);
                    },
                    cx,
                )),
        )
        .into_any_element()
}

pub(crate) fn video_controls(
    model: &MediaStudioModel,
    item: &GalleryItem,
    theme: &Theme,
    cx: &mut Context<RootView>,
) -> gpui::AnyElement {
    let max_ms = max_scrub_ms(item.duration_sec);
    let cur_ms = model.video_scrub_ms.min(max_ms);
    let mut poster_box = div()
        .id("media-video-poster")
        .debug_selector(|| "media-video-poster".to_string())
        .w_full()
        .h(px(220.0))
        .rounded(px(theme.radius_interactive))
        .bg(theme.colors.surface_base)
        .flex()
        .items_center()
        .justify_center();
    let fb = thumb_path_for(item);
    let poster = item
        .poster_path
        .as_ref()
        .filter(|p| is_regular_file(p))
        .or(fb.as_ref());
    if let Some(p) = poster {
        poster_box = poster_box.child(
            gpui::img(gpui::ImageSource::from(p.clone()))
                .w_full()
                .h_full()
                .object_fit(ObjectFit::Contain),
        );
    } else {
        poster_box = poster_box.child(
            div()
                .text_sm()
                .text_color(theme.colors.text_secondary)
                .child("Video poster pending"),
        );
    }

    let id_back = item.id.clone();
    let id_fwd = item.id.clone();
    let back_ms = cur_ms.saturating_sub(500);
    let fwd_ms = cur_ms.saturating_add(500).min(max_ms);
    v_flex()
        .w_full()
        .gap(px(8.0))
        .child(poster_box)
        .child(
            h_flex()
                .w_full()
                .flex_wrap()
                .items_center()
                .gap(px(8.0))
                .child(action_button(
                    "media-scrub-back",
                    "-0.5s",
                    false,
                    false,
                    theme,
                    move |this, window, cx| {
                        this.dispatch_media(
                            MediaMsg::VideoScrubChanged {
                                item_id: id_back.clone(),
                                seconds_milli: back_ms,
                            },
                            window,
                            cx,
                        );
                    },
                    cx,
                ))
                .child(
                    div()
                        .id("media-video-time")
                        .debug_selector(|| "media-video-time".to_string())
                        .text_xs()
                        .text_color(theme.colors.text_secondary)
                        .child(format!("{cur_ms} ms")),
                )
                .child(action_button(
                    "media-scrub-fwd",
                    "+0.5s",
                    false,
                    false,
                    theme,
                    move |this, window, cx| {
                        this.dispatch_media(
                            MediaMsg::VideoScrubChanged {
                                item_id: id_fwd.clone(),
                                seconds_milli: fwd_ms,
                            },
                            window,
                            cx,
                        );
                    },
                    cx,
                ))
                .child(action_button(
                    "media-play-external",
                    "Play externally",
                    false,
                    false,
                    theme,
                    {
                        let id = item.id.clone();
                        move |this, window, cx| {
                            this.dispatch_media(
                                MediaMsg::PlayVideoExternalPressed {
                                    item_id: id.clone(),
                                },
                                window,
                                cx,
                            );
                        }
                    },
                    cx,
                )),
        )
        .into_any_element()
}
