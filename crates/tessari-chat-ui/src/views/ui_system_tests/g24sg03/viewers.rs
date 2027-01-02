//! T-08 window test: explorer opens code/image/video/audio with info below and actions.

use super::{draw_now, mount_root, seed_workspace_files, try_click, TempFixture};
use crate::views::workspace_panel::explorer::entry_selector;
use gpui::TestAppContext;

#[gpui::test]
fn workspace_explorer_opens_code_image_video_audio_with_info_below_and_actions(
    cx: &mut TestAppContext,
) {
    let fx = TempFixture::new("viewers");
    seed_workspace_files(&fx.path);
    let exp_out = TempFixture::new("exports");

    let (_store, view, vtc) = mount_root(cx);
    view.update(vtc, |v, cx| {
        v.preview_open = true;
        v.workspace_panel.root_override = Some(fx.path.clone());
        v.workspace_panel.export_dir = Some(exp_out.path.clone());
        v.workspace_panel.tab = crate::views::workspace_panel::model::WorkspaceTab::Files;
        cx.notify();
    });
    for _ in 0..3 {
        vtc.run_until_parked();
    }
    draw_now(vtc);

    assert!(
        vtc.debug_bounds("workspace-files-pane").is_some(),
        "workspace files pane must be visible inside right panel"
    );
    assert!(
        vtc.debug_bounds("workspace-explorer").is_some(),
        "workspace explorer list must render in right panel"
    );

    for rel in ["main.rs", "app.py", "notes.md"] {
        let sel = entry_selector(rel);
        assert!(
            try_click(vtc, &sel),
            "explorer entry {rel} clickable via selector {sel}"
        );
        let cv = vtc.debug_bounds("ws-code-view");
        assert!(
            cv.is_some(),
            "clicking {rel} renders code viewer ws-code-view"
        );
        let got_name = view.read_with(vtc, |v, _| {
            v.workspace_panel
                .selected_path
                .as_ref()
                .and_then(|p| p.file_name())
                .and_then(|s| s.to_str())
                .map(str::to_string)
        });
        assert_eq!(
            got_name.as_deref(),
            Some(rel),
            "selected_path updated to {rel}"
        );
        let info = vtc.debug_bounds("ws-file-info");
        assert!(
            info.is_some(),
            "info block ws-file-info rendered below code view for {rel}"
        );
        if let (Some(c), Some(i)) = (cv, info) {
            assert!(
                i.origin.y >= c.origin.y + c.size.height - gpui::px(2.0),
                "info block sits BELOW code viewer for {rel}"
            );
        }
        assert!(
            vtc.debug_bounds("ws-download-btn").is_some(),
            "download action present for {rel}"
        );
    }

    // PNG viewer: image + info below + zoom & download actions
    let png_sel = entry_selector("sample.png");
    assert!(try_click(vtc, &png_sel), "sample.png entry clickable");
    let img_b = vtc.debug_bounds("ws-image-view");
    assert!(img_b.is_some(), "PNG file renders ws-image-view");
    for sel in [
        "ws-zoom-in",
        "ws-zoom-out",
        "ws-zoom-reset",
        "ws-download-btn",
    ] {
        assert!(
            vtc.debug_bounds(sel).is_some(),
            "image action {sel} must render"
        );
    }
    let info_b = vtc
        .debug_bounds("ws-file-info")
        .unwrap_or_else(|| panic!("ws-file-info must exist under image"));
    if let Some(ib) = img_b {
        assert!(
            info_b.origin.y >= ib.origin.y + ib.size.height - gpui::px(2.0),
            "metadata info must be BELOW image viewer"
        );
    }
    let z0 = view.read_with(vtc, |v, _| v.workspace_panel.image_zoom);
    assert!(try_click(vtc, "ws-zoom-in"), "zoom-in button clickable");
    let z1 = view.read_with(vtc, |v, _| v.workspace_panel.image_zoom);
    assert!(z1 > z0, "zoom-in increases image zoom ({z0} -> {z1})");
    assert!(try_click(vtc, "ws-zoom-out"), "zoom-out button clickable");
    let z2 = view.read_with(vtc, |v, _| v.workspace_panel.image_zoom);
    assert!(z2 < z1, "zoom-out decreases image zoom ({z1} -> {z2})");

    assert!(
        try_click(vtc, "ws-download-btn"),
        "download button clickable for PNG"
    );
    let exported_png = exp_out.path.join("sample.png");
    assert!(
        exported_png.is_file(),
        "Download action exports file copy to export dir"
    );
    assert_eq!(
        std::fs::read(&exported_png).expect("read exported png"),
        std::fs::read(fx.path.join("sample.png")).expect("read source png"),
        "exported PNG bytes equal original file bytes"
    );

    // MP4 video player: controls + info below
    let mp4_sel = entry_selector("clip.mp4");
    assert!(try_click(vtc, &mp4_sel), "clip.mp4 entry clickable");
    let vb = vtc.debug_bounds("ws-video-player");
    assert!(
        vb.is_some(),
        "MP4 renders video player surface ws-video-player"
    );
    for sel in [
        "ws-player-play",
        "ws-player-back",
        "ws-player-fwd",
        "ws-download-btn",
    ] {
        assert!(
            vtc.debug_bounds(sel).is_some(),
            "video control {sel} rendered"
        );
    }
    let vinfo = vtc.debug_bounds("ws-file-info");
    assert!(vinfo.is_some(), "video info below rendered");
    if let (Some(vv), Some(vi)) = (vb, vinfo) {
        assert!(
            vi.origin.y >= vv.origin.y + vv.size.height - gpui::px(2.0),
            "video info below player surface"
        );
    }
    let p0 = view.read_with(vtc, |v, _| v.workspace_panel.player.playing);
    assert!(
        try_click(vtc, "ws-player-play"),
        "video play button clickable"
    );
    assert_ne!(
        view.read_with(vtc, |v, _| v.workspace_panel.player.playing),
        p0,
        "clicking video play toggles player state"
    );

    // Audio player: embedded controls + info below + download
    let wav_sel = entry_selector("sound.wav");
    assert!(try_click(vtc, &wav_sel), "sound.wav entry clickable");
    let ab = vtc.debug_bounds("ws-audio-player");
    assert!(ab.is_some(), "audio renders player ws-audio-player");
    assert!(
        vtc.debug_bounds("ws-player-play").is_some(),
        "audio play control rendered"
    );
    assert!(
        vtc.debug_bounds("ws-download-btn").is_some(),
        "audio download control rendered"
    );
    let ainfo = vtc.debug_bounds("ws-file-info");
    assert!(ainfo.is_some(), "audio info rendered");
    if let (Some(aa), Some(ai)) = (ab, ainfo) {
        assert!(
            ai.origin.y >= aa.origin.y + aa.size.height - gpui::px(2.0),
            "audio info below audio player"
        );
    }
    assert!(
        try_click(vtc, "ws-player-play"),
        "audio play button clickable"
    );
    assert!(
        view.read_with(vtc, |v, _| v.workspace_panel.player.playing),
        "audio play button starts player state"
    );
}
