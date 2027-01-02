//! GPUI window test for `C04` attachment chip preview/type icon, uppercase badge and typed click intent.

use crate::views::workspace_panel::model::WorkspaceTab;

use super::{click_selector, draw_now, mount_chip_message};

#[gpui::test]
fn attachment_chip_shows_preview_or_type_icon_and_opens_on_click(cx: &mut gpui::TestAppContext) {
    let (view, vtc, dir, msg_id) = mount_chip_message(cx);

    let thumb_sel = format!("msg-image-thumb-{msg_id}-0");
    let tb = vtc
        .debug_bounds(Box::leak(thumb_sel.clone().into_boxed_str()))
        .unwrap_or_else(|| panic!("image thumbnail selector {thumb_sel} must render"));
    assert!(
        f32::from(tb.size.width) >= 180.0 && f32::from(tb.size.height) >= 120.0,
        "image attachment must render bounded thumbnail preview, got {}x{}",
        f32::from(tb.size.width),
        f32::from(tb.size.height)
    );

    let expected_non_images = [(1, "TXT"), (2, "PDF"), (3, "ZIP"), (4, "RS")];
    for (idx, literal_badge) in expected_non_images {
        let chip_sel = format!("msg-file-chip-{msg_id}-{idx}");
        let b = vtc
            .debug_bounds(Box::leak(chip_sel.clone().into_boxed_str()))
            .unwrap_or_else(|| {
                panic!("non-image attachment chip must render selector: {chip_sel}")
            });
        assert!(
            f32::from(b.size.height) >= 24.0,
            "non-image chip must meet WCAG 24px minimum target height: {} for {chip_sel}",
            f32::from(b.size.height)
        );
        let icon_sel = format!("{chip_sel}-icon");
        let ib = vtc
            .debug_bounds(Box::leak(icon_sel.clone().into_boxed_str()))
            .unwrap_or_else(|| panic!("non-image chip must render SVG icon selector: {icon_sel}"));
        assert!(
            f32::from(ib.size.width) > 0.0 && f32::from(ib.size.height) > 0.0,
            "non-image chip icon must have non-zero visible box: {icon_sel}"
        );
        let badge_sel = format!("{chip_sel}-badge");
        let bb = vtc
            .debug_bounds(Box::leak(badge_sel.clone().into_boxed_str()))
            .unwrap_or_else(|| {
                panic!("non-image chip must render extension badge selector: {badge_sel}")
            });
        assert!(
            f32::from(bb.size.width) > 0.0 && f32::from(bb.size.height) > 0.0,
            "non-image chip extension badge must have visible bounds: {badge_sel} expected {literal_badge}"
        );
    }

    vtc.simulate_accessibility_activation();
    vtc.run_until_parked();
    draw_now(vtc);
    draw_now(vtc);
    assert!(vtc.update(|w, _| w.is_a11y_active()));
    let tree_json = vtc.update(|w, _| w.debug_a11y_tree_json().unwrap_or_default());
    let names = [
        (1, "TXT", "notes.txt"),
        (2, "PDF", "doc.pdf"),
        (3, "ZIP", "bundle.zip"),
        (4, "RS", "main.rs"),
    ];
    for (_, literal_badge, file_name) in names {
        let needle = format!("Open attachment {literal_badge}: {file_name}");
        assert!(
            tree_json.contains(&needle),
            "chip a11y label must contain pinned uppercase extension badge {literal_badge}: {needle}"
        );
    }

    draw_now(vtc);
    draw_now(vtc);
    let pdf_path = dir.join("doc.pdf");
    let pdf_chip_sel = format!("msg-file-chip-{msg_id}-2");
    assert!(
        click_selector(vtc, &pdf_chip_sel),
        "non-image chip {pdf_chip_sel} must be clickable to emit typed open intent"
    );
    let (intent_after_pdf, sel_after_pdf, open_after_pdf, tab_after_pdf, collapsed_after_pdf) =
        view.read_with(vtc, |v, _| {
            (
                v.last_attachment_open_intent.clone(),
                v.workspace_panel.selected_path.clone(),
                v.preview_open,
                v.workspace_panel.tab,
                v.state.collapsed_messages.contains(&msg_id),
            )
        });
    let got_pdf =
        intent_after_pdf.expect("click on non-image chip must record Some AttachmentOpenIntent");
    assert_eq!(
        got_pdf.path, pdf_path,
        "typed open-file intent path must equal clicked attachment PathBuf without shell string"
    );
    assert_eq!(
        got_pdf.badge, "PDF",
        "typed intent badge for pdf must be literal uppercase PDF"
    );
    assert!(
        !got_pdf.is_image,
        "typed intent for pdf must have is_image=false"
    );
    assert_eq!(
        sel_after_pdf,
        Some(pdf_path.clone()),
        "non-image chip click must select opened file in workspace panel"
    );
    assert!(
        open_after_pdf && tab_after_pdf == WorkspaceTab::Files,
        "non-image click must open right Files viewer on clicked file"
    );
    assert!(
        !collapsed_after_pdf,
        "chip click must not collapse message bubble"
    );

    let zip_path = dir.join("bundle.zip");
    let zip_chip_sel = format!("msg-file-chip-{msg_id}-3");
    assert!(
        click_selector(vtc, &zip_chip_sel),
        "zip chip must be clickable"
    );
    let intent_zip = view
        .read_with(vtc, |v, _| v.last_attachment_open_intent.clone())
        .expect("zip click intent Some");
    assert_eq!(
        intent_zip.path, zip_path,
        "second non-image click updates typed intent path"
    );
    assert_eq!(
        intent_zip.badge, "ZIP",
        "zip typed intent badge must be uppercase ZIP"
    );

    let png_path = dir.join("pic.png");
    assert!(
        click_selector(vtc, &thumb_sel),
        "image thumbnail must be clickable"
    );
    let (img_intent, enlarged) = view.read_with(vtc, |v, _| {
        (
            v.last_attachment_open_intent.clone(),
            v.enlarged_image.clone(),
        )
    });
    let got_img = img_intent.expect("image click must record typed AttachmentOpenIntent");
    assert_eq!(
        got_img.path, png_path,
        "image typed open intent path must equal image PathBuf"
    );
    assert_eq!(
        got_img.badge, "PNG",
        "image typed intent badge must be uppercase PNG"
    );
    assert!(got_img.is_image, "image typed intent is_image must be true");
    assert_eq!(
        enlarged,
        Some(png_path.to_string_lossy().into_owned()),
        "image click must still open in-app lightbox path"
    );
    assert!(
        !view.read_with(vtc, |v, _| v.state.collapsed_messages.contains(&msg_id)),
        "image chip click must not collapse message bubble"
    );
    view.update(vtc, |v, cx| {
        v.close_image_preview(cx);
    });
    draw_now(vtc);

    // Composer staged chips render type icon/badge and open via typed intent without removing staged item.
    let notes_path = dir.join("notes.txt");
    view.update(vtc, |v, _| {
        v.state.draft_attachments = vec![
            notes_path.to_string_lossy().into_owned(),
            pdf_path.to_string_lossy().into_owned(),
        ];
    });
    vtc.run_until_parked();
    draw_now(vtc);
    draw_now(vtc);
    let draft_chip_sel = "draft-attachment-chip-0";
    let db = vtc.debug_bounds(draft_chip_sel).unwrap_or_else(|| {
        panic!("composer staged attachment chip selector must render: {draft_chip_sel}")
    });
    assert!(
        f32::from(db.size.width) > 0.0 && f32::from(db.size.height) >= 24.0,
        "composer chip visible bounds"
    );
    assert!(
        click_selector(vtc, draft_chip_sel),
        "composer staged chip must be clickable"
    );
    let (draft_intent, draft_len) = view.read_with(vtc, |v, _| {
        (
            v.last_attachment_open_intent.clone(),
            v.state.draft_attachments.len(),
        )
    });
    let got_draft = draft_intent.expect("composer chip click records typed intent");
    assert_eq!(
        got_draft.path, notes_path,
        "composer chip typed intent path must equal staged file PathBuf"
    );
    assert_eq!(
        got_draft.badge, "TXT",
        "composer txt chip intent badge must be TXT"
    );
    assert_eq!(
        draft_len, 2,
        "opening staged chip must not remove staged attachments"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
