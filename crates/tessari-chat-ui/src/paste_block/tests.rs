//! Pure paste-block model tests (C17): thresholds N-1/N/N+1, numbering, removal, expand, byte equality.

use super::model::{
    inserted_span, PasteBlockModel, PASTE_CHIP_CHAR_THRESHOLD, PASTE_CHIP_LINE_THRESHOLD,
};

#[test]
fn paste_block_threshold_boundaries_chars_and_lines_n_minus_1_n_n_plus_1() {
    let chars = PASTE_CHIP_CHAR_THRESHOLD;
    assert!(
        !PasteBlockModel::is_large_paste(&"x".repeat(chars - 1)),
        "N-1 chars must stay inline"
    );
    assert!(
        PasteBlockModel::is_large_paste(&"x".repeat(chars)),
        "N chars must become chip"
    );
    assert!(
        PasteBlockModel::is_large_paste(&"x".repeat(chars + 1)),
        "N+1 chars must become chip"
    );

    let lines = PASTE_CHIP_LINE_THRESHOLD;
    let mk_lines = |n: usize| {
        (0..n)
            .map(|i| format!("l{i}"))
            .collect::<Vec<_>>()
            .join("\n")
    };
    assert!(
        !PasteBlockModel::is_large_paste(&mk_lines(lines - 1)),
        "N-1 lines short chars must stay inline"
    );
    assert!(
        PasteBlockModel::is_large_paste(&mk_lines(lines)),
        "N lines must become chip even when <2000 chars"
    );
    assert!(
        PasteBlockModel::is_large_paste(&mk_lines(lines + 1)),
        "N+1 lines must become chip"
    );

    let small = "короткая вставка 123";
    let m = PasteBlockModel::new();
    assert_eq!(
        m.expand_draft(small),
        small,
        "plain inline text unchanged by model"
    );
}

#[test]
fn paste_block_numbering_removal_expand_and_byte_exact_reconstruction() {
    let mut m = PasteBlockModel::new();
    let big1 = format!("===BLOCK_ONE===\n{}", "abcdef".repeat(400));
    let big2 = (1..=22)
        .map(|i| format!("B2-line-{i}"))
        .collect::<Vec<_>>()
        .join("\n");
    let big3 = format!("===BLOCK_THREE===\n{}", "xyz123".repeat(450));

    // Sequential insertion into mixed typed text + small paste.
    let mut draft = "Intro: ".to_string();
    let mut expected_plain = "Intro: ".to_string();

    let pos1 = draft.chars().count();
    let (d1, id1) = m.apply_insert(&draft, pos1, &big1);
    draft = d1;
    expected_plain.push_str(&big1);
    assert_eq!(id1, Some(1));
    assert!(
        draft.contains("[Вставленный текст 1]") && !draft.contains("abcdefabcdef"),
        "large paste replaced by compact token: {draft}"
    );
    assert!(
        draft.lines().count() <= 2,
        "composer stays compact (0 huge height jump)"
    );

    // Small inline paste between large blocks stays inline and creates no chip.
    let small = " [small inline] ";
    let (d_small, id_small) = m.apply_insert(&draft, draft.chars().count(), small);
    draft = d_small;
    expected_plain.push_str(small);
    assert_eq!(id_small, None);
    assert_eq!(m.blocks.len(), 1);
    assert!(draft.contains(small));

    let (d2, id2) = m.apply_insert(&draft, draft.chars().count(), &big2);
    draft = d2;
    expected_plain.push_str(&big2);
    assert_eq!(id2, Some(2));

    let (d3, id3) = m.apply_insert(&draft, draft.chars().count(), &big3);
    draft = d3;
    expected_plain.push_str(&big3);
    assert_eq!(id3, Some(3));

    assert_eq!(
        m.expand_draft(&draft).as_bytes(),
        expected_plain.as_bytes(),
        "send expands ordered inline text + paste blocks to exact original concatenated bytes"
    );
    assert_eq!(
        m.preview_text(2),
        Some(big2.as_str()),
        "preview returns full text of block 2"
    );

    // Remove block 2 of 3 via × model action: blocks 1 and 3 contents intact, k labels stable.
    let draft_after_rm = m.remove_block(2, &draft);
    let remaining_ids: Vec<u64> = m.blocks.iter().map(|b| b.id).collect();
    assert_eq!(
        remaining_ids,
        vec![1, 3],
        "block 2 removed, blocks 1 and 3 remain with stable ids"
    );
    assert_eq!(PasteBlockModel::label_for(1), "[Вставленный текст 1]");
    assert_eq!(PasteBlockModel::label_for(3), "[Вставленный текст 3]");
    assert!(
        !draft_after_rm.contains("[Вставленный текст 2]"),
        "chip 2 token removed from composer text"
    );
    assert_eq!(m.blocks[0].text, big1, "block 1 content intact");
    assert_eq!(m.blocks[1].text, big3, "block 3 content intact");
    let exp_after_rm = m.expand_draft(&draft_after_rm);
    assert!(
        exp_after_rm.contains(&big1)
            && exp_after_rm.contains(&big3)
            && !exp_after_rm.contains(&big2)
    );

    // «Вставить как текст» expand-back restores exact full block 3 inline and removes chip 3.
    let draft_expanded = m.expand_block_to_text(3, &draft_after_rm);
    assert!(
        draft_expanded.contains(&big3),
        "expand-back puts full original text back into draft inline"
    );
    assert!(
        m.blocks.iter().all(|b| b.id != 3),
        "expanded block no longer a chip"
    );
    assert!(
        !draft_expanded.contains("[Вставленный текст 3]"),
        "no leftover token for expanded block"
    );

    m.clear();
    assert!(m.blocks.is_empty());
}

#[test]
fn paste_block_inserted_span_diff_helper() {
    let (s, e) = inserted_span("abcXYZ", "abcBIGXYZ");
    assert_eq!(&"abcBIGXYZ"[s..e], "BIG");
    let (s2, e2) = inserted_span("hello ", "hello WORLD");
    assert_eq!(&"hello WORLD"[s2..e2], "WORLD");
}
