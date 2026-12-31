//! Pure parser tests for `markdown_table_render` (C14: GFM Examples 198–205, fences, streaming).

use super::parser::{parse_markdown_segments, ColumnAlign, MarkdownSegment, PipeTable};

fn only_table(input: &str) -> PipeTable {
    let segs = parse_markdown_segments(input);
    assert_eq!(
        segs.len(),
        1,
        "expected exactly one Table segment, got {segs:?}"
    );
    match &segs[0] {
        MarkdownSegment::Table(t) => t.clone(),
        MarkdownSegment::Text(t) => panic!("expected Table, got Text {t:?}"),
    }
}

fn all_text(segs: &[MarkdownSegment]) -> String {
    let mut out = String::new();
    for s in segs {
        match s {
            MarkdownSegment::Text(t) => out.push_str(t),
            MarkdownSegment::Table(_) => panic!("unexpected Table in all-text segment list"),
        }
    }
    out
}

#[test]
fn markdown_table_render_gfm_198_199_alignment_and_optional_pipes() {
    // GFM Example 198
    let t1 = only_table("| foo | bar |\n| --- | --- |\n| baz | bim |\n");
    assert_eq!(t1.headers, vec!["foo", "bar"]);
    assert_eq!(t1.alignments, vec![ColumnAlign::Left, ColumnAlign::Left]);
    assert_eq!(t1.rows, vec![vec!["baz".to_string(), "bim".to_string()]]);

    // GFM Example 199: inconsistent outer pipes, alignment colons on delimiter
    let t2 = only_table("| abc | defghi |\n:-: | -----------:\nbar | baz\n");
    assert_eq!(t2.headers, vec!["abc", "defghi"]);
    assert_eq!(t2.alignments, vec![ColumnAlign::Center, ColumnAlign::Right]);
    assert_eq!(t2.rows, vec![vec!["bar".to_string(), "baz".to_string()]]);

    // remark-gfm example: `-` single hyphen delimiter + all three alignments
    let t3 = only_table("| a | b | c | d |\n| - | :- | -: | :-: |\n");
    assert_eq!(
        t3.alignments,
        vec![
            ColumnAlign::Left,
            ColumnAlign::Left,
            ColumnAlign::Right,
            ColumnAlign::Center
        ]
    );
    assert!(t3.rows.is_empty(), "Example 205 allows zero body rows");
}

#[test]
fn markdown_table_render_gfm_200_204_escaped_pipes_and_row_padding() {
    // GFM Example 200: pipes escaped inside backticks and strong spans stay in cell
    let t = only_table("| f\\|oo  |\n| ------ |\n| b `\\|` az |\n| b **\\|** im |\n");
    assert_eq!(t.headers, vec!["f|oo"]);
    assert_eq!(t.rows.len(), 2);
    assert_eq!(
        t.rows[0].len(),
        1,
        "escaped pipe in backticks must not split cell"
    );
    assert_eq!(t.rows[0][0], "b `|` az");
    assert_eq!(t.rows[1][0], "b **|** im");

    // GFM Example 204: fewer body cells padded with "", excess cells ignored
    let t2 = only_table("| abc | def |\n| --- | --- |\n| bar |\n| bar | baz | boo |\n");
    assert_eq!(t2.rows[0], vec!["bar", ""]);
    assert_eq!(t2.rows[1], vec!["bar", "baz"]);
}

#[test]
fn markdown_table_render_gfm_201_203_mismatch_and_block_breaks() {
    // GFM Example 203: header cell count != delimiter cell count -> NOT a table
    let input203 = "| abc | def |\n| --- |\n| bar |\n";
    let segs = parse_markdown_segments(input203);
    assert_eq!(
        all_text(&segs),
        input203,
        "non-table block must stay verbatim"
    );

    // GFM Example 201: blockquote start breaks the table
    let input201 = "| abc | def |\n| --- | --- |\n| bar | baz |\n> bar\n";
    let segs = parse_markdown_segments(input201);
    assert_eq!(
        segs.len(),
        2,
        "expected Table then blockquote Text, got {segs:?}"
    );
    match &segs[0] {
        MarkdownSegment::Table(t) => assert_eq!(t.rows.len(), 1),
        MarkdownSegment::Text(t) => panic!("expected table first, got {t}"),
    }
    match &segs[1] {
        MarkdownSegment::Text(t) => assert!(t.contains("> bar"), "blockquote preserved: {t}"),
        MarkdownSegment::Table(_) => panic!("expected Text blockquote"),
    }
}

#[test]
fn markdown_table_render_code_fence_negative_arm_is_lossless() {
    let fenced =
        "Intro paragraph\n\n```rust\n| a | b |\n| --- | --- |\n| 1 | 2 |\n```\n\nOutro text\n";
    let segs = parse_markdown_segments(fenced);
    assert_eq!(
        all_text(&segs),
        fenced,
        "fenced code pipes must stay verbatim text, never a table"
    );
}

#[test]
fn markdown_table_render_partial_streaming_states_keep_surrounding_text() {
    // 1) Delimiter line still streaming (no trailing newline yet) -> stays verbatim Text
    let partial_delim = "Before\n\n| Metric | Value |\n| ---";
    let s1 = parse_markdown_segments(partial_delim);
    assert_eq!(
        all_text(&s1),
        partial_delim,
        "incomplete delimiter must not flicker into table"
    );

    // 2) Delimiter completed with newline -> table renders immediately (0 body rows)
    let s2 = parse_markdown_segments("| Metric | Value |\n| --- | --- |\n");
    assert_eq!(s2.len(), 1);
    match &s2[0] {
        MarkdownSegment::Table(t) => {
            assert_eq!(t.headers, vec!["Metric", "Value"]);
            assert!(t.rows.is_empty());
        }
        MarkdownSegment::Text(t) => panic!("complete delimiter must render table, got {t:?}"),
    }

    // 3) Streamed rows + following paragraph separated by blank line stay separate
    let streamed = "Before table\n\n| Metric | Value |\n| :--- | ---: |\n| CPU | 42% |\n\nAfter table paragraph with | pipe";
    let s3 = parse_markdown_segments(streamed);
    assert_eq!(s3.len(), 3, "expected Text + Table + Text, got {s3:?}");
    match (&s3[0], &s3[1], &s3[2]) {
        (MarkdownSegment::Text(pre), MarkdownSegment::Table(t), MarkdownSegment::Text(post)) => {
            assert!(pre.contains("Before table"), "pre paragraph kept: {pre:?}");
            assert_eq!(t.alignments, vec![ColumnAlign::Left, ColumnAlign::Right]);
            assert_eq!(t.rows, vec![vec!["CPU".to_string(), "42%".to_string()]]);
            assert!(
                post.contains("After table paragraph with | pipe"),
                "post paragraph with literal pipe kept whole: {post:?}"
            );
        }
        other => panic!("unexpected segments: {other:?}"),
    }
}
