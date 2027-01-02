//! Pure unit tests for `AnsiScreen` parser and grid.

use super::ansi::AnsiScreen;

#[test]
fn terminal_ansi_screen_handles_cr_overwrite_sgr_colors_utf8_split_and_scrollback() {
    let mut s = AnsiScreen::new(40, 5);
    s.feed(b"hello");
    s.feed(b"\rhi");
    let p1 = s.plain_text();
    let first_line = p1.lines().next().unwrap_or("").trim_end().to_string();
    assert_eq!(
        first_line, "hillo",
        "carriage return must overwrite from column 0 (`hi` over `hello` => `hillo`), not append"
    );

    let mut c = AnsiScreen::new(40, 5);
    c.feed(b"\x1b[31mred\x1b[0m plain");
    let styled = c.styled_lines();
    let flat: Vec<_> = styled.into_iter().flatten().collect();
    let red_span = flat.iter().find(|sp| sp.0.contains("red"));
    let plain_span = flat.iter().find(|sp| sp.0.contains("plain"));
    assert!(
        red_span.is_some_and(|sp| sp.1 == Some(31)),
        "SGR 31 text `red` must carry fg code Some(31), got spans: {flat:?}"
    );
    assert!(
        plain_span.is_some_and(|sp| sp.1.is_none()),
        "SGR 0 reset must clear fg back to None on `plain`, got spans: {flat:?}"
    );

    let mut u = AnsiScreen::new(40, 5);
    let euro = "€".as_bytes();
    u.feed(&euro[..2]);
    let mid = u.plain_text();
    assert!(
        !mid.contains('€') && !mid.contains('\u{FFFD}'),
        "partial UTF-8 sequence must be held until next feed, never emit replacement char: {mid:?}"
    );
    u.feed(&euro[2..]);
    let done_u = u.plain_text();
    assert!(
        done_u.contains('€') && !done_u.contains('\u{FFFD}'),
        "completed split UTF-8 character must render as €: {done_u:?}"
    );

    let mut sc = AnsiScreen::new(12, 3);
    for i in 0..600 {
        sc.feed(format!("line{i:03}\n").as_bytes());
    }
    let sp = sc.plain_text();
    assert!(
        sp.contains("line599"),
        "bottom visible screen must contain latest line599: {sp:?}"
    );
    assert!(
        !sp.contains("line000"),
        "scrolled-off line000 must not remain on visible screen lines: {sp:?}"
    );
    assert!(
        sc.scrollback_len() > 0 && sc.scrollback_len() <= 500,
        "scrollback must retain scrolled lines with a bounded cap <=500, got {}",
        sc.scrollback_len()
    );
}
