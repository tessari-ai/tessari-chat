//! TDD tests for GOAL-024 SG-03 (C03 workspace right panel everywhere, T-07/T-08/T-09).

use crate::app::NavSection;
use crate::theme::ThemePalette;
use crate::views::test_store::{self, FakeStore};
use crate::views::{ChatStore, RootView};
use gpui::{px, size, Modifiers, TestAppContext, VisualTestContext};
use std::path::{Path, PathBuf};
use std::sync::Arc;

mod consoles;
mod rightpanel;
mod units;
mod viewers;

pub(super) fn draw_now(vtc: &mut VisualTestContext) {
    vtc.update(|window, cx| {
        window.draw(cx).clear(cx);
    });
}

pub(super) fn leak(s: &str) -> &'static str {
    Box::leak(s.to_string().into_boxed_str())
}

pub(super) fn mount_root(
    cx: &mut TestAppContext,
) -> (
    Arc<FakeStore>,
    gpui::Entity<RootView>,
    &mut VisualTestContext,
) {
    let ch = test_store::sample_chat(4);
    let cid = ch.id();
    let store = Arc::new(FakeStore::with_chat_and_skills(ch.clone(), Vec::new()));
    cx.update(gpui_component::init);
    cx.update(crate::composer_keymap::init);
    let dyn_store: Arc<dyn ChatStore> = store.clone();
    let (view, vtc) = cx.add_window_view(move |window, cx| RootView::new(dyn_store, window, cx));
    vtc.run_until_parked();
    vtc.simulate_resize(size(px(1440.0), px(960.0)));
    view.update(vtc, |v, cx| {
        v.state.chats = vec![ch];
        v.state.current = Some(cid);
        v.state.nav = NavSection::Chats;
        v.state.app_settings.appearance.theme_palette = ThemePalette::ClassicDark;
        cx.notify();
    });
    for _ in 0..3 {
        vtc.run_until_parked();
    }
    draw_now(vtc);
    (store, view, vtc)
}

pub(super) fn try_click(vtc: &mut VisualTestContext, sel: &str) -> bool {
    draw_now(vtc);
    let Some(b) = vtc.debug_bounds(leak(sel)) else {
        return false;
    };
    vtc.simulate_click(b.center(), Modifiers::default());
    for _ in 0..3 {
        vtc.run_until_parked();
    }
    draw_now(vtc);
    true
}

pub(super) struct TempFixture {
    pub path: PathBuf,
}

impl TempFixture {
    pub fn new(tag: &str) -> Self {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let p =
            std::env::temp_dir().join(format!("tessari-sg03-{tag}-{nanos}-{}", std::process::id()));
        std::fs::create_dir_all(&p).expect("create temp fixture dir");
        Self { path: p }
    }
}

impl Drop for TempFixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn crc32(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

fn adler32(data: &[u8]) -> u32 {
    let mut a: u32 = 1;
    let mut b: u32 = 0;
    for &byte in data {
        a = (a + u32::from(byte)) % 65_521;
        b = (b + a) % 65_521;
    }
    (b << 16) | a
}

fn png_chunk(kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(u32::try_from(data.len()).unwrap_or(u32::MAX)).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let mut crc_in = kind.to_vec();
    crc_in.extend_from_slice(data);
    out.extend_from_slice(&crc32(&crc_in).to_be_bytes());
    out
}

/// Builds a real decodable RGBA PNG of exact (w, h) using uncompressed zlib stored block.
pub(super) fn make_test_png(w: u32, h: u32) -> Vec<u8> {
    let row_bytes = usize::try_from(w)
        .unwrap_or(1)
        .saturating_mul(4)
        .saturating_add(1);
    let total = row_bytes.saturating_mul(usize::try_from(h).unwrap_or(1));
    let mut raw = Vec::with_capacity(total);
    for _ in 0..h {
        let mut row = vec![0u8];
        for _ in 0..w {
            row.extend_from_slice(&[40, 120, 200, 255]);
        }
        raw.extend_from_slice(&row);
    }
    let len16 = u16::try_from(raw.len()).unwrap_or(u16::MAX);
    let mut z = vec![0x78, 0x01, 0x01];
    z.extend_from_slice(&len16.to_le_bytes());
    z.extend_from_slice(&(!len16).to_le_bytes());
    z.extend_from_slice(&raw);
    z.extend_from_slice(&adler32(&raw).to_be_bytes());

    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&w.to_be_bytes());
    ihdr.extend_from_slice(&h.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);

    let mut png = vec![137, 80, 78, 71, 13, 10, 26, 10];
    png.extend(png_chunk(b"IHDR", &ihdr));
    png.extend(png_chunk(b"IDAT", &z));
    png.extend(png_chunk(b"IEND", &[]));
    png
}

pub(super) fn seed_workspace_files(root: &Path) {
    std::fs::write(
        root.join("main.rs"),
        "pub fn main() {\n    let value: u32 = 42;\n}\n",
    )
    .expect("write rs");
    std::fs::write(root.join("app.py"), "def run():\n    return 7\n").expect("write py");
    std::fs::write(root.join("notes.md"), "# Heading\n\nSome text\n").expect("write md");
    std::fs::write(root.join("sample.png"), make_test_png(8, 6)).expect("write png");
    std::fs::write(
        root.join("clip.mp4"),
        b"\x00\x00\x00\x18ftypmp42samplevideo",
    )
    .expect("write mp4");
    std::fs::write(root.join("sound.wav"), b"RIFF\x24\x00\x00\x00WAVEfmt ").expect("write wav");
}
