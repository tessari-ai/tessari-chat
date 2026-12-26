//! Embedded monochrome brand tray icon (`logo-mark.svg` center mark + wavy outer ring from `logo.svg`, 32x32 RGBA).
//! Pure black RGB on transparent alpha for macOS template tinting; zero new crate deps.

pub(crate) const TRAY_WIDTH: u32 = 32;
pub(crate) const TRAY_HEIGHT: u32 = 32;

const ALPHA_RLE: &[u16] = &[
    0xac00, 0x0108, 0x016f, 0x01a7, 0x0192, 0x013a, 0x1a00, 0x0116, 0x01d1, 0x01cd, 0x017a, 0x0196,
    0x01f2, 0x01e7, 0x01c3, 0x01cd, 0x01af, 0x0142, 0x1300, 0x0115, 0x0167, 0x01e9, 0x01ac, 0x0105,
    0x0200, 0x010d, 0x013c, 0x0160, 0x0153, 0x017f, 0x01f3, 0x0159, 0x1000, 0x0106, 0x0197, 0x01f9,
    0x01d1, 0x0155, 0x0900, 0x0152, 0x01ec, 0x010a, 0x0f00, 0x018e, 0x01d1, 0x0126, 0x0c00, 0x01c9,
    0x019f, 0x0e00, 0x0105, 0x01f3, 0x0136, 0x0d00, 0x011d, 0x01e4, 0x019f, 0x0109, 0x0c00, 0x0120,
    0x01ff, 0x0103, 0x0e00, 0x011f, 0x01c4, 0x01b0, 0x0c00, 0x0163, 0x01cf, 0x0300, 0x01b0, 0x09ff,
    0x0199, 0x0200, 0x0113, 0x01f3, 0x0130, 0x0a00, 0x0106, 0x01ce, 0x0172, 0x0200, 0x0166, 0x0aff,
    0x0113, 0x0300, 0x01cc, 0x0154, 0x0a00, 0x016e, 0x01d4, 0x0108, 0x0199, 0x0151, 0x0140, 0x0100,
    0x08ff, 0x01bf, 0x0100, 0x0160, 0x0100, 0x0105, 0x01ee, 0x0136, 0x0a00, 0x01bc, 0x016a, 0x0200,
    0x0140, 0x0153, 0x0200, 0x0153, 0x0120, 0x03ff, 0x0146, 0x012d, 0x0300, 0x0166, 0x011b, 0x01ff,
    0x0106, 0x0a00, 0x01bc, 0x016a, 0x0200, 0x0140, 0x0100, 0x01c2, 0x0166, 0x024d, 0x03ff, 0x024d,
    0x0171, 0x01b8, 0x014d, 0x01b1, 0x0199, 0x01ff, 0x0106, 0x0a00, 0x016e, 0x01d4, 0x0108, 0x010a,
    0x0240, 0x0300, 0x0166, 0x03ff, 0x0160, 0x0400, 0x0126, 0x0105, 0x01ee, 0x0136, 0x0a00, 0x0106,
    0x01ce, 0x0172, 0x018f, 0x016c, 0x010d, 0x0200, 0x0159, 0x0100, 0x03ff, 0x0100, 0x0113, 0x0200,
    0x0166, 0x0200, 0x01cc, 0x0154, 0x0b00, 0x0163, 0x01cf, 0x0200, 0x014d, 0x014e, 0x0166, 0x0159,
    0x0100, 0x03ff, 0x0100, 0x0166, 0x0260, 0x0200, 0x0113, 0x01f3, 0x0130, 0x0b00, 0x0120, 0x01ff,
    0x0103, 0x0200, 0x0199, 0x0300, 0x03ff, 0x0300, 0x0160, 0x0100, 0x011f, 0x01c4, 0x01b0, 0x0c00,
    0x0105, 0x01f3, 0x0136, 0x0600, 0x03ff, 0x0400, 0x011d, 0x01e4, 0x019f, 0x0109, 0x0d00, 0x018e,
    0x01d1, 0x0126, 0x0600, 0x01ff, 0x0500, 0x01c9, 0x019f, 0x0f00, 0x0106, 0x0197, 0x01f9, 0x01d1,
    0x0155, 0x0900, 0x0152, 0x01ec, 0x010a, 0x1100, 0x0115, 0x0167, 0x01e9, 0x01ac, 0x0105, 0x0200,
    0x010d, 0x013c, 0x0160, 0x0153, 0x017f, 0x01f3, 0x0159, 0x1400, 0x0116, 0x01d1, 0x01cd, 0x017a,
    0x0196, 0x01f2, 0x01e7, 0x01c3, 0x01cd, 0x01af, 0x0142, 0x1600, 0x0108, 0x016f, 0x01a7, 0x0192,
    0x013a, 0xaf00,
];

pub(crate) fn decode_tray_rgba() -> [u8; 4096] {
    let mut out = [0u8; 4096];
    let mut idx = 0usize;
    for &entry in ALPHA_RLE {
        let count = usize::from(entry >> 8);
        let val = u8::try_from(entry & 0xff).unwrap_or(0);
        for _ in 0..count {
            if let Some(slot) = out.get_mut(idx.saturating_mul(4).saturating_add(3)) {
                *slot = val;
            }
            idx = idx.saturating_add(1);
        }
    }
    out
}

pub(crate) fn tray_template_rgba() -> (Vec<u8>, u32, u32) {
    (decode_tray_rgba().to_vec(), TRAY_WIDTH, TRAY_HEIGHT)
}

#[cfg(test)]
mod tests {
    use super::{tray_template_rgba, TRAY_HEIGHT, TRAY_WIDTH};

    fn pixel(data: &[u8], x: usize, y: usize) -> (u8, u8, u8, u8) {
        let o = (y * usize::try_from(TRAY_WIDTH).unwrap_or(32) + x) * 4;
        (data[o], data[o + 1], data[o + 2], data[o + 3])
    }

    #[test]
    fn tray_template_dimensions_and_pure_black_transparent_pixels() {
        assert_eq!((TRAY_WIDTH, TRAY_HEIGHT), (32, 32));
        let (rgba, w, h) = tray_template_rgba();
        assert_eq!((w, h), (32, 32));
        assert_eq!(rgba.len(), 32 * 32 * 4);
        for (x, y) in [(0, 0), (31, 0), (0, 31), (31, 31)] {
            assert_eq!(
                pixel(&rgba, x, y).3,
                0,
                "corner ({x},{y}) must be transparent"
            );
        }
        for y in 0..32_usize {
            for x in 0..32_usize {
                let (r, g, b, a) = pixel(&rgba, x, y);
                if a > 0 {
                    assert_eq!((r, g, b), (0, 0, 0), "pixel ({x},{y}) not pure black RGB");
                }
            }
        }
        let png = include_bytes!("../assets/tray-template.png");
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n", "asset is PNG signature");
        assert_eq!(&png[16..20], &32u32.to_be_bytes(), "PNG width 32");
        assert_eq!(&png[20..24], &32u32.to_be_bytes(), "PNG height 32");
        assert_eq!((png[24], png[25]), (8, 6), "PNG 8-bit RGBA color type");
    }

    #[test]
    fn tray_template_is_brand_t_with_mesh_not_badge_or_bubble() {
        let (rgba, _, _) = tray_template_rgba();
        let nonzero = (0..32)
            .flat_map(|y| (0..32).map(move |x| (x, y)))
            .filter(|&(x, y)| pixel(&rgba, x, y).3 > 0)
            .count();
        let ratio = nonzero as f64 / 1024.0;
        assert!(
            (0.03..=0.60).contains(&ratio),
            "silhouette alpha ratio out of band: {ratio:.3}"
        );

        // Outermost border rows/columns stay transparent -> not a full-bleed badge; wavy ring sits inside.
        for i in 0..32_usize {
            for (x, y) in [(i, 0), (i, 31), (0, i), (31, i)] {
                assert_eq!(
                    pixel(&rgba, x, y).3,
                    0,
                    "outer border pixel ({x},{y}) must be transparent (not a badge)"
                );
            }
        }

        // Bold T top bar: some row has a horizontal run >= 5 opaque pixels.
        let opaque = |x: usize, y: usize| pixel(&rgba, x, y).3 >= 128;
        let max_h_run = (0..32)
            .map(|y| {
                let mut best = 0;
                let mut cur = 0;
                for x in 0..32 {
                    if opaque(x, y) {
                        cur += 1;
                        best = best.max(cur);
                    } else {
                        cur = 0;
                    }
                }
                best
            })
            .max()
            .unwrap_or(0);
        assert!(
            max_h_run >= 5,
            "expected solid T horizontal bar run >=5 px, got {max_h_run}"
        );

        // Vertical T stem: some column has vertical run >= 5 opaque pixels below top bar.
        let max_v_run = (0..32)
            .map(|x| {
                let mut best = 0;
                let mut cur = 0;
                for y in 10..24 {
                    if opaque(x, y) {
                        cur += 1;
                        best = best.max(cur);
                    } else {
                        cur = 0;
                    }
                }
                best
            })
            .max()
            .unwrap_or(0);
        assert!(
            max_v_run >= 5,
            "expected solid T vertical stem run >=5 px, got {max_v_run}"
        );

        // Mesh / nodes beyond solid T core: semi-transparent or outer-mesh pixels present on both sides.
        let side_alpha = |x0: usize, x1: usize| {
            (x0..x1)
                .any(|x| (0..32).any(|y| pixel(&rgba, x, y).3 > 0 && pixel(&rgba, x, y).3 < 128))
        };
        assert!(
            side_alpha(7, 12) && side_alpha(20, 26),
            "network mesh flanks must be present beside T stem"
        );
    }

    #[test]
    fn tray_template_has_closed_wavy_outer_ring_with_inner_gap() {
        let (rgba, _, _) = tray_template_rgba();
        let alpha = |x: usize, y: usize| pixel(&rgba, x, y).3;

        // Closed wavy ring from brand logo: all 16 rays from center hit opaque ring in radial band [8, 12.5].
        let mut ray_hits = 0_usize;
        for k in 0..16_usize {
            let angle = (std::f64::consts::TAU * f64::from(k as u32)) / 16.0;
            let mut hit = false;
            for step in 0..=90_usize {
                let r = 8.0 + f64::from(step as u32) * (4.5 / 90.0);
                let x = (15.5 + r * angle.cos()).round() as i32;
                let y = (15.5 + r * angle.sin()).round() as i32;
                if (0..32).contains(&x)
                    && (0..32).contains(&y)
                    && alpha(x as usize, y as usize) >= 128
                {
                    hit = true;
                    break;
                }
            }
            if hit {
                ray_hits += 1;
            }
        }
        assert_eq!(
            ray_hits, 16,
            "outer ring must be closed around center (16/16 rays)"
        );

        // Ring extends into outer columns on both sides (anti-aliased stroke alpha >= 64).
        let min_col_64 = (0..32)
            .filter(|&x| (0..32).any(|y| alpha(x, y) >= 64))
            .min()
            .unwrap_or(99);
        let max_col_64 = (0..32)
            .filter(|&x| (0..32).any(|y| alpha(x, y) >= 64))
            .max()
            .unwrap_or(0);
        assert!(
            min_col_64 <= 6,
            "ring reaches left outer band, min col {min_col_64}"
        );
        assert!(
            max_col_64 >= 26,
            "ring reaches right outer band, max col {max_col_64}"
        );

        // Inner separation corridor between center T/mesh and ring stays non-solid (not a filled disc).
        let transparent_gap_px = (0..32)
            .flat_map(|y| (0..32).map(move |x| (x, y)))
            .filter(|&(x, y)| {
                let dx2 = (2 * x as i32 - 31) * (2 * x as i32 - 31);
                let dy2 = (2 * y as i32 - 31) * (2 * y as i32 - 31);
                (100..=256).contains(&(dx2 + dy2)) && alpha(x, y) == 0
            })
            .count();
        assert!(
            transparent_gap_px >= 40,
            "inner gap corridor must stay mostly transparent between center and ring, got {transparent_gap_px} px"
        );

        for (x, y) in [(0, 0), (1, 1), (30, 30), (31, 31)] {
            assert_eq!(alpha(x, y), 0, "corner ({x},{y}) remains clear");
        }
    }
}
