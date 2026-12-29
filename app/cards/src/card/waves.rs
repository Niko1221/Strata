//! Strata's contour lines, as on the published speed images: layers of thin grey lines with every ninth one green.
use super::Palette;
use std::fmt::Write;

fn mulberry(mut state: u32) -> impl FnMut() -> f32 {
    move || {
        state = state.wrapping_add(0x6d2b79f5);
        let t = (state ^ (state >> 15)).wrapping_mul(1 | state);
        let t = t.wrapping_add((t ^ (t >> 7)).wrapping_mul(61 | t)) ^ t;
        ((t ^ (t >> 14)) as f64 / 4294967296.) as f32
    }
}

/// The lines over the box (left, top, width, height), hidden up to `clear` of its width, ending above `floor`, at `strength`.
pub(super) fn draw(p: &Palette, seed: u32, area: (f32, f32, f32, f32), clear: f32, floor: f32, strength: f32) -> String {
    let (left, top, w, h) = area;
    let mut random = mulberry(seed);
    // Long swells that drift slowly from one line to the next, so lines gather and spread without crossing.
    let swells: Vec<[f32; 4]> = (0..4)
        .map(|i| {
            let i = i as f32;
            [15. / (1. + i * 0.55), 0.0042 * (1. + i * 0.62) * (0.85 + 0.3 * random()), random() * 6.283, 0.07 + 0.05 * random()]
        })
        .collect();
    let line = |n: i32| {
        let mut d = String::new();
        let mut x = -20.;
        while x <= w + 20. {
            let swell: f32 = swells.iter().map(|[a, f, o, drift]| a * (x * f + o + n as f32 * drift).sin()).sum();
            let tilt = -(x / w) * 36.;
            let _ = write!(d, "{}{:.1} {:.1}", if d.is_empty() { "M" } else { "L" }, left + x, top + n as f32 * 14. + swell + tilt);
            x += 8.;
        }
        d
    };
    let (green, ink) = (p.green, p.ink);
    let (from, to) = (left, left + w);
    let fade = |id: &str, color: &str| {
        format!(
            r##"<linearGradient id="{id}" gradientUnits="userSpaceOnUse" x1="{from}" y1="0" x2="{to}" y2="0">
            <stop offset="{clear}" stop-color="{color}" stop-opacity="0"/>
            <stop offset="{}" stop-color="{color}" stop-opacity=".35"/>
            <stop offset="{}" stop-color="{color}"/></linearGradient>"##,
            clear + 0.08,
            clear + 0.2
        )
    };
    let mut doc = format!(
        r##"<defs>{}{}<clipPath id="waves"><rect x="{left}" y="{top}" width="{w}" height="{}"/></clipPath></defs>
        <g clip-path="url(#waves)" opacity="{strength}">"##,
        fade("wave-green", green),
        fade("wave-ink", ink),
        floor - top
    );
    for n in -4..(h / 14.) as i32 + 8 {
        let (stroke, size, opacity) = match n.rem_euclid(9) {
            0 => ("wave-green", 1.7, 0.95),
            4 => ("wave-ink", 1.1, p.wave * 2.6),
            _ => ("wave-ink", 0.9, p.wave),
        };
        let _ = write!(doc, r##"<path d="{}" fill="none" stroke="url(#{stroke})" stroke-width="{size}" opacity="{opacity}"/>"##, line(n));
    }
    doc + "</g>"
}
