//! The glass that the images and the video share: soft light on the paper, a deep shadow, and panes that blur what is behind.
use super::COLORS;
use anyhow::{Context, Result};
use resvg::tiny_skia::{
    BlendMode, ColorU8, FillRule, FilterQuality, Paint, Path, PathBuilder, Pattern, Pixmap, PremultipliedColorU8, SpreadMode, Transform,
};

/// The window on the right (left, top, width, height), its corners, and how far bars float from its edge: their corners
/// share a centre.
pub const WINDOW: (f32, f32, f32, f32) = (716., 44., 440., 542.);
pub const CORNER: f32 = 34.;
pub const INSET: f32 = 12.;
pub const BAR_CORNER: f32 = CORNER - INSET;

/// White edges, brightest where the light comes from. For panes on paper, and for bars on them.
pub const DEFS: &str = r##"<linearGradient id="pane" x1="0" x2="1" y1="0" y2="1"><stop stop-color="#FFFFFF" stop-opacity=".72"/><stop offset="1" stop-color="#FFFFFF" stop-opacity=".56"/></linearGradient>
    <linearGradient id="bar" x1="0" x2="0" y1="0" y2="1"><stop stop-color="#FFFFFF" stop-opacity=".78"/><stop offset="1" stop-color="#FFFFFF" stop-opacity=".5"/></linearGradient>
    <linearGradient id="edge" x1="0" x2="1" y1="0" y2="1"><stop stop-color="#FFFFFF"/><stop offset=".45" stop-color="#FFFFFF" stop-opacity=".35"/><stop offset="1" stop-color="#FFFFFF" stop-opacity=".95"/></linearGradient>"##;

/// The window's pale glass.
pub fn pane() -> String {
    let (x, y, w, h) = WINDOW;
    format!(r##"<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{CORNER}" fill="url(#pane)"/>"##)
}
/// The window's edge: a hair of green outside, light inside.
pub fn edge() -> String {
    let (x, y, w, h) = WINDOW;
    format!(
        r##"<rect x="{}" y="{}" width="{}" height="{}" rx="{}" fill="none" stroke="#0B3B2B" stroke-opacity=".10"/><rect x="{}" y="{}" width="{}" height="{}" rx="{}" fill="none" stroke="url(#edge)" stroke-width="1.8"/>"##,
        x - 0.5, y - 0.5, w + 1., h + 1., CORNER + 0.5, x + 0.9, y + 0.9, w - 1.8, h - 1.8, CORNER - 0.9
    )
}
/// A bar floating in the window.
pub fn bar(top: f32, height: f32) -> String {
    let (x, width) = (WINDOW.0 + INSET, WINDOW.2 - 2. * INSET);
    format!(
        r##"<rect x="{x}" y="{}" width="{width}" height="{height}" rx="{BAR_CORNER}" fill="#0B3B2B" fill-opacity=".05"/><rect x="{x}" y="{top}" width="{width}" height="{height}" rx="{BAR_CORNER}" fill="url(#bar)"/>
        <rect x="{}" y="{}" width="{}" height="{}" rx="{}" fill="none" stroke="url(#edge)" stroke-width="1.2"/>"##,
        top + 1.5, x + 0.6, top + 0.6, width - 1.2, height - 1.2, BAR_CORNER - 0.6
    )
}

/// Fills the picture with paper and three soft lights, `turn` of the way round, `power` strong. The light is so soft that it
/// needs a little grain, or its steps would show as rings.
pub fn light(pixels: &mut Pixmap, scale: f32, turn: f32, power: f32) {
    let rgb = |c: &str| [1, 3, 5].map(|i| u8::from_str_radix(&c[i..i + 2], 16).unwrap_or(255) as f32);
    let turn = turn * std::f32::consts::TAU;
    let lights: Vec<_> = [(1130., 120., 150., "#34D399", 0.46, 46.), (775., 520., 135., "#6EE7B7", 0.44, 58.), (1010., 420., 120., "#A7F3D0", 0.5, 40.)]
        .into_iter()
        .enumerate()
        .map(|(i, (x, y, r, color, strength, reach))| {
            let a = turn + i as f32 * 2.1;
            let (x, y, r) = ((x + reach * a.cos()) * scale, (y + reach * a.sin()) * scale, r * scale);
            // A bell shape is the same across and down: each side is worked out once.
            let bell = |n: u32, at: f32| -> Vec<f32> { (0..n).map(|i| (-(i as f32 - at).powi(2) / (2. * r * r)).exp()).collect() };
            (bell(pixels.width(), x), bell(pixels.height(), y), rgb(color), strength * power)
        })
        .collect();
    let (paper, stride) = (rgb(COLORS.paper), pixels.width() as usize);
    for (i, p) in pixels.pixels_mut().iter_mut().enumerate() {
        let (x, y) = (i % stride, i / stride);
        let mut color = paper;
        for (across, down, light, strength) in &lights {
            let part = across[x] * down[y] * strength;
            for c in 0..3 {
                color[c] += (light[c] - color[c]) * part;
            }
        }
        // The grain is the same in every picture, so it does not flicker.
        let grain = (52.982_92 * (0.067_110_56 * x as f32 + 0.005_837_15 * y as f32).fract()).fract();
        let [r, g, b] = color.map(|c| (c + grain).min(255.) as u8);
        *p = ColorU8::from_rgba(r, g, b, 255).premultiply();
    }
}

fn rounded((x, y, w, h): (f32, f32, f32, f32), r: f32, scale: f32) -> Result<Path> {
    // Four quarter circles, as curves.
    let k = r * 0.447_715;
    let mut path = PathBuilder::new();
    path.move_to(x + r, y);
    path.line_to(x + w - r, y);
    path.cubic_to(x + w - k, y, x + w, y + k, x + w, y + r);
    path.line_to(x + w, y + h - r);
    path.cubic_to(x + w, y + h - k, x + w - k, y + h, x + w - r, y + h);
    path.line_to(x + r, y + h);
    path.cubic_to(x + k, y + h, x, y + h - k, x, y + h - r);
    path.line_to(x, y + r);
    path.cubic_to(x, y + k, x + k, y, x + r, y);
    path.close();
    path.finish().and_then(|p| p.transform(Transform::from_scale(scale, scale))).context("a pane")
}

/// The window's shadow, in `pixels` that are clear. Glass lets light through: there is none under the window itself.
pub fn shadow(pixels: &mut Pixmap, scale: f32) -> Result<()> {
    let (x, y, w, h) = WINDOW;
    let svg = format!(
        r##"<filter id="far" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="26"/></filter><filter id="near" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="5"/></filter>
        <rect x="{}" y="{}" width="{}" height="{h}" rx="{CORNER}" fill="#0B3B2B" fill-opacity=".20" filter="url(#far)"/>
        <rect x="{x}" y="{}" width="{w}" height="{h}" rx="{CORNER}" fill="#0B3B2B" fill-opacity=".09" filter="url(#near)"/>"##,
        x + 10., y + 20., w - 20., y + 3.
    );
    resvg::render(&super::tree(&svg)?, Transform::from_scale(scale, scale), &mut pixels.as_mut());
    let hole = Paint { blend_mode: BlendMode::DestinationOut, anti_alias: true, ..Default::default() };
    pixels.fill_path(&rounded(WINDOW, CORNER, scale)?, &hole, FillRule::Winding, Transform::identity(), None);
    Ok(())
}

/// Blurs what is behind a pane, and only there.
pub fn frost(pixels: &mut Pixmap, area: (f32, f32, f32, f32), corner: f32, radius: f32, scale: f32) -> Result<()> {
    let (x, y, w, h) = area;
    let at = |v: f32, most: u32| (v * scale).clamp(0., most as f32) as usize;
    // Some of what is around the pane shines in, as in real glass.
    let more = radius * 2.;
    let mut soft = pixels.clone();
    let (right, low) = (at(x + w + more, pixels.width()), at(y + h + more, pixels.height()));
    soften(&mut soft, (at(x - more, pixels.width()), at(y - more, pixels.height()), right, low), (radius * scale) as usize);
    let shader = Pattern::new(soft.as_ref(), SpreadMode::Pad, FilterQuality::Nearest, 1., Transform::identity());
    let paint = Paint { shader, anti_alias: true, ..Default::default() };
    pixels.fill_path(&rounded((x, y, w, h), corner, scale)?, &paint, FillRule::Winding, Transform::identity(), None);
    Ok(())
}

/// Blurs a box of the picture, colour and opacity alike. Three passes of a moving average look like a soft lens.
pub fn soften(pixels: &mut Pixmap, (left, top, right, bottom): (usize, usize, usize, usize), radius: usize) {
    let stride = pixels.width() as usize;
    let data = pixels.pixels_mut();
    let mut pass = |start: usize, step: usize, count: usize| {
        let mut line: Vec<[u32; 4]> = (0..count)
            .map(|i| data[start + i * step])
            .map(|p| [p.red(), p.green(), p.blue(), p.alpha()].map(|c| c as u32 * 256))
            .collect();
        if line.iter().all(|p| p[3] == 0) {
            return;
        }
        let size = 2 * radius as u32 + 1;
        for _ in 0..3 {
            let at = |i: isize| line[i.clamp(0, count as isize - 1) as usize];
            let mut sum = [0; 4];
            for i in -(radius as isize)..=radius as isize {
                for c in 0..4 {
                    sum[c] += at(i)[c];
                }
            }
            let next = (0..count as isize)
                .map(|i| {
                    let out = sum.map(|s| s / size);
                    let (new, old) = (at(i + radius as isize + 1), at(i - radius as isize));
                    for c in 0..4 {
                        sum[c] = sum[c] + new[c] - old[c];
                    }
                    out
                })
                .collect();
            line = next;
        }
        for (i, p) in line.iter().enumerate() {
            let [r, g, b, a] = p.map(|c| ((c + 128) / 256).min(255) as u8);
            if let Some(p) = PremultipliedColorU8::from_rgba(r.min(a), g.min(a), b.min(a), a) {
                data[start + i * step] = p;
            }
        }
    };
    for y in top..bottom {
        pass(y * stride + left, 1, right - left);
    }
    for x in left..right {
        pass(top * stride + x, stride, bottom - top);
    }
}
