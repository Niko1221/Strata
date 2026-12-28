//! The two share images in Strata's style. Render once, off the UI thread.
mod glass;
mod logo;
mod rank;
mod waves;

use crate::state::text;
use anyhow::{Context, Result};
use resvg::{tiny_skia, usvg};
use serde_json::Value;
use std::{fmt::Write, sync::LazyLock};

pub use rank::{RANKS, rank_of};
pub const WIDTH: u32 = 1200;
pub const HEIGHT: u32 = 630;
const ROWS: [(&str, &str); 4] =
    [("conv", "Conversation"), ("struct", "Structured JSON"), ("prose", "Prose"), ("prefill", "Prefill")];
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Style {
    Standard,
    /// Moe, dressed for the rank the run earned.
    Rank,
}
/// Colours from the brand guidelines and the app's tokens.css and app.css.
struct Palette {
    paper: &'static str,
    line: &'static str,
    ink: &'static str,
    muted: &'static str,
    green: &'static str,
    green_text: &'static str,
    /// Behind a model maker's mark.
    tile: &'static str,
    /// Opacity of the grey waves.
    wave: f32,
}
const COLORS: Palette = Palette {
    paper: "#F9FAFB",
    line: "#DEE5EE",
    ink: "#221E1F",
    muted: "#6F6F6F",
    green: "#10B981",
    green_text: "#0C8A60",
    tile: "#FFFFFF",
    wave: 0.13,
};
pub fn rate(value: f64, prefill: bool) -> String {
    use crate::fit::grouped;
    if prefill {
        return grouped(value);
    }
    let tenths = (value * 10.).round() as u64;
    format!("{}.{}", grouped((tenths / 10) as f64), tenths % 10)
}

/// Small models read a shorter prompt, and the card must not claim more. Without a count it is the standard prompt.
fn prefill(tokens: Option<u64>) -> String {
    match tokens.unwrap_or(16_000) {
        n @ 1..1000 => format!("Prefill ({n})"),
        n => format!("Prefill ({}K)", (n as f64 / 1000.).round()),
    }
}

// Values from the server are always text nodes.
fn escape(value: &str, limit: usize) -> String {
    value
        .chars()
        .filter(|c| !c.is_control() && !matches!(c, '\u{fffe}' | '\u{ffff}'))
        .take(limit)
        .collect::<String>()
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn tree(content: &str) -> Result<usvg::Tree> {
    tree_of(content, (WIDTH, HEIGHT))
}
fn tree_of(content: &str, (width, height): (u32, u32)) -> Result<usvg::Tree> {
    static FONTS: LazyLock<usvg::FontdbResolver> = LazyLock::new(|| {
        usvg::FontdbResolver::new(|| {
            let mut db = usvg::fontdb::Database::new();
            db.load_font_data(include_bytes!("../assets/fonts/GTWalsheimPro-Medium.ttf").to_vec());
            db.load_font_data(include_bytes!("../assets/fonts/GTWalsheimPro-Bold.ttf").to_vec());
            db.load_font_data(include_bytes!("../assets/fonts/GTWalsheimPro-Black.ttf").to_vec());
            // The font has Latin letters only: other scripts in a model's name come from the system.
            db.load_system_fonts();
            db
        })
    });
    let resolvers = usvg::Resolvers {
        font: &*FONTS,
        image_href: usvg::ImageHrefResolver { resolve_string: Box::new(|_, _, _| None), ..Default::default() },
    };
    let svg = format!(
        r#"<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"
        width="{width}" height="{height}" font-family="GT Walsheim Pro" xml:space="preserve">{content}</svg>"#
    );
    Ok(usvg::Tree::from_str(&svg, &usvg::Options::default(), &resolvers)?)
}

/// Width of a label with its letters `spacing` ems apart.
fn width(label: &str, weight: u32, size: f32, spacing: f32) -> Result<f32> {
    // The video asks for the same words again and again.
    type Known = std::collections::HashMap<(String, u32, u32, u32), f32>;
    static KNOWN: LazyLock<std::sync::Mutex<Known>> = LazyLock::new(Default::default);
    let key = (label.to_owned(), weight, size.to_bits(), spacing.to_bits());
    if let Some(&width) = KNOWN.lock().expect("the widths").get(&key) {
        return Ok(width);
    }
    let svg = format!(r#"<text font-size="{size}" font-weight="{weight}" letter-spacing="{}">{label}</text>"#, size * spacing);
    let width = tree(&svg)?.root().bounding_box().map_or(0., |bounds| bounds.width());
    KNOWN.lock().expect("the widths").insert(key, width);
    Ok(width)
}

fn fit(label: &str, weight: u32, size: f32, available: f32) -> Result<f32> {
    let measured = width(label, weight, size, 0.)?;
    Ok(size * (available / measured.max(available)))
}

/// Chip names as people say them: "AMD Ryzen 9 9950X 16-Core Processor" is a "Ryzen 9 9950X".
fn chip(name: &str) -> String {
    static NOISE: LazyLock<regex::Regex> = LazyLock::new(|| {
        regex::Regex::new(r"(?i)\b(?:NVIDIA|GeForce|AMD|Intel)\s+|\s+(?:\d+-Core Processor|CPU\s+@.*|Processor)$").expect("the chip pattern")
    });
    let name = name.replace("(R)", "").replace("(TM)", "");
    NOISE.replace_all(name.trim(), "").split_whitespace().collect::<Vec<_>>().join(" ")
}

struct Card {
    model: String,
    /// The model's id as it came, to find its maker's mark.
    id: String,
    gpu: String,
    /// Memory, quant and whatever else is known of the run.
    specs: String,
    /// Processor and system memory.
    system: String,
    build: String,
    date: String,
    speeds: [Option<f64>; 4],
    rates: [String; 4],
    /// "Prefill (16K)", with the size that was really read.
    prefill: String,
}

impl Card {
    fn new(result: &Value) -> Self {
        let date = result["at"]
            .as_i64()
            .and_then(chrono::DateTime::from_timestamp_millis)
            .map(|at| at.with_timezone(&chrono::Local).format("%-d %b %Y").to_string().replace(" Sep ", " Sept "))
            .unwrap_or_default();
        let id = text(&result["model"]).to_owned();
        let specs = ["memory", "quant"].map(|key| escape(text(&result[key]), 48));
        let speeds = ROWS.map(|(key, _)| result["rows"][key]["tps"].as_f64());
        Self {
            // The organisation is left out: its mark is beside the name.
            model: escape(id.rsplit('/').next().unwrap_or(&id), 256),
            gpu: escape(&chip(text(&result["gpu"])), 256),
            system: {
                let ram = text(&result["ram"]);
                let ram = if ram.is_empty() { String::new() } else { format!("{ram} RAM") };
                let parts = [chip(text(&result["cpu"])), ram].map(|s| escape(&s, 96));
                parts.into_iter().filter(|s| !s.is_empty()).collect::<Vec<_>>().join(" · ")
            },
            specs: specs.into_iter().filter(|s| !s.is_empty()).collect::<Vec<_>>().join(" · "),
            build: escape(text(&result["build"]), 72),
            date,
            rates: std::array::from_fn(|i| speeds[i].map_or("–".into(), |v| rate(v, i == 3 || v >= 1000.))),
            speeds,
            prefill: prefill(result["rows"]["prefill"]["n"].as_u64()),
            id,
        }
    }

    /// The fastest of the three tests that write text. Prefill reads, so it never leads.
    fn top(&self) -> usize {
        (0..3).max_by(|&a, &b| self.speeds[a].unwrap_or(-1.).total_cmp(&self.speeds[b].unwrap_or(-1.))).unwrap_or(0)
    }

    fn footer(&self) -> String {
        [self.date.as_str(), self.build.as_str()].into_iter().filter(|s| !s.is_empty()).collect::<Vec<_>>().join("  ·  ")
    }

    /// The maker's mark and the model, which lead the card, then the GPU, then the rest of the computer in grey.
    fn heading(&self, p: &Palette, y: f32, available: f32) -> Result<String> {
        const TILE: f32 = 100.;
        let room = available - TILE - 22.;
        let x = 72. + TILE + 22.;
        let model_size = fit(&self.model, 700, 42., room)?;
        let specs = if self.specs.is_empty() || self.gpu.is_empty() { self.specs.clone() } else { format!(" · {}", self.specs) };
        let gpu_size = fit(&format!("{}{specs}", self.gpu), 700, 23., room)?;
        let system_size = fit(&self.system, 500, 19., room)?;
        // Lines that are missing close up, and what is left stays centred on the mark.
        let lines = [(true, 40.), (!self.gpu.is_empty() || !self.specs.is_empty(), 32.), (!self.system.is_empty(), 28.)];
        let height: f32 = lines.iter().filter(|l| l.0).map(|l| l.1).sum();
        let mut at = y + (TILE - height) / 2. - 7.;
        let mut baseline = |i: usize| {
            at += if lines[i].0 { lines[i].1 } else { 0. };
            at
        };
        let (first, second, third) = (baseline(0), baseline(1), baseline(2));
        Ok(format!(
            r##"{}<text x="{x}" y="{first}" font-size="{model_size}" font-weight="700" letter-spacing="-.4" fill="{}">{}</text>
            <text x="{x}" y="{second}" font-size="{gpu_size}" font-weight="700" fill="{}">{}<tspan font-weight="500" fill="{}">{specs}</tspan></text>
            <text x="{x}" y="{third}" font-size="{system_size}" font-weight="500" fill="{}">{}</text>"##,
            logo::tile(p, &self.id, 72., y, TILE),
            p.ink,
            self.model,
            p.green_text,
            self.gpu,
            p.muted,
            p.muted,
            self.system
        ))
    }

    /// The bottom line: Strata's mark beside the address, and the run's date and build at the `right` edge.
    fn signature(&self, p: &Palette, y: f32, right: f32) -> Result<String> {
        let (ink, green) = (p.ink, p.green);
        let size = fit(&self.footer(), 500, 17., right - 72. - 290.)?;
        Ok(format!(
            r##"<g transform="translate(67.2 {}) scale(.96)"><rect x="11" y="9" width="26" height="7" rx="3.5" fill="{ink}"/>
            <rect x="5" y="20.5" width="38" height="7" rx="3.5" fill="{green}"/><rect x="11" y="32" width="26" height="7" rx="3.5" fill="{ink}"/></g>
            <text x="122" y="{y}" font-size="30" font-weight="700" letter-spacing="-.6" fill="{ink}">strata<tspan fill="{}">moe</tspan>.com</text>
            <text x="{right}" y="{y}" font-size="{size}" font-weight="500" text-anchor="end" fill="{}">{}</text>"##,
            y - 32.5,
            p.green_text,
            p.muted,
            self.footer()
        ))
    }

    /// The big number on the baseline `y`, and which test it is from.
    fn hero(&self, p: &Palette, lead: usize, y: f32, size: f32, available: f32) -> Result<String> {
        const TIGHT: f32 = -0.045;
        let label = if lead == self.top() { "TOP SPEED  ·  " } else { "" };
        let value = self.speeds[lead].map_or("–".into(), |v| rate(v, v >= 100.));
        let unit = size * 0.27;
        let room = available - width("tok/s", 900, unit, 0.)? - 18.;
        let size = size * (room / width(&value, 900, size, TIGHT)?.max(room));
        let end = 72. + width(&value, 900, size, TIGHT)?;
        Ok(format!(
            r##"<defs><linearGradient id="hero" gradientUnits="userSpaceOnUse" x1="0" x2="0" y1="{}" y2="{y}"><stop offset=".25" stop-color="{}"/>
            <stop offset="1" stop-color="{}"/></linearGradient></defs>
            <text x="74" y="{}" font-size="18" font-weight="700" letter-spacing="2.2" fill="{}">{label}{}</text>
            <text x="68" y="{y}" font-size="{size}" font-weight="900" letter-spacing="{}" fill="url(#hero)">{value}</text>
            <text x="{}" y="{y}" font-size="{unit}" font-weight="900" fill="{}">tok/s</text>"##,
            y - size * 0.72,
            p.ink,
            p.green_text,
            y - size * 0.72 - 22.,
            p.green_text,
            ROWS[lead].1.to_uppercase(),
            size * TIGHT,
            end + 16.,
            p.ink
        ))
    }

    /// The three tests that write text in the window, their bars on one scale, and prefill in a bar of its own.
    fn standard(&self, p: &Palette, seed: u32) -> Result<Art> {
        const TOP: f32 = 44.;
        const LOW: f32 = 74.;
        let (x, y, w, h) = glass::WINDOW;
        let (left, right) = (x + 28., x + w - 28.);
        let (ink, muted, green) = (p.ink, p.muted, p.green_text);
        let low = y + h - glass::INSET - LOW;
        let mut doc = format!(
            r##"<defs>{0}<linearGradient id="full" x1="0" x2="1" y1="0" y2="0"><stop stop-color="#0C8A60"/><stop offset="1" stop-color="#34D399"/></linearGradient>
            <linearGradient id="part" x1="0" x2="1" y1="0" y2="0"><stop stop-color="#5CC29C"/><stop offset="1" stop-color="#93E0C2"/></linearGradient>
            <linearGradient id="gloss" x1="0" x2="0" y1="0" y2="1"><stop stop-color="#FFFFFF" stop-opacity=".34"/><stop offset=".55" stop-color="#FFFFFF" stop-opacity="0"/></linearGradient></defs>{1}{2}{4}
            <text x="{left}" y="{3}" font-size="18" font-weight="700" fill="{muted}">Writing speed</text>
            <text x="{right}" y="{3}" font-size="18" font-weight="700" text-anchor="end" fill="{muted}">tok/s</text>"##,
            glass::DEFS,
            glass::pane(),
            glass::bar(y + glass::INSET, TOP),
            y + glass::INSET + 28.3,
            glass::bar(low, LOW)
        );
        let best = self.speeds[self.top()].unwrap_or(0.).max(f64::MIN_POSITIVE);
        let first = y + glass::INSET + TOP;
        let step = (low - first) / 3.;
        for (i, (_, label)) in ROWS.iter().enumerate().take(3) {
            let at = first + step * i as f32 + step / 2.;
            let lead = i == self.top() && self.speeds[i].is_some();
            let room = right - left;
            let bar = (self.speeds[i].unwrap_or(0.) / best * room as f64).max(16.);
            write!(
                doc,
                r##"<text x="{left}" y="{0}" font-size="23" font-weight="{1}" fill="{2}">{label}</text>
                <text x="{right}" y="{0}" font-size="42" font-weight="900" letter-spacing="-.8" text-anchor="end" fill="{3}">{4}</text>
                <rect x="{left}" y="{5}" width="{room}" height="16" rx="8" fill="#0B3B2B" fill-opacity=".08"/>
                <rect x="{left}" y="{5}" width="{bar:.1}" height="16" rx="8" fill="url(#{6})"/><rect x="{left}" y="{5}" width="{bar:.1}" height="16" rx="8" fill="url(#gloss)"/>"##,
                at + 4.,
                if lead { 700 } else { 500 },
                if lead { ink } else { muted },
                if lead { green } else { ink },
                self.rates[i],
                at + 22.,
                if lead { "full" } else { "part" }
            )?;
        }
        write!(
            doc,
            r##"<text x="{left}" y="{}" font-size="20" font-weight="700" fill="{ink}">{}</text><text x="{left}" y="{}" font-size="16" font-weight="500" fill="{muted}">Reading a long prompt</text>
            <text x="{right}" y="{}" font-size="34" font-weight="900" letter-spacing="-.5" text-anchor="end" fill="{ink}">{}</text>{}"##,
            low + 33.,
            self.prefill,
            low + 55.,
            low + 49.,
            self.rates[3],
            glass::edge()
        )?;
        doc += &self.heading(p, y, 600.)?;
        doc += &self.hero(p, self.top(), 436., 200., 600.)?;
        doc += &self.signature(p, 580., 672.)?;
        Ok(Art {
            under: waves::draw(p, seed, (0., 0., WIDTH as f32, HEIGHT as f32), 0.555, HEIGHT as f32, 0.8),
            panes: vec![(glass::WINDOW, glass::CORNER, 9.)],
            over: doc,
            power: 1.,
        })
    }

    fn art(&self, style: Style, seed: u32) -> Result<Art> {
        match style {
            Style::Standard => self.standard(&COLORS, seed),
            Style::Rank => rank::artwork(self, &COLORS),
        }
    }
}

/// A card in layers: `under` the glass, the panes (box, corner, blur) that blur it, and what is `over` them.
struct Art {
    under: String,
    panes: Vec<((f32, f32, f32, f32), f32, f32)>,
    over: String,
    /// Strength of the light on the paper.
    power: f32,
}

/// The finished card as PNG bytes, at `scale` times 1200 x 630. `seed` picks the waves.
pub fn render(result: &Value, style: Style, seed: u32, scale: u32) -> Result<Vec<u8>> {
    let blank = || tiny_skia::Pixmap::new(WIDTH * scale, HEIGHT * scale).context("Cannot allocate the benchmark card");
    let art = Card::new(result).art(style, seed)?;
    let size = scale as f32;
    let zoom = tiny_skia::Transform::from_scale(size, size);
    let (mut pixels, mut shadow) = (blank()?, blank()?);
    glass::light(&mut pixels, size, 0., art.power);
    glass::shadow(&mut shadow, size)?;
    resvg::render(&tree(&art.under)?, zoom, &mut pixels.as_mut());
    pixels.draw_pixmap(0, 0, shadow.as_ref(), &Default::default(), tiny_skia::Transform::identity(), None);
    for (area, corner, blur) in art.panes {
        glass::frost(&mut pixels, area, corner, blur, size)?;
    }
    resvg::render(&tree(&art.over)?, zoom, &mut pixels.as_mut());
    Ok(pixels.encode_png()?)
}

#[cfg(test)]
mod tests {
    use super::*;

    const STYLES: [Style; 2] = [Style::Rank, Style::Standard];
    #[test]
    fn card_fields_stay_text_and_rates_keep_their_units() {
        let card = Card::new(&serde_json::json!({"model":"an-org/<text><image>","gpu":"A&B","build":"<v0.8.0>",
            "rows":{"conv":{"tps":133.4},"struct":{"tps":344.9},"prose":{"tps":63.6},"prefill":{"tps":2417}}}));
        for style in STYLES {
            let doc = card.art(style, 1).unwrap().over;
            assert!(doc.contains(">&lt;text&gt;&lt;image&gt;<"));
            assert!(doc.contains("A&amp;B"));
            assert!(doc.contains("&lt;v0.8.0&gt;"));
            assert!(doc.contains("STRUCTURED JSON"));
            for value in [">133.4<", ">345<", ">63.6<", ">2,417<"] {
                assert!(doc.contains(value));
            }
            tree(&doc).unwrap();
        }
    }
    #[test]
    fn every_card_has_the_share_size_even_without_values() {
        for style in STYLES {
            let png = render(&serde_json::json!({}), style, 1, 1).unwrap();
            let card = tiny_skia::Pixmap::decode_png(&png).unwrap();
            assert_eq!((card.width(), card.height()), (WIDTH, HEIGHT));
        }
    }
    #[test]
    fn long_names_shrink_to_the_card() {
        let name = "a-very-long-model-name-".repeat(6);
        let size = fit(&name, 700, 46., 612.).unwrap();
        let svg = format!(r#"<text font-size="{size}" font-weight="700">{name}</text>"#);
        assert!(tree(&svg).unwrap().root().bounding_box().unwrap().width() <= 613.);
    }
    #[test]
    fn prefill_shows_the_size_that_was_read() {
        assert_eq!([None, Some(16_384), Some(3_900), Some(512)].map(prefill), ["Prefill (16K)", "Prefill (16K)", "Prefill (4K)", "Prefill (512)"]);
    }
    #[test]
    fn the_brand_font_is_used() {
        let (medium, black) = (width("strata", 500, 40., 0.).unwrap(), width("strata", 900, 40., 0.).unwrap());
        assert!(medium > 0. && black > medium);
    }
    #[test]
    fn the_big_number_is_the_fastest_writing_test_never_prefill() {
        let card = |rows: Value| Card::new(&serde_json::json!({"at":1798456073159_i64,"build":"v0.2.45","rows":rows}));
        assert_eq!(card(serde_json::json!({"conv":{"tps":10},"prose":{"tps":20},"prefill":{"tps":9000}})).top(), 2);
        let est_card = card(serde_json::json!({"conv":{"tps":10,"est":true}}));
        assert!(!est_card.footer().contains("estimated"));
        assert!(est_card.footer().contains("v0.2.45"));
        for style in STYLES {
            let doc = est_card.art(style, 1).unwrap().over;
            assert!(!doc.to_lowercase().contains("estimated"), "{style:?} must never show estimated");
        }
        assert!(!card(serde_json::json!({"conv":{"tps":10,"est":false}})).footer().contains("estimated"));
    }
    #[test]
    fn chip_names_lose_their_noise_and_the_computer_is_shown() {
        assert_eq!(chip("AMD Ryzen 9 9950X 16-Core Processor"), "Ryzen 9 9950X");
        assert_eq!(chip("Intel(R) Core(TM) i9-14900K CPU @ 3.20GHz"), "Core i9-14900K");
        assert_eq!(chip("NVIDIA GeForce RTX 5090"), "RTX 5090");
        assert_eq!(chip("Apple M5 Max"), "Apple M5 Max");
        let card = Card::new(&serde_json::json!({"cpu":"AMD Ryzen 7 9800X3D 8-Core Processor","ram":"96 GB"}));
        assert_eq!(card.system, "Ryzen 7 9800X3D · 96 GB RAM");
    }
    #[test]
    fn every_rank_can_be_drawn() {
        for rank in &RANKS {
            let result = serde_json::json!({"rows":{"conv":{"tps":rank.from}}});
            let art = Card::new(&result).art(Style::Rank, 1).unwrap();
            assert!(art.over.contains(&rank.name.to_uppercase()));
            tree(&art.under).unwrap();
            tree(&art.over).unwrap();
        }
    }
}
