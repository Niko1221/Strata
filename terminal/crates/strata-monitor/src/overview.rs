use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use serde_json::Value;
use strata_client::telemetry::card_link;
use strata_client::{Json, finite};

use crate::draw::{self, Block, Corners, ROUNDED, SQUARE, Title, beside, panel, rgb};
use crate::nav;
use crate::text::{clock, grouped, left, right};
use crate::view::{shares_memory, short_gpu};

const GIB: f64 = 1_073_741_824.0;
const BLUE: Color = rgb(0x5aa9ff);
const AMBER: Color = rgb(0xf5c56b);
const RED: Color = rgb(0xf28b82);
const ACCENT: Color = rgb(0x34d399);
const GREY: Color = rgb(0x59636b);
const STATES: [&str; 5] = ["Idle", "Reading", "Generating", "Queued", "Error"];

/// How the Overview draws: Unicode blocks, ASCII, or the classic Windows console's solid look.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Glyphs {
    Unicode,
    Ascii,
    Solid,
    Braille,
}

/// One graphics card's readings in the Overview.
#[derive(Debug, Clone, PartialEq)]
struct Card {
    index: Value,
    name: Value,
    util: Option<f64>,
    mem_used: Option<f64>,
    mem_total: Option<f64>,
    temp: Option<f64>,
    power: Option<f64>,
    link: Value,
}

/// The numbers the Overview draws, from the server's `/metrics`; None where the server did not report one.
#[derive(Debug, Clone, PartialEq)]
pub struct Model {
    model: Option<String>,
    max_context: Option<f64>,
    state: &'static str,
    queued: i64,
    progress: (Option<f64>, Option<f64>),
    phase: &'static str,
    context_used: Option<f64>,
    speed: (Option<f64>, &'static str, Vec<Option<f64>>),
    cards: Vec<Card>,
    gpu_name: Option<String>,
    util: Option<f64>,
    util_hist: Vec<Option<f64>>,
    vram_used: Option<f64>,
    vram_total: Option<f64>,
    vram_hist: Vec<Option<f64>>,
    temp: Option<f64>,
    temp_hist: Vec<Option<f64>>,
    power: Option<f64>,
    power_limit: Option<f64>,
    power_hist: Vec<Option<f64>>,
    pcie_rx: Option<f64>,
    pcie_hist: Vec<Option<f64>>,
    pcie_gen: Option<f64>,
    pcie_gen_max: Option<f64>,
    pcie_width: Option<f64>,
    pcie_width_max: Option<f64>,
    gpu_count: Option<f64>,
    cpu_load: Option<f64>,
    cpu_hist: Vec<Option<f64>>,
    cores: Option<f64>,
    threads: Option<f64>,
    sockets: Option<f64>,
    disk_read: Option<f64>,
    disk_write: Option<f64>,
    disk_hist: Vec<Option<f64>>,
    ram: (Option<f64>, Option<f64>),
    expert_slots: Option<f64>,
    experts: Option<f64>,
    expert_gb: Option<f64>,
    recent: Vec<Recent>,
    sampled_at: Option<f64>,
}

/// One finished request in the Overview's table.
#[derive(Debug, Clone, PartialEq)]
struct Recent {
    time: Option<f64>,
    state: &'static str,
    prompt: Option<f64>,
    reused: Option<f64>,
    output: Option<f64>,
    tps: Option<f64>,
    duration: Option<f64>,
}

fn gib(value: &Value) -> Option<f64> {
    finite(value).map(|v| v / GIB)
}

/// The last 60 samples of one history series, scaled.
fn series(history: &Value, key: &str, scale: f64) -> Vec<Option<f64>> {
    let raw = history.list(key);
    raw[raw.len().saturating_sub(60)..]
        .iter()
        .map(|x| finite(x).map(|v| v / scale))
        .collect()
}

fn round1(value: f64) -> f64 {
    (value * 10.0).round_ties_even() / 10.0
}

/// A request's decode speed: the server's own figure, else tokens over decode time (never for a single token).
fn request_speed(row: &Value) -> Option<f64> {
    if let Some(speed) = row.num("decode_tok_s") {
        return Some(speed);
    }
    let out = row.num("output_tokens").filter(|o| *o >= 2.0)?;
    let ms = row.num("decode_ms").filter(|m| *m > 0.0)?;
    Some(round1(out / (ms / 1000.0)))
}

/// The run's average decode speed from the server's totals.
fn run_average_speed(metrics: &Value) -> Option<f64> {
    let totals = metrics.key("totals");
    let out = totals.num("output_tokens").filter(|o| *o >= 2.0)?;
    let ms = totals.num("decode_ms").filter(|m| *m > 0.0)?;
    Some(round1(out / (ms / 1000.0)))
}

fn largest(values: impl Iterator<Item = Option<f64>>) -> Option<f64> {
    values.flatten().reduce(f64::max)
}

fn sum(values: impl Iterator<Item = Option<f64>>) -> Option<f64> {
    values.flatten().reduce(|a, b| a + b)
}

/// The Overview's numbers, or None when the server does not serve `/metrics` with live state.
pub fn build(metrics: &Value) -> Option<Model> {
    let live = metrics.key("live");
    if !live.is_object() {
        return None;
    }
    let engine = metrics.key("engine");
    let hw = metrics.key("hardware");
    let fixed = metrics.key("hardware_static");
    let history = metrics.key("history");
    let recent: Vec<&Value> = metrics
        .list("requests")
        .iter()
        .filter(|r| r.is_object())
        .collect();
    let state_raw = live
        .text("state")
        .filter(|s| !s.is_empty())
        .unwrap_or("idle");
    let queued = live.num("queued").filter(|q| *q != 0.0).unwrap_or(0.0);
    let state = if engine.key("error").as_bool() == Some(true)
        || engine.text("error").is_some_and(|e| !e.is_empty())
        || state_raw == "error"
    {
        "Error"
    } else if state_raw == "reading" {
        "Reading"
    } else if state_raw == "generating" {
        "Generating"
    } else if queued > 0.0 {
        "Queued"
    } else {
        "Idle"
    };
    let active = matches!(state, "Reading" | "Generating");
    let (prompt_read, prompt_total) = (live.num("prompt_read"), live.num("prompt_total"));
    let (generated, max_tokens) = (live.num("generated"), live.num("max_tokens"));
    let progress = match (
        state,
        prompt_total.filter(|t| *t != 0.0),
        max_tokens.filter(|t| *t != 0.0),
    ) {
        ("Reading", Some(total), _) => (Some(prompt_read.unwrap_or(0.0)), Some(total)),
        ("Generating", _, Some(total)) => (Some(generated.unwrap_or(0.0)), Some(total)),
        _ => (None, None),
    };
    let last = recent.first().copied();
    let context_used = match (active, live.num("prompt_tokens"), generated) {
        (true, Some(prompt), Some(out)) => Some(prompt + out),
        _ => last.and_then(|l| Some(l.num("prompt_tokens")? + l.num("output_tokens")?)),
    };
    let tok_s = series(history, "tok_s", 1.0);
    let speed = if state == "Generating" && live.num("tok_s").is_some() {
        (live.num("tok_s"), "now")
    } else if state == "Reading" && live.num("prefill_tok_s_mean").is_some() {
        (live.num("prefill_tok_s_mean"), "reading the prompt")
    } else {
        match run_average_speed(metrics) {
            Some(average) => (Some(average), "average of the run"),
            None => (last.and_then(request_speed), "last request"),
        }
    };
    let cards: Vec<Card> = hw
        .list("gpus")
        .iter()
        .take(16)
        .filter(|c| c.is_object())
        .map(|c| Card {
            index: c.key("index").clone(),
            name: c.key("name").clone(),
            util: c.num("util"),
            mem_used: gib(c.key("mem_used")),
            mem_total: gib(c.key("mem_total")),
            temp: c.num("temp"),
            power: c.num("power"),
            link: c.clone(),
        })
        .collect();
    let cards = if cards.len() >= 2 { cards } else { Vec::new() };
    let cache_mib = engine.num("expert_cache_mib");
    let mut model = Model {
        model: engine.text("model").map(str::to_owned),
        max_context: engine.num("max_context"),
        state,
        queued: queued as i64,
        progress,
        phase: match state {
            "Idle" => "Waiting for a request",
            "Reading" => "Reading prompt",
            "Generating" => "Generating a reply",
            "Queued" => "Requests are queued",
            _ => "Model unavailable",
        },
        context_used,
        speed: (speed.0, speed.1, tok_s),
        gpu_name: fixed.text("gpu_name").map(str::to_owned),
        util: hw.num("gpu_util"),
        util_hist: series(history, "gpu_util", 1.0),
        vram_used: gib(hw.key("gpu_mem_used")),
        vram_total: gib(hw.key("gpu_mem_total"))
            .filter(|t| *t != 0.0)
            .or_else(|| {
                fixed
                    .num("gpu_vram_total_mib")
                    .filter(|m| *m != 0.0)
                    .map(|m| m / 1024.0)
            }),
        vram_hist: series(history, "gpu_mem_used", GIB),
        temp: hw.num("gpu_temp"),
        temp_hist: series(history, "gpu_temp", 1.0),
        power: hw.num("gpu_power"),
        power_limit: hw.num("gpu_power_limit"),
        power_hist: series(history, "gpu_power", 1.0),
        pcie_rx: hw.num("gpu_pcie_rx_mb"),
        pcie_hist: series(history, "gpu_pcie_rx_mb", 1.0),
        pcie_gen: hw
            .num("gpu_pcie_gen")
            .or_else(|| hw.num("gpu_pcie_gen_max")),
        pcie_gen_max: hw.num("gpu_pcie_gen_max"),
        pcie_width: hw.num("gpu_pcie_width"),
        pcie_width_max: hw.num("gpu_pcie_width_max"),
        gpu_count: fixed.num("gpu_count"),
        cpu_load: if hw.key("cpu_pct").is_null() {
            hw.num("cpu")
        } else {
            hw.num("cpu_pct")
        },
        cpu_hist: series(history, "cpu", 1.0),
        cores: fixed.num("cores"),
        threads: fixed.num("threads"),
        sockets: fixed.num("sockets"),
        disk_read: hw.num("disk_read_mb"),
        disk_write: hw.num("disk_write_mb"),
        disk_hist: series(history, "disk_read_mb", 1.0),
        ram: (gib(hw.key("ram_used")), gib(hw.key("ram_total"))),
        expert_slots: engine.num("expert_slots"),
        experts: engine.num("experts"),
        expert_gb: cache_mib.map(|m| m / 1024.0),
        recent: recent
            .iter()
            .take(6)
            .map(|r| {
                let finish = r
                    .text("finish_reason")
                    .filter(|f| !f.is_empty())
                    .or_else(|| r.text("finish"));
                let error = r.key("error").as_bool() == Some(true)
                    || r.text("error").is_some_and(|e| !e.is_empty());
                Recent {
                    time: r.num("time"),
                    state: if error {
                        "Error"
                    } else if matches!(finish, Some("cancelled" | "error" | "abort")) {
                        "Stopped"
                    } else {
                        "Done"
                    },
                    prompt: r.num("prompt_tokens"),
                    reused: r.num("reused"),
                    output: r.num("output_tokens"),
                    tps: request_speed(r),
                    duration: r.num("duration_s"),
                }
            })
            .collect(),
        sampled_at: metrics.num("time"),
        cards,
    };
    if !model.cards.is_empty() {
        let cards = &model.cards;
        model.util = largest(cards.iter().map(|c| c.util));
        model.vram_used = sum(cards.iter().map(|c| c.mem_used));
        model.vram_total = sum(cards.iter().map(|c| c.mem_total));
        model.vram_hist = model
            .vram_used
            .map(|v| vec![Some(v); 60])
            .unwrap_or_default();
        model.temp = largest(cards.iter().map(|c| c.temp));
        model.power = sum(cards.iter().map(|c| c.power));
        model.power_limit = sum(cards.iter().map(|c| c.link.num("power_limit")));
        model.gpu_count = Some(cards.len() as f64);
        let slow = hw.key("gpu_pcie_bottleneck");
        if slow.is_object() {
            model.pcie_gen = slow.num("gen").or_else(|| slow.num("gen_max"));
            model.pcie_gen_max = slow.num("gen_max");
            model.pcie_width = slow.num("width");
            model.pcie_width_max = slow.num("width_max");
        }
    }
    Some(model)
}

/// The Overview's colours.
struct Palette {
    accent: Option<Color>,
    blue: Option<Color>,
    amber: Option<Color>,
    red: Option<Color>,
}

fn style(color: Option<Color>) -> Style {
    draw::tint(color)
}

fn dim() -> Style {
    draw::dim()
}

/// A sparkline of the last `width` samples; blanks where a sample is missing.
fn spark(
    values: &[Option<f64>],
    width: usize,
    glyphs: Glyphs,
    lo: Option<f64>,
    hi: Option<f64>,
) -> Line<'static> {
    let shown = &values[values.len().saturating_sub(width)..];
    let present: Vec<f64> = shown.iter().flatten().copied().collect();
    if present.is_empty() {
        return Line::from(" ".repeat(width));
    }
    let low = lo.unwrap_or_else(|| present.iter().copied().fold(f64::INFINITY, f64::min));
    let mut high = hi.unwrap_or_else(|| present.iter().copied().fold(f64::NEG_INFINITY, f64::max));
    if high - low < 1e-9 {
        high = low + 1.0;
    }
    let mut spans = vec![Span::raw(" ".repeat(width - shown.len()))];
    if glyphs == Glyphs::Solid {
        for value in shown {
            spans.push(match value {
                None => Span::raw(" "),
                Some(v) => {
                    let f = (v - low) / (high - low);
                    if f < 0.25 {
                        Span::styled("▄", Style::new().fg(Color::DarkGray))
                    } else if f < 0.6 {
                        Span::raw("▄")
                    } else {
                        Span::raw("█")
                    }
                }
            });
        }
        return Line::from(spans);
    }
    let ramp: Vec<char> = if glyphs == Glyphs::Ascii {
        ".:-=+*#@"
    } else {
        "▁▂▃▄▅▆▇█"
    }
    .chars()
    .collect();
    let cells: String = shown
        .iter()
        .map(|value| match value {
            None => ' ',
            Some(v) => ramp[(((v - low) / (high - low) * 7.999) as i64).clamp(0, 7) as usize],
        })
        .collect();
    spans.push(Span::raw(cells));
    Line::from(spans)
}

/// A bar `width` cells long, `fraction` of it filled.
fn bar(
    fraction: Option<f64>,
    width: usize,
    glyphs: Glyphs,
    color: Option<Color>,
    color_on: bool,
) -> Line<'static> {
    let filled =
        |f: f64| ((f.clamp(0.0, 1.0) * width as f64).round_ties_even() as usize).min(width);
    if glyphs == Glyphs::Solid {
        let n = fraction.map_or(0, filled);
        return Line::from(vec![
            Span::styled("█".repeat(n), style(color)),
            Span::styled("▄".repeat(width - n), Style::new().fg(Color::DarkGray)),
        ]);
    }
    let (full, hollow) = if glyphs == Glyphs::Ascii {
        ("#", ".")
    } else {
        ("█", "░")
    };
    let grey = if color_on { Some(GREY) } else { None };
    match fraction {
        None => Line::from(Span::styled(hollow.repeat(width), style(grey))),
        Some(f) => {
            let n = filled(f);
            Line::from(vec![
                Span::styled(full.repeat(n), style(color)),
                Span::styled(hollow.repeat(width - n), style(grey)),
            ])
        }
    }
}

fn fmt(value: Option<f64>, digits: usize, unit: &str) -> String {
    value.map_or_else(
        || "--".to_owned(),
        |v| format!("{}{unit}", grouped(v, digits)),
    )
}

fn k(value: Option<f64>) -> String {
    match value {
        None => "--".to_owned(),
        Some(v) if v >= 1024.0 => format!("{:.0}K", v / 1024.0),
        Some(v) => format!("{v:.0}"),
    }
}

/// The first of `options` that fits `room` characters, else the last one cut.
fn fitting(options: &[String], room: usize) -> String {
    options
        .iter()
        .find(|s| s.chars().count() <= room)
        .cloned()
        .unwrap_or_else(|| {
            options
                .last()
                .map(|s| s.chars().take(room).collect())
                .unwrap_or_default()
        })
}

/// One tile: a title in its top edge, a big figure, a dim line and a sparkline.
#[allow(clippy::too_many_arguments)]
fn tile(
    title: &str,
    big: String,
    sub: &[String],
    series: Line<'static>,
    width: usize,
    accent: Option<Color>,
    corners: Corners,
) -> Block {
    let sub = fitting(sub, width.saturating_sub(4));
    let mut styled_series = series;
    for span in &mut styled_series.spans {
        if span.style.fg.is_none() {
            span.style = span.style.patch(style(accent));
        }
    }
    panel(
        vec![
            Line::from(Span::styled(big, Style::new().add_modifier(Modifier::BOLD))),
            Line::from(Span::styled(sub, dim())),
            styled_series,
        ],
        Some(Line::from(Span::styled(title.to_owned(), dim()))),
        Title::Left,
        width,
        corners,
        dim(),
        None,
    )
}

/// One line per card (up to 4) with a load bar and that card's own PCIe link.
fn cards_strip(
    cards: &[Card],
    glyphs: Glyphs,
    accent: Option<Color>,
    color_on: bool,
    width: usize,
) -> Block {
    let ascii = glyphs == Glyphs::Ascii;
    let mut out = vec![Line::from(Span::styled("Cards", draw::bold(accent)))];
    let shown = &cards[..cards.len().min(4)];
    let names: Vec<String> = shown.iter().map(|c| short_gpu(c.name.as_str())).collect();
    let pad = names
        .iter()
        .map(|n| n.chars().count())
        .max()
        .unwrap_or(0)
        .min(16);
    let mut heads = Vec::new();
    let mut tails = Vec::new();
    for (card, name) in shown.iter().zip(&names) {
        let index = if card.index.is_null() {
            "?".to_owned()
        } else {
            crate::text::shown(&card.index)
        };
        let short: String = name.chars().take(pad).collect();
        heads.push(format!("GPU {index}  {}  ", left(&short, pad)));
        let memory = match (card.mem_used, card.mem_total) {
            (Some(used), Some(total)) => format!(
                "{} / {} GB",
                fmt(Some(used), 1, ""),
                fmt(Some(total), 0, "")
            ),
            _ if shares_memory(&card.name) => "shared memory".to_owned(),
            _ => "-- GB".to_owned(),
        };
        let temp = format!(
            "{} {}",
            fmt(card.temp, 0, ""),
            if ascii { "C" } else { "°C" }
        );
        tails.push(format!(
            "  {} %   {}  {}   {} W",
            right(&fmt(card.util, 0, ""), 3),
            left(&memory, 14),
            right(&temp, 6),
            right(&fmt(card.power, 0, ""), 4)
        ));
    }
    let link_of = |card: &Card, gap: bool, generation: bool| {
        if shares_memory(&card.name) {
            String::new()
        } else {
            card_link(&card.link, gap, generation)
        }
    };
    let mut links: Vec<String> = shown.iter().map(|c| link_of(c, true, true)).collect();
    let mut column = links.iter().map(|l| l.chars().count()).max().unwrap_or(0);
    let room = width as i64
        - heads
            .iter()
            .zip(&tails)
            .map(|(h, t)| (h.chars().count() + 10 + t.chars().count()) as i64)
            .max()
            .unwrap_or(0)
        - 2;
    for form in [Some((false, true)), Some((false, false)), None] {
        if column == 0 || column as i64 <= room {
            break;
        }
        links = shown
            .iter()
            .map(|c| form.map_or_else(String::new, |(gap, generation)| link_of(c, gap, generation)))
            .collect();
        column = links.iter().map(|l| l.chars().count()).max().unwrap_or(0);
    }
    for ((card, head), (tail, link)) in shown.iter().zip(&heads).zip(tails.iter().zip(&links)) {
        let mut spans = vec![Span::raw(head.clone())];
        spans.extend(bar(card.util.map(|u| u / 100.0), 10, glyphs, accent, color_on).spans);
        let end = if column > 0 {
            format!("  {}", right(link, column))
        } else {
            String::new()
        };
        spans.push(Span::raw(format!("{tail}{end}")));
        out.push(Line::from(spans));
    }
    if cards.len() > 4 {
        out.push(Line::from(Span::styled(
            format!("+ {} more cards: press 5", cards.len() - 4),
            dim(),
        )));
    }
    out.push(Line::default());
    out
}

/// How the Overview is drawn.
pub struct Look<'a> {
    pub width: usize,
    pub height: usize,
    pub connection: &'a str,
    pub state: &'a str,
    pub frozen: bool,
    pub glyphs: Glyphs,
    pub color: bool,
    pub light: bool,
    pub connect: bool,
    pub now: f64,
    pub bullet: &'a str,
}

/// The Overview: heading, tabs, model state, eight tiles, the card strip, bars and the recent requests.
pub fn render(model: &Model, look: &Look<'_>) -> Block {
    let width = look.width;
    let height = look.height;
    let ascii = look.glyphs == Glyphs::Ascii;
    let dot = if ascii { "-" } else { "·" };
    let solid = look.glyphs == Glyphs::Solid;
    let corners = if ascii || solid { SQUARE } else { ROUNDED };
    let palette = if !look.color {
        Palette {
            accent: None,
            blue: None,
            amber: None,
            red: None,
        }
    } else if solid {
        Palette {
            accent: Some(Color::LightGreen),
            blue: Some(Color::LightBlue),
            amber: Some(Color::Yellow),
            red: Some(Color::Red),
        }
    } else {
        Palette {
            accent: Some(if look.light { rgb(0x0c8a60) } else { ACCENT }),
            blue: Some(BLUE),
            amber: Some(AMBER),
            red: Some(RED),
        }
    };
    let accent = palette.accent;
    let state = model.state;
    let state_color = match state {
        "Reading" => palette.blue,
        "Generating" => accent,
        "Queued" => palette.amber,
        "Error" => palette.red,
        _ => None,
    };
    let state_style = if state == "Idle" {
        dim()
    } else {
        style(state_color)
    };
    let age = model.sampled_at.map(|t| look.now - t);
    let mut marker = if look.frozen {
        "FROZEN"
    } else {
        match look.state {
            "connected" => "LIVE",
            "stale" => "STALE",
            "connecting" => "CONNECTING",
            "disconnected" => "DISCONNECTED",
            "auth_required" => "AUTH REQUIRED",
            "incompatible" => "INCOMPATIBLE",
            _ => "STALE",
        }
    };
    if marker == "LIVE" && age.is_some_and(|a| a > 6.0) {
        marker = "STALE";
    }
    let (ctx_used, ctx_max) = (model.context_used, model.max_context);
    let (done, total) = model.progress;
    let pct = match (done, total.filter(|t| *t != 0.0)) {
        (Some(d), Some(t)) => Some((100.0 * d / t).round_ties_even() as i64),
        _ => None,
    };
    let pct_text = |words: &str| {
        let tail = match pct {
            Some(p) if matches!(state, "Reading" | "Generating") => format!(" {dot} {p}%"),
            _ => String::new(),
        };
        format!(
            "{}{words}{tail}",
            if ascii {
                "* ".to_owned()
            } else {
                format!("{} ", look.bullet)
            }
        )
    };
    let marker_style = if marker == "LIVE" {
        draw::bold(accent)
    } else {
        draw::bold(Some(Color::Yellow))
    };
    let right_part = |words: &str| {
        vec![
            Span::styled(pct_text(words), state_style),
            Span::raw("   "),
            Span::styled(format!("[{marker}]"), marker_style),
        ]
    };
    let width_of = |spans: &[Span<'_>]| {
        spans
            .iter()
            .map(|s| s.content.chars().count())
            .sum::<usize>()
    };
    let mut right_spans = right_part(model.phase);
    let mut label = format!(
        "{} {}",
        model.model.clone().unwrap_or_default(),
        if ctx_max.is_some_and(|c| c != 0.0) {
            k(ctx_max)
        } else {
            String::new()
        }
    )
    .trim()
    .to_owned();
    let prefix = "STRATA  Overview   ";
    let mut connection = look.connection.to_owned();
    let room = |right: &[Span<'_>]| width as i64 - width_of(right) as i64 - 2 - prefix.len() as i64;
    let fits = |connection: &str, label: &str, room: i64| {
        (connection.chars().count() + 3 + label.chars().count()) as i64 <= room
    };
    let mut space = room(&right_spans);
    if !fits(&connection, &label, space) {
        right_spans = right_part(state);
        space = room(&right_spans);
    }
    if !fits(&connection, &label, space) {
        let tail = if ctx_max.is_some_and(|c| c != 0.0) {
            k(ctx_max)
        } else {
            String::new()
        };
        let name = model.model.clone().unwrap_or_default();
        let keep = space - connection.chars().count() as i64 - 3 - tail.chars().count() as i64 - 2;
        let ellipsis = if ascii { "." } else { "…" };
        if !name.is_empty() && keep >= 6 {
            label = format!(
                "{}{ellipsis}{}",
                name.chars().take(keep as usize).collect::<String>(),
                if tail.is_empty() {
                    String::new()
                } else {
                    format!(" {tail}")
                }
            );
        } else {
            label = String::new();
            if connection.chars().count() as i64 > space {
                let keep = (space - 1).max(8) as usize;
                connection = format!(
                    "{}{ellipsis}",
                    connection.chars().take(keep).collect::<String>()
                );
            }
        }
    }
    let mut head = vec![
        Span::styled(prefix, draw::bold(accent)),
        Span::styled(
            format!("{connection}{}", if label.is_empty() { "" } else { "   " }),
            draw::bold(accent),
        ),
        Span::styled(label, Style::new().add_modifier(Modifier::BOLD)),
    ];
    let pad = width
        .saturating_sub(width_of(&head) + width_of(&right_spans))
        .max(2);
    head.push(Span::raw(" ".repeat(pad)));
    head.extend(right_spans);
    let wide = width.min(110);
    let tabs = nav::styled(0, wide, look.connect, style(accent));
    let rule = Line::from(Span::styled(
        (if ascii { "-" } else { "─" }).repeat(wide),
        dim(),
    ));

    let bar_width = 20.max(wide.saturating_sub(2));
    let mut state_line = vec![Span::styled("Model state  ", draw::bold(accent))];
    for name in STATES {
        let text = if name == state {
            format!("[{name}]")
        } else {
            name.to_owned()
        };
        let styled = if name == state && state != "Idle" {
            style(state_color)
        } else if name == state {
            Style::new().add_modifier(Modifier::BOLD)
        } else {
            dim()
        };
        state_line.push(Span::styled(format!("{text}  "), styled));
    }
    let tokens = |v: f64| grouped(v, 0);
    let mut right_text = match (done, total.filter(|t| *t != 0.0)) {
        (Some(d), Some(t)) => format!(
            "{} / {} tokens {dot} {}%",
            tokens(d),
            tokens(t),
            pct.unwrap_or(0)
        ),
        _ if model.queued != 0 => format!("{} queued", model.queued),
        _ => String::new(),
    };
    let used_now = width_of(&state_line);
    if let (Some(d), Some(t)) = (done, total.filter(|t| *t != 0.0)) {
        if used_now + 2 + right_text.chars().count() > wide {
            right_text = format!("{} / {} {dot} {}%", tokens(d), tokens(t), pct.unwrap_or(0));
            if used_now + 2 + right_text.chars().count() > wide {
                right_text = format!("{}%", pct.unwrap_or(0));
            }
        }
    }
    let gap = wide
        .saturating_sub(used_now + right_text.chars().count())
        .max(2);
    state_line.push(Span::styled(
        format!("{}{right_text}", " ".repeat(gap)),
        dim(),
    ));
    let fraction = match (done, total.filter(|t| *t != 0.0)) {
        (Some(d), Some(t)) => Some(d / t),
        _ => None,
    };
    let state_bar = bar(
        fraction,
        bar_width,
        look.glyphs,
        if state == "Idle" { accent } else { state_color },
        look.color,
    );

    let ncards = model.cards.len();
    let tile_width = 18.max(wide.saturating_sub(3) / 4);
    let inner = tile_width.saturating_sub(4);
    let unified = shares_memory(&model.gpu_name.clone().map_or(Value::Null, Value::String));
    let (speed, speed_note, speed_hist) = &model.speed;
    let gpu_sub: Vec<String> = if ncards > 0 {
        vec![
            format!("busiest of {ncards} cards"),
            "busiest card".to_owned(),
        ]
    } else if model.gpu_count.is_none_or(|c| c == 1.0) {
        vec![short_gpu(model.gpu_name.as_deref())]
    } else {
        vec![format!(
            "{} +{}",
            short_gpu(model.gpu_name.as_deref()),
            model.gpu_count.unwrap_or(1.0) as i64 - 1
        )]
    };
    let memory_tile = if unified && model.vram_total.is_none() {
        tile(
            "Memory",
            format!(
                "{} / {} GB",
                fmt(model.ram.0, 1, ""),
                fmt(model.ram.1, 0, "")
            ),
            &[
                "shared with graphics".to_owned(),
                "shared memory".to_owned(),
            ],
            spark(&[], inner, look.glyphs, Some(0.0), None),
            tile_width,
            accent,
            corners,
        )
    } else {
        let sub = if ncards > 0 {
            vec![format!("all {ncards} cards")]
        } else if let Some(slots) = model.expert_slots {
            vec![
                format!("{} experts cached", grouped(slots.trunc(), 0)),
                format!("{} experts", grouped(slots.trunc(), 0)),
            ]
        } else {
            vec!["graphics memory".to_owned()]
        };
        tile(
            "VRAM",
            format!(
                "{} / {} GB",
                fmt(model.vram_used, 1, ""),
                fmt(model.vram_total, 0, "")
            ),
            &sub,
            spark(
                &model.vram_hist,
                inner,
                look.glyphs,
                Some(0.0),
                model.vram_total,
            ),
            tile_width,
            accent,
            corners,
        )
    };
    let tiles_top = vec![
        tile(
            "Speed",
            if speed.is_some() {
                format!("{} tok/s", fmt(*speed, 1, ""))
            } else {
                "-- tok/s".to_owned()
            },
            &[(*speed_note).to_owned()],
            spark(speed_hist, inner, look.glyphs, None, None),
            tile_width,
            accent,
            corners,
        ),
        tile(
            "GPU load",
            format!("{} %", fmt(model.util, 0, "")),
            &gpu_sub,
            spark(&model.util_hist, inner, look.glyphs, Some(0.0), Some(100.0)),
            tile_width,
            accent,
            corners,
        ),
        memory_tile,
        tile(
            "GPU temp",
            if ascii {
                format!("{} C", fmt(model.temp, 0, ""))
            } else {
                format!("{} °C", fmt(model.temp, 0, ""))
            },
            &[if ncards > 0 {
                "hottest card".to_owned()
            } else {
                String::new()
            }],
            spark(
                &model.temp_hist,
                inner,
                look.glyphs,
                Some(20.0),
                Some(100.0),
            ),
            tile_width,
            palette.amber.filter(|_| look.color),
            corners,
        ),
    ];
    let generation = model.pcie_gen.filter(|g| *g != 0.0);
    let mut link = generation.map_or_else(|| "PCIe".to_owned(), |g| format!("Gen{}", g as i64));
    if let Some(w) = model.pcie_width.filter(|w| *w != 0.0) {
        link = format!("{link} x{}", w as i64);
        if let Some(cap) = model.pcie_width_max.filter(|c| *c > w) {
            link.push_str(&format!(" of x{}", cap as i64));
        }
    }
    let link_note = match (generation, model.pcie_gen_max.filter(|g| *g != 0.0)) {
        (Some(g), Some(max)) if g < max => format!("idle, max Gen{}", max as i64),
        _ => String::new(),
    };
    let cpu_sub: Vec<String> = match (
        model.sockets,
        model.cores.filter(|c| *c != 0.0),
        model.threads.filter(|t| *t != 0.0),
    ) {
        (Some(s), Some(c), _) if s > 1.0 => vec![
            format!("{} CPUs {dot} {} cores", s as i64, c as i64),
            format!("{} CPUs", s as i64),
        ],
        (_, Some(c), Some(t)) => vec![
            format!("{} cores {dot} {} threads", c as i64, t as i64),
            format!("{} cores", c as i64),
            format!("{} threads", t as i64),
        ],
        (_, _, Some(t)) => vec![format!("{} threads", t as i64)],
        _ => vec![String::new()],
    };
    let limit = model.power_limit.filter(|l| *l != 0.0);
    let power_sub = if ncards == 0 {
        limit.map_or_else(String::new, |l| {
            format!("of {} W limit", fmt(Some(l), 0, ""))
        })
    } else {
        let together = limit.map_or_else(
            || format!("{ncards} cards"),
            |l| format!("{ncards} cards {dot} limit {} W", fmt(Some(l), 0, "")),
        );
        if together.chars().count() <= inner {
            together
        } else {
            format!("{ncards} cards")
        }
    };
    let pcie_tile = if unified {
        tile(
            "PCIe",
            "not used".to_owned(),
            &["memory is shared".to_owned(), "memory shared".to_owned()],
            spark(&[], inner, look.glyphs, Some(0.0), None),
            tile_width,
            accent,
            corners,
        )
    } else {
        let sub = if !link_note.is_empty() {
            vec![link_note]
        } else if ncards > 0 {
            vec![
                format!("slowest of {ncards} cards"),
                "slowest card".to_owned(),
            ]
        } else if let Some(rx) = model.pcie_rx {
            vec![
                format!("to GPU {} MB/s", fmt(Some(rx), 0, "")),
                format!("{} MB/s", fmt(Some(rx), 0, "")),
            ]
        } else {
            vec!["to GPU --".to_owned()]
        };
        tile(
            "PCIe",
            link,
            &sub,
            spark(&model.pcie_hist, inner, look.glyphs, Some(0.0), None),
            tile_width,
            accent,
            corners,
        )
    };
    let tiles_bottom = vec![
        tile(
            "Power",
            format!("{} W", fmt(model.power, 0, "")),
            &[power_sub],
            spark(&model.power_hist, inner, look.glyphs, Some(0.0), None),
            tile_width,
            accent,
            corners,
        ),
        pcie_tile,
        tile(
            "CPU",
            format!("{} %", fmt(model.cpu_load, 0, "")),
            &cpu_sub,
            spark(&model.cpu_hist, inner, look.glyphs, Some(0.0), Some(100.0)),
            tile_width,
            accent,
            corners,
        ),
        tile(
            "Disk read",
            format!("{} MB/s", fmt(model.disk_read, 1, "")),
            &[model.disk_write.map_or_else(
                || "write --".to_owned(),
                |w| format!("write {} MB/s", fmt(Some(w), 1, "")),
            )],
            spark(&model.disk_hist, inner, look.glyphs, Some(0.0), None),
            tile_width,
            accent,
            corners,
        ),
    ];
    let widths = [tile_width; 4];

    let left_width = 32.max(wide * 2 / 5);
    let fraction_of = |a: Option<f64>, b: Option<f64>| match (a, b.filter(|b| *b != 0.0)) {
        (Some(a), Some(b)) => Some(a / b),
        _ => None,
    };
    let used_context = fraction_of(ctx_used, ctx_max);
    let ram_fraction = fraction_of(model.ram.0, model.ram.1);
    let mut bars = Vec::new();
    bars.push(Line::from(vec![
        Span::styled("Context fill  ", draw::bold(accent)),
        Span::raw(format!(
            "{} / {}{}",
            k(ctx_used),
            k(ctx_max),
            used_context.map_or_else(String::new, |u| format!("  {:.0}%", u * 100.0))
        )),
    ]));
    bars.push(bar(
        used_context,
        left_width,
        look.glyphs,
        accent,
        look.color,
    ));
    bars.push(Line::from(vec![
        Span::raw("Experts in VRAM   "),
        Span::styled(
            format!(
                "{}{}",
                fmt(model.expert_slots, 0, ""),
                model
                    .expert_gb
                    .map_or_else(String::new, |g| format!(" {dot} {g:.1} GB"))
            ),
            dim(),
        ),
    ]));
    bars.push(bar(
        fraction_of(model.expert_slots, model.experts),
        left_width,
        look.glyphs,
        accent,
        look.color,
    ));
    bars.push(Line::from(vec![
        Span::raw("System RAM        "),
        Span::styled(
            format!(
                "{} / {} GB",
                fmt(model.ram.0, 1, ""),
                fmt(model.ram.1, 0, "")
            ),
            dim(),
        ),
    ]));
    let ram_color = if ram_fraction.is_some_and(|f| f > 0.9) && look.color {
        palette.red
    } else {
        accent
    };
    bars.push(bar(
        ram_fraction,
        left_width,
        look.glyphs,
        ram_color,
        look.color,
    ));

    let narrow = wide.saturating_sub(left_width + 3) < 52;
    let strip_rows = if ncards > 0 {
        1 + ncards.min(4) + usize::from(ncards > 4) + 1
    } else {
        0
    };
    let show = 2.max(6.min(height.saturating_sub(20 + strip_rows)));
    let headers: Vec<(&str, bool)> = if narrow {
        vec![
            ("TIME", false),
            ("STATE", false),
            ("IN", true),
            ("OUT", true),
            ("TOK/S", true),
            ("TOOK", true),
        ]
    } else {
        vec![
            ("TIME", false),
            ("STATUS", false),
            ("PROMPT", true),
            ("REUSED", true),
            ("OUTPUT", true),
            ("TOK/S", true),
            ("DURATION", true),
        ]
    };
    let mut rows: Vec<Vec<(String, Style)>> = Vec::new();
    for r in model.recent.iter().take(show) {
        let state_style = match r.state {
            "Done" => style(accent),
            "Error" => style(palette.red),
            _ => style(palette.amber),
        };
        let mut cells = vec![
            (
                if r.time.is_some_and(|t| t != 0.0) {
                    clock(r.time)
                } else {
                    "--".to_owned()
                },
                Style::new(),
            ),
            (
                r.state.to_owned(),
                if look.color {
                    state_style
                } else {
                    Style::new()
                },
            ),
            (fmt(r.prompt, 0, ""), Style::new()),
            (fmt(r.reused, 0, ""), Style::new()),
            (fmt(r.output, 0, ""), Style::new()),
            (fmt(r.tps, 1, ""), Style::new()),
            (fmt(r.duration, 1, " s"), Style::new()),
        ];
        if narrow {
            cells.remove(3);
        }
        rows.push(cells);
    }
    if model.recent.is_empty() {
        let mut cells = vec![("No requests yet".to_owned(), Style::new())];
        cells.extend((1..headers.len()).map(|_| (String::new(), Style::new())));
        rows.push(cells);
    }
    let column_widths: Vec<usize> = headers
        .iter()
        .enumerate()
        .map(|(i, (h, _))| {
            rows.iter()
                .map(|r| r[i].0.chars().count())
                .chain([h.len()])
                .max()
                .unwrap_or(0)
        })
        .collect();
    let between = if narrow { " " } else { "  " };
    let table_line = |cells: Vec<(String, Style)>| {
        let mut spans = Vec::new();
        for (i, (text, cell_style)) in cells.into_iter().enumerate() {
            if i > 0 {
                spans.push(Span::raw(between));
            }
            let width = column_widths[i];
            let text = if headers[i].1 {
                right(&text, width)
            } else {
                left(&text, width)
            };
            spans.push(Span::styled(text, cell_style));
        }
        Line::from(spans)
    };
    let mut table = vec![
        Line::from(Span::styled("Recent requests", draw::bold(accent))),
        table_line(
            headers
                .iter()
                .map(|(h, _)| ((*h).to_owned(), dim()))
                .collect(),
        ),
    ];
    table.extend(rows.into_iter().map(table_line));
    let table_width = table.iter().map(draw::width).max().unwrap_or(0);
    let bottom = beside(vec![bars, table], &[left_width, table_width], 3);

    let tight = height < 24;
    let keys = if width < 100 {
        format!(
            "{} views   / filter   Space freeze   r refresh   t theme   ? help   q quit",
            nav::keys(look.connect)
        )
    } else {
        format!(
            "{} views   / filter   Space freeze   r refresh   t theme   b open in browser   ? help   q quit",
            nav::keys(look.connect)
        )
    };
    let mut parts: Block = vec![
        Line::from(head),
        tabs,
        rule,
        Line::from(state_line),
        state_bar,
    ];
    if !tight {
        parts.push(Line::default());
    }
    parts.extend(beside(tiles_top, &widths, 1));
    parts.extend(beside(tiles_bottom, &widths, 1));
    if ncards > 0 && !tight {
        parts.push(Line::default());
        parts.extend(cards_strip(
            &model.cards,
            look.glyphs,
            accent,
            look.color,
            width,
        ));
    }
    parts.extend(bottom);
    if !tight {
        parts.push(Line::default());
    }
    parts.push(Line::from(Span::styled(keys, dim())));
    draw::cropped(parts, width)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    const NOW: f64 = 1_000_000.0;

    fn hist(base: f64, amp: f64) -> Value {
        json!(
            (0..60)
                .map(|i| base + amp * f64::from((i * 7) % 5) / 4.0)
                .collect::<Vec<_>>()
        )
    }

    fn metrics(state: &str) -> Value {
        let reading = state == "reading";
        let generating = state == "generating";
        json!({
            "time": NOW,
            "engine": {"model": "IQ3_S", "max_context": 131072, "expert_slots": 1644, "experts": 5120, "expert_cache_mib": 3280},
            "live": {"state": state, "queued": 0, "prompt_read": if reading { json!(35610) } else { Value::Null },
                     "prompt_total": if reading { json!(36742) } else { Value::Null }, "prompt_tokens": 36742,
                     "generated": if generating { 120 } else { 0 }, "max_tokens": 4096,
                     "tok_s": if generating { json!(50.4) } else { Value::Null }, "prefill_tok_s_mean": 820.0},
            "hardware": {"gpu_util": 88, "gpu_mem_used": 11.2 * GIB, "gpu_mem_total": 12.0 * GIB, "gpu_temp": 54, "gpu_power": 114,
                         "gpu_power_limit": 250, "gpu_pcie_rx_mb": 18237, "gpu_pcie_gen": 4, "gpu_pcie_width": 16, "cpu": 14,
                         "ram_used": 58.5 * GIB, "ram_total": 63.0 * GIB, "disk_read_mb": 0.1, "disk_write_mb": 0.0},
            "hardware_static": {"gpu_name": "RTX 5070", "gpu_count": 1, "cores": 6, "threads": 12},
            "history": {"tok_s": hist(40.0, 10.0), "gpu_util": hist(80.0, 10.0), "gpu_mem_used": vec![11.2 * GIB; 60],
                        "gpu_temp": vec![54; 60], "gpu_power": hist(110.0, 10.0), "gpu_pcie_rx_mb": hist(10000.0, 9000.0),
                        "cpu": hist(10.0, 8.0), "disk_read_mb": hist(0.0, 3.0)},
            "requests": [{"id": "a", "time": NOW - 5.0, "duration_s": 429.8, "finish_reason": "stop", "prompt_tokens": 17183,
                          "reused": 0, "output_tokens": 19511, "decode_ms": 386000},
                         {"id": "b", "time": NOW - 9.0, "duration_s": 4.0, "finish_reason": "stop", "prompt_tokens": 626,
                          "reused": 0, "output_tokens": 11, "decode_ms": 410}],
            "totals": {"requests": 12, "prompt_tokens": 90000, "reused": 5000, "output_tokens": 40000,
                       "prompt_ms": 120000.0, "decode_ms": 1000000.0},
        })
    }

    fn model(raw: &Value) -> Model {
        build(raw).unwrap()
    }

    fn look(width: usize, height: usize, glyphs: Glyphs) -> Look<'static> {
        Look {
            width,
            height,
            connection: "http://127.0.0.1:8080",
            state: "connected",
            frozen: false,
            glyphs,
            color: glyphs != Glyphs::Ascii,
            light: false,
            connect: true,
            now: NOW,
            bullet: "●",
        }
    }

    fn shown(raw: &Value, look: &Look<'_>) -> String {
        let block = render(&model(raw), look);
        let text = draw::text_of(&block);
        assert!(
            block.iter().all(|line| draw::width(line) <= look.width),
            "{text}"
        );
        text
    }

    fn draw(raw: &Value, width: usize, height: usize) -> String {
        shown(raw, &look(width, height, Glyphs::Unicode))
    }

    fn plain(line: Line<'static>) -> String {
        line.spans.iter().map(|s| s.content.to_string()).collect()
    }

    fn card(index: u32) -> Value {
        json!({"index": index, "name": "NVIDIA RTX A4000", "util": 3, "mem_used": GIB, "mem_total": 16.0 * GIB, "temp": 40,
               "power": 20, "power_limit": 140, "pcie_gen": 1, "pcie_gen_max": 4, "pcie_width": 16, "pcie_width_max": 16})
    }

    #[test]
    fn reading_shows_the_prompt_progress() {
        let m = model(&metrics("reading"));
        assert_eq!(m.state, "Reading");
        assert_eq!(m.progress, (Some(35610.0), Some(36742.0)));
        assert_eq!(
            (m.context_used, m.max_context),
            (Some(36742.0), Some(131072.0))
        );
        assert_eq!((m.speed.0, m.speed.1), (Some(820.0), "reading the prompt"));
    }

    #[test]
    fn generating_uses_the_live_rate_and_prompt_plus_generated_for_context() {
        let m = model(&metrics("generating"));
        assert_eq!(m.state, "Generating");
        assert_eq!((m.speed.0, m.speed.1), (Some(50.4), "now"));
        assert_eq!(m.context_used, Some(36742.0 + 120.0));
        assert_eq!(m.progress, (Some(120.0), Some(4096.0)));
    }

    #[test]
    fn idle_shows_the_run_average() {
        let m = model(&metrics("idle"));
        assert_eq!(m.state, "Idle");
        assert_eq!((m.speed.0, m.speed.1), (Some(40.0), "average of the run"));
        assert_eq!(m.context_used, Some(17183.0 + 19511.0));
        assert_eq!(m.progress, (None, None));
        assert!(draw(&metrics("idle"), 110, 30).contains("average of the run"));
    }

    #[test]
    fn the_run_average_is_token_weighted_and_never_invented() {
        let average = |totals: Value| run_average_speed(&json!({"totals": totals}));
        assert_eq!(
            average(json!({"output_tokens": 40000, "decode_ms": 1000000.0})),
            Some(40.0)
        );
        assert_eq!(
            average(json!({"output_tokens": 19522, "decode_ms": 386410.0})),
            Some(50.5)
        );
        for totals in [
            Value::Null,
            json!({}),
            json!({"output_tokens": 0, "decode_ms": 100.0}),
            json!({"output_tokens": 1, "decode_ms": 100.0}),
            json!({"output_tokens": 500, "decode_ms": 0}),
            json!({"output_tokens": 500}),
            json!({"decode_ms": 500.0}),
            json!({"output_tokens": true, "decode_ms": 5.0}),
            json!({"output_tokens": "9", "decode_ms": 3.0}),
        ] {
            assert_eq!(average(totals.clone()), None, "{totals}");
        }
        assert_eq!(run_average_speed(&json!({})), None);
    }

    #[test]
    fn without_totals_idle_falls_back_to_the_last_request() {
        let mut raw = metrics("idle");
        raw.as_object_mut().unwrap().remove("totals");
        let m = model(&raw);
        assert_eq!((m.speed.0, m.speed.1), (Some(50.5), "last request"));
        raw["totals"] = json!({"requests": 0, "output_tokens": 0, "decode_ms": 0.0});
        assert_eq!(model(&raw).speed.1, "last request");
    }

    #[test]
    fn queued_and_error() {
        let mut raw = metrics("idle");
        raw["live"] = json!({"state": "idle", "queued": 3});
        assert_eq!(model(&raw).state, "Queued");
        let mut raw = metrics("idle");
        raw["engine"] = json!({"model": "x", "error": "boom"});
        assert_eq!(model(&raw).state, "Error");
    }

    #[test]
    fn hardware_is_in_gb() {
        let m = model(&metrics("reading"));
        assert!((m.vram_used.unwrap() - 11.2).abs() < 1e-9);
        assert_eq!(m.vram_total, Some(12.0));
        assert!((m.ram.0.unwrap() - 58.5).abs() < 1e-9);
        assert_eq!(
            (m.expert_slots, m.experts, m.expert_gb),
            (Some(1644.0), Some(5120.0), Some(3280.0 / 1024.0))
        );
    }

    #[test]
    fn missing_numbers_stay_missing() {
        let raw = json!({"live": {"state": "idle"}, "engine": {}, "hardware": {}, "requests": []});
        let m = model(&raw);
        assert_eq!((m.util, m.speed.0), (None, None));
        let text = draw(&raw, 110, 30);
        assert!(text.contains("-- tok/s"), "{text}");
        assert!(text.contains("No requests yet"), "{text}");
        assert!(!text.replace("-- %", "").contains("0 %"), "{text}");
        assert!(build(&Value::Null).is_none());
        assert!(build(&json!({"engine": {}})).is_none());
    }

    #[test]
    fn the_approved_layout() {
        let text = draw(&metrics("reading"), 110, 30);
        for part in [
            "STRATA  Overview",
            "IQ3_S 128K",
            "Reading prompt · 97%",
            "[LIVE]",
            "[1 Overview]",
            "7 Connect",
            "Model state",
            "[Reading]",
            "35,610 / 36,742 tokens · 97%",
            "Speed",
            "GPU load",
            "VRAM",
            "GPU temp",
            "Power",
            "PCIe",
            "CPU",
            "Disk read",
            "88 %",
            "RTX 5070",
            "11.2 / 12 GB",
            "1,644 experts cached",
            "54 °C",
            "114 W",
            "of 250 W limit",
            "Gen4 x16",
            "to GPU 18,237 MB/s",
            "6 cores · 12 threads",
            "0.1 MB/s",
            "write 0.0 MB/s",
            "Context fill",
            "36K / 128K",
            "Experts in VRAM",
            "1,644 · 3.2 GB",
            "System RAM",
            "58.5 / 63 GB",
            "Recent requests",
            "TIME",
            "STATUS",
            "PROMPT",
            "REUSED",
            "OUTPUT",
            "TOK/S",
            "DURATION",
            "17,183",
            "19,511",
            "429.8 s",
            "1-7 views",
            "b open in browser",
            "q quit",
        ] {
            assert!(text.contains(part), "{part}\n{text}");
        }
    }

    #[test]
    fn without_connect_the_hint_says_six_views() {
        let text = shown(
            &metrics("reading"),
            &Look {
                connect: false,
                ..look(110, 30, Glyphs::Unicode)
            },
        );
        assert!(text.contains("1-6 views"), "{text}");
        assert!(!text.contains("7 Connect"), "{text}");
    }

    #[test]
    fn ascii_has_no_glyph_the_classic_console_font_lacks() {
        for state in ["idle", "reading", "generating"] {
            let text = shown(&metrics(state), &look(110, 30, Glyphs::Ascii));
            assert!(!text.contains(|c| "▁▂▃▄▅▆▇█░╭╮╰╯✓●·".contains(c)), "{text}");
            assert!(text.contains('#') && text.contains("54 C"), "{text}");
        }
        assert!(draw(&metrics("reading"), 110, 30).contains('·'));
    }

    #[test]
    fn it_fits_the_width_it_is_given() {
        for width in [78, 98, 118] {
            draw(&metrics("reading"), width, 30);
        }
    }

    #[test]
    fn spark_fills_its_width() {
        assert_eq!(
            plain(spark(
                &[Some(1.0), Some(2.0), Some(3.0)],
                8,
                Glyphs::Unicode,
                None,
                None
            ))
            .chars()
            .count(),
            8
        );
        assert_eq!(
            plain(spark(&[None, None], 4, Glyphs::Unicode, None, None)),
            "    "
        );
        let ends = [Some(0.0), Some(100.0)];
        assert_eq!(
            plain(spark(&ends, 2, Glyphs::Unicode, Some(0.0), Some(100.0))),
            "▁█"
        );
        assert_eq!(
            plain(spark(&ends, 2, Glyphs::Ascii, Some(0.0), Some(100.0))),
            ".@"
        );
    }

    #[test]
    fn at_80_columns_the_request_table_has_whole_headers_and_cells() {
        let text = draw(&metrics("generating"), 78, 22);
        for head in ["TIME", "STATE", "TOK/S", "TOOK"] {
            assert!(text.contains(head), "{head}\n{text}");
        }
        assert!(
            !text.split("Recent requests").nth(1).unwrap().contains('…'),
            "{text}"
        );
        assert!(
            text.contains("429.8 s") && text.contains("17,183"),
            "{text}"
        );
    }

    #[test]
    fn a_wide_window_keeps_the_full_headers() {
        let text = draw(&metrics("generating"), 110, 30);
        for head in ["STATUS", "PROMPT", "REUSED", "OUTPUT", "DURATION"] {
            assert!(text.contains(head), "{head}\n{text}");
        }
    }

    #[test]
    fn the_help_line_is_there_in_22_rows_even_with_two_cards() {
        let mut two = metrics("idle");
        two["hardware"]["gpus"] = json!([card(0), card(1)]);
        two["hardware"]["gpu_pcie_bottleneck"] =
            json!({"card": 0, "gen": 1, "gen_max": 4, "width": 16, "width_max": 16});
        for raw in [metrics("generating"), two.clone()] {
            let text = draw(&raw, 78, 22);
            let lines: Vec<&str> = text.lines().collect();
            assert!(lines.len() <= 22, "{text}");
            let last = lines.last().unwrap();
            assert!(
                last.contains("? help   q quit") && last.contains("7 views"),
                "{text}"
            );
        }
        let tall = draw(&two, 110, 36);
        assert!(
            tall.contains("Cards") && tall.contains("idle, max Gen4"),
            "{tall}"
        );
    }

    #[test]
    fn nothing_in_the_state_line_is_cut() {
        let text = draw(&metrics("generating"), 78, 22);
        let line = text.lines().find(|l| l.starts_with("Model state")).unwrap();
        assert!(line.ends_with("3%"), "{line}");
    }

    #[test]
    fn the_tiles_say_whole_words() {
        let mut mac = metrics("generating");
        mac["hardware_static"] =
            json!({"gpu_name": "Apple M5 Max", "gpu_count": 1, "cores": 18, "threads": 18});
        for key in [
            "gpu_mem_used",
            "gpu_mem_total",
            "gpu_pcie_gen",
            "gpu_pcie_width",
        ] {
            mac["hardware"][key] = Value::Null;
        }
        mac["hardware"]["ram_total"] = json!(128.0 * GIB);
        let text = draw(&mac, 78, 22);
        for whole in ["shared memory", "memory shared", "18 cores"] {
            assert!(text.contains(whole), "{whole}\n{text}");
        }
        for cut in ["shar ", "cac ", "18 cores · 18 "] {
            assert!(!text.contains(cut), "{cut}\n{text}");
        }
        let text = draw(&metrics("generating"), 78, 22);
        assert!(
            text.contains("1,644 experts") && !text.contains("experts cac"),
            "{text}"
        );
    }

    #[test]
    fn an_idle_card_says_its_link_is_resting() {
        let mut idle = metrics("idle");
        idle["hardware"]["gpu_pcie_gen"] = json!(1);
        idle["hardware"]["gpu_pcie_gen_max"] = json!(4);
        let text = draw(&idle, 110, 30);
        assert!(
            text.contains("Gen1 x16") && text.contains("idle, max Gen4"),
            "{text}"
        );
        let mut busy = metrics("generating");
        busy["hardware"]["gpu_pcie_gen_max"] = json!(4);
        assert!(!draw(&busy, 110, 30).contains("idle, max"));
    }

    fn three_cards(sockets: u32) -> Value {
        let mut m = metrics("generating");
        let cards: Vec<Value> = [(88, 22.1, 61, 236), (71, 21.4, 58, 201), (64, 20.8, 55, 188)]
            .iter()
            .enumerate()
            .map(|(i, (util, used, temp, power))| {
                json!({"index": i, "name": "NVIDIA GeForce RTX 3090", "util": util, "mem_used": used * GIB,
                       "mem_total": 24.0 * GIB, "temp": temp, "power": power, "power_limit": 350})
            })
            .collect();
        m["hardware"]["gpus"] = json!(cards);
        m["hardware_static"] = json!({"gpu_name": "NVIDIA GeForce RTX 3090", "gpu_count": 3, "cores": 64, "threads": 128,
                                      "sockets": sockets, "numa_nodes": 2});
        m
    }

    fn links(raw: &mut Value, links: &[(Value, Value, Value, Value)]) {
        for (card, (generation, top, width, cap)) in raw["hardware"]["gpus"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .zip(links)
        {
            card["pcie_gen"] = generation.clone();
            card["pcie_gen_max"] = top.clone();
            card["pcie_width"] = width.clone();
            card["pcie_width_max"] = cap.clone();
        }
    }

    fn strip(text: &str) -> Vec<&str> {
        text.lines().filter(|l| l.starts_with("GPU ")).collect()
    }

    fn power_sub(raw: &Value, width: usize) -> String {
        let text = draw(raw, width, 40);
        let lines: Vec<&str> = text.lines().collect();
        let top = lines.iter().position(|l| l.contains("─ Power ─")).unwrap();
        lines[top + 2].split('│').nth(1).unwrap().trim().to_owned()
    }

    #[test]
    fn the_solid_look_has_solid_blocks_square_boxes_and_palette_colours() {
        let solid = look(110, 40, Glyphs::Solid);
        let text = shown(&metrics("generating"), &solid);
        assert!(!text.contains(|c| "░▒▓▁▂▃▅▆▇╭╮╰╯".contains(c)), "{text}");
        assert!("█▄┌┐└┘".chars().all(|c| text.contains(c)), "{text}");
        assert_eq!(
            plain(bar(Some(0.25), 20, Glyphs::Solid, None, true)),
            format!("{}{}", "█".repeat(5), "▄".repeat(15))
        );
        assert_eq!(plain(bar(None, 4, Glyphs::Solid, None, true)), "▄▄▄▄");
        let thirds = [Some(0.0), Some(50.0), Some(100.0)];
        assert_eq!(
            plain(spark(&thirds, 3, Glyphs::Solid, Some(0.0), Some(100.0))),
            "▄▄█"
        );
        let block = render(&model(&metrics("generating")), &solid);
        assert!(block.iter().flat_map(|l| &l.spans).all(|span| {
            ![span.style.fg, span.style.bg]
                .iter()
                .any(|c| matches!(c, Some(Color::Rgb(..))))
        }));
        for bullet in ["●", "•"] {
            let text = shown(&metrics("generating"), &Look { bullet, ..solid });
            assert!(text.contains(&format!("{bullet} Generating")), "{text}");
        }
        assert!(draw(&metrics("generating"), 110, 40).contains('╭'));
        assert!(!shown(&metrics("generating"), &look(110, 40, Glyphs::Ascii)).contains('╭'));
    }

    #[test]
    fn one_card_looks_exactly_as_before() {
        let base = metrics("generating");
        let mut one = metrics("generating");
        one["hardware"]["gpus"] = json!([{"index": 0, "name": "NVIDIA GeForce RTX 5070", "util": 88, "mem_used": 11.2 * GIB,
                                          "mem_total": 12.0 * GIB, "temp": 54, "power": 114}]);
        for glyphs in [Glyphs::Unicode, Glyphs::Ascii, Glyphs::Solid] {
            assert_eq!(
                shown(&base, &look(110, 40, glyphs)),
                shown(&one, &look(110, 40, glyphs))
            );
        }
        assert!(!draw(&base, 110, 40).contains("Cards"));
    }

    #[test]
    fn the_tiles_speak_for_the_whole_computer() {
        let m = model(&three_cards(2));
        assert_eq!(
            (m.util, m.temp, m.gpu_count),
            (Some(88.0), Some(61.0), Some(3.0))
        );
        assert!((m.vram_used.unwrap() - 64.3).abs() < 0.05);
        assert_eq!(m.vram_total, Some(72.0));
        assert_eq!((m.power, m.power_limit), (Some(625.0), Some(1050.0)));
        let text = draw(&three_cards(2), 110, 40);
        for want in [
            "busiest of 3 cards",
            "all 3 cards",
            "hottest card",
            "64.3 / 72 GB",
            "625 W",
            "3 cards",
            "61 °C",
        ] {
            assert!(text.contains(want), "{want}\n{text}");
        }
        assert!(!text.contains("+2"), "{text}");
        assert!(text.contains("2 CPUs · 64 cores"), "{text}");
        let one_socket = draw(&three_cards(1), 110, 40);
        assert!(
            one_socket.contains("64 cores · 128 threads") && !one_socket.contains("CPUs"),
            "{one_socket}"
        );
        assert!(draw(&metrics("generating"), 110, 40).contains("6 cores · 12 threads"));
    }

    #[test]
    fn the_power_tile_says_which_cards_it_added() {
        assert_eq!(power_sub(&three_cards(2), 110), "3 cards");
        assert_eq!(power_sub(&three_cards(2), 90), "3 cards");
        let narrow = draw(&three_cards(2), 90, 40);
        assert!(
            !narrow.contains("of 1,050") && !narrow.contains("W limit"),
            "{narrow}"
        );
        let mut two = three_cards(2);
        two["hardware"]["gpus"].as_array_mut().unwrap().truncate(2);
        two["hardware_static"]["gpu_count"] = json!(2);
        assert_eq!(power_sub(&two, 110), "2 cards · limit 700 W");
        let mut no_limit = three_cards(2);
        for card in no_limit["hardware"]["gpus"].as_array_mut().unwrap() {
            card["power_limit"] = Value::Null;
        }
        assert_eq!(power_sub(&no_limit, 110), "3 cards");
        let mut one = metrics("generating");
        one["hardware"]["gpus"] = json!([{"index": 0, "name": "NVIDIA GeForce RTX 5070", "util": 88, "mem_used": 11.2 * GIB,
                                          "mem_total": 12.0 * GIB, "temp": 54, "power": 114, "power_limit": 250}]);
        assert_eq!(power_sub(&one, 110), "of 250 W limit");
    }

    #[test]
    fn the_cards_strip_has_one_line_per_card_and_four_at_most() {
        let text = draw(&three_cards(2), 110, 40);
        let lines = strip(&text);
        assert_eq!(lines.len(), 3, "{text}");
        for (want, line) in ["88 %", "71 %", "64 %"].iter().zip(&lines) {
            assert!(line.contains(want), "{line}");
        }
        for want in ["22.1 / 24 GB", "61 °C", "236 W", "RTX 3090"] {
            assert!(lines[0].contains(want), "{want} {}", lines[0]);
        }
        let mut six = three_cards(2);
        let first = six["hardware"]["gpus"][0].clone();
        for index in 3..6 {
            let mut card = first.clone();
            card["index"] = json!(index);
            six["hardware"]["gpus"].as_array_mut().unwrap().push(card);
        }
        let text = draw(&six, 110, 44);
        assert_eq!(strip(&text).len(), 4, "{text}");
        assert!(text.contains("+ 2 more cards: press 5"), "{text}");
    }

    #[test]
    fn each_card_shows_its_own_link_and_the_tile_the_servers_slowest() {
        let mut m = three_cards(2);
        links(
            &mut m,
            &[
                (json!(5), json!(5), json!(8), Value::Null),
                (json!(5), json!(5), json!(4), Value::Null),
                (json!(5), json!(5), json!(16), Value::Null),
            ],
        );
        m["hardware"]["gpu_pcie_bottleneck"] =
            json!({"card": 1, "gen": 5, "gen_max": 5, "width": 4, "width_max": null});
        let built = model(&m);
        assert_eq!(
            (built.pcie_gen, built.pcie_width, built.pcie_width_max),
            (Some(5.0), Some(4.0), None)
        );
        let text = draw(&m, 110, 40);
        assert!(
            text.contains("slowest of 3 cards") && !text.contains(" of x"),
            "{text}"
        );
        for (want, line) in ["Gen5 x8", "Gen5 x4", "Gen5 x16"].iter().zip(strip(&text)) {
            assert!(line.contains(want), "{want} {line}");
        }
        links(
            &mut m,
            &[
                (Value::Null, json!(5), json!(8), Value::Null),
                (json!(3), json!(3), json!(16), Value::Null),
                (Value::Null, Value::Null, Value::Null, Value::Null),
            ],
        );
        let text = draw(&m, 110, 40);
        let lines = strip(&text);
        assert!(
            lines[0].contains("Gen5 x8")
                && lines[1].contains("Gen3 x16")
                && !lines[2].contains("Gen"),
            "{text}"
        );
    }

    #[test]
    fn a_card_narrower_than_it_could_be_says_both_numbers() {
        let mut m = three_cards(2);
        links(
            &mut m,
            &[
                (json!(5), json!(5), json!(8), json!(16)),
                (json!(5), json!(5), json!(4), json!(4)),
                (json!(5), json!(5), json!(16), json!(16)),
            ],
        );
        m["hardware"]["gpu_pcie_bottleneck"] =
            json!({"card": 1, "gen": 5, "gen_max": 5, "width": 4, "width_max": 4});
        let text = draw(&m, 110, 40);
        let lines = strip(&text);
        assert!(
            lines[0].contains("Gen5 x8 of x16")
                && lines[1].contains("Gen5 x4")
                && lines[2].contains("Gen5 x16"),
            "{text}"
        );
        assert!(
            !lines[1].contains(" of x") && !text.contains("x4 of x16"),
            "{text}"
        );
        m["hardware"]["gpu_pcie_bottleneck"]["width_max"] = json!(16);
        assert_eq!(model(&m).pcie_width_max, Some(16.0));
        assert!(draw(&m, 110, 40).contains("Gen5 x4 of x16"));
    }

    #[test]
    fn the_strip_link_shrinks_whole_as_the_terminal_narrows() {
        let mut m = three_cards(2);
        let capped = (json!(5), json!(5), json!(8), json!(16));
        links(&mut m, &[capped.clone(), capped.clone(), capped]);
        let first = |width: usize| strip(&draw(&m, width, 40))[0].to_owned();
        assert!(first(110).contains("Gen5 x8 of x16"));
        let at80 = first(80);
        assert!(
            at80.contains("Gen5 x8") && !at80.contains("of x16") && !at80.contains("x8 o"),
            "{at80}"
        );
        let at76 = first(76);
        assert!(at76.contains(" x8") && !at76.contains("Gen"), "{at76}");
        let at70 = first(70);
        assert!(!at70.contains("x8") && !at70.contains("Gen"), "{at70}");
    }

    #[test]
    fn a_missing_card_reading_stays_missing() {
        let mut m = three_cards(2);
        for card in m["hardware"]["gpus"].as_array_mut().unwrap() {
            card["temp"] = Value::Null;
            card["power"] = Value::Null;
        }
        let built = model(&m);
        assert_eq!((built.temp, built.power), (None, None));
        assert!(draw(&m, 110, 40).contains("-- °C"));
        for glyphs in [Glyphs::Unicode, Glyphs::Ascii, Glyphs::Solid] {
            shown(&three_cards(2), &look(100, 40, glyphs));
        }
    }
}
