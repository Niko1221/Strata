use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

use ratatui::style::{Color, Style};
use ratatui::text::{Line, Span};
use serde_json::Value;
use strata_client::telemetry::complete_slots;
use strata_client::{Json, finite};

use crate::draw::{self, Block, Corners, ROUNDED, SQUARE, Title, panel, rgb};
use crate::nav;
use crate::overview::Glyphs;
use crate::text::{display_width, field, left, num, number, right, safe, safe_value, shown};
use crate::view::{activity_continuity_notice, activity_label, group_occupancy, queue_wait};

/// A retained engine sample stops representing current work after this many seconds.
const WORK_SAMPLE_MAX_AGE_S: f64 = 5.0;
const HISTORY: usize = 32;

/// Whether a retained engine sample is recent enough to stand for current work.
pub fn current_sample(row: &Value, age_key: &str) -> bool {
    row.num(age_key)
        .is_some_and(|age| (0.0..=WORK_SAMPLE_MAX_AGE_S).contains(&age))
}

/// A batch figure of `row`, only while its sample is current.
pub fn current_batch(row: &Value, key: &str) -> Option<f64> {
    if current_sample(row, "batch_sample_age_s") {
        row.num(key)
    } else {
        None
    }
}

/// One display series of at most 32 samples.
pub type Series = VecDeque<Option<f64>>;

fn push(series: &mut Series, value: Option<f64>) {
    if series.len() == HISTORY {
        series.pop_front();
    }
    series.push_back(value);
}

/// A small display-only history per card and per rate, reset when the server instance changes.
#[derive(Debug, Default, Clone)]
pub struct MonitorHistory {
    instance: Option<(String, String)>,
    pub device_util: BTreeMap<i64, Series>,
    pub device_vram: BTreeMap<i64, Series>,
    pub output_rate: Series,
    pub prefill_rate: Series,
    pub answer_rate: Series,
    pub batch_rows: Series,
    pub pre_admit: Series,
    pub replica_batch_rows: BTreeMap<i64, Series>,
}

fn sample(value: Option<f64>) -> Option<f64> {
    value.filter(|v| (0.0..=1_000_000_000.0).contains(v))
}

impl MonitorHistory {
    /// Keeps an outage visible between samples of the same instance.
    pub fn gap(&mut self) {
        for series in [
            &mut self.output_rate,
            &mut self.prefill_rate,
            &mut self.answer_rate,
            &mut self.batch_rows,
            &mut self.pre_admit,
        ] {
            push(series, None);
        }
        for series in self
            .device_util
            .values_mut()
            .chain(self.device_vram.values_mut())
            .chain(self.replica_batch_rows.values_mut())
        {
            push(series, None);
        }
    }

    /// Adds one snapshot of `instance`.
    pub fn add(&mut self, snapshot: &Value, instance: Option<(String, String)>) {
        if instance != self.instance {
            *self = Self {
                instance,
                ..Self::default()
            };
        }
        let rates = snapshot.key("rates");
        push(
            &mut self.output_rate,
            sample(rates.num("aggregate_output_tok_s")),
        );
        push(&mut self.prefill_rate, sample(rates.num("prefill_tok_s")));
        push(&mut self.answer_rate, sample(rates.num("answer_tok_s")));
        let work = snapshot.key("work");
        push(
            &mut self.batch_rows,
            sample(current_batch(work, "effective_rows_window")),
        );
        push(&mut self.pre_admit, sample(work.num("queued")));
        let mut reported: HashMap<i64, &Value> = HashMap::new();
        let mut ambiguous = HashSet::new();
        for row in work.list("replica_batches").iter().take(16) {
            if let Some(replica) = row.int("replica").filter(|r| (0..16).contains(r)) {
                if reported.insert(replica, row).is_some() {
                    ambiguous.insert(replica);
                }
            }
        }
        let topology = snapshot.key("topology");
        let configured: Vec<i64> = topology
            .list("replica_devices")
            .iter()
            .take(16)
            .filter_map(|row| row.int("replica").filter(|r| (0..16).contains(r)))
            .collect();
        let current: Vec<i64> = if configured.is_empty() {
            reported.keys().copied().collect()
        } else {
            configured
        };
        let mut kept = BTreeMap::new();
        for replica in current {
            let mut series = self.replica_batch_rows.remove(&replica).unwrap_or_default();
            let row = if ambiguous.contains(&replica) {
                None
            } else {
                reported.get(&replica)
            };
            push(
                &mut series,
                sample(row.and_then(|r| current_batch(r, "effective_rows_window"))),
            );
            kept.insert(replica, series);
        }
        self.replica_batch_rows = kept;
        let mut devices: HashMap<i64, &Value> = HashMap::new();
        let mut ambiguous = HashSet::new();
        let mut order = Vec::new();
        for row in snapshot.list("devices").iter().take(16) {
            if let Some(index) = row.int("index").filter(|i| (0..=65535).contains(i)) {
                if devices.insert(index, row).is_some() {
                    ambiguous.insert(index);
                } else {
                    order.push(index);
                }
            }
        }
        let mut indices: Vec<i64> = Vec::new();
        for index in topology
            .list("selected_devices")
            .iter()
            .take(16)
            .filter_map(Value::as_i64)
        {
            if (0..=65535).contains(&index) && !indices.contains(&index) {
                indices.push(index);
            }
        }
        if indices.is_empty() {
            indices = order;
        }
        let mut util = BTreeMap::new();
        let mut vram = BTreeMap::new();
        for index in indices {
            let row = if ambiguous.contains(&index) {
                None
            } else {
                devices.get(&index)
            };
            let mut u = self.device_util.remove(&index).unwrap_or_default();
            push(&mut u, row.and_then(|r| r.num("util")));
            let mut v = self.device_vram.remove(&index).unwrap_or_default();
            let share = row.and_then(|r| {
                let (used, total) = (r.num("mem_used")?, r.num("mem_total")?);
                (total > 0.0 && used >= 0.0 && used <= total).then(|| 100.0 * used / total)
            });
            push(&mut v, share);
            util.insert(index, u);
            vram.insert(index, v);
        }
        self.device_util = util;
        self.device_vram = vram;
    }
}

/// A little graph of percentages: blocks, ASCII or braille (two samples per cell).
pub fn spark(values: Option<&Series>, glyphs: Glyphs, width: usize) -> String {
    let all: Vec<Option<f64>> = values
        .map(|v| v.iter().copied().collect())
        .unwrap_or_default();
    let keep = if glyphs == Glyphs::Braille {
        width * 2
    } else {
        width
    };
    let mut samples: Vec<Option<f64>> = all[all.len().saturating_sub(keep)..].to_vec();
    if samples.iter().all(Option::is_none) {
        return "--".to_owned();
    }
    if glyphs != Glyphs::Braille {
        let ramp: Vec<char> = if glyphs == Glyphs::Ascii {
            ".:-=+*#@"
        } else {
            "▁▂▃▄▅▆▇█"
        }
        .chars()
        .collect();
        return samples
            .iter()
            .map(|v| {
                v.map_or(' ', |v| {
                    ramp[((v / 100.0 * 7.0) as i64).clamp(0, 7) as usize]
                })
            })
            .collect();
    }
    let left_dots = [0x40, 0x04, 0x02, 0x01];
    let right_dots = [0x80, 0x20, 0x10, 0x08];
    if samples.len() % 2 == 1 {
        samples.insert(0, None);
    }
    samples
        .chunks(2)
        .map(|pair| {
            let mut bits = 0u32;
            for (value, dots) in [(pair[0], left_dots), (pair[1], right_dots)] {
                if let Some(v) = value {
                    let level = ((v / 100.0 * 4.0).round_ties_even() as i64).clamp(1, 4) as usize;
                    bits |= dots[..level].iter().sum::<u32>();
                }
            }
            if bits == 0 {
                ' '
            } else {
                char::from_u32(0x2800 + bits).unwrap_or(' ')
            }
        })
        .collect()
}

/// Samples scaled to 0-100 between their lowest and highest.
fn scaled(samples: &[Option<f64>]) -> Option<(Series, f64, f64)> {
    let valid: Vec<f64> = samples.iter().flatten().copied().collect();
    if valid.len() < 2 || samples.last().is_none_or(Option::is_none) {
        return None;
    }
    let low = valid.iter().copied().fold(f64::INFINITY, f64::min);
    let high = valid.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let series = samples
        .iter()
        .map(|v| {
            v.map(|v| {
                if high == 0.0 {
                    0.0
                } else if high == low {
                    50.0
                } else {
                    100.0 * (v - low) / (high - low)
                }
            })
        })
        .collect();
    Some((series, low, high))
}

fn last(values: &Series, count: usize) -> Vec<Option<f64>> {
    let all: Vec<Option<f64>> = values.iter().copied().collect();
    all[all.len().saturating_sub(count)..].to_vec()
}

/// Python's `%.3g`.
fn three_g(value: f64) -> String {
    if value == 0.0 {
        return "0".to_owned();
    }
    let exponent = value.abs().log10().floor() as i32;
    if !(-4..3).contains(&exponent) {
        let mantissa = value / 10f64.powi(exponent);
        let text = format!("{mantissa:.2}");
        let text = text.trim_end_matches('0').trim_end_matches('.');
        return format!(
            "{text}e{}{:02}",
            if exponent < 0 { '-' } else { '+' },
            exponent.abs()
        );
    }
    let decimals = (2 - exponent).max(0) as usize;
    let text = format!("{value:.decimals$}");
    if text.contains('.') {
        text.trim_end_matches('0').trim_end_matches('.').to_owned()
    } else {
        text
    }
}

fn output_trend(values: Option<&Series>, glyphs: Glyphs, compact: bool) -> String {
    let width = if compact { 6 } else { 8 };
    let label = if compact { "Output" } else { "Output trend" };
    let count = width * if glyphs == Glyphs::Braille { 2 } else { 1 };
    let samples = values.map(|v| last(v, count)).unwrap_or_default();
    let Some((series, low, high)) = scaled(&samples) else {
        return format!("{label}  --");
    };
    let range = if high == low {
        three_g(low)
    } else {
        format!("{}-{}", three_g(low), three_g(high))
    };
    format!(
        "{label}  {}  {range} tok/s",
        spark(Some(&series), glyphs, width)
    )
}

fn work_trend(
    values: Option<&Series>,
    glyphs: Glyphs,
    label: &str,
    unit: &str,
    digits: usize,
) -> Option<String> {
    let count = 8 * if glyphs == Glyphs::Braille { 2 } else { 1 };
    let samples = values.map(|v| last(v, count)).unwrap_or_default();
    let (series, low, high) = scaled(&samples)?;
    let mut range = number(Some(low), "", digits);
    if high != low {
        range.push('-');
        range.push_str(&number(Some(high), "", digits));
    }
    Some(format!(
        "{label}  {}  {range}{unit}",
        spark(Some(&series), glyphs, 8)
    ))
}

/// A recent-rate sparkline over the last eight samples.
pub fn rate_spark(values: Option<&Series>, glyphs: Glyphs) -> String {
    let count = if glyphs == Glyphs::Braille { 16 } else { 8 };
    let samples = values.map(|v| last(v, count)).unwrap_or_default();
    let valid: Vec<f64> = samples.iter().flatten().copied().collect();
    if valid.len() < 2 || samples.last().is_none_or(Option::is_none) {
        return "--".to_owned();
    }
    let low = valid.iter().copied().fold(f64::INFINITY, f64::min);
    let high = valid.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let series: Series = samples
        .iter()
        .map(|v| {
            v.map(|v| {
                if high == low {
                    50.0
                } else {
                    100.0 * (v - low) / (high - low)
                }
            })
        })
        .collect();
    spark(Some(&series), glyphs, 8)
}

/// The dashboard colours of one theme; None everywhere without colour.
#[derive(Debug, Clone, Copy)]
pub struct Palette {
    pub cyan: Option<Color>,
    pub green: Option<Color>,
    pub amber: Option<Color>,
    pub violet: Option<Color>,
    pub red: Option<Color>,
}

impl Palette {
    pub fn new(color: bool, light: bool) -> Self {
        if !color {
            Self {
                cyan: None,
                green: None,
                amber: None,
                violet: None,
                red: None,
            }
        } else if light {
            Self {
                cyan: Some(rgb(0x087b9a)),
                green: Some(rgb(0x0c8a60)),
                amber: Some(rgb(0x946000)),
                violet: Some(rgb(0x7842af)),
                red: Some(rgb(0xb01a2e)),
            }
        } else {
            Self {
                cyan: Some(rgb(0x22d3ee)),
                green: Some(rgb(0x34d399)),
                amber: Some(rgb(0xfbbf24)),
                violet: Some(rgb(0xa78bfa)),
                red: Some(rgb(0xff8a98)),
            }
        }
    }
}

/// The panel corners: square in the ASCII look.
pub fn corners(glyphs: Glyphs) -> Corners {
    if glyphs == Glyphs::Ascii {
        SQUARE
    } else {
        ROUNDED
    }
}

/// Text with the state words and graphs coloured.
fn highlighted(text: &str, accent: Option<Color>, color: bool) -> Line<'static> {
    if !color {
        return Line::from(text.to_owned());
    }
    let words: [(&str, Option<Color>); 11] = [
        ("READY", accent),
        ("LIVE", accent),
        ("GENERATING", accent),
        ("READING", accent),
        ("STALE", Some(Color::Yellow)),
        ("FROZEN", Some(Color::Yellow)),
        ("QUEUED", Some(Color::Yellow)),
        ("DRAINING", Some(Color::Yellow)),
        ("DISCONNECTED", Some(Color::Red)),
        ("INCOMPATIBLE", Some(Color::Red)),
        ("REJECTED", Some(Color::Red)),
    ];
    let chars: Vec<char> = text.chars().collect();
    let mut spans = Vec::new();
    let mut plain = String::new();
    let mut i = 0;
    let word_char = |c: char| c.is_alphanumeric() || c == '_';
    while i < chars.len() {
        let graph = |c: char| ('\u{2800}'..='\u{28ff}').contains(&c) || "▁▂▃▄▅▆▇█".contains(c);
        if graph(chars[i]) {
            let start = i;
            while i < chars.len() && graph(chars[i]) {
                i += 1;
            }
            spans.push(Span::raw(std::mem::take(&mut plain)));
            spans.push(Span::styled(
                chars[start..i].iter().collect::<String>(),
                draw::tint(accent),
            ));
            continue;
        }
        let boundary = i == 0 || !word_char(chars[i - 1]);
        let rest: String = chars[i..].iter().collect();
        let found = boundary
            .then(|| {
                words
                    .iter()
                    .copied()
                    .chain([("AUTH REQUIRED", Some(Color::Red))])
                    .find(|(w, _)| {
                        rest.starts_with(w)
                            && rest[w.len()..].chars().next().is_none_or(|c| !word_char(c))
                    })
            })
            .flatten();
        if let Some((word, tint)) = found {
            spans.push(Span::raw(std::mem::take(&mut plain)));
            spans.push(Span::styled(word.to_owned(), draw::tint(tint)));
            i += word.chars().count();
            continue;
        }
        plain.push(chars[i]);
        i += 1;
    }
    spans.push(Span::raw(plain));
    Line::from(spans)
}

/// A dashboard panel: lines with coloured state words, the title centred in the top edge.
fn text_panel(
    lines: &[String],
    title: &str,
    accent: Option<Color>,
    color: bool,
    width: usize,
    glyphs: Glyphs,
) -> Block {
    panel(
        lines
            .iter()
            .map(|l| highlighted(l, accent, color))
            .collect(),
        Some(Line::from(Span::styled(
            title.to_owned(),
            if color {
                draw::bold(accent)
            } else {
                draw::bold(None)
            },
        ))),
        Title::Center,
        width,
        corners(glyphs),
        if color { draw::dim() } else { Style::new() },
        None,
    )
}

/// A visual panel: square corners, an optional fixed height.
pub fn visual_panel(
    lines: Block,
    title: &str,
    accent: Option<Color>,
    color: bool,
    width: usize,
    height: Option<usize>,
) -> Block {
    panel(
        lines,
        Some(Line::from(Span::styled(
            title.to_owned(),
            if color {
                draw::bold(accent)
            } else {
                draw::bold(None)
            },
        ))),
        Title::Center,
        width,
        SQUARE,
        if color { draw::dim() } else { Style::new() },
        height,
    )
}

/// The connection state as the heading names it, and whether the data is live.
pub fn state_label(
    snapshot: &Value,
    connection_state: &str,
    frozen: bool,
    now: f64,
) -> (String, bool) {
    let age = age(snapshot, now);
    let mut state = match connection_state {
        "connected" => "LIVE",
        "connecting" => "CONNECTING",
        "disconnected" => "DISCONNECTED",
        "auth_required" => "AUTH REQUIRED",
        "incompatible" => "INCOMPATIBLE",
        _ => "STALE",
    };
    if state == "LIVE" && age.is_none_or(|a| !(-5.0..=5.0).contains(&a)) {
        state = "STALE";
    }
    if state == "LIVE" && snapshot.key("model").key("loaded").as_bool() == Some(false) {
        state = "SLEEPING";
    }
    (
        if frozen {
            format!("FROZEN / {state}")
        } else {
            state.to_owned()
        },
        state == "LIVE",
    )
}

/// Seconds since the snapshot was taken.
pub fn age(snapshot: &Value, now: f64) -> Option<f64> {
    snapshot.num("sampled_at").map(|t| now - t)
}

/// A size in GiB with one decimal, or "--".
pub fn gib(value: &Value) -> String {
    finite(value).map_or_else(
        || "--".to_owned(),
        |v| number(Some(v / 1_073_741_824.0), "", 1),
    )
}

fn prompt_progress(work: &Value, compact: bool, glyphs: Glyphs) -> Option<String> {
    for row in work.list("requests") {
        if row.text("state") != Some("reading") {
            continue;
        }
        let (Some(done), Some(total)) = (row.num("prompt_read"), row.num("prompt_tokens")) else {
            continue;
        };
        if total <= 0.0 || done < 0.0 {
            continue;
        }
        let size = if compact { 6 } else { 8 };
        let filled =
            ((done / total * size as f64).round_ties_even() as i64).clamp(0, size as i64) as usize;
        let (full, empty) = if glyphs == Glyphs::Ascii {
            ("#", ".")
        } else {
            ("█", "░")
        };
        let prefix = if compact {
            "Read".to_owned()
        } else {
            format!("Reading {}", safe_value(row.key("id"), 11))
        };
        return Some(format!(
            "{prefix}  {}/{}  [{}{}]",
            number(Some(done), "", 0),
            number(Some(total), "", 0),
            full.repeat(filled),
            empty.repeat(size - filled)
        ));
    }
    None
}

fn groups(work: &Value, compact: bool, glyphs: Glyphs) -> Vec<String> {
    let Some(occupancy) = group_occupancy(work) else {
        return vec!["Group occupancy --".to_owned()];
    };
    let mut owners: HashMap<i64, HashSet<Option<i64>>> = HashMap::new();
    for row in complete_slots(work).map(Vec::as_slice).unwrap_or_default() {
        if let Some(group) = row.int("group") {
            owners.entry(group).or_default().insert(row.int("replica"));
        }
    }
    let label = |group: i64| match owners
        .get(&group)
        .filter(|s| s.len() == 1)
        .and_then(|s| s.iter().next().copied().flatten())
    {
        Some(replica) => format!("R{replica} G{group}"),
        None => format!("G{group}"),
    };
    let labels: Vec<String> = occupancy
        .iter()
        .map(|(g, (busy, total))| format!("{} {busy}/{total}", label(*g)))
        .collect();
    if compact {
        let mut lines = if labels.len() > 2 {
            vec![
                labels[..2].join("  "),
                labels[2..labels.len().min(4)].join("  "),
            ]
        } else {
            vec![labels.join("  ")]
        };
        if labels.len() > 4 {
            lines.push(format!("+{} groups; press 2", labels.len() - 4));
        }
        return lines;
    }
    let (full, empty) = if glyphs == Glyphs::Ascii {
        ("#", ".")
    } else {
        ("█", "░")
    };
    let mut lines = vec![if glyphs == Glyphs::Ascii {
        "Pipeline groups / occupied slots".to_owned()
    } else {
        "Pipeline groups · occupied slots".to_owned()
    }];
    for (group, (busy, total)) in occupancy.iter().take(5) {
        let bar = format!(
            "{}{}",
            full.repeat((*busy).min(8)),
            empty.repeat(total.saturating_sub(*busy).min(8))
        );
        lines.push(format!(
            "{} {bar}  {busy}/{total} slots",
            left(&label(*group), 6)
        ));
    }
    if occupancy.len() > 5 {
        lines.push(format!("+{} groups; press 2", occupancy.len() - 5));
    }
    lines
}

/// Each replica's own batch window; never a cross-replica average.
fn replica_batch_line(work: &Value, compact: bool) -> String {
    let mut rows: Vec<&Value> = work.list("replica_batches").iter().collect();
    rows.sort_by_key(|r| r.int("replica").unwrap_or(0));
    if rows.is_empty() {
        return if compact {
            "Batch rows -- across replicas"
        } else {
            "Rows/window -- across replicas"
        }
        .to_owned();
    }
    let parts: Vec<String> = rows
        .iter()
        .take(2)
        .map(|row| {
            if compact {
                format!(
                    "R{} {}",
                    shown(row.key("replica")),
                    number(current_batch(row, "effective_rows_window"), "", 1)
                )
            } else {
                format!(
                    "R{} {}/{}",
                    shown(row.key("replica")),
                    number(current_batch(row, "effective_rows_window"), "", 1),
                    number(current_batch(row, "batch_active_rows_window"), "", 1)
                )
            }
        })
        .collect();
    let text = if compact {
        format!("Proc/win {}", parts.join(" "))
    } else {
        format!("Rows/win p/a {}", parts.join("  "))
    };
    if rows.len() > 2 {
        format!("{text} +{}", rows.len() - 2)
    } else {
        text
    }
}

fn slot_phases(work: &Value, compact: bool) -> Option<String> {
    let slots = complete_slots(work)?;
    let count = |state: &str| {
        slots
            .iter()
            .filter(|r| r.text("state") == Some(state))
            .count()
    };
    Some(format!(
        "{}  read {}  decode {}  idle {}",
        if compact { "Phases" } else { "Slot phases" },
        count("reading"),
        count("decoding"),
        count("idle")
    ))
}

/// The selected cards in serving order (or every reported one), with whether each has its own reading.
fn device_rows(snapshot: &Value) -> (Vec<(Value, bool)>, bool) {
    let devices = snapshot.list("devices");
    let mut selected: Vec<i64> = Vec::new();
    for index in snapshot
        .key("topology")
        .list("selected_devices")
        .iter()
        .filter_map(Value::as_i64)
    {
        if index >= 0 && !selected.contains(&index) {
            selected.push(index);
        }
    }
    if selected.is_empty() {
        return (devices.iter().map(|r| (r.clone(), true)).collect(), false);
    }
    let mut reported: HashMap<i64, &Value> = HashMap::new();
    let mut ambiguous = HashSet::new();
    for row in devices {
        if let Some(index) = row.int("index").filter(|i| *i >= 0) {
            if reported.insert(index, row).is_some() {
                ambiguous.insert(index);
            }
        }
    }
    let rows = selected
        .iter()
        .map(|index| match reported.get(index) {
            Some(row) if !ambiguous.contains(index) => ((*row).clone(), true),
            _ => (serde_json::json!({"index": index}), false),
        })
        .collect();
    (rows, true)
}

fn hardware(
    snapshot: &Value,
    history: &MonitorHistory,
    glyphs: Glyphs,
    compact: bool,
) -> Vec<String> {
    let (rows, selected) = device_rows(snapshot);
    if rows.is_empty() {
        return vec!["Per-device readings unavailable".to_owned()];
    }
    let topology = snapshot.key("topology");
    let mapped: HashMap<i64, Value> = if topology.is_true("resolved") {
        topology
            .list("stages")
            .iter()
            .filter_map(|r| Some((r.int("device_index")?, r.key("stage").clone())))
            .collect()
    } else {
        HashMap::new()
    };
    let replica_map: HashMap<i64, Value> = topology
        .list("replica_devices")
        .iter()
        .flat_map(|row| {
            row.list("devices")
                .iter()
                .filter_map(move |d| Some((d.as_i64()?, row.key("replica").clone())))
        })
        .collect();
    let mut replica_stages: HashMap<i64, Vec<(i64, i64)>> = HashMap::new();
    for entry in topology.list("replica_stages") {
        let Some(replica) = entry.int("replica") else {
            continue;
        };
        for stage in entry.list("stages") {
            if let (Some(device), Some(stage_id)) = (stage.int("device_index"), stage.int("stage"))
            {
                if (0..16).contains(&replica)
                    && (0..16).contains(&stage_id)
                    && replica_map.get(&device).and_then(Value::as_i64) == Some(replica)
                {
                    replica_stages
                        .entry(device)
                        .or_default()
                        .push((replica, stage_id));
                }
            }
        }
    }
    let mut lines = Vec::new();
    for (row, present) in rows.iter().take(4) {
        let index = row.int("index");
        let label = format!("GPU {}", num(row.key("index"), "", 0));
        let local = index
            .and_then(|i| replica_stages.get(&i))
            .cloned()
            .unwrap_or_default();
        let stage = if local.len() == 1 {
            format!("R{}/S{}", local[0].0, local[0].1)
        } else if let Some(replica) = index.and_then(|i| replica_map.get(&i)) {
            format!("R{}", num(replica, "", 0))
        } else if let Some(stage) = index.and_then(|i| mapped.get(&i)) {
            format!("S{}", num(stage, "", 0))
        } else {
            "S--".to_owned()
        };
        let memory = field(
            &Value::String(format!(
                "{}/{}G",
                gib(row.key("mem_used")),
                gib(row.key("mem_total"))
            )),
            13,
        );
        let util_series = index.and_then(|i| history.device_util.get(&i));
        let graph = if *present {
            spark(util_series, glyphs, if compact { 6 } else { 8 })
        } else {
            "--".to_owned()
        };
        let vram_graph = if *present {
            spark(index.and_then(|i| history.device_vram.get(&i)), glyphs, 6)
        } else {
            "--".to_owned()
        };
        if compact {
            lines.push(format!(
                "{} {} {} {} {graph}",
                left(&label, 5),
                left(&stage, 5),
                left(&memory, 11),
                right(&num(row.key("util"), "%", 0), 4)
            ));
        } else {
            lines.push(format!(
                "{} {} {} {memory}  vram {vram_graph}",
                left(&label, 5),
                left(&stage, 5),
                field(row.key("name"), 18)
            ));
            lines.push(format!(
                "      load {}  temp {}  power {}  {graph}",
                right(&num(row.key("util"), "%", 0), 4),
                right(&num(row.key("temp"), "C", 0), 4),
                right(&num(row.key("power"), "W", 0), 5)
            ));
        }
    }
    if rows.len() > 4 {
        lines.push(format!(
            "+{} {}devices; press 5 for all",
            rows.len() - 4,
            if selected { "selected " } else { "" }
        ));
    }
    lines
}

fn request_lines(snapshot: &Value, compact: bool, filter: &str, tall: bool) -> Vec<String> {
    let work = snapshot.key("work");
    let needle = filter.to_lowercase();
    let live: Vec<&Value> = work
        .list("requests")
        .iter()
        .filter(|row| {
            needle.is_empty()
                || format!(
                    "{}{}",
                    safe_value(row.key("id"), 80),
                    safe_value(row.key("state"), 80)
                )
                .to_lowercase()
                .contains(&needle)
        })
        .collect();
    let limit = if compact {
        2
    } else if tall {
        12
    } else {
        4
    };
    let queued: Vec<&Value> = live
        .iter()
        .copied()
        .filter(|r| r.text("state") == Some("queued"))
        .collect();
    let admitted: Vec<&Value> = live
        .iter()
        .copied()
        .filter(|r| r.key("slot").is_null() && r.text("state") != Some("queued"))
        .collect();
    let running: Vec<&Value> = live
        .iter()
        .copied()
        .filter(|r| !r.key("slot").is_null())
        .collect();
    let preferred: Vec<&Value> = if compact {
        queued
            .iter()
            .take(1)
            .chain(running.iter().take(1))
            .copied()
            .collect()
    } else {
        queued
            .iter()
            .take(2)
            .chain(admitted.iter().take(1))
            .chain(running.iter().take(1))
            .copied()
            .collect()
    };
    let mut chosen: Vec<&Value> = Vec::new();
    for row in preferred.into_iter().chain(live.iter().copied()) {
        if !chosen.iter().any(|c| std::ptr::eq(*c, row)) {
            chosen.push(row);
        }
        if chosen.len() == limit {
            break;
        }
    }
    let mut lines = Vec::new();
    for row in chosen {
        let wait = queue_wait(row, snapshot.num("sampled_at"));
        let state = safe_value(row.key("state"), 9);
        let column = field(row.key("state"), if compact { 7 } else { 9 });
        let work_label = if state == "queued" {
            format!("wait {}", number(wait, "s", 1))
        } else if row.key("slot").is_null() {
            "awaiting slot".to_owned()
        } else if state == "reading" {
            format!("read {}", num(row.key("prompt_read"), "", 0))
        } else {
            format!("out {}", num(row.key("generated"), "", 0))
        };
        let replica = row
            .int("replica")
            .map_or_else(String::new, |r| format!("r{r} "));
        let route = format!(
            "{replica}s{} g{}",
            num(row.key("slot"), "", 0),
            num(row.key("group"), "", 0)
        );
        lines.push(if compact {
            if state == "queued" {
                format!("{} {column} {work_label}", field(row.key("id"), 9))
            } else {
                format!("{} {column} {route} {work_label}", field(row.key("id"), 9))
            }
        } else {
            format!(
                "{} {column} {route}  {work_label}",
                field(row.key("id"), 12)
            )
        });
    }
    if live.len() > limit {
        lines.push(format!("+{} more; press 3 for all", live.len() - limit));
    }
    if lines.is_empty() {
        let slots: Vec<&Value> = work
            .list("slots")
            .iter()
            .filter(|r| r.text("state") != Some("idle"))
            .collect();
        if slots.is_empty() {
            lines.push("No active requests".to_owned());
        } else {
            lines.push("Request identities unavailable".to_owned());
            for row in slots.iter().take(limit) {
                let replica = row
                    .int("replica")
                    .map_or_else(String::new, |r| format!("R{r}  "));
                lines.push(format!(
                    "{replica}Slot {}  G{}  {}  {} out",
                    num(row.key("slot"), "", 0),
                    num(row.key("group"), "", 0),
                    safe_value(row.key("state"), 12),
                    num(row.key("generated"), "", 0)
                ));
            }
        }
    }
    lines
}

fn activity(snapshot: &Value, compact: bool, filter: &str) -> Vec<String> {
    let activity = snapshot.key("activity");
    if !activity.is_true("available") {
        return vec!["Request activity unavailable".to_owned()];
    }
    let notice = activity_continuity_notice(snapshot);
    let needle = filter.to_lowercase();
    let rows: Vec<&Value> = activity
        .list("events")
        .iter()
        .filter(|row| {
            row.is_object()
                && (needle.is_empty()
                    || format!(
                        "{}{}",
                        safe_value(row.key("event"), 80),
                        safe_value(row.key("request_id"), 80)
                    )
                    .to_lowercase()
                    .contains(&needle))
        })
        .collect();
    let mut lines: Vec<String> = notice.iter().cloned().collect();
    if rows.is_empty() {
        lines.push(
            if needle.is_empty() {
                "No recent transitions"
            } else {
                "No matching transitions"
            }
            .to_owned(),
        );
        return lines;
    }
    let keep = if compact {
        if notice.is_some() { 1 } else { 2 }
    } else if notice.is_some() {
        3
    } else {
        4
    };
    let tail = &rows[rows.len().saturating_sub(keep)..];
    for row in tail {
        lines.push(if compact {
            format!(
                "{} {}",
                field(row.key("request_id"), 10),
                safe_value(row.key("event"), 18)
            )
        } else {
            activity_label(row, 48)
        });
    }
    lines
}

const DIGITS: [(char, [&str; 5]); 13] = [
    ('0', [" ███ ", "█   █", "█   █", "█   █", " ███ "]),
    ('1', ["  █  ", " ██  ", "  █  ", "  █  ", " ███ "]),
    ('2', [" ███ ", "█   █", "   █ ", "  █  ", "█████"]),
    ('3', ["████ ", "    █", " ███ ", "    █", "████ "]),
    ('4', ["█   █", "█   █", "█████", "    █", "    █"]),
    ('5', ["█████", "█    ", "████ ", "    █", "████ "]),
    ('6', [" ███ ", "█    ", "████ ", "█   █", " ███ "]),
    ('7', ["█████", "    █", "   █ ", "  █  ", " █   "]),
    ('8', [" ███ ", "█   █", " ███ ", "█   █", " ███ "]),
    ('9', [" ███ ", "█   █", " ████", "    █", " ███ "]),
    ('.', ["  ", "  ", "  ", "██", "██"]),
    (',', ["   ", "   ", "   ", " ██", " █ "]),
    ('-', ["     ", "     ", "█████", "     ", "     "]),
];

/// Five-row numerals of a rate; the exact value is repeated in plain text below.
fn big_rate(value: Option<f64>, color: Option<Color>, glyphs: Glyphs) -> Block {
    let label = number(value, "", 1);
    let style = draw::bold(color);
    if glyphs == Glyphs::Ascii || label.chars().count() > 9 {
        return vec![Line::from(Span::styled(format!("{label} tok/s"), style))];
    }
    (0..5)
        .map(|row| {
            let cells: Vec<&str> = label
                .chars()
                .map(|c| {
                    DIGITS
                        .iter()
                        .find(|(d, _)| *d == c)
                        .map_or("     ", |(_, rows)| rows[row])
                })
                .collect();
            Line::from(Span::styled(cells.join(" "), style))
        })
        .collect()
}

/// `[####....]`: `value` of `total` in `size` cells; question marks when the pair is not sound.
pub fn meter(value: Option<f64>, total: Option<f64>, size: usize, glyphs: Glyphs) -> String {
    match (value, total) {
        (Some(v), Some(t)) if t > 0.0 && (0.0..=t).contains(&v) => {
            let filled = ((v / t * size as f64).round_ties_even() as usize).min(size);
            let (on, off) = if glyphs == Glyphs::Ascii {
                ("#", ".")
            } else {
                ("█", "░")
            };
            format!("[{}{}]", on.repeat(filled), off.repeat(size - filled))
        }
        _ => format!("[{}]", "?".repeat(size)),
    }
}

/// The card's role: its replica, or its engine stage.
pub fn device_role(index: Option<i64>, topology: &Value) -> String {
    for replica in topology.list("replica_devices") {
        if index.is_some_and(|i| {
            replica
                .list("devices")
                .iter()
                .any(|d| d.as_i64() == Some(i))
        }) {
            return format!("R{}", num(replica.key("replica"), "", 0));
        }
    }
    if topology.is_true("resolved") {
        for stage in topology.list("stages") {
            if index.is_some() && stage.int("device_index") == index {
                return format!("S{}", num(stage.key("stage"), "", 0));
            }
        }
    }
    String::new()
}

fn text_line(text: String, style: Style) -> Line<'static> {
    Line::from(Span::styled(text, style))
}

/// What the dashboard draws besides the snapshot.
pub struct Look<'a> {
    pub width: usize,
    pub height: usize,
    pub connection: &'a str,
    pub state: &'a str,
    pub frozen: bool,
    pub filter: &'a str,
    pub glyphs: Glyphs,
    pub color: bool,
    pub light: bool,
    pub connect: bool,
    pub now: f64,
}

#[allow(clippy::too_many_lines)]
fn visual(
    snapshot: &Value,
    history: &MonitorHistory,
    look: &Look<'_>,
    live: bool,
    header: Block,
    footer: Line<'static>,
) -> Block {
    let (width, height) = (look.width, look.height);
    let palette = Palette::new(look.color, look.light);
    let (cyan, green, amber, violet) = (palette.cyan, palette.green, palette.amber, palette.violet);
    let dim = if look.color {
        draw::dim()
    } else {
        Style::new()
    };
    let tint = |c: Option<Color>| {
        if look.color {
            draw::tint(c)
        } else {
            Style::new()
        }
    };
    let glyphs = look.glyphs;
    let (model, work, rates) = (
        snapshot.key("model"),
        snapshot.key("work"),
        snapshot.key("rates"),
    );
    let topology = snapshot.key("topology");
    let slots = complete_slots(work);
    let pick = |v: Option<f64>| if live { v } else { None };
    let output = pick(rates.num("aggregate_output_tok_s"));
    let prefill = pick(rates.num("prefill_tok_s"));
    let answer = pick(rates.num("answer_tok_s"));
    let empty = Series::new();
    let series = |s: &Series| if live { s.clone() } else { empty.clone() };
    let mut hero = vec![text_line(
        format!(
            "{}   {} active  ·  {} pre-admit",
            safe_value(model.key("id"), 35),
            num(work.key("active"), "", 0),
            num(work.key("queued"), "", 0)
        ),
        dim,
    )];
    hero.extend(big_rate(output, cyan, glyphs));
    hero.push(text_line(
        format!("{} tok/s  ·  ALL REQUESTS", number(output, "", 1)),
        if look.color {
            draw::bold(cyan)
        } else {
            draw::bold(None)
        },
    ));
    hero.push(text_line(
        format!(
            "PROMPT {} tok/s     ANSWER {} tok/s",
            number(prefill, "", 1),
            number(answer, "", 1)
        ),
        Style::new(),
    ));
    hero.push(text_line(
        output_trend(Some(&series(&history.output_rate)), glyphs, false),
        dim,
    ));
    hero.push(text_line(
        format!(
            "Prefill  {}     Answer  {}",
            rate_spark(Some(&series(&history.prefill_rate)), glyphs),
            rate_spark(Some(&series(&history.answer_rate)), glyphs)
        ),
        dim,
    ));
    while hero.len() < 9 {
        hero.push(Line::default());
    }
    let (rows, selected) = device_rows(snapshot);
    let mut gpu_lines = Vec::new();
    for (row, _) in rows.iter().take(4) {
        let index = row.int("index");
        let util = pick(row.num("util"));
        let used = if live {
            row.key("mem_used").clone()
        } else {
            Value::Null
        };
        let total = if live {
            row.key("mem_total").clone()
        } else {
            Value::Null
        };
        gpu_lines.push(text_line(
            format!(
                "GPU {} {} {} load {}  {}  {}",
                shown(row.key("index")),
                left(&device_role(index, topology), 5),
                field(row.key("name"), 19),
                right(&number(util, "%", 0), 4),
                right(&number(pick(row.num("power")), "W", 0), 5),
                right(&number(pick(row.num("temp")), "C", 0), 4)
            ),
            Style::new(),
        ));
        let util_series = if live {
            index.and_then(|i| history.device_util.get(&i))
        } else {
            None
        };
        gpu_lines.push(text_line(
            format!(
                "   {}  VRAM {} {}/{}G  {}",
                meter(util, Some(100.0), 16, glyphs),
                meter(finite(&used), finite(&total), 12, glyphs),
                gib(&used),
                gib(&total),
                spark(util_series, glyphs, 6)
            ),
            tint(green),
        ));
    }
    if gpu_lines.is_empty() {
        gpu_lines.push(text_line("Per-device sensors unavailable".to_owned(), dim));
    }
    if rows.len() > 4 {
        gpu_lines.push(text_line(
            format!("+{} selected cards · press 5", rows.len() - 4),
            dim,
        ));
    }
    while gpu_lines.len() < 9 {
        gpu_lines.push(Line::default());
    }
    let context = model.num("context");
    let held: Vec<f64> = if live {
        slots
            .map(Vec::as_slice)
            .unwrap_or_default()
            .iter()
            .filter(|r| r.text("state") != Some("idle"))
            .filter_map(|r| r.num("held_tokens").filter(|h| *h >= 0.0))
            .collect()
    } else {
        Vec::new()
    };
    let all_idle = slots.is_some_and(|s| s.iter().all(|r| r.text("state") == Some("idle")));
    let max_held = if !held.is_empty() {
        Some(held.iter().copied().fold(f64::NEG_INFINITY, f64::max))
    } else if live && all_idle {
        Some(0.0)
    } else {
        None
    };
    let mut context_lines = vec![
        text_line(
            format!(
                "CAPACITY {} tokens / slot     MAX ACTIVE HELD {}",
                number(context, "", 0),
                number(max_held, "", 0)
            ),
            Style::new(),
        ),
        text_line(
            meter(
                max_held,
                context,
                12.max(80.min(width.saturating_sub(8))),
                glyphs,
            ),
            tint(violet),
        ),
        text_line(
            format!(
                "Slots {}/{} occupied  ·  wait {}  ·  queue {}  ·  rows/window {} processed / {} active",
                num(work.key("occupied_slots"), "", 0),
                num(work.key("slots_effective"), "", 0),
                num(work.key("waiting"), "", 0),
                num(work.key("queued"), "", 0),
                number(current_batch(work, "effective_rows_window"), "", 1),
                number(current_batch(work, "batch_active_rows_window"), "", 1)
            ),
            Style::new(),
        ),
    ];
    context_lines.push(if work.list("replica_batches").is_empty() {
        text_line(
            "Held is the largest active slot cache; groups are not GPU lanes.".to_owned(),
            dim,
        )
    } else {
        text_line(replica_batch_line(work, false), dim)
    });
    let mut slot_lines = Vec::new();
    match slots {
        None => slot_lines.push(text_line("Complete slot map unavailable".to_owned(), dim)),
        Some(slots) => {
            let mut grouped: BTreeMap<(i64, i64), Vec<&Value>> = BTreeMap::new();
            for row in slots {
                grouped
                    .entry((
                        row.int("replica").unwrap_or(-1),
                        row.int("group").unwrap_or(-1),
                    ))
                    .or_default()
                    .push(row);
            }
            for ((replica, group), rows) in grouped.iter().take(10) {
                let mut label = if *replica >= 0 {
                    format!("R{replica} ")
                } else {
                    String::new()
                };
                label.push_str(&if *group >= 0 {
                    format!("G{group}")
                } else {
                    "G--".to_owned()
                });
                let mut spans = vec![Span::raw(format!("{} ", left(&label, 7)))];
                for row in rows.iter().take(8) {
                    let (state, shade) = match row.text("state") {
                        Some("reading") => ("P", tint(amber)),
                        Some("decoding") => ("D", tint(green)),
                        Some("idle") => ("·", dim),
                        _ => ("?", dim),
                    };
                    spans.push(Span::styled(
                        format!("[{} {state}] ", right(&num(row.key("slot"), "", 0), 2)),
                        shade,
                    ));
                }
                if rows.len() > 8 {
                    spans.push(Span::styled(format!("+{}", rows.len() - 8), dim));
                }
                slot_lines.push(Line::from(spans));
            }
            if grouped.len() > 10 {
                slot_lines.push(text_line(
                    format!("+{} groups · press 2", grouped.len() - 10),
                    dim,
                ));
            }
        }
    }
    slot_lines.insert(
        0,
        text_line(
            "P prefill   D decode   · idle   |   engine slots".to_owned(),
            dim,
        ),
    );
    slot_lines.push(text_line(
        slot_phases(work, false).unwrap_or_else(|| "Slot phases unavailable".to_owned()),
        dim,
    ));
    slot_lines.push(text_line(
        if work.list("replica_batches").is_empty() {
            format!(
                "Oldest queue {}  ·  admission {}/{}",
                num(work.key("oldest_queue_s"), "s", 1),
                num(work.key("admission_reserved"), "", 0),
                num(work.key("admission_limit"), "", 0)
            )
        } else {
            replica_batch_line(work, false)
        },
        dim,
    ));
    let active: Vec<&Value> = slots
        .map(Vec::as_slice)
        .unwrap_or_default()
        .iter()
        .filter(|r| r.text("state") != Some("idle"))
        .collect();
    if !active.is_empty() {
        slot_lines.push(text_line(
            "ACTIVE CONTEXTS  ·  held / capacity".to_owned(),
            dim,
        ));
        let room = 1.max(8.min(height.saturating_sub(32)));
        for row in active.iter().take(room) {
            let held = pick(row.num("held_tokens"));
            slot_lines.push(text_line(
                format!(
                    "S{} {}  {}/{} tokens  {} t/s",
                    left(&num(row.key("slot"), "", 0), 3),
                    meter(held, context, 10, glyphs),
                    number(held, "", 0),
                    number(context, "", 0),
                    number(pick(row.num("tok_s")), "", 1)
                ),
                tint(green),
            ));
        }
        if active.len() > room {
            slot_lines.push(text_line(
                format!("+{} slots · press 2", active.len() - room),
                dim,
            ));
        }
    }
    let needle = look.filter.to_lowercase();
    let mut requests: Vec<&Value> = work
        .list("requests")
        .iter()
        .filter(|row| {
            needle.is_empty()
                || format!(
                    "{}{}",
                    safe_value(row.key("id"), 80),
                    safe_value(row.key("state"), 80)
                )
                .to_lowercase()
                .contains(&needle)
        })
        .collect();
    requests.sort_by_key(|row| {
        (
            row.text("state") != Some("queued"),
            row.key("slot").is_null(),
            row.int("slot").unwrap_or(999),
        )
    });
    let slot_rates: HashMap<(String, String), Option<f64>> = slots
        .map(Vec::as_slice)
        .unwrap_or_default()
        .iter()
        .filter(|r| !r.key("request_id").is_null())
        .map(|r| {
            (
                (r.key("slot").to_string(), r.key("request_id").to_string()),
                r.num("tok_s"),
            )
        })
        .collect();
    let narrow = width < 138;
    let mut request_lines = vec![text_line(
        if narrow {
            "ID         STATE    SLOT   PROMPT    OUT    t/s   1ST ENGINE"
        } else {
            "ID           STATE      ROUTE     PROMPT      OUT  SLOT t/s  1ST ENGINE"
        }
        .to_owned(),
        dim,
    )];
    let limit = 5.max(15.min(height.saturating_sub(28)));
    for row in requests.iter().take(limit) {
        let mut route = row
            .int("replica")
            .map_or_else(String::new, |r| format!("R{r}/"));
        route.push_str(
            &row.int("slot")
                .map_or_else(|| "--".to_owned(), |s| format!("S{s}")),
        );
        let prompt = if row.text("state") == Some("reading") {
            format!(
                "{}/{}",
                num(row.key("prompt_read"), "", 0),
                num(row.key("prompt_tokens"), "", 0)
            )
        } else {
            num(row.key("prompt_tokens"), "", 0)
        };
        let first = if row.text("state") == Some("queued") {
            format!(
                "wait {}",
                number(queue_wait(row, snapshot.num("sampled_at")), "s", 1)
            )
        } else {
            num(row.key("first_engine_token_s"), "s", 2)
        };
        let rate = if live {
            slot_rates
                .get(&(row.key("slot").to_string(), row.key("id").to_string()))
                .copied()
                .flatten()
        } else {
            None
        };
        let state = safe_value(row.key("state"), 10);
        let shade = match state.as_str() {
            "reading" => amber,
            "decoding" => green,
            _ => violet,
        };
        let text = if narrow {
            format!(
                "{} {} {} {} {}  {}  {first}",
                field(row.key("id"), 10),
                left(&state, 8),
                left(&route, 6),
                left(&prompt, 9),
                right(&num(row.key("generated"), "", 0), 4),
                right(&number(rate, "", 1), 5)
            )
        } else {
            format!(
                "{} {} {} {} {}  {}   {first}",
                field(row.key("id"), 12),
                left(&state, 10),
                left(&route, 9),
                left(&prompt, 11),
                right(&num(row.key("generated"), "", 0), 4),
                right(&number(rate, "", 1), 7)
            )
        };
        request_lines.push(text_line(text, tint(shade)));
    }
    if requests.len() > limit {
        request_lines.push(text_line(
            format!("+{} more · press 3", requests.len() - limit),
            dim,
        ));
    }
    if requests.is_empty() {
        request_lines.push(text_line(
            if work.key("requests").is_null() {
                "Request identities unavailable"
            } else {
                "No active requests"
            }
            .to_owned(),
            dim,
        ));
    }
    if work.num("requests_omitted").is_some_and(|n| n != 0.0) {
        request_lines.push(text_line(
            format!(
                "{} additional rows omitted by server",
                num(work.key("requests_omitted"), "", 0)
            ),
            dim,
        ));
    }
    let lower_rows = slot_lines.len().max(request_lines.len());
    let rows_label = format!(
        "GPUS · {} {}",
        rows.len(),
        if selected { "selected" } else { "reported" }
    );
    let top = draw::pair(
        width,
        (3, 4),
        |w| visual_panel(hero, "THROUGHPUT", cyan, look.color, w, None),
        |w| visual_panel(gpu_lines, &rows_label, green, look.color, w, None),
    );
    let middle = visual_panel(
        context_lines,
        "CONTEXT / BATCHING",
        violet,
        look.color,
        width,
        None,
    );
    let lower_height = (lower_rows + 2).max(height.saturating_sub(23));
    let requests_title = format!("REQUESTS · {} visible", requests.len());
    let lower = draw::pair(
        width,
        (3, 4),
        |w| {
            visual_panel(
                slot_lines,
                "PARALLEL SLOTS",
                amber,
                look.color,
                w,
                Some(lower_height),
            )
        },
        |w| {
            visual_panel(
                request_lines,
                &requests_title,
                green,
                look.color,
                w,
                Some(lower_height),
            )
        },
    );
    let mut out = header;
    out.extend(top);
    out.extend(middle);
    out.extend(lower);
    out.push(footer);
    out
}

/// The primary one-screen monitor at standard sizes; smaller terminals keep the text view.
pub fn render_dashboard(snapshot: &Value, history: &MonitorHistory, look: &Look<'_>) -> Block {
    let (width, height) = (look.width, look.height);
    let compact = width < 100 || height < 27;
    let accent = if look.color {
        Some(if look.light {
            rgb(0x0c8a60)
        } else {
            rgb(0x34d399)
        })
    } else {
        None
    };
    let danger = if look.color {
        Some(if look.light {
            rgb(0xb01a2e)
        } else {
            rgb(0xff8a98)
        })
    } else {
        None
    };
    let danger_border = if look.color {
        Some(if look.light {
            rgb(0xe0283f)
        } else {
            rgb(0xff5a6e)
        })
    } else {
        None
    };
    let (model, instance, work, rates) = (
        snapshot.key("model"),
        snapshot.key("instance"),
        snapshot.key("work"),
        snapshot.key("rates"),
    );
    let topology = snapshot.key("topology");
    let recent = snapshot.list("recent");
    let (state, live) = state_label(snapshot, look.state, look.frozen, look.now);
    let model_state = if instance.text("state") == Some("draining") {
        "DRAINING"
    } else {
        match model.key("loaded").as_bool() {
            Some(true) => "READY",
            Some(false) => "NO MODEL LOADED",
            None => "UNKNOWN",
        }
    };
    let state_style = if state == "LIVE" {
        draw::bold(accent)
    } else if ["SLEEPING", "STALE", "CONNECTING"].contains(&state.as_str()) {
        draw::bold(Some(Color::Yellow))
    } else if ["DISCONNECTED", "AUTH REQUIRED", "INCOMPATIBLE"].contains(&state.as_str()) {
        draw::bold(danger)
    } else {
        draw::bold(None)
    };
    let blocked = matches!(
        look.state,
        "disconnected" | "auth_required" | "incompatible"
    );
    let border = draw::tint(if blocked { danger_border } else { accent });
    let heading = Line::from(vec![
        Span::styled("STRATA  /  MONITOR", draw::bold(accent)),
        Span::raw("   "),
        Span::styled(state.clone(), state_style),
        Span::raw(format!(
            "   {}",
            safe(look.connection, width.saturating_sub(45))
        )),
    ]);
    let head = panel(
        vec![heading],
        None,
        Title::Left,
        width,
        corners(look.glyphs),
        border,
        None,
    );
    if matches!(
        look.state,
        "connecting" | "disconnected" | "auth_required" | "incompatible"
    ) {
        let (title, message, action) = match look.state {
            "connecting" => (
                "CONNECTING",
                "Waiting for the first Strata telemetry snapshot.",
                "The monitor will update automatically.",
            ),
            "disconnected" => (
                "CONNECTION LOST",
                "The Strata server is not responding.",
                "Retrying automatically; press r to retry now.",
            ),
            "auth_required" => (
                "AUTHORIZATION REQUIRED",
                "The telemetry credential was rejected.",
                "Update the saved monitor connection, then press r.",
            ),
            _ => (
                "INCOMPATIBLE SERVER",
                "This telemetry schema is unsupported.",
                "Connect to a compatible Strata server, then press r.",
            ),
        };
        let last_seen = match age(snapshot, look.now).filter(|a| *a >= 0.0) {
            Some(a) => format!("Last snapshot {} ago", number(Some(a), "s", 1)),
            None => "No telemetry snapshot available".to_owned(),
        };
        let title_style = draw::bold(if blocked { danger } else { accent });
        let inner_height = 8.max(height.saturating_sub(4));
        let body = draw::centered(
            vec![
                text_line(title.to_owned(), title_style),
                text_line(message.to_owned(), Style::new()),
                text_line(action.to_owned(), draw::dim()),
                text_line(last_seen, draw::dim()),
            ],
            width.saturating_sub(4),
            inner_height.saturating_sub(2),
        );
        let mut out = head;
        out.extend(panel(
            body,
            Some(text_line("CONNECTION".to_owned(), title_style)),
            Title::Center,
            width,
            corners(look.glyphs),
            if blocked {
                draw::tint(danger_border)
            } else {
                draw::dim()
            },
            Some(inner_height),
        ));
        out.push(text_line(
            format!("r Retry   q Detach   {} Views", nav::keys(look.connect)),
            draw::dim(),
        ));
        return draw::cropped(out, width);
    }
    let name = safe_value(model.key("id"), 80);
    let name = if compact && display_width(&name) > 19 {
        format!("{}…", safe(&name, 18))
    } else {
        safe(&name, if compact { 19 } else { 35 })
    };
    let mut serving = vec![
        format!("Model  {name}"),
        if compact {
            format!(
                "State  {model_state}  {} active",
                num(work.key("active"), "", 0)
            )
        } else {
            format!(
                "State  {model_state}  |  {} in flight",
                num(work.key("active"), "", 0)
            )
        },
        if compact {
            format!(
                "Queue  {} engine  {} pre-admit",
                num(work.key("waiting"), "", 0),
                num(work.key("queued"), "", 0)
            )
        } else {
            format!(
                "Queue  {} engine  /  {} pre-admit",
                num(work.key("waiting"), "", 0),
                num(work.key("queued"), "", 0)
            )
        },
    ];
    if live {
        if let Some(progress) = prompt_progress(work, compact, look.glyphs) {
            serving.push(progress);
        }
    }
    let pick = |v: Option<f64>| if live { v } else { None };
    let answer = number(pick(rates.num("answer_tok_s")), "", 1);
    let prompt = number(pick(rates.num("prefill_tok_s")), "", 1);
    let aggregate = number(pick(rates.num("aggregate_output_tok_s")), " tok/s", 1);
    let mut performance = if compact {
        vec![
            format!("P {prompt}  A {answer} tok/s"),
            format!("All {aggregate} server"),
        ]
    } else {
        vec![
            format!("Prompt {prompt}  Answer {answer} tok/s"),
            format!("Aggregate {aggregate} server"),
        ]
    };
    let empty = Series::new();
    performance.push(output_trend(
        Some(if live { &history.output_rate } else { &empty }),
        look.glyphs,
        compact,
    ));
    let rows_window = number(current_batch(work, "effective_rows_window"), "", 1);
    let active_window = number(current_batch(work, "batch_active_rows_window"), "", 1);
    let mut batch = vec![
        format!(
            "Slots {}/{}  req {}  groups {}",
            num(work.key("occupied_slots"), "", 0),
            num(work.key("slots_effective"), "", 0),
            num(work.key("slots_requested"), "", 0),
            num(work.key("groups"), "", 0)
        ),
        format!("Rows/win {rows_window} processed  {active_window} active"),
        format!(
            "Admit {}/{}  oldest {}  reject {}",
            num(work.key("admission_reserved"), "", 0),
            num(work.key("admission_limit"), "", 0),
            num(work.key("oldest_queue_s"), "s", 1),
            num(work.key("admission_rejected"), "", 0)
        ),
    ];
    let replica_ids: HashSet<i64> = complete_slots(work)
        .map(Vec::as_slice)
        .unwrap_or_default()
        .iter()
        .filter_map(|r| r.int("replica"))
        .collect();
    let replica_count = replica_ids
        .len()
        .max(topology.list("replica_devices").len())
        .max(work.list("replica_batches").len());
    if replica_count > 0 {
        batch[0] = format!(
            "Slots {}/{}  | requested {}  | replicas {replica_count}",
            num(work.key("occupied_slots"), "", 0),
            num(work.key("slots_effective"), "", 0),
            num(work.key("slots_requested"), "", 0)
        );
        batch[1] = replica_batch_line(work, false);
    }
    if compact {
        batch[0] = format!(
            "Slots {}/{}  {}",
            num(work.key("occupied_slots"), "", 0),
            num(work.key("slots_effective"), "", 0),
            if replica_count > 0 {
                format!("replicas {replica_count}")
            } else {
                format!("groups {}", num(work.key("groups"), "", 0))
            }
        );
        batch[1] = if replica_count > 0 {
            replica_batch_line(work, true)
        } else {
            format!("Batch rows {rows_window}  active {active_window}")
        };
        batch[2] = format!(
            "Admit {}/{}  oldest {}",
            num(work.key("admission_reserved"), "", 0),
            num(work.key("admission_limit"), "", 0),
            num(work.key("oldest_queue_s"), "s", 1)
        );
    }
    if let Some(phases) = slot_phases(work, compact) {
        batch.push(if compact {
            phases.replace("Phases  ", "")
        } else {
            phases
        });
    }
    batch.extend(groups(work, compact, look.glyphs));
    if !compact {
        let samples = work.list("replica_stage_samples");
        if !samples.is_empty() {
            for row in samples.iter().take(2) {
                let stages = if current_sample(row, "stage_sample_age_s") {
                    row.list("stage_in_flight")
                } else {
                    &[]
                };
                let text = if stages.is_empty() {
                    "--".to_owned()
                } else {
                    format!(
                        "{}  age {}",
                        stages
                            .iter()
                            .map(|s| format!(
                                "S{} {}",
                                num(s.key("stage"), "", 0),
                                num(s.key("percent"), "%", 0)
                            ))
                            .collect::<Vec<_>>()
                            .join("  "),
                        num(row.key("stage_sample_age_s"), "s", 1)
                    )
                };
                batch.push(format!("Host span R{} {text}", shown(row.key("replica"))));
            }
            if samples.len() > 2 {
                batch.push(format!("+{} replicas; see Engine", samples.len() - 2));
            }
        } else {
            let stages = if current_sample(work, "stage_sample_age_s") {
                work.list("stage_in_flight")
            } else {
                &[]
            };
            batch.push(if stages.is_empty() {
                "Stage host span --".to_owned()
            } else {
                format!(
                    "Host span {}",
                    stages
                        .iter()
                        .map(|s| format!(
                            "S{}/{}",
                            num(s.key("stage"), "", 0),
                            num(s.key("percent"), "%", 0)
                        ))
                        .collect::<Vec<_>>()
                        .join("  ")
                )
            });
        }
        if live {
            let trends: Vec<Option<String>> = if replica_count > 0 {
                history
                    .replica_batch_rows
                    .iter()
                    .take(2)
                    .map(|(replica, series)| {
                        work_trend(
                            Some(series),
                            look.glyphs,
                            &format!("R{replica} rows"),
                            "/win",
                            1,
                        )
                    })
                    .collect()
            } else {
                vec![
                    work_trend(
                        Some(&history.batch_rows),
                        look.glyphs,
                        "Rows trend",
                        "/win",
                        1,
                    ),
                    work_trend(
                        Some(&history.pre_admit),
                        look.glyphs,
                        "Pre-admit",
                        " req",
                        0,
                    ),
                ]
            };
            let detail_rows = if width >= 100 && height >= 40 { 10 } else { 0 };
            let used =
                3 + 1 + serving.len() + 2 + performance.len() + 2 + batch.len() + 2 + detail_rows;
            let room = (height + 1).saturating_sub(used);
            batch.extend(trends.into_iter().flatten().take(room));
        }
    }
    let mut hardware_lines = hardware(snapshot, history, look.glyphs, compact);
    let ram = snapshot.key("ram");
    if ram.num("used").is_some() && ram.num("total").is_some() {
        hardware_lines.push(format!(
            "RAM {}/{} GiB",
            gib(ram.key("used")),
            gib(ram.key("total"))
        ));
    }
    hardware_lines.push(
        if compact {
            if replica_count > 0 {
                "Each request stays in one replica"
            } else {
                "Groups are not GPU lanes"
            }
        } else if replica_count > 0 {
            "Per-card sensors; replicas serve independently"
        } else {
            "Per-card sensors; requests cross all stages"
        }
        .to_owned(),
    );
    let requests = request_lines(snapshot, compact, look.filter, height >= 40);
    let activity_lines = activity(snapshot, compact, look.filter);
    let age_text = format!("age {}", number(age(snapshot, look.now), "s", 1));
    let footer = text_line(
        format!(
            "{}    {age_text}",
            nav::plain(
                0,
                20.max(width.saturating_sub(age_text.len() + 4)),
                look.connect
            )
        ),
        draw::dim(),
    );
    if width >= 126 && height >= 34 {
        return draw::cropped(visual(snapshot, history, look, live, head, footer), width);
    }
    let mut left_sections = vec![
        (serving, "SERVING"),
        (performance, "PERFORMANCE"),
        (batch, "BATCHING / PARALLEL"),
    ];
    if width >= 100 && height >= 40 {
        let totals = snapshot.key("totals");
        left_sections.push((
            vec![
                format!(
                    "Completed {}  [server lifetime]",
                    num(totals.key("requests"), "", 0)
                ),
                format!("Prompt {} tokens", num(totals.key("prompt_tokens"), "", 0)),
                format!("Output {} tokens", num(totals.key("output_tokens"), "", 0)),
            ],
            "SESSION",
        ));
        left_sections.push((
            vec![
                format!("Context {} tokens", num(model.key("context"), "", 0)),
                format!("Topology {}", safe_value(topology.key("mode"), 26)),
                format!(
                    "Last engine token {}",
                    recent.first().map_or_else(
                        || "--".to_owned(),
                        |r| num(r.key("first_engine_token_s"), "s", 3)
                    )
                ),
            ],
            "ENGINE",
        ));
    }
    let right_sections = [
        (hardware_lines, "HARDWARE"),
        (requests, "REQUESTS"),
        (activity_lines, "ACTIVITY"),
    ];
    let panel_rows = left_sections
        .iter()
        .map(|(l, _)| l.len() + 2)
        .sum::<usize>()
        .max(
            right_sections
                .iter()
                .map(|(l, _)| l.len() + 2)
                .sum::<usize>(),
        );
    let filler = (height + 1).saturating_sub(3 + panel_rows + 1).min(200);
    let columns = draw::pair(
        width,
        (3, 4),
        |w| {
            left_sections
                .iter()
                .flat_map(|(lines, title)| {
                    text_panel(lines, title, accent, look.color, w, look.glyphs)
                })
                .collect()
        },
        |w| {
            right_sections
                .iter()
                .flat_map(|(lines, title)| {
                    text_panel(lines, title, accent, look.color, w, look.glyphs)
                })
                .collect()
        },
    );
    let mut out = head;
    out.extend(columns);
    out.extend((0..filler).map(|_| Line::from(" ")));
    out.push(footer);
    draw::cropped(out, width)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn snapshot() -> Value {
        json!({
            "schema_version": 1, "source": "server-v1", "sampled_at": 1000.0,
            "instance": {"id": "i1", "state": "ready"},
            "model": {"id": "qwen", "loaded": true, "context": 32768},
            "work": {"active": 1, "occupied_slots": 1, "slots_effective": 2, "waiting": 0, "queued": 1, "groups": 1,
                     "slots": [{"slot": 0, "group": 0, "state": "decoding", "request_id": "r1", "held_tokens": 2000, "tok_s": 40.0},
                               {"slot": 1, "group": 0, "state": "idle"}],
                     "requests": [{"id": "r1", "state": "decoding", "slot": 0, "group": 0, "generated": 12},
                                  {"id": "r2", "state": "queued", "queued_at": 999.0}],
                     "replica_batches": [], "replica_stage_samples": [], "stage_in_flight": []},
            "rates": {"answer_tok_s": 42.5, "prefill_tok_s": 1234.5, "aggregate_output_tok_s": 80.0},
            "topology": {"mode": "single", "stages": [], "replica_stages": [], "replica_devices": [], "selected_devices": [0]},
            "devices": [{"index": 0, "name": "RTX 5090", "mem_used": 8589934592u64, "mem_total": 34359738368u64,
                         "util": 87, "temp": 61, "power": 410}],
            "recent": [], "totals": {"requests": 17},
            "activity": {"available": true, "last_seq": 1, "events": [
                {"seq": 1, "at": 1000, "request_id": "0123456789ab", "event": "queued", "outcome": null}]},
            "quality": {"telemetry": "available"},
        })
    }

    #[test]
    fn history_follows_the_instance() {
        let mut history = MonitorHistory::default();
        history.add(&snapshot(), Some(("id".into(), "i1".into())));
        history.add(&snapshot(), Some(("id".into(), "i1".into())));
        assert_eq!(history.output_rate.len(), 2);
        assert_eq!(history.device_util[&0].back(), Some(&Some(87.0)));
        assert_eq!(history.device_vram[&0].back(), Some(&Some(25.0)));
        history.gap();
        assert_eq!(history.output_rate.back(), Some(&None));
        history.add(&snapshot(), Some(("id".into(), "i2".into())));
        assert_eq!(history.output_rate.len(), 1);
    }

    #[test]
    fn graphs_and_numbers() {
        let series: Series = [Some(0.0), Some(50.0), None, Some(100.0)]
            .into_iter()
            .collect();
        assert_eq!(spark(Some(&series), Glyphs::Unicode, 8), "▁▄ █");
        assert_eq!(spark(Some(&series), Glyphs::Ascii, 8), ".= @");
        assert_eq!(spark(None, Glyphs::Unicode, 8), "--");
        assert_eq!(spark(Some(&series), Glyphs::Braille, 2), "\u{28e0}\u{28b8}");
        assert_eq!(meter(Some(5.0), Some(10.0), 4, Glyphs::Ascii), "[##..]");
        assert_eq!(meter(Some(11.0), Some(10.0), 3, Glyphs::Ascii), "[???]");
        assert_eq!(three_g(1234.5), "1.23e+03");
        assert_eq!(three_g(12.345), "12.3");
        assert_eq!(three_g(80.0), "80");
    }

    #[test]
    fn every_layout_fits() {
        let mut history = MonitorHistory::default();
        history.add(&snapshot(), Some(("id".into(), "i1".into())));
        history.add(&snapshot(), Some(("id".into(), "i1".into())));
        for (width, height) in [(78, 22), (98, 30), (120, 44), (140, 40)] {
            for state in ["connected", "disconnected", "connecting"] {
                let look = Look {
                    width,
                    height,
                    connection: "http://127.0.0.1:8080",
                    state,
                    frozen: false,
                    filter: "",
                    glyphs: Glyphs::Unicode,
                    color: true,
                    light: false,
                    connect: false,
                    now: 1001.0,
                };
                let block = render_dashboard(&snapshot(), &history, &look);
                let text = draw::text_of(&block);
                assert!(
                    block.iter().all(|l| draw::width(l) <= width),
                    "{width}x{height} {state}\n{text}"
                );
                assert!(text.contains("STRATA  /  MONITOR"));
            }
        }
    }
}
