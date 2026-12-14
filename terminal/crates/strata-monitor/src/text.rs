use chrono::{Local, TimeZone};
use serde_json::Value;
use strata_client::finite;
use unicode_segmentation::UnicodeSegmentation;
use unicode_width::UnicodeWidthChar;

const ZWJ: char = '\u{200d}';
const VS16: char = '\u{fe0f}';

fn regional_indicator(c: char) -> bool {
    ('\u{1F1E6}'..='\u{1F1FF}').contains(&c)
}

/// A user-perceived character a terminal can show, without controls or bidi formatters; None when nothing is left.
fn cleaned(grapheme: &str) -> Option<String> {
    let kept: String = grapheme
        .chars()
        .filter(|c| *c == ZWJ || *c == VS16 || strata_client::printable(*c))
        .collect();
    let kept = kept.trim_end_matches(ZWJ).to_owned();
    (!kept.is_empty() && !kept.starts_with(ZWJ)).then_some(kept)
}

/// The columns one cleaned cluster takes.
fn cluster_width(cluster: &str) -> usize {
    if cluster.contains(ZWJ) || cluster.contains(VS16) {
        return 2;
    }
    let chars: Vec<char> = cluster.chars().collect();
    if chars.len() == 2 && chars.iter().all(|c| regional_indicator(*c)) {
        return 2;
    }
    chars
        .iter()
        .map(|c| {
            if ('\u{1F000}'..='\u{1FAFF}').contains(c) && !('\u{1F3FB}'..='\u{1F3FF}').contains(c) {
                2
            } else {
                c.width().unwrap_or(0)
            }
        })
        .sum()
}

/// The printable clusters of `text`.
fn clusters(text: &str) -> impl Iterator<Item = String> + '_ {
    text.graphemes(true).filter_map(cleaned)
}

/// Columns `text` takes once made safe.
pub fn display_width(text: &str) -> usize {
    clusters(text).map(|c| cluster_width(&c)).sum()
}

/// `text` wrapped at spaces into lines of at most `width` characters; a longer word is cut into pieces.
pub fn wrap(text: &str, width: usize) -> Vec<String> {
    let width = width.max(1);
    let mut lines: Vec<String> = Vec::new();
    for word in text.split_whitespace() {
        let chars: Vec<char> = word.chars().collect();
        for piece in chars.chunks(width) {
            let piece: String = piece.iter().collect();
            match lines.last_mut() {
                Some(last) if last.chars().count() + 1 + piece.chars().count() <= width => {
                    last.push(' ');
                    last.push_str(&piece);
                }
                _ => lines.push(piece),
            }
        }
    }
    lines
}

/// A value as Python's `str()` shows it; "--" for nothing.
pub fn shown(value: &Value) -> String {
    match value {
        Value::Null => "--".to_owned(),
        Value::String(text) => text.clone(),
        Value::Bool(true) => "True".to_owned(),
        Value::Bool(false) => "False".to_owned(),
        other => other.to_string(),
    }
}

/// `text` made safe for a terminal and cut to `width` columns, never inside a cluster.
pub fn safe(text: &str, width: usize) -> String {
    let mut cells = 0;
    let mut out = String::new();
    for cluster in clusters(text) {
        let needed = cluster_width(&cluster);
        if cells + needed > width {
            break;
        }
        out.push_str(&cluster);
        cells += needed;
    }
    out
}

/// A JSON value made safe and cut to `width` columns ("--" for null).
pub fn safe_value(value: &Value, width: usize) -> String {
    safe(&shown(value), width)
}

/// A value padded to exactly `width` columns.
pub fn field(value: &Value, width: usize) -> String {
    let text = safe_value(value, width);
    let pad = width.saturating_sub(display_width(&text));
    format!("{text}{}", " ".repeat(pad))
}

/// `value` with `digits` decimals and thousands separators.
pub fn grouped(value: f64, digits: usize) -> String {
    let text = format!("{value:.digits$}");
    let (sign, body) = text
        .strip_prefix('-')
        .map_or(("", text.as_str()), |rest| ("-", rest));
    let (whole, fraction) = body
        .split_once('.')
        .map_or((body, None), |(w, f)| (w, Some(f)));
    let mut out = String::new();
    for (i, digit) in whole.chars().enumerate() {
        if i > 0 && (whole.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(digit);
    }
    match fraction {
        Some(fraction) => format!("{sign}{out}.{fraction}"),
        None => format!("{sign}{out}"),
    }
}

/// A number with `digits` decimals, thousands separators and `unit`; "--" when there is none.
pub fn number(value: Option<f64>, unit: &str, digits: usize) -> String {
    match value {
        Some(v) => format!("{}{unit}", grouped(v, digits)),
        None => "--".to_owned(),
    }
}

/// `number` of a JSON value.
pub fn num(value: &Value, unit: &str, digits: usize) -> String {
    number(finite(value), unit, digits)
}

/// Pads `text` on the right to `width` characters (Python's `:<width`).
pub fn left(text: &str, width: usize) -> String {
    format!("{text:<width$}")
}

/// Pads `text` on the left to `width` characters (Python's `:>width`).
pub fn right(text: &str, width: usize) -> String {
    format!("{text:>width$}")
}

/// Cuts `text` to `width` characters (Python's slice).
pub fn cut(text: &str, width: usize) -> String {
    text.chars().take(width).collect()
}

/// The local wall-clock time of a Unix timestamp, `HH:MM:SS`.
pub fn clock(at: Option<f64>) -> String {
    at.filter(|a| a.is_finite() && a.abs() < 1e12)
        .and_then(|a| Local.timestamp_opt(a.trunc() as i64, 0).single())
        .map_or_else(
            || "--:--:--".to_owned(),
            |time| time.format("%H:%M:%S").to_string(),
        )
}

/// Seconds since the Unix epoch.
pub fn now() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64())
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn numbers_read_like_python_format() {
        assert_eq!(number(Some(1234567.0), "", 0), "1,234,567");
        assert_eq!(number(Some(1234.5678), " tok/s", 1), "1,234.6 tok/s");
        assert_eq!(number(Some(-1234.0), "", 0), "-1,234");
        assert_eq!(number(Some(0.25), "", 0), "0");
        assert_eq!(number(Some(999.96), "", 1), "1,000.0");
        assert_eq!(number(None, " s", 1), "--");
        assert_eq!(num(&json!(true), "", 0), "--");
        assert_eq!(num(&json!(12), "%", 0), "12%");
    }

    #[test]
    fn text_is_safe_and_measured_in_columns() {
        assert_eq!(safe("a\u{1b}b\u{202e}c", 80), "abc");
        assert_eq!(display_width("漢字"), 4);
        assert_eq!(safe("漢字x", 3), "漢");
        assert_eq!(display_width("👨\u{200d}👩"), 2);
        assert_eq!(display_width("🇫🇷"), 2);
        assert_eq!(display_width("é"), 1);
        assert_eq!(field(&json!("ab"), 4), "ab  ");
        assert_eq!(field(&Value::Null, 3), "-- ");
        assert_eq!(shown(&json!(2.5)), "2.5");
    }

    #[test]
    fn a_clock_needs_a_time() {
        assert_eq!(clock(None), "--:--:--");
        assert_eq!(clock(Some(f64::NAN)), "--:--:--");
        assert_eq!(clock(Some(0.0)).len(), 8);
    }
}
