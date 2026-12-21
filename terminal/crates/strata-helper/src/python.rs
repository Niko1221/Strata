use serde_json::Value;

use crate::json::float;

/// A value as Python's `bool()` takes it.
pub fn truthy(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) => false,
        Some(Value::Bool(flag)) => *flag,
        Some(Value::Number(number)) => number.as_f64() != Some(0.0),
        Some(Value::String(text)) => !text.is_empty(),
        Some(Value::Array(items)) => !items.is_empty(),
        Some(Value::Object(fields)) => !fields.is_empty(),
    }
}

/// A value as Python's `int()` takes it; the error names it as `what`.
pub fn int(value: Option<&Value>, what: &str) -> Result<i64, String> {
    let number = match value {
        Some(Value::Number(number)) => number.as_i64().or_else(|| {
            number
                .as_f64()
                .map(f64::trunc)
                .filter(|whole| {
                    (-9.223_372_036_854_776e18..9.223_372_036_854_776e18).contains(whole)
                })
                .map(|whole| whole as i64)
        }),
        Some(Value::Bool(flag)) => Some(i64::from(*flag)),
        Some(Value::String(text)) => parse_int(text),
        _ => None,
    };
    number.ok_or_else(|| format!("{what} is not a number"))
}

/// A text as Python's `int()` reads it: blanks around it, a sign, digits that single underscores may separate.
pub fn parse_int(text: &str) -> Option<i64> {
    let text = strip(text);
    let digits = text.strip_prefix(['+', '-']).unwrap_or(text);
    digits
        .split('_')
        .all(|run| !run.is_empty() && run.bytes().all(|byte| byte.is_ascii_digit()))
        .then(|| text.replace('_', "").parse().ok())
        .flatten()
}

/// `text` without the blanks around it, as Python's `str.strip()` takes them off.
pub fn strip(text: &str) -> &str {
    text.trim_matches(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c))
}

/// A value as Python's `float()` takes it (a number, a boolean, or a text that spells one); the error names it as `what`.
pub fn float_of(value: Option<&Value>, what: &str) -> Result<f64, String> {
    let number = match value {
        Some(Value::Number(number)) => number.as_f64(),
        Some(Value::Bool(flag)) => Some(f64::from(u8::from(*flag))),
        Some(Value::String(text)) => spelled(text),
        _ => None,
    };
    number.ok_or_else(|| format!("{what} is not a number"))
}

fn spelled(text: &str) -> Option<f64> {
    let text = text.trim();
    let (sign, body) = match text.strip_prefix('-') {
        Some(body) => (-1.0, body),
        None => (1.0, text.strip_prefix('+').unwrap_or(text)),
    };
    match body.to_ascii_lowercase().as_str() {
        "inf" | "infinity" => return Some(sign * f64::INFINITY),
        "nan" => return Some(f64::NAN),
        _ => {}
    }
    let digits = |part: &str| {
        part.split('_')
            .all(|run| !run.is_empty() && run.bytes().all(|b| b.is_ascii_digit()))
    };
    let (mantissa, exponent) = body.split_once(['e', 'E']).unwrap_or((body, ""));
    let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let mantissa_ok = (whole.is_empty() || digits(whole))
        && (fraction.is_empty() || digits(fraction))
        && !(whole.is_empty() && fraction.is_empty());
    let exponent_ok =
        !body.contains(['e', 'E']) || digits(exponent.strip_prefix(['+', '-']).unwrap_or(exponent));
    (mantissa_ok && exponent_ok)
        .then(|| body.replace('_', "").parse::<f64>().ok())
        .flatten()
        .map(|number| sign * number)
}

/// The sum of `values` as Python's `sum()` adds floats (Neumaier's compensated summation, Python 3.12 and later).
pub fn sum(values: impl IntoIterator<Item = f64>) -> f64 {
    let (mut total, mut compensation) = (0.0_f64, 0.0_f64);
    for value in values {
        let next = total + value;
        compensation += if total.abs() >= value.abs() {
            (total - next) + value
        } else {
            (value - next) + total
        };
        total = next;
    }
    if compensation != 0.0 && compensation.is_finite() {
        total + compensation
    } else {
        total
    }
}

/// The larger of `a` and `b` as Python's `max(a, b)` picks it: `b` only when it is greater (a NaN `a` stays).
pub fn max(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

/// The smaller of `a` and `b` as Python's `min(a, b)` picks it: `b` only when it is smaller.
pub fn min(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

/// `value` as Python's `round(value)` gives it: to the nearest whole number, ties to even.
pub fn round_even(value: f64) -> f64 {
    value.round_ties_even()
}

/// `value` with `decimals` decimals, as Python's `f"{value:.<decimals>f}"` writes it.
pub fn fixed(value: f64, decimals: usize) -> String {
    if value.is_nan() {
        "nan".to_owned()
    } else {
        format!("{value:.decimals$}")
    }
}

/// `text` as Python's `str.title()` writes it: each run of letters capitalised, the rest of it lower case.
pub fn title(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut after_letter = false;
    for c in text.chars() {
        let cased = c.is_lowercase() || c.is_uppercase();
        if cased && !after_letter {
            out.extend(c.to_uppercase());
        } else if cased {
            out.extend(c.to_lowercase());
        } else {
            out.push(c);
        }
        after_letter = cased;
    }
    out
}

/// A shape as Python writes a tuple.
pub fn tuple(dims: &[u64]) -> String {
    match dims {
        [one] => format!("({one},)"),
        _ => {
            let parts: Vec<String> = dims.iter().map(u64::to_string).collect();
            format!("({})", parts.join(", "))
        }
    }
}

/// A text as Python's `repr` quotes it.
pub fn quoted(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::from(quote);
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// A JSON value as Python's `str` writes what `json.load` gives for it.
pub fn text(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => repr(other),
    }
}

/// `value` rounded to `digits` decimals, as Python's `round` gives it.
pub fn round(value: f64, digits: usize) -> f64 {
    format!("{value:.digits$}").parse().unwrap_or(value)
}

/// A JSON value as Python's `repr` writes what `json.load` gives for it.
pub fn repr(value: &Value) -> String {
    match value {
        Value::Null => "None".to_owned(),
        Value::Bool(flag) => if *flag { "True" } else { "False" }.to_owned(),
        Value::Number(number) => match (number.as_i64(), number.as_u64()) {
            (Some(whole), _) => whole.to_string(),
            (None, Some(whole)) => whole.to_string(),
            _ => float(number.as_f64().unwrap_or_default()),
        },
        Value::String(text) => quoted(text),
        Value::Array(items) => format!(
            "[{}]",
            items.iter().map(repr).collect::<Vec<_>>().join(", ")
        ),
        Value::Object(fields) => format!(
            "{{{}}}",
            fields
                .iter()
                .map(|(key, value)| format!("{}: {}", quoted(key), repr(value)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}
