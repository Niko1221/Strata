use std::io;

use serde::Serialize;
use serde_json::Value;
use serde_json::ser::{Formatter, Serializer};

static EMPTY: Vec<Value> = Vec::new();
static NULL: Value = Value::Null;

/// Reading untrusted JSON without panics: a missing key, or a value of another type, reads as absent.
pub trait Json {
    /// The member `name`, or null.
    fn key(&self, name: &str) -> &Value;
    /// A finite number (never a boolean).
    fn num(&self, name: &str) -> Option<f64>;
    /// A JSON integer (never a float or a boolean).
    fn int(&self, name: &str) -> Option<i64>;
    /// A string.
    fn text(&self, name: &str) -> Option<&str>;
    /// An array, or an empty one.
    fn list(&self, name: &str) -> &[Value];
    /// The boolean `true`.
    fn is_true(&self, name: &str) -> bool;
}

impl Json for Value {
    fn key(&self, name: &str) -> &Value {
        self.get(name).unwrap_or(&NULL)
    }

    fn num(&self, name: &str) -> Option<f64> {
        finite(self.key(name))
    }

    fn int(&self, name: &str) -> Option<i64> {
        self.key(name).as_i64()
    }

    fn text(&self, name: &str) -> Option<&str> {
        self.key(name).as_str()
    }

    fn list(&self, name: &str) -> &[Value] {
        self.key(name).as_array().unwrap_or(&EMPTY)
    }

    fn is_true(&self, name: &str) -> bool {
        self.key(name).as_bool() == Some(true)
    }
}

/// A finite number, as Python's telemetry rules accept it: never a boolean, NaN or infinity.
pub fn finite(value: &Value) -> Option<f64> {
    value.as_f64().filter(|number| number.is_finite())
}

/// The number itself (an integer stays an integer), or null.
pub(crate) fn number(value: &Value) -> Value {
    match finite(value) {
        Some(_) => value.clone(),
        None => Value::Null,
    }
}

/// A character a terminal shows as itself: not a control, a format or bidi character, a separator other than the space,
/// or a private-use code point.
pub fn printable(c: char) -> bool {
    let code = u32::from(c);
    !(c.is_control()
        || matches!(code,
            0xAD | 0x600..=0x605 | 0x61C | 0x6DD | 0x70F | 0x890..=0x891 | 0x8E2 | 0x180E
            | 0x200B..=0x200F | 0x202A..=0x202E | 0x2060..=0x2064 | 0x2066..=0x206F | 0xFEFF
            | 0xFFF9..=0xFFFB | 0x110BD | 0x110CD | 0x13430..=0x1343F | 0x1BCA0..=0x1BCA3
            | 0x1D173..=0x1D17A | 0xE0001 | 0xE0020..=0xE007F)
        || matches!(
            code,
            0xA0 | 0x1680 | 0x2000..=0x200A | 0x2028 | 0x2029 | 0x202F | 0x205F | 0x3000
        )
        || matches!(code, 0xE000..=0xF8FF | 0xF0000..=0x10FFFF))
}

/// Python's default JSON separators: `", "` between items and `": "` after a key.
struct Spaced;

impl Formatter for Spaced {
    fn begin_array_value<W: ?Sized + io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> io::Result<()> {
        if first {
            Ok(())
        } else {
            writer.write_all(b", ")
        }
    }

    fn begin_object_key<W: ?Sized + io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> io::Result<()> {
        if first {
            Ok(())
        } else {
            writer.write_all(b", ")
        }
    }

    fn begin_object_value<W: ?Sized + io::Write>(&mut self, writer: &mut W) -> io::Result<()> {
        writer.write_all(b": ")
    }
}

/// `value` on one line as Python's `json.dumps` writes it; `ascii` escapes every other character (`ensure_ascii`).
pub fn json_line(value: &Value, ascii_only: bool) -> String {
    let mut out = Vec::new();
    let written = value.serialize(&mut Serializer::with_formatter(&mut out, Spaced));
    let text = written
        .ok()
        .and_then(|()| String::from_utf8(out).ok())
        .unwrap_or_default();
    if ascii_only { ascii(&text) } else { text }
}

/// JSON text with every character past ASCII written as `\uXXXX` (two of them for a character past U+FFFF), as Python escapes it.
/// Only strings hold such characters in JSON text, so the escapes land inside strings.
pub fn ascii(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut units = [0u16; 2];
    for c in text.chars() {
        if c.is_ascii() {
            out.push(c);
        } else {
            for unit in c.encode_utf16(&mut units) {
                out.push_str(&format!("\\u{unit:04x}"));
            }
        }
    }
    out
}

/// Untrusted text for a terminal: every character it would not show as itself becomes a space, cut to `limit` characters.
pub fn short(value: &Value, limit: usize) -> Value {
    match value.as_str() {
        Some(text) => Value::String(
            text.chars()
                .take(limit)
                .map(|c| if printable(c) { c } else { ' ' })
                .collect(),
        ),
        None => Value::Null,
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn numbers_are_finite_and_never_booleans() {
        let row = json!({"a": 1, "b": 2.5, "c": true, "d": "3", "e": null});
        assert_eq!(row.num("a"), Some(1.0));
        assert_eq!(row.num("b"), Some(2.5));
        assert_eq!(row.num("c"), None);
        assert_eq!(row.num("d"), None);
        assert_eq!(row.int("b"), None);
        assert_eq!(number(&json!(7)), json!(7));
        assert_eq!(number(&json!(false)), Value::Null);
    }

    #[test]
    fn short_text_has_no_terminal_controls() {
        assert_eq!(
            short(&json!("a\u{1b}[31mb\u{7f}c\u{202e}d"), 120),
            json!("a [31mb c d")
        );
        assert_eq!(short(&json!("abcdef"), 3), json!("abc"));
        assert_eq!(short(&json!(5), 3), Value::Null);
        assert_eq!(short(&json!("é漢😀"), 10), json!("é漢😀"));
    }

    #[test]
    fn json_lines_are_written_as_python_writes_them() {
        let value = json!({"a": [1, 2.5, {"b": null}], "c": "é😀", "d": {}, "e": []});
        assert_eq!(
            json_line(&value, false),
            r#"{"a": [1, 2.5, {"b": null}], "c": "é😀", "d": {}, "e": []}"#
        );
        assert_eq!(
            json_line(&value, true),
            r#"{"a": [1, 2.5, {"b": null}], "c": "\u00e9\ud83d\ude00", "d": {}, "e": []}"#
        );
        assert_eq!(
            ascii(&serde_json::to_string_pretty(&json!({"k": "ü"})).unwrap()),
            "{\n  \"k\": \"\\u00fc\"\n}"
        );
    }
}
