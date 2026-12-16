use std::io;

use serde::Serialize;
use serde_json::ser::{Formatter, Serializer};

/// Python's `json.dumps` layout: `", "` and `": "` on one line, or `indent` spaces a level with `","` ending a line; numbers as
/// Python writes them.
struct Python {
    indent: Option<usize>,
    level: usize,
    has_value: bool,
}

impl Python {
    fn new_line<W: ?Sized + io::Write>(&self, writer: &mut W) -> io::Result<()> {
        if let Some(width) = self.indent {
            writer.write_all(b"\n")?;
            writer.write_all(" ".repeat(width * self.level).as_bytes())?;
        }
        Ok(())
    }

    fn item<W: ?Sized + io::Write>(&self, writer: &mut W, first: bool) -> io::Result<()> {
        match (first, self.indent) {
            (true, _) => {}
            (false, None) => writer.write_all(b", ")?,
            (false, Some(_)) => writer.write_all(b",")?,
        }
        self.new_line(writer)
    }

    fn open<W: ?Sized + io::Write>(&mut self, writer: &mut W, mark: &[u8]) -> io::Result<()> {
        self.level += 1;
        self.has_value = false;
        writer.write_all(mark)
    }

    fn close<W: ?Sized + io::Write>(&mut self, writer: &mut W, mark: &[u8]) -> io::Result<()> {
        self.level -= 1;
        if self.has_value {
            self.new_line(writer)?;
        }
        self.has_value = true;
        writer.write_all(mark)
    }
}

impl Formatter for Python {
    fn write_f32<W: ?Sized + io::Write>(&mut self, writer: &mut W, value: f32) -> io::Result<()> {
        writer.write_all(float(f64::from(value)).as_bytes())
    }

    fn write_f64<W: ?Sized + io::Write>(&mut self, writer: &mut W, value: f64) -> io::Result<()> {
        writer.write_all(float(value).as_bytes())
    }

    fn begin_array<W: ?Sized + io::Write>(&mut self, writer: &mut W) -> io::Result<()> {
        self.open(writer, b"[")
    }

    fn end_array<W: ?Sized + io::Write>(&mut self, writer: &mut W) -> io::Result<()> {
        self.close(writer, b"]")
    }

    fn begin_array_value<W: ?Sized + io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> io::Result<()> {
        self.item(writer, first)
    }

    fn end_array_value<W: ?Sized + io::Write>(&mut self, _writer: &mut W) -> io::Result<()> {
        self.has_value = true;
        Ok(())
    }

    fn begin_object<W: ?Sized + io::Write>(&mut self, writer: &mut W) -> io::Result<()> {
        self.open(writer, b"{")
    }

    fn end_object<W: ?Sized + io::Write>(&mut self, writer: &mut W) -> io::Result<()> {
        self.close(writer, b"}")
    }

    fn begin_object_key<W: ?Sized + io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> io::Result<()> {
        self.item(writer, first)
    }

    fn begin_object_value<W: ?Sized + io::Write>(&mut self, writer: &mut W) -> io::Result<()> {
        writer.write_all(b": ")
    }

    fn end_object_value<W: ?Sized + io::Write>(&mut self, _writer: &mut W) -> io::Result<()> {
        self.has_value = true;
        Ok(())
    }
}

/// `value` as Python's `json.dumps(value, indent=indent, ensure_ascii=ascii_only)` writes it.
pub fn dumps<T: Serialize + ?Sized>(value: &T, indent: Option<usize>, ascii_only: bool) -> String {
    let mut out = Vec::new();
    let formatter = Python {
        indent,
        level: 0,
        has_value: false,
    };
    let written = value.serialize(&mut Serializer::with_formatter(&mut out, formatter));
    let text = written
        .ok()
        .and_then(|()| String::from_utf8(out).ok())
        .unwrap_or_default();
    if ascii_only { ascii(&text) } else { text }
}

/// `value` on one line as Python's `json.dumps` writes it; `ascii_only` escapes every other character (`ensure_ascii`).
pub fn json_line<T: Serialize + ?Sized>(value: &T, ascii_only: bool) -> String {
    dumps(value, None, ascii_only)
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

/// The shortest digits that read back as `value`, the nearest of them to it (ties to even, as Python's `repr` picks them), and the
/// power of ten before the first: `value` is `0.digits * 10^point`.
fn shortest(value: f64) -> (String, i32) {
    let split = |written: &str| -> (String, i32) {
        let (mantissa, exponent) = written.split_once('e').unwrap_or((written, "0"));
        let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
        (digits, exponent.parse::<i32>().unwrap_or(0) + 1)
    };
    let value = value.abs();
    let (digits, point) = split(&format!("{value:e}"));
    let nearest = format!("{value:.*e}", digits.len() - 1);
    if nearest.parse::<f64>() == Ok(value) {
        split(&nearest)
    } else {
        (digits, point)
    }
}

fn exponent(power: i32) -> String {
    format!("e{}{:02}", if power < 0 { '-' } else { '+' }, power.abs())
}

/// `value` as Python's `repr` writes a float.
pub fn float(value: f64) -> String {
    if value.is_nan() {
        return "NaN".to_owned();
    }
    let sign = if value.is_sign_negative() { "-" } else { "" };
    if value.is_infinite() {
        return format!("{sign}Infinity");
    }
    let (digits, point) = shortest(value);
    let body = if point <= -4 || point > 16 {
        let (first, rest) = digits.split_at(1);
        let rest = if rest.is_empty() {
            String::new()
        } else {
            format!(".{rest}")
        };
        format!("{first}{rest}{}", exponent(point - 1))
    } else if point <= 0 {
        format!("0.{}{digits}", "0".repeat(point.unsigned_abs() as usize))
    } else if point as usize >= digits.len() {
        format!("{digits}{}.0", "0".repeat(point as usize - digits.len()))
    } else {
        let (whole, fraction) = digits.split_at(point as usize);
        format!("{whole}.{fraction}")
    };
    format!("{sign}{body}")
}

fn without_trailing_zeros(text: &str) -> &str {
    if text.contains('.') {
        text.trim_end_matches('0').trim_end_matches('.')
    } else {
        text
    }
}

/// `value` as Python's `"%.<precision>g"` writes it.
pub fn general(value: f64, precision: usize) -> String {
    let precision = precision.max(1);
    if value.is_nan() {
        return "nan".to_owned();
    }
    if value.is_infinite() {
        return if value < 0.0 { "-inf" } else { "inf" }.to_owned();
    }
    let scientific = format!("{:.*e}", precision - 1, value);
    let (mantissa, power) = scientific.split_once('e').unwrap_or((&scientific, "0"));
    let power: i32 = power.parse().unwrap_or(0);
    if power < -4 || power >= precision as i32 {
        format!("{}{}", without_trailing_zeros(mantissa), exponent(power))
    } else {
        let decimals = (precision as i32 - 1 - power) as usize;
        without_trailing_zeros(&format!("{value:.decimals$}")).to_owned()
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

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
    }

    #[test]
    fn indented_json_is_written_as_python_writes_it() {
        let value = json!({"k": "ü", "list": [1, {"x": 1e-5}], "empty": [], "none": {}});
        assert_eq!(
            dumps(&value, Some(1), true),
            "{\n \"k\": \"\\u00fc\",\n \"list\": [\n  1,\n  {\n   \"x\": 1e-05\n  }\n ],\n \"empty\": [],\n \"none\": {}\n}"
        );
    }

    #[test]
    fn floats_are_written_as_python_writes_them() {
        for (value, python) in [
            (0.0, "0.0"),
            (-0.0, "-0.0"),
            (1.0, "1.0"),
            (0.0001, "0.0001"),
            (0.00001, "1e-05"),
            (1.52587890625e-05, "1.52587890625e-05"),
            (123.456, "123.456"),
            (1e16, "1e+16"),
            (1234567890123456.0, "1234567890123456.0"),
            (2.5e-300, "2.5e-300"),
            (0.1 + 0.2, "0.30000000000000004"),
            (2f64.powi(-25), "2.9802322387695312e-08"),
        ] {
            assert_eq!(float(value), python, "{value}");
        }
    }

    #[test]
    fn general_numbers_are_written_as_python_writes_them() {
        for (value, python) in [
            (0.0, "0"),
            (0.00390625, "0.00391"),
            (1.5e-5, "1.5e-05"),
            (0.0001, "0.0001"),
            (9.996, "10"),
            (123456.0, "1.23e+05"),
            (100.0, "100"),
            (0.5, "0.5"),
        ] {
            assert_eq!(general(value, 3), python, "{value}");
        }
    }
}
