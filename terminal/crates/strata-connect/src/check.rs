use std::time::Instant;

use serde_json::{Value, json};
use strata_client::{Json, SendFailure, json_line, printable, send};

/// What one app asks: one simple prompt, then one tool call.
const PROMPT: &str = "Reply with exactly one word: pong";
const TOOL_PROMPT: &str = "What is the weather in Paris? Use the get_weather tool.";

/// One check of the server, the way an app sends it: did it work, and what happened in plain words.
#[derive(Debug, Clone, PartialEq)]
pub struct Check {
    /// `prompt` or `tool call`.
    pub name: &'static str,
    pub ok: bool,
    pub detail: String,
    pub seconds: f64,
}

/// The API an app speaks: Codex the Responses API, Claude Code the Messages API, the others chat completions.
fn wire(harness_id: &str) -> &'static str {
    match harness_id {
        "codex" => "responses",
        "claude-code" => "messages",
        _ => "chat",
    }
}

fn tool_schema() -> Value {
    json!({"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]})
}

fn prompt_request(wire: &str, base: &str, model: &str) -> (String, Value) {
    match wire {
        "responses" => (
            format!("{base}/v1/responses"),
            json!({"model": model, "input": PROMPT, "max_output_tokens": 256}),
        ),
        "messages" => (
            format!("{base}/v1/messages"),
            json!({"model": model, "max_tokens": 256, "messages": [{"role": "user", "content": PROMPT}]}),
        ),
        _ => (
            format!("{base}/v1/chat/completions"),
            json!({"model": model, "max_tokens": 256, "messages": [{"role": "user", "content": PROMPT}]}),
        ),
    }
}

fn tool_request(wire: &str, base: &str, model: &str) -> (String, Value) {
    match wire {
        "responses" => (
            format!("{base}/v1/responses"),
            json!({"model": model, "input": TOOL_PROMPT, "max_output_tokens": 1536, "tool_choice": "auto",
                   "tools": [{"type": "function", "name": "get_weather", "description": "Weather of a city", "parameters": tool_schema()}]}),
        ),
        "messages" => (
            format!("{base}/v1/messages"),
            json!({"model": model, "max_tokens": 1536, "messages": [{"role": "user", "content": TOOL_PROMPT}],
                   "tools": [{"name": "get_weather", "description": "Weather of a city", "input_schema": tool_schema()}]}),
        ),
        _ => (
            format!("{base}/v1/chat/completions"),
            json!({"model": model, "max_tokens": 1536, "messages": [{"role": "user", "content": TOOL_PROMPT}],
                   "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Weather of a city",
                                                               "parameters": tool_schema()}}]}),
        ),
    }
}

/// The answer's text: the message parts of a Responses answer (never its reasoning), the text blocks of a Messages answer, the
/// message content of a chat completion.
fn answer_text(wire: &str, data: &Value) -> String {
    match wire {
        "responses" => {
            let parts: Vec<&str> = data
                .list("output")
                .iter()
                .filter(|item| {
                    item.is_object() && matches!(item.text("type"), None | Some("message"))
                })
                .flat_map(|item| item.list("content"))
                .filter(|c| {
                    c.is_object() && matches!(c.text("type"), None | Some("output_text" | "text"))
                })
                .filter_map(|c| c.text("text").filter(|t| !t.is_empty()))
                .collect();
            if parts.is_empty() {
                data.text("output_text").unwrap_or("").to_owned()
            } else {
                parts.concat()
            }
        }
        "messages" => data
            .list("content")
            .iter()
            .filter(|b| b.text("type") == Some("text"))
            .filter_map(|b| b.text("text"))
            .collect(),
        _ => data
            .list("choices")
            .first()
            .map_or("", |c| c.key("message").text("content").unwrap_or(""))
            .to_owned(),
    }
}

/// JSON text that a tool call's arguments are given as, read; None stops the reading (as Python stops at the first error).
fn arguments(value: &Value) -> Option<Value> {
    match value {
        Value::Null => Some(json!({})),
        Value::String(text) if text.is_empty() => Some(json!({})),
        Value::String(text) => serde_json::from_str(text).ok(),
        _ => None,
    }
}

/// The tool calls in an answer, as (name, arguments); reading stops at the first one that cannot be read.
fn tool_calls(wire: &str, data: &Value) -> Vec<(Value, Value)> {
    let mut out = Vec::new();
    match wire {
        "responses" => {
            for item in data.list("output") {
                if !item.is_object() {
                    break;
                }
                if item.text("type") == Some("function_call") {
                    let Some(args) = arguments(item.key("arguments")) else {
                        break;
                    };
                    out.push((item.get("name").cloned().unwrap_or(json!("")), args));
                }
            }
        }
        "messages" => {
            for block in data.list("content") {
                if block.text("type") == Some("tool_use") {
                    let input = block.key("input");
                    let input =
                        if input.is_null() || input.as_object().is_some_and(|o| o.is_empty()) {
                            json!({})
                        } else {
                            input.clone()
                        };
                    out.push((block.get("name").cloned().unwrap_or(json!("")), input));
                }
            }
        }
        _ => {
            let Some(message) = data.list("choices").first().map(|c| c.key("message")) else {
                return out;
            };
            for call in message.list("tool_calls") {
                if !call.is_object() {
                    break;
                }
                let function = call.key("function");
                let Some(args) = arguments(function.key("arguments")) else {
                    break;
                };
                out.push((function.get("name").cloned().unwrap_or(json!("")), args));
            }
        }
    }
    out
}

/// A name as Python's `str()` shows it.
fn shown(name: &Value) -> String {
    name.as_str()
        .map_or_else(|| name.to_string(), str::to_owned)
}

/// Text as Python's `repr()` writes it: quoted, with what a terminal would not show escaped.
fn repr(text: &str) -> String {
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
            c if printable(c) => out.push(c),
            c if u32::from(c) < 0x100 => out.push_str(&format!("\\x{:02x}", u32::from(c))),
            c if u32::from(c) < 0x10000 => out.push_str(&format!("\\u{:04x}", u32::from(c))),
            c => out.push_str(&format!("\\U{:08x}", u32::from(c))),
        }
    }
    out.push(quote);
    out
}

/// Why a request failed, in plain words.
fn why(failure: &SendFailure) -> String {
    match failure {
        SendFailure::Status(401 | 403) => "The server refused the key. Check the API key in the config.".to_owned(),
        SendFailure::Status(404) => {
            "The server does not have that address. Check the server address and the app's endpoint type.".to_owned()
        }
        SendFailure::Status(code) => format!("The server answered with an error (HTTP {code})."),
        SendFailure::Unreachable => "The server could not be reached. Is it running (strata launch --status)?".to_owned(),
        SendFailure::Unreadable(kind) => format!("The check could not finish: {kind}."),
    }
}

/// Python's `str.strip()`: whitespace and the information separators.
fn strip(text: &str) -> &str {
    text.trim_matches(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c))
}

fn first(text: &str, count: usize) -> String {
    text.chars().take(count).collect()
}

/// The two checks of one app against the server at `url`: the app's own wire format with its address, key and model; the prompt's
/// answer must hold the word asked for and the tool call must name the city. `post` sends one request.
pub fn run_checks_with(
    harness_id: &str,
    url: &str,
    model: &str,
    mut post: impl FnMut(&str, &Value) -> Result<Value, SendFailure>,
) -> Vec<Check> {
    let base = url.trim_end_matches('/');
    let wire = wire(harness_id);
    let mut checks = Vec::new();
    let started = Instant::now();
    let (address, body) = prompt_request(wire, base, model);
    checks.push(match post(&address, &body) {
        Ok(data) => {
            let text = answer_text(wire, &data);
            let text = strip(&text);
            let ok = text.to_lowercase().contains("pong");
            let detail = if ok {
                format!("It answered: {}.", repr(&first(text, 60)))
            } else if text.is_empty() {
                "The server replied but with no text.".to_owned()
            } else {
                format!(
                    "It answered {}, not the word asked for.",
                    repr(&first(text, 60))
                )
            };
            Check {
                name: "prompt",
                ok,
                detail,
                seconds: started.elapsed().as_secs_f64(),
            }
        }
        Err(failure) => Check {
            name: "prompt",
            ok: false,
            detail: why(&failure),
            seconds: started.elapsed().as_secs_f64(),
        },
    });
    let started = Instant::now();
    let (address, body) = tool_request(wire, base, model);
    checks.push(match post(&address, &body) {
        Ok(data) => {
            let calls = tool_calls(wire, &data);
            let hit = calls.iter().find(|(name, args)| {
                name.as_str() == Some("get_weather")
                    && json_line(args, true).to_lowercase().contains("paris")
            });
            let (ok, detail) = match (hit, calls.first()) {
                (Some((name, args)), _) => (
                    true,
                    format!("It called {} with {}.", shown(name), json_line(args, true)),
                ),
                (None, Some((name, args))) => (
                    false,
                    format!(
                        "It called {} with {}, not the city asked for.",
                        shown(name),
                        first(&json_line(args, true), 60)
                    ),
                ),
                (None, None) => (
                    false,
                    "The model answered in words and did not call the tool.".to_owned(),
                ),
            };
            Check {
                name: "tool call",
                ok,
                detail,
                seconds: started.elapsed().as_secs_f64(),
            }
        }
        Err(failure) => Check {
            name: "tool call",
            ok: false,
            detail: why(&failure),
            seconds: started.elapsed().as_secs_f64(),
        },
    });
    checks
}

/// The two checks of one app against the running server, sent with `key` and at most `timeout` seconds each.
pub fn run_checks(harness_id: &str, url: &str, key: &str, model: &str, timeout: f64) -> Vec<Check> {
    run_checks_with(harness_id, url, model, |address, body| {
        send(address, key, body, timeout)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn good(address: &str, body: &Value) -> Result<Value, SendFailure> {
        let tools = body.get("tools").is_some();
        Ok(if address.ends_with("/v1/responses") {
            if tools {
                json!({"output": [{"type": "reasoning", "summary": []},
                                  {"type": "function_call", "name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}]})
            } else {
                json!({"output": [{"type": "reasoning", "content": [{"text": "hmm"}]}], "output_text": "pong"})
            }
        } else if address.ends_with("/v1/messages") {
            if tools {
                json!({"content": [{"type": "tool_use", "name": "get_weather", "input": {"city": "Paris"}}]})
            } else {
                json!({"content": [{"type": "text", "text": "pong"}]})
            }
        } else if tools {
            json!({"choices": [{"message": {"content": null, "tool_calls": [{"function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]}}]})
        } else {
            json!({"choices": [{"message": {"content": " Pong.\n"}}]})
        })
    }

    #[test]
    fn each_app_is_checked_in_its_own_wire_format() {
        for (id, ending) in [
            ("opencode", "/v1/chat/completions"),
            ("codex", "/v1/responses"),
            ("claude-code", "/v1/messages"),
        ] {
            let mut seen = Vec::new();
            let checks = run_checks_with(id, "http://127.0.0.1:1/", "m", |address, body| {
                seen.push(address.to_owned());
                good(address, body)
            });
            assert_eq!(
                checks.iter().map(|c| c.ok).collect::<Vec<_>>(),
                [true, true],
                "{id}"
            );
            assert!(
                seen.iter()
                    .all(|a| a.ends_with(ending) && !a.contains("1//")),
                "{id} {seen:?}"
            );
            assert_eq!(
                checks[1].detail,
                "It called get_weather with {\"city\": \"Paris\"}."
            );
        }
        let chat = run_checks_with("pi", "http://x", "m", good);
        assert_eq!(chat[0].detail, "It answered: 'Pong.'.");
    }

    #[test]
    fn a_wrong_answer_says_what_came_back() {
        let wrong = |_: &str, body: &Value| -> Result<Value, SendFailure> {
            Ok(if body.get("tools").is_some() {
                json!({"choices": [{"message": {"content": "It is sunny.", "tool_calls": null}}]})
            } else {
                json!({"choices": [{"message": {"content": "it's hello there"}}]})
            })
        };
        let checks = run_checks_with("pi", "http://x", "m", wrong);
        assert_eq!(
            checks.iter().map(|c| c.ok).collect::<Vec<_>>(),
            [false, false]
        );
        assert_eq!(
            checks[0].detail,
            "It answered \"it's hello there\", not the word asked for."
        );
        assert_eq!(
            checks[1].detail,
            "The model answered in words and did not call the tool."
        );
        let other_city = |_: &str, body: &Value| -> Result<Value, SendFailure> {
            Ok(if body.get("tools").is_some() {
                json!({"content": [{"type": "tool_use", "name": "get_weather", "input": {"city": "Rome"}}]})
            } else {
                json!({"content": []})
            })
        };
        let checks = run_checks_with("claude-code", "http://x", "m", other_city);
        assert_eq!(checks[0].detail, "The server replied but with no text.");
        assert_eq!(
            checks[1].detail,
            "It called get_weather with {\"city\": \"Rome\"}, not the city asked for."
        );
    }

    #[test]
    fn a_failed_request_is_a_sentence() {
        for (failure, words) in [
            (SendFailure::Status(401), "refused the key"),
            (SendFailure::Status(404), "does not have that address"),
            (SendFailure::Status(500), "(HTTP 500)"),
            (SendFailure::Unreachable, "could not be reached"),
            (
                SendFailure::Unreadable("JSONDecodeError"),
                "could not finish: JSONDecodeError.",
            ),
        ] {
            let checks = run_checks_with("pi", "http://x", "", |_, _| Err(failure.clone()));
            assert!(
                checks.iter().all(|c| !c.ok && c.detail.contains(words)),
                "{words}"
            );
        }
    }

    #[test]
    fn text_is_quoted_as_python_quotes_it() {
        assert_eq!(repr("pong"), "'pong'");
        assert_eq!(repr("it's"), "\"it's\"");
        assert_eq!(repr("a'b\"c"), "'a\\'b\"c'");
        assert_eq!(repr("x\ny\u{7}é"), "'x\\ny\\x07é'");
        assert_eq!(strip("\u{1f} pong \n"), "pong");
    }
}
