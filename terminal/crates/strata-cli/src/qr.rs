//! `strata qr` and `strata connect qr`: render a terminal QR code for easy mobile pairing.
//!
//! Encodes either a JSON pairing payload (default) or a plain URL so the Strust/Strata
//! Flutter mobile app can connect with a single scan.

use std::ffi::OsString;
use std::net::{IpAddr, UdpSocket};
use std::process::{Command, ExitCode, Stdio};

use serde_json::json;

fn detect_lan_ip() -> String {
    if let Ok(sock) = UdpSocket::bind("0.0.0.0:0") {
        if sock.connect("1.1.1.1:80").is_ok() {
            if let Ok(addr) = sock.local_addr() {
                let ip = addr.ip();
                if !ip.is_loopback() && matches!(ip, IpAddr::V4(_)) {
                    return ip.to_string();
                }
            }
        }
    }
    "127.0.0.1".to_string()
}

pub fn build_payload(
    url: &str,
    model: Option<&str>,
    api_key: Option<&str>,
    format: &str,
) -> String {
    if format == "url" {
        return url.to_string();
    }
    let mut obj = json!({
        "type": "strust-connect",
        "version": 1,
        "url": url,
    });
    if let Some(m) = model.filter(|s| !s.is_empty()) {
        obj["model"] = json!(m);
    }
    if let Some(k) = api_key.filter(|s| !s.is_empty()) {
        obj["api_key"] = json!(k);
    }
    obj.to_string()
}

fn render_qr_utf8(payload: &str) -> Option<String> {
    let mut child = Command::new("qrencode")
        .args(["-t", "UTF8", "-m", "1", "-o", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    if let Some(mut stdin) = child.stdin.take() {
        use std::io::Write;
        stdin.write_all(payload.as_bytes()).ok()?;
    }
    let output = child.wait_with_output().ok()?;
    if output.status.success() {
        String::from_utf8(output.stdout).ok()
    } else {
        None
    }
}

pub fn run(args: &[OsString]) -> Option<ExitCode> {
    let words: Vec<&str> = args
        .iter()
        .map(|arg| arg.to_str())
        .collect::<Option<Vec<_>>>()?;

    let mut host: Option<String> = None;
    let mut port: u16 = 8080;
    let mut explicit_url: Option<String> = None;
    let mut model: Option<String> = None;
    let mut api_key: Option<String> = std::env::var("STRATA_API_KEY").ok();
    let mut format = "json";
    let mut output = "human";

    let mut i = 0;
    while i < words.len() {
        match words[i] {
            "--host" => {
                host = Some(words.get(i + 1)?.to_string());
                i += 2;
            }
            "--port" => {
                let p = words.get(i + 1)?;
                port = p.parse().ok()?;
                i += 2;
            }
            "--url" => {
                explicit_url = Some(words.get(i + 1)?.to_string());
                i += 2;
            }
            "--model" => {
                model = Some(words.get(i + 1)?.to_string());
                i += 2;
            }
            "--api-key" => {
                api_key = Some(words.get(i + 1)?.to_string());
                i += 2;
            }
            "--format" => {
                format = words.get(i + 1)?;
                i += 2;
            }
            "--output" => {
                output = words.get(i + 1)?;
                i += 2;
            }
            "-h" | "--help" => {
                println!(
                    "usage: strata qr [--url URL | --host HOST --port PORT] [--model NAME] [--api-key KEY] [--format json|url] [--output human|json]"
                );
                return Some(ExitCode::SUCCESS);
            }
            _ => {
                eprintln!("strata qr: unknown argument '{}'", words[i]);
                return Some(ExitCode::from(2));
            }
        }
    }

    if !matches!(format, "json" | "url") || !matches!(output, "human" | "json") {
        eprintln!("strata qr: --format must be json|url and --output must be human|json");
        return Some(ExitCode::from(2));
    }

    let url = if let Some(u) = explicit_url {
        u
    } else {
        let h = match host.as_deref() {
            Some("0.0.0.0") | Some("127.0.0.1") | Some("localhost") | None => detect_lan_ip(),
            Some(other) => other.to_string(),
        };
        format!("http://{h}:{port}")
    };

    let payload = build_payload(&url, model.as_deref(), api_key.as_deref(), format);

    if output == "json" {
        let info = json!({
            "url": url,
            "model": model,
            "has_api_key": api_key.as_deref().is_some_and(|s| !s.is_empty()),
            "format": format,
            "payload": payload,
        });
        println!("{}", serde_json::to_string_pretty(&info).unwrap_or_default());
        return Some(ExitCode::SUCCESS);
    }

    println!("Scan with the Strust / Strata mobile app:\n");
    if let Some(qr) = render_qr_utf8(&payload) {
        print!("{qr}");
    } else {
        println!("(install `qrencode` to render the QR matrix in the terminal)");
    }
    println!("\nURL:     {url}");
    if let Some(m) = model.as_deref().filter(|s| !s.is_empty()) {
        println!("Model:   {m}");
    }
    println!("Payload: {payload}");
    Some(ExitCode::SUCCESS)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_json_and_url_payloads() {
        assert_eq!(
            build_payload("http://192.168.1.10:8080", None, None, "url"),
            "http://192.168.1.10:8080"
        );
        let j = build_payload(
            "http://192.168.1.10:8080",
            Some("minicpm5-15b"),
            Some("sk-test"),
            "json",
        );
        let parsed: serde_json::Value = serde_json::from_str(&j).unwrap();
        assert_eq!(parsed["type"], "strust-connect");
        assert_eq!(parsed["url"], "http://192.168.1.10:8080");
        assert_eq!(parsed["model"], "minicpm5-15b");
        assert_eq!(parsed["api_key"], "sk-test");
    }
}
