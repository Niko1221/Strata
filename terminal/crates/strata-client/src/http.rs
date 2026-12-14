use std::io::{self, Read};
use std::time::Duration;

use serde_json::{Map, Value};
use ureq::Agent;
use ureq::tls::TlsConfig;

use crate::address::{server_url, this_computer, url_prefix};
use crate::error::ClientError;
use crate::telemetry::sanitize;
use crate::value::json_line;

/// The largest telemetry answer read, in bytes.
const MAX_BODY: usize = 2 * 1024 * 1024;

/// The largest answer to an app's request read, in bytes.
const MAX_ANSWER: usize = 16 * 1024 * 1024;

/// The read-only paths of the telemetry contract.
const PATHS: [&str; 4] = ["/v1/telemetry", "/v1/status", "/metrics", "/health"];

/// One Strata server: its root, the credential sent to it, the time a request may take and a reverse-proxy prefix.
#[derive(Debug, Clone, PartialEq)]
pub struct Endpoint {
    /// The normalized server root.
    pub root: String,
    /// The bearer credential, if any.
    pub credential: Option<String>,
    /// Seconds, more than 0 and at most 30.
    pub timeout: f64,
    /// A reverse-proxy path, or "".
    pub prefix: String,
}

impl Endpoint {
    /// An endpoint whose root, prefix and timeout follow the rules; the error is the sentence for a bad argument.
    pub fn new(
        root: &str,
        credential: Option<String>,
        timeout: f64,
        prefix: &str,
    ) -> Result<Self, String> {
        let root = server_url(root)?;
        let prefix = url_prefix(prefix)?;
        if !(timeout > 0.0 && timeout <= 30.0) {
            return Err("timeout must be between 0 and 30 seconds".to_owned());
        }
        Ok(Self {
            root,
            credential: credential.filter(|value| !value.is_empty()),
            timeout,
            prefix,
        })
    }

    /// The root and the prefix: where the paths start.
    pub fn base_url(&self) -> String {
        format!("{}{}", self.root, self.prefix)
    }

    /// One JSON object from a read-only path: no redirect followed, no proxy for this computer, at most `MAX_BODY` bytes.
    pub fn get(&self, path: &str) -> Result<Map<String, Value>, ClientError> {
        if !PATHS.contains(&path) {
            return Err(ClientError::new(
                "endpoint is not part of the read-only telemetry contract",
                2,
            ));
        }
        let base = self.base_url();
        let mut request = agent(&self.root, self.timeout)
            .get(format!("{base}{path}"))
            .header("Accept", "application/json")
            .header("User-Agent", "Strata-Terminal/0.1");
        if let Some(credential) = &self.credential {
            request = request.header("Authorization", format!("Bearer {credential}"));
        }
        let mut response = request.call().map_err(unreachable)?;
        let status = response.status().as_u16();
        if !(200..300).contains(&status) {
            let (message, code) = match status {
                401 | 403 => (
                    "telemetry authentication or permission failed".to_owned(),
                    4,
                ),
                301 | 302 | 303 | 307 | 308 => (
                    "telemetry endpoint redirected; use the final server root".to_owned(),
                    3,
                ),
                _ => (format!("telemetry request failed: HTTP {status}"), 3),
            };
            return Err(ClientError {
                message,
                exit_code: code,
                http_status: Some(status),
            });
        }
        let json = response
            .headers()
            .get("Content-Type")
            .and_then(|value| value.to_str().ok())
            .is_some_and(|value| value.contains("application/json"));
        if !json {
            return Err(ClientError::new("server did not return JSON telemetry", 3));
        }
        let mut body = Vec::new();
        response
            .body_mut()
            .as_reader()
            .take(MAX_BODY as u64 + 1)
            .read_to_end(&mut body)
            .map_err(|error| reach_failure(&error))?;
        if body.len() > MAX_BODY {
            return Err(ClientError::new(
                "telemetry response exceeds the 2 MiB limit",
                3,
            ));
        }
        match serde_json::from_slice::<Value>(&body) {
            Ok(Value::Object(object)) => Ok(object),
            Ok(_) => Err(ClientError::new(
                "server returned a non-object telemetry response",
                3,
            )),
            Err(_) => Err(ClientError::new(
                "server returned malformed JSON telemetry",
                3,
            )),
        }
    }

    /// The versioned telemetry, bounded and stripped to the v1 fields. A server without `/v1/telemetry` is too old for this
    /// client: it says so instead of adapting older endpoints.
    pub fn snapshot(&self) -> Result<Value, ClientError> {
        let raw = self.get("/v1/telemetry").map_err(|error| {
            if error.http_status == Some(404) {
                ClientError {
                    message:
                        "this Strata server has no /v1/telemetry; update the server to monitor it"
                            .to_owned(),
                    exit_code: 5,
                    http_status: Some(404),
                }
            } else {
                error
            }
        })?;
        if raw.get("schema_version").and_then(Value::as_i64) != Some(1)
            || raw.get("schema_version").is_some_and(Value::is_boolean)
        {
            return Err(ClientError::new("incompatible telemetry schema version", 5));
        }
        Ok(sanitize(&Value::Object(raw)))
    }
}

/// Why an app's request got no answer that can be read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SendFailure {
    /// The server answered with this HTTP status.
    Status(u16),
    /// Nothing answered at that address.
    Unreachable,
    /// The answer could not be read, named as Python names the failure.
    Unreadable(&'static str),
}

/// One JSON request to an inference path, as an app sends it: the key as a bearer token and as `x-api-key`. No redirect is followed
/// and this computer is reached without a proxy.
pub fn send(url: &str, key: &str, body: &Value, timeout: f64) -> Result<Value, SendFailure> {
    let mut request = agent(url, timeout)
        .post(url)
        .header("Content-Type", "application/json")
        .header("Accept", "application/json");
    if !key.is_empty() {
        request = request
            .header("Authorization", format!("Bearer {key}"))
            .header("x-api-key", key);
    }
    let mut response = request
        .send(json_line(body, true))
        .map_err(|error| match error {
            ureq::Error::Timeout(_) => SendFailure::Unreadable("TimeoutError"),
            ureq::Error::BadUri(_) => SendFailure::Unreadable("ValueError"),
            _ => SendFailure::Unreachable,
        })?;
    let status = response.status().as_u16();
    if !(200..300).contains(&status) {
        return Err(SendFailure::Status(status));
    }
    let mut answer = Vec::new();
    response
        .body_mut()
        .as_reader()
        .take(MAX_ANSWER as u64)
        .read_to_end(&mut answer)
        .map_err(|error| match error.kind() {
            io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock => {
                SendFailure::Unreadable("TimeoutError")
            }
            _ => SendFailure::Unreadable("OSError"),
        })?;
    serde_json::from_slice(&answer).map_err(|_| SendFailure::Unreadable("JSONDecodeError"))
}

/// An HTTP client for `url` that gives up after `timeout` seconds, follows no redirect, hands every status back, and does not use a
/// proxy for this computer.
fn agent(url: &str, timeout: f64) -> Agent {
    let mut config = Agent::config_builder()
        .timeout_global(Some(Duration::from_secs_f64(timeout)))
        .max_redirects(0)
        .http_status_as_error(false)
        .tls_config(tls());
    if this_computer(host(url)) {
        config = config.proxy(None);
    }
    config.build().into()
}

/// The host of a URL (`http://[::1]:8080/v1` gives `[::1]`).
fn host(url: &str) -> &str {
    let rest = url.split_once("://").map_or(url, |(_, rest)| rest);
    let authority = rest.split(['/', '?', '#']).next().unwrap_or(rest);
    match authority.find(']') {
        Some(end) if authority.starts_with('[') => &authority[..=end],
        _ => authority.split(':').next().unwrap_or(authority),
    }
}

/// A request that got no HTTP answer.
fn unreachable(error: ureq::Error) -> ClientError {
    let kind = match &error {
        ureq::Error::Timeout(_) => "TimeoutError",
        ureq::Error::Io(io) => return reach_failure(io),
        ureq::Error::HostNotFound => "gaierror",
        ureq::Error::ConnectionFailed => "ConnectionRefusedError",
        ureq::Error::Tls(_) => "SSLError",
        _ => "URLError",
    };
    ClientError::new(format!("cannot reach Strata server: {kind}"), 3)
}

/// An I/O failure while asking or reading, named as Python names it.
fn reach_failure(error: &io::Error) -> ClientError {
    let kind = match error.kind() {
        io::ErrorKind::ConnectionRefused => "ConnectionRefusedError",
        io::ErrorKind::ConnectionReset => "ConnectionResetError",
        io::ErrorKind::ConnectionAborted => "ConnectionAbortedError",
        io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock => "TimeoutError",
        _ => "OSError",
    };
    ClientError::new(format!("cannot reach Strata server: {kind}"), 3)
}

/// TLS through rustls and ring (pure Rust and a little C, nothing to install), trusting the system's certificate store (the
/// bundled Mozilla roots when it has none). rustls marks the ring provider deprecated only because ring has no post-quantum key
/// exchange.
#[cfg(target_os = "linux")]
#[allow(deprecated)]
fn tls() -> TlsConfig {
    use std::sync::Arc;
    use ureq::tls::{Certificate, RootCerts, TlsProvider};
    let found = rustls_native_certs::load_native_certs();
    let certs: Vec<Certificate<'static>> = found
        .certs
        .iter()
        .map(|cert| Certificate::from_der(cert.as_ref()).to_owned())
        .collect();
    let roots = if certs.is_empty() {
        RootCerts::WebPki
    } else {
        RootCerts::new_with_certs(&certs)
    };
    TlsConfig::builder()
        .provider(TlsProvider::Rustls)
        .root_certs(roots)
        .unversioned_rustls_crypto_provider(Arc::new(rustls::crypto::ring::default_provider()))
        .build()
}

/// TLS through the operating system (schannel on Windows, Security.framework on macOS), with its own certificate store.
#[cfg(not(target_os = "linux"))]
fn tls() -> TlsConfig {
    use ureq::tls::{RootCerts, TlsProvider};
    TlsConfig::builder()
        .provider(TlsProvider::NativeTls)
        .root_certs(RootCerts::PlatformVerifier)
        .build()
}

#[cfg(test)]
mod tests {
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;
    use std::thread;

    use serde_json::json;

    use super::*;

    /// A one-request HTTP server on loopback that answers `status`, `kind` and `body`, and returns the request's head and body.
    fn serve(status: &str, kind: &str, body: Vec<u8>) -> (String, thread::JoinHandle<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let root = format!("http://{}", listener.local_addr().unwrap());
        let status = status.to_owned();
        let kind = kind.to_owned();
        let handle = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut head = String::new();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            loop {
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                if line == "\r\n" || line.is_empty() {
                    break;
                }
                head.push_str(&line);
            }
            let length = head
                .lines()
                .find_map(|l| {
                    l.strip_prefix("content-length: ")
                        .or_else(|| l.strip_prefix("Content-Length: "))
                })
                .and_then(|n| n.trim().parse::<usize>().ok())
                .unwrap_or(0);
            let mut sent = vec![0; length];
            reader.read_exact(&mut sent).unwrap();
            head.push_str(&String::from_utf8_lossy(&sent));
            let reply = format!(
                "HTTP/1.1 {status}\r\nContent-Type: {kind}\r\nContent-Length: {}\r\nLocation: http://127.0.0.1:1/\r\nConnection: close\r\n\r\n",
                body.len()
            );
            stream.write_all(reply.as_bytes()).unwrap();
            stream.write_all(&body).unwrap();
            head
        });
        (root, handle)
    }

    fn endpoint(root: &str, credential: Option<&str>) -> Endpoint {
        Endpoint::new(root, credential.map(str::to_owned), 3.0, "").unwrap()
    }

    #[test]
    fn a_snapshot_is_sanitized_and_carries_the_credential() {
        let (root, server) = serve(
            "200 OK",
            "application/json; charset=utf-8",
            br#"{"schema_version": 1, "source": "server-v1", "model": {"id": "m\u001b", "loaded": true}}"#
                .to_vec(),
        );
        let snapshot = endpoint(&root, Some("secret")).snapshot().unwrap();
        let head = server.join().unwrap();
        assert!(head.starts_with("GET /v1/telemetry HTTP/1.1"));
        assert!(
            head.contains("authorization: Bearer secret")
                || head.contains("Authorization: Bearer secret")
        );
        assert_eq!(snapshot["model"]["id"], "m ");
        assert_eq!(snapshot["model"]["loaded"], true);
        assert_eq!(snapshot["quality"]["telemetry"], "available");
    }

    #[test]
    fn refusals_have_their_exit_codes() {
        for (status, kind, body, code, words) in [
            (
                "401 Unauthorized",
                "application/json",
                b"{}".to_vec(),
                4,
                "authentication",
            ),
            (
                "302 Found",
                "application/json",
                b"{}".to_vec(),
                3,
                "redirected",
            ),
            (
                "500 Oops",
                "application/json",
                b"{}".to_vec(),
                3,
                "HTTP 500",
            ),
            (
                "200 OK",
                "text/html",
                b"{}".to_vec(),
                3,
                "did not return JSON",
            ),
            (
                "200 OK",
                "application/json",
                b"[1]".to_vec(),
                3,
                "non-object",
            ),
            ("200 OK", "application/json", b"{".to_vec(), 3, "malformed"),
            (
                "404 Not Found",
                "application/json",
                b"{}".to_vec(),
                5,
                "no /v1/telemetry",
            ),
            (
                "200 OK",
                "application/json",
                br#"{"schema_version": 2}"#.to_vec(),
                5,
                "schema version",
            ),
            (
                "200 OK",
                "application/json",
                vec![b' '; MAX_BODY + 10],
                3,
                "2 MiB",
            ),
        ] {
            let (root, server) = serve(status, kind, body);
            let error = endpoint(&root, None).snapshot().unwrap_err();
            server.join().unwrap();
            assert_eq!(error.exit_code, code, "{status} {kind}: {error}");
            assert!(error.message.contains(words), "{status}: {error}");
        }
    }

    #[test]
    fn a_closed_port_cannot_be_reached() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let root = format!("http://{}", listener.local_addr().unwrap());
        drop(listener);
        let error = endpoint(&root, None).get("/health").unwrap_err();
        assert_eq!(error.exit_code, 3);
        assert!(error.message.starts_with("cannot reach Strata server"));
    }

    #[test]
    fn an_app_request_carries_the_key_and_reads_the_answer() {
        let (root, handle) = serve("200 OK", "application/json", br#"{"choices": []}"#.to_vec());
        let answer = send(
            &format!("{root}/v1/chat/completions"),
            "sk-1",
            &json!({"model": "m", "n": [1, 2]}),
            5.0,
        );
        assert_eq!(answer, Ok(json!({"choices": []})));
        let request = handle.join().unwrap().to_lowercase();
        assert!(
            request.starts_with("post /v1/chat/completions"),
            "{request}"
        );
        assert!(
            request.contains("authorization: bearer sk-1") && request.contains("x-api-key: sk-1"),
            "{request}"
        );
        assert!(
            request.ends_with(r#"{"model": "m", "n": [1, 2]}"#),
            "{request}"
        );
        let (root, handle) = serve("401 Unauthorized", "application/json", b"{}".to_vec());
        assert_eq!(
            send(&root, "", &json!({}), 5.0),
            Err(SendFailure::Status(401))
        );
        assert!(
            !handle
                .join()
                .unwrap()
                .to_lowercase()
                .contains("authorization")
        );
        let (root, handle) = serve("200 OK", "text/plain", b"pong".to_vec());
        assert_eq!(
            send(&root, "", &json!({}), 5.0),
            Err(SendFailure::Unreadable("JSONDecodeError"))
        );
        handle.join().unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let closed = format!("http://{}", listener.local_addr().unwrap());
        drop(listener);
        assert_eq!(
            send(&closed, "", &json!({}), 5.0),
            Err(SendFailure::Unreachable)
        );
        assert_eq!(host("http://[::1]:8080/v1"), "[::1]");
        assert_eq!(host("http://localhost/v1/messages"), "localhost");
        assert_eq!(host("https://example.org:443"), "example.org");
    }

    #[test]
    fn only_read_only_paths_and_sane_arguments() {
        assert_eq!(
            endpoint("http://127.0.0.1:1", None)
                .get("/v1/chat/completions")
                .unwrap_err()
                .exit_code,
            2
        );
        assert!(Endpoint::new("http://127.0.0.1:1", None, 0.0, "").is_err());
        assert!(Endpoint::new("http://127.0.0.1:1", None, 31.0, "").is_err());
        assert!(Endpoint::new("http://127.0.0.1:1", None, 3.0, "x").is_err());
        let endpoint =
            Endpoint::new("http://127.0.0.1:1/", Some(String::new()), 3.0, "/strata").unwrap();
        assert_eq!(endpoint.base_url(), "http://127.0.0.1:1/strata");
        assert_eq!(endpoint.credential, None);
    }
}
