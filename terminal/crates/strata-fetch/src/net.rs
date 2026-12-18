use std::env;
use std::fmt;
use std::io::{self, Read};
use std::time::{SystemTime, UNIX_EPOCH};

use chrono::NaiveDateTime;
use ureq::http::{StatusCode, Uri};
use ureq::{Agent, Body, ResponseExt};

use strata_net::rule::{Times, seconds};

/// Why a request did not bring what was asked for.
#[derive(Debug, Clone, PartialEq)]
pub enum Trouble {
    /// The server cannot be used with byte ranges (no 206, or another range).
    NoRange(String),
    /// The server's file is not the one the first answer came from (another ETag).
    Changed(String),
    /// The file on this computer cannot be written or read.
    Disk(String),
    /// An HTTP error status, and the wait its Retry-After asks for (at most a minute).
    Status(u16, f64),
    /// Anything else on the way; `hiccup` when asking again soon may help (a timeout, a reset, a broken answer), not when there is
    /// no network at all (no name, no route, refused) or the server's certificate is refused.
    Net {
        /// What happened.
        words: String,
        /// Worth one more try.
        hiccup: bool,
    },
}

impl fmt::Display for Trouble {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoRange(words) | Self::Changed(words) | Self::Disk(words) => out.write_str(words),
            Self::Net { words, .. } => out.write_str(words),
            Self::Status(code, _) => {
                let reason = StatusCode::from_u16(*code)
                    .ok()
                    .and_then(|status| status.canonical_reason())
                    .unwrap_or("");
                write!(out, "HTTP Error {code}: {reason}")
            }
        }
    }
}

/// A trouble on the way, worth trying again.
pub fn net(words: impl Into<String>) -> Trouble {
    Trouble::Net {
        words: words.into(),
        hiccup: true,
    }
}

fn read_trouble(error: &io::Error) -> Trouble {
    let hiccup = matches!(
        error.kind(),
        io::ErrorKind::TimedOut
            | io::ErrorKind::WouldBlock
            | io::ErrorKind::ConnectionReset
            | io::ErrorKind::ConnectionAborted
            | io::ErrorKind::BrokenPipe
            | io::ErrorKind::UnexpectedEof
    );
    Trouble::Net {
        words: strata_helper::reason(error),
        hiccup,
    }
}

fn request_trouble(error: ureq::Error) -> Trouble {
    match error {
        ureq::Error::Io(error) => read_trouble(&error),
        ureq::Error::Timeout(_)
        | ureq::Error::Protocol(_)
        | ureq::Error::LargeResponseHeader(..) => net(error.to_string()),
        other => Trouble::Net {
            words: other.to_string(),
            hiccup: false,
        },
    }
}

/// An answer whose body is being read.
pub struct Answer {
    /// Its status.
    pub status: u16,
    /// The address that answered, after redirects.
    pub url: String,
    headers: ureq::http::HeaderMap,
    body: Box<dyn Read + Send>,
}

impl Answer {
    /// A header as text; None when it is missing or not text.
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.get(name).and_then(|value| value.to_str().ok())
    }

    /// The object identity the answer names: its ETag without the weak mark and quotes.
    pub fn etag(&self) -> Option<String> {
        let raw = self.header("ETag").unwrap_or("").trim();
        let raw = raw
            .strip_prefix("W/")
            .or_else(|| raw.strip_prefix("w/"))
            .unwrap_or(raw);
        let tag = raw.trim_matches('"');
        (!tag.is_empty()).then(|| tag.to_owned())
    }

    /// Up to `buffer.len()` bytes of the body, as they arrive; 0 at its end.
    pub fn read(&mut self, buffer: &mut [u8]) -> Result<usize, Trouble> {
        loop {
            match self.body.read(buffer) {
                Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                other => return other.map_err(|error| read_trouble(&error)),
            }
        }
    }
}

/// The parts of a `Content-Range: bytes first-last/total` header.
pub fn content_range(text: &str) -> Option<(u64, u64, u64)> {
    let rest = text.trim().strip_prefix("bytes ")?;
    let (span, total) = rest.split_once('/')?;
    let (first, last) = span.split_once('-')?;
    let number = |part: &str| {
        (!part.is_empty() && part.bytes().all(|byte| byte.is_ascii_digit()))
            .then(|| part.parse().ok())
            .flatten()
    };
    Some((number(first)?, number(last)?, number(total)?))
}

/// Hugging Face's token of the environment (HF_TOKEN, HUGGING_FACE_HUB_TOKEN), for Hugging Face's own hosts and HF_ENDPOINT's.
#[derive(Debug, Clone, Default)]
pub struct Token {
    token: Option<String>,
    endpoint: Option<String>,
}

impl Token {
    /// The token of the environment, if any.
    pub fn from_env() -> Self {
        let variable = |name: &str| env::var(name).ok().filter(|value| !value.is_empty());
        let token = variable("HF_TOKEN")
            .or_else(|| variable("HUGGING_FACE_HUB_TOKEN"))
            .map(|token| token.trim().to_owned())
            .filter(|token| !token.is_empty());
        let endpoint = variable("HF_ENDPOINT")
            .and_then(|address| host(address.trim()))
            .filter(|host| !host.is_empty());
        Self { token, endpoint }
    }

    /// The `Authorization` header a request to `url` carries, if any.
    pub fn header(&self, url: &str) -> Option<String> {
        let token = self.token.as_deref()?;
        let host = host(url)?;
        let hugging = host == "huggingface.co"
            || host.ends_with(".huggingface.co")
            || host == "hf.co"
            || host.ends_with(".hf.co")
            || self.endpoint.as_deref() == Some(host.as_str());
        hugging.then(|| format!("Bearer {token}"))
    }
}

/// The client of the ranged requests of a download: the system's certificates and proxy, a bounded wait for each phase before the
/// answer's headers and for every read after them, and Hugging Face's token for Hugging Face's own hosts (never across a
/// redirect).
#[derive(Clone)]
pub struct Client {
    agent: Agent,
    token: Token,
}

impl Client {
    /// A client whose requests wait `phase` seconds at most for each step to their answer and `stall` seconds for each read after it.
    pub fn new(phase: f64, stall: f64) -> Self {
        let phase = Some(seconds(phase));
        let agent = Agent::config_builder()
            .http_status_as_error(false)
            .timeout_resolve(phase)
            .timeout_connect(phase)
            .timeout_send_request(phase)
            .timeout_recv_response(phase)
            .timeout_per_read(Some(seconds(stall)))
            .tls_config(strata_net::tls())
            .build()
            .into();
        Self {
            agent,
            token: Token::from_env(),
        }
    }

    /// A client with the waits of the network rule's `times`: its longest try for each phase, its stall for each read.
    pub fn timed(times: &Times) -> Self {
        Self::new(times.longest(), times.stall)
    }

    /// A GET of `url` for the byte range `range` ("bytes=0-").
    pub fn get(&self, url: &str, range: &str) -> Result<Answer, Trouble> {
        let mut request = self
            .agent
            .get(url)
            .header("User-Agent", "strata-setup")
            .header("Range", range);
        if let Some(auth) = self.token.header(url) {
            request = request.header("Authorization", auth);
        }
        let response = request.call().map_err(request_trouble)?;
        let status = response.status().as_u16();
        let url = response.get_uri().to_string();
        let (parts, body) = response.into_parts();
        Ok(Answer {
            status,
            url,
            headers: parts.headers,
            body: Box::new(Body::into_reader(body)),
        })
    }
}

/// The host of an http(s) address, lowercase; None for another scheme.
fn host(url: &str) -> Option<String> {
    let uri: Uri = url.parse().ok()?;
    matches!(uri.scheme_str(), Some("http" | "https"))
        .then(|| uri.host().map(str::to_ascii_lowercase))
        .flatten()
}

/// The HTTP error an answer is, with the wait its Retry-After asks for (429 and 503 only, at most a minute); None below 400.
pub fn status_trouble(answer: &Answer) -> Option<Trouble> {
    if answer.status < 400 {
        return None;
    }
    let wait = if matches!(answer.status, 429 | 503) {
        answer
            .header("Retry-After")
            .and_then(|text| text.trim().parse::<f64>().ok())
            .filter(|wait| wait.is_finite())
            .map_or(0.0, |wait| wait.clamp(0.0, 60.0))
    } else {
        0.0
    };
    Some(Trouble::Status(answer.status, wait))
}

/// Seconds a signed address (a CDN's, after the redirect) is still valid by its own query (Expires, or X-Amz-Date and
/// X-Amz-Expires); None without one, and for a figure out of 0..30 days (a PC clock that is far off says nothing).
pub fn ttl(url: &str, now: SystemTime) -> Option<f64> {
    let query = url.split_once('?')?.1.split('#').next().unwrap_or("");
    let value = |key: &str| {
        query
            .split('&')
            .find_map(|pair| pair.split_once('=').filter(|(name, _)| *name == key))
            .map(|(_, value)| value)
    };
    let now = now.duration_since(UNIX_EPOCH).ok()?.as_secs_f64();
    let left = if let Some(expires) = value("Expires") {
        expires.parse::<f64>().ok()? - now
    } else {
        let start = NaiveDateTime::parse_from_str(value("X-Amz-Date")?, "%Y%m%dT%H%M%SZ").ok()?;
        start.and_utc().timestamp() as f64 + value("X-Amz-Expires")?.parse::<f64>().ok()? - now
    };
    (left > 0.0 && left < 30.0 * 86400.0).then_some(left)
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    #[test]
    fn only_a_hiccup_is_worth_another_try() {
        let io = |kind| ureq::Error::Io(io::Error::from(kind));
        for hiccup in [
            io(io::ErrorKind::ConnectionReset),
            io(io::ErrorKind::TimedOut),
            io(io::ErrorKind::UnexpectedEof),
            ureq::Error::Timeout(ureq::Timeout::Connect),
        ] {
            assert!(matches!(
                request_trouble(hiccup),
                Trouble::Net { hiccup: true, .. }
            ));
        }
        for offline in [
            ureq::Error::HostNotFound,
            io(io::ErrorKind::ConnectionRefused),
            io(io::ErrorKind::NetworkUnreachable),
            io(io::ErrorKind::HostUnreachable),
            ureq::Error::BadUri("x".to_owned()),
            ureq::Error::ConnectionFailed,
        ] {
            assert!(matches!(
                request_trouble(offline),
                Trouble::Net { hiccup: false, .. }
            ));
        }
    }

    #[test]
    fn content_ranges() {
        assert_eq!(content_range(" bytes 0-0/12345 "), Some((0, 0, 12345)));
        assert_eq!(content_range("bytes 5-9/10"), Some((5, 9, 10)));
        for bad in [
            "bytes 5-9/*",
            "bytes */10",
            "items 0-1/2",
            "bytes 1-/2",
            "bytes +1-2/3",
            "",
        ] {
            assert_eq!(content_range(bad), None, "{bad}");
        }
    }

    #[test]
    fn signed_addresses() {
        let now = UNIX_EPOCH + Duration::from_secs(1_800_000_000);
        assert_eq!(
            ttl("https://cdn.example/f?Expires=1800000600&Signature=x", now),
            Some(600.0)
        );
        assert_eq!(ttl("https://cdn.example/f", now), None);
        assert_eq!(ttl("https://cdn.example/f?Expires=1799999995", now), None);
        assert_eq!(ttl("https://cdn.example/f?Expires=soon", now), None);
        assert_eq!(
            ttl(
                "https://cdn.example/f?X-Amz-Date=20270115T080000Z&X-Amz-Expires=900",
                now
            ),
            Some(900.0)
        );
    }

    #[test]
    fn hugging_face_hosts_get_the_token() {
        let token = Token {
            token: Some("t".to_owned()),
            endpoint: Some("hub.example".to_owned()),
        };
        for url in [
            "https://huggingface.co/x",
            "https://cdn-lfs.huggingface.co/x",
            "https://cas-bridge.xethub.hf.co/x",
            "https://HF.co/x",
            "http://hub.example:8080/x",
        ] {
            assert_eq!(token.header(url).as_deref(), Some("Bearer t"), "{url}");
        }
        for url in [
            "https://example.com/x",
            "https://nothuggingface.co/x",
            "file:///huggingface.co",
        ] {
            assert_eq!(token.header(url), None, "{url}");
        }
        assert_eq!(Token::default().header("https://huggingface.co/x"), None);
    }

    #[test]
    fn status_words_are_pythons() {
        assert_eq!(
            Trouble::Status(500, 0.0).to_string(),
            "HTTP Error 500: Internal Server Error"
        );
    }
}
