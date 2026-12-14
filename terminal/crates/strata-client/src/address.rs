use std::net::{IpAddr, Ipv6Addr};

/// Loopback, or one of this computer's own addresses: a server started with "One address only" (`strata launch --listen`)
/// listens on that address alone, so the monitor reaches it there, over plain HTTP like loopback and never through a proxy.
pub fn this_computer(host: &str) -> bool {
    let addresses: Vec<IpAddr> = if_addrs::get_if_addrs()
        .map(|interfaces| interfaces.iter().map(|interface| interface.ip()).collect())
        .unwrap_or_default();
    among(host, &addresses)
}

/// Loopback, or one of `addresses` that others can reach.
fn among(host: &str, addresses: &[IpAddr]) -> bool {
    let host = host.trim_matches(|c| c == '[' || c == ']').to_lowercase();
    matches!(host.as_str(), "localhost" | "127.0.0.1" | "::1")
        || addresses
            .iter()
            .filter(|ip| !excluded(ip))
            .any(|ip| ip.to_string().to_lowercase() == host)
}

/// Loopback, link-local and unspecified addresses are never "this computer's address" for others.
fn excluded(ip: &IpAddr) -> bool {
    let text = ip.to_string().to_lowercase();
    text.starts_with("127.")
        || text.starts_with("169.254.")
        || text.starts_with("0.")
        || text == "::1"
        || text == "::"
        || text.starts_with("fe80:")
}

/// The parts of an http(s) URL that decide whether it is a server root.
struct Parts<'a> {
    scheme: String,
    netloc: &'a str,
    path: &'a str,
    query: &'a str,
    fragment: &'a str,
}

/// The URL as Python's `urllib.parse.urlsplit` reads it: leading controls and spaces dropped, tabs and line breaks removed.
fn clean(raw: &str) -> String {
    raw.trim_start_matches(|c: char| c <= ' ')
        .chars()
        .filter(|c| !matches!(c, '\t' | '\r' | '\n'))
        .collect()
}

/// Splits a cleaned URL into its parts, as `urlsplit` does for the URLs a server root can be.
fn parts(text: &str) -> Parts<'_> {
    let (scheme, rest) = match text.find(':') {
        Some(at)
            if at > 0
                && text[..at]
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'))
                && text[..1].chars().all(|c| c.is_ascii_alphabetic()) =>
        {
            (text[..at].to_ascii_lowercase(), &text[at + 1..])
        }
        _ => (String::new(), text),
    };
    let (rest, fragment) = rest.split_once('#').unwrap_or((rest, ""));
    let (rest, query) = rest.split_once('?').unwrap_or((rest, ""));
    let (netloc, path) = match rest.strip_prefix("//") {
        Some(after) => match after.find('/') {
            Some(at) => (&after[..at], &after[at..]),
            None => (after, ""),
        },
        None => ("", rest),
    };
    Parts {
        scheme,
        netloc,
        path,
        query,
        fragment,
    }
}

/// Host and port of a network location without credentials, as Python reads them.
fn host_and_port(netloc: &str) -> Result<(String, Option<u16>), String> {
    let (host, port) = if let Some(rest) = netloc.strip_prefix('[') {
        let Some((inside, after)) = rest.split_once(']') else {
            return Err("Invalid IPv6 URL".to_owned());
        };
        if inside.parse::<Ipv6Addr>().is_err() {
            return Err(format!(
                "'{inside}' does not appear to be an IPv4 or IPv6 address"
            ));
        }
        (inside, after.strip_prefix(':').unwrap_or(""))
    } else {
        if netloc.contains(']') {
            return Err("Invalid IPv6 URL".to_owned());
        }
        netloc.split_once(':').unwrap_or((netloc, ""))
    };
    let port = if port.is_empty() {
        None
    } else if !port.chars().all(|c| c.is_ascii_digit()) {
        return Err("invalid server port".to_owned());
    } else {
        Some(
            port.parse::<u16>()
                .map_err(|_| "invalid server port".to_owned())?,
        )
    };
    Ok((host.to_lowercase(), port))
}

/// A server root (`http(s)://host[:port]`), without credentials, path, query or fragment; plain HTTP only to this computer.
pub fn server_url(raw: &str) -> Result<String, String> {
    let cleaned = clean(raw);
    let parts = parts(&cleaned);
    if !matches!(parts.scheme.as_str(), "http" | "https") || parts.netloc.contains('@') {
        return Err("URL must be an http(s) server root without embedded credentials".to_owned());
    }
    let (host, port) = host_and_port(parts.netloc)?;
    if host.is_empty() {
        return Err("URL must be an http(s) server root without embedded credentials".to_owned());
    }
    if !matches!(parts.path, "" | "/") || !parts.query.is_empty() || !parts.fragment.is_empty() {
        return Err("URL must be the server root, without a path, query or fragment".to_owned());
    }
    if parts.scheme != "https" && !this_computer(&host) {
        return Err("remote monitoring requires HTTPS or a local SSH tunnel".to_owned());
    }
    let authority = if host.contains(':') {
        format!("[{host}]")
    } else {
        host
    };
    Ok(match port {
        Some(port) => format!("{}://{authority}:{port}", parts.scheme),
        None => format!("{}://{authority}", parts.scheme),
    })
}

/// A saved reverse-proxy path (`/strata`), never an alternate origin or query.
pub fn url_prefix(value: &str) -> Result<String, String> {
    const WRONG: &str = "connection prefix must use simple /path segments without traversal";
    if value.chars().count() > 256 {
        return Err("connection prefix must be a short URL path".to_owned());
    }
    if matches!(value, "" | "/") {
        return Ok(String::new());
    }
    let mut segments = value.split('/');
    if segments.next() != Some("") {
        return Err(WRONG.to_owned());
    }
    let rest: Vec<&str> = segments.collect();
    if rest.is_empty()
        || rest.iter().any(|segment| {
            segment.is_empty()
                || matches!(*segment, "." | "..")
                || !segment
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '~' | '-'))
        })
    {
        return Err(WRONG.to_owned());
    }
    Ok(value.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_server_root_is_normalized() {
        assert_eq!(
            server_url("http://127.0.0.1:8080").unwrap(),
            "http://127.0.0.1:8080"
        );
        assert_eq!(
            server_url("HTTP://LocalHost:8095/").unwrap(),
            "http://localhost:8095"
        );
        assert_eq!(server_url("http://[::1]:9").unwrap(), "http://[::1]:9");
        assert_eq!(
            server_url("https://Monitor.Example.org").unwrap(),
            "https://monitor.example.org"
        );
        assert_eq!(
            server_url("  https://example.org:443").unwrap(),
            "https://example.org:443"
        );
    }

    #[test]
    fn anything_but_a_root_is_refused() {
        for (raw, words) in [
            ("ftp://localhost", "without embedded credentials"),
            ("http://user:pw@localhost", "without embedded credentials"),
            ("http://localhost/strata", "without a path"),
            ("http://localhost/?a=1", "without a path"),
            ("http://localhost#top", "without a path"),
            ("http://localhost:99999", "invalid server port"),
            ("http://localhost:8x", "invalid server port"),
            ("http://[::1", "Invalid IPv6 URL"),
            ("http://example.org", "requires HTTPS"),
            ("localhost:8080", "without embedded credentials"),
            ("http://", "without embedded credentials"),
        ] {
            let error = server_url(raw).unwrap_err();
            assert!(error.contains(words), "{raw}: {error}");
        }
    }

    #[test]
    fn a_prefix_is_a_plain_path() {
        assert_eq!(url_prefix("").unwrap(), "");
        assert_eq!(url_prefix("/").unwrap(), "");
        assert_eq!(url_prefix("/strata").unwrap(), "/strata");
        assert_eq!(url_prefix("/a/b-c.d_e~f").unwrap(), "/a/b-c.d_e~f");
        for bad in [
            "strata", "/a/../b", "/a//b", "/a?x", "/a b", "//host", "/a/",
        ] {
            assert!(url_prefix(bad).is_err(), "{bad}");
        }
        assert!(url_prefix(&format!("/{}", "a".repeat(300))).is_err());
    }

    #[test]
    fn loopback_and_this_computers_addresses_are_this_computer() {
        let here: Vec<IpAddr> = [
            "192.168.2.100",
            "10.8.0.2",
            "2001:db8::5",
            "169.254.1.1",
            "fe80::1",
        ]
        .iter()
        .map(|a| a.parse().unwrap())
        .collect();
        for host in [
            "localhost",
            "[::1]",
            "127.0.0.1",
            "192.168.2.100",
            "10.8.0.2",
            "[2001:DB8::5]",
        ] {
            assert!(among(host, &here), "{host}");
        }
        for host in [
            "example.org",
            "127.0.0.2",
            "192.168.7.7",
            "169.254.1.1",
            "fe80::1",
        ] {
            assert!(!among(host, &here), "{host}");
        }
        assert!(this_computer("localhost"));
    }

    #[test]
    fn plain_http_reaches_an_address_of_this_computer_only() {
        let ours = if_addrs::get_if_addrs()
            .unwrap_or_default()
            .iter()
            .map(|interface| interface.ip())
            .find(|ip| !excluded(ip));
        if let Some(ip) = ours {
            let url = match ip {
                IpAddr::V4(v4) => format!("http://{v4}:8080"),
                IpAddr::V6(v6) => format!("http://[{v6}]:8080"),
            };
            assert_eq!(server_url(&url).unwrap(), url);
        }
        assert!(
            server_url("http://192.0.2.7:8080")
                .unwrap_err()
                .contains("HTTPS")
        );
        assert_eq!(
            server_url("http://127.0.0.1:8080").unwrap(),
            "http://127.0.0.1:8080"
        );
    }
}
