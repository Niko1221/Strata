use std::io::Read;
use std::time::Instant;

use strata_net::rule::{Ask, Missed, Rule, Way, host_of};
use ureq::ResponseExt;

use crate::net::Token;
use crate::tuning::Small;

/// The answer of a small request: an HTTP error comes back too, without its body.
#[derive(Debug, Clone, PartialEq)]
pub struct Fetched {
    /// Its status.
    pub status: u16,
    /// The address that answered, after redirects.
    pub url: String,
    /// Its headers, as name and value.
    pub headers: Vec<(String, String)>,
    /// Its body: at most the request's limit and one more byte, none for a HEAD or an error.
    pub body: Vec<u8>,
}

/// A small request that brought no answer.
#[derive(Debug, Clone, PartialEq)]
pub struct Unread {
    /// `no_answer`, `offline` or `again` (the network rule gave the host up), `certificate`, or `other`.
    pub kind: &'static str,
    /// The address's host.
    pub host: String,
    /// How long it waited.
    pub seconds: f64,
    /// The raw reason, for a log.
    pub detail: String,
}

/// The answer to `job` under `rule`; `say` gets the lines naming a host that has not answered yet.
pub fn read(job: &Small, rule: &Rule, say: &(dyn Fn(&str) + Sync)) -> Result<Fetched, Unread> {
    let start = Instant::now();
    let unread = |kind, detail: String| Unread {
        kind,
        host: host_of(&job.url),
        seconds: start.elapsed().as_secs_f64(),
        detail,
    };
    let auth = Token::from_env().header(&job.url);
    let mut headers: Vec<(&str, &str)> = job
        .headers
        .iter()
        .map(|(name, value)| (name.as_str(), value.as_str()))
        .collect();
    if let Some(auth) = &auth
        && !headers
            .iter()
            .any(|(name, _)| name.eq_ignore_ascii_case("Authorization"))
    {
        headers.push(("Authorization", auth));
    }
    let ask = Ask {
        url: &job.url,
        head: job.head,
        headers: &headers,
        https_only: job.https_only,
    };
    let way = Way {
        tries: job.tries.as_deref(),
        check_memory: job.check_memory,
        automatic: job.automatic,
        say: Some(say),
    };
    let (answer, keep) = match rule.open(&ask, &way) {
        Ok(answer) => (answer, !job.head),
        Err(Missed::Status(answer)) => (answer, false),
        Err(Missed::Unreachable(failure)) => {
            return Err(Unread {
                kind: failure.kind.name(),
                host: failure.host,
                seconds: failure.seconds,
                detail: failure.detail,
            });
        }
        Err(Missed::Certificate(error)) => return Err(unread("certificate", error.to_string())),
        Err(Missed::Other(error)) => return Err(unread("other", error.to_string())),
    };
    let status = answer.status().as_u16();
    let url = answer.get_uri().to_string();
    let headers = answer
        .headers()
        .iter()
        .filter_map(|(name, value)| Some((name.to_string(), value.to_str().ok()?.to_owned())))
        .collect();
    let mut body = Vec::new();
    if keep {
        answer
            .into_body()
            .into_reader()
            .take(job.limit.saturating_add(1))
            .read_to_end(&mut body)
            .map_err(|error| unread("other", error.to_string()))?;
    }
    Ok(Fetched {
        status,
        url,
        headers,
        body,
    })
}

#[cfg(test)]
mod tests {
    use std::io::Write;
    use std::net::TcpListener;
    use std::thread;

    use strata_net::rule::Times;

    use super::*;

    fn job(url: &str, limit: u64) -> Small {
        Small {
            url: url.to_owned(),
            head: false,
            headers: vec![("Cache-Control".to_owned(), "no-cache".to_owned())],
            limit,
            tries: Some(vec![0.5]),
            check_memory: true,
            automatic: false,
            https_only: false,
            given_up: Default::default(),
            times: Times::default(),
        }
    }

    fn serve(answer: &'static str) -> (String, thread::JoinHandle<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/feed.json", listener.local_addr().unwrap());
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut seen = Vec::new();
            let mut byte = [0];
            while !seen.ends_with(b"\r\n\r\n") && stream.read(&mut byte).unwrap_or(0) == 1 {
                seen.push(byte[0]);
            }
            let _ = stream.write_all(answer.as_bytes());
            String::from_utf8_lossy(&seen).into_owned()
        });
        (url, server)
    }

    fn rule() -> Rule {
        Rule::with(Times::default(), None)
    }

    #[test]
    fn an_answer_comes_back_with_its_headers_and_at_most_one_byte_more_than_the_limit() {
        let (url, server) = serve(
            "HTTP/1.1 200 OK\r\nDate: Wed, 01 Jan 2027 00:00:00 GMT\r\nContent-Length: 10\r\nConnection: close\r\n\r\n0123456789",
        );
        let fetched = read(&job(&url, 4), &rule(), &|_| {}).unwrap();
        assert_eq!(
            (fetched.status, fetched.body.as_slice()),
            (200, &b"01234"[..])
        );
        assert_eq!(fetched.url, url);
        assert!(fetched.headers.contains(&(
            "date".to_owned(),
            "Wed, 01 Jan 2027 00:00:00 GMT".to_owned()
        )));
        assert!(server.join().unwrap().contains("cache-control: no-cache"));
    }

    #[test]
    fn an_error_is_an_answer_without_its_body() {
        let (url, server) =
            serve("HTTP/1.1 404 Not Found\r\nContent-Length: 4\r\nConnection: close\r\n\r\ngone");
        let fetched = read(&job(&url, 100), &rule(), &|_| {}).unwrap();
        assert_eq!((fetched.status, fetched.body.len()), (404, 0));
        server.join().unwrap();
    }

    #[test]
    fn a_host_that_cannot_be_reached_is_named() {
        let port = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let unread = read(
            &job(&format!("http://127.0.0.1:{port}/f"), 1),
            &rule(),
            &|_| {},
        )
        .unwrap_err();
        assert_eq!(
            (unread.kind, unread.host.as_str()),
            ("offline", "127.0.0.1")
        );
        assert!(!unread.detail.is_empty());
        let mut https = job("http://127.0.0.1:1/f", 1);
        https.https_only = true;
        assert_eq!(read(&https, &rule(), &|_| {}).unwrap_err().kind, "other");
    }
}
