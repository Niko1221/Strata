use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread;

/// What the test server answers.
pub enum Reply {
    /// A status, more headers and the body.
    Answer(u16, Vec<(String, String)>, Vec<u8>),
    /// The headers of the whole body, then only its first bytes, then the connection is closed.
    Cut(Vec<u8>, usize),
}

/// A request the server got.
#[derive(Clone, Debug, PartialEq)]
pub struct Asked {
    /// Its path.
    pub path: String,
    /// The byte range it asked for.
    pub range: Option<(u64, u64)>,
    /// A HEAD.
    pub head: bool,
}

/// A local HTTP server: its address and the requests it got.
pub struct Mirror {
    /// `http://127.0.0.1:<port>`.
    pub base: String,
    /// Every request so far, in the order they came.
    pub asked: Arc<Mutex<Vec<Asked>>>,
}

impl Mirror {
    /// The requests so far.
    pub fn asked(&self) -> Vec<Asked> {
        self.asked
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

/// `data` as an honest server sends it: the range asked for as a 206, or the whole as a 200.
pub fn file(data: &[u8], range: Option<(u64, u64)>) -> Reply {
    match range {
        Some((start, end)) => {
            let end = end.min(data.len() as u64 - 1);
            let header = format!("bytes {start}-{end}/{}", data.len());
            Reply::Answer(
                206,
                vec![("Content-Range".into(), header)],
                data[start as usize..=end as usize].to_vec(),
            )
        }
        None => Reply::Answer(200, Vec::new(), data.to_vec()),
    }
}

/// The empty answer `status`.
pub fn status(status: u16) -> Reply {
    Reply::Answer(status, Vec::new(), Vec::new())
}

fn read(stream: &TcpStream) -> Option<Asked> {
    let mut lines = BufReader::new(stream.try_clone().ok()?);
    let mut first = String::new();
    lines.read_line(&mut first).ok()?;
    let mut parts = first.split_whitespace();
    let head = parts.next()? == "HEAD";
    let path = parts.next()?.to_owned();
    let mut range = None;
    loop {
        let mut line = String::new();
        if lines.read_line(&mut line).ok()? == 0 || line.trim().is_empty() {
            break;
        }
        if let Some((name, value)) = line.split_once(':')
            && name.eq_ignore_ascii_case("range")
        {
            let span = value.trim().strip_prefix("bytes=")?;
            let (start, end) = span.split_once('-')?;
            range = Some((start.parse().ok()?, end.parse().ok()?));
        }
    }
    Some(Asked { path, range, head })
}

fn reply(mut stream: TcpStream, reply: Reply, head: bool) {
    let (code, extra, body, sent) = match reply {
        Reply::Answer(code, extra, body) => {
            let sent = body.len();
            (code, extra, body, sent)
        }
        Reply::Cut(body, sent) => (200, Vec::new(), body, sent),
    };
    let mut text = format!(
        "HTTP/1.1 {code} Test\r\nContent-Length: {}\r\nConnection: close\r\n",
        body.len()
    );
    for (name, value) in extra {
        text.push_str(&format!("{name}: {value}\r\n"));
    }
    text.push_str("\r\n");
    let _ = stream.write_all(text.as_bytes());
    if !head {
        let _ = stream.write_all(&body[..sent.min(body.len())]);
    }
}

/// A server answering every request with `answer(request, its number)`, each connection on its own thread.
pub fn serve(answer: impl Fn(&Asked, usize) -> Reply + Send + Sync + 'static) -> Mirror {
    let listener = TcpListener::bind("127.0.0.1:0").expect("a local port");
    let base = format!("http://{}", listener.local_addr().expect("its address"));
    let asked = Arc::new(Mutex::new(Vec::new()));
    let seen = Arc::clone(&asked);
    let answer = Arc::new(answer);
    thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let (seen, answer) = (Arc::clone(&seen), Arc::clone(&answer));
            thread::spawn(move || {
                let Some(request) = read(&stream) else {
                    return;
                };
                let number = {
                    let mut seen = seen.lock().unwrap_or_else(PoisonError::into_inner);
                    seen.push(request.clone());
                    seen.len() - 1
                };
                reply(stream, answer(&request, number), request.head);
            });
        }
    });
    Mirror { base, asked }
}
