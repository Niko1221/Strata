use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;
use std::time::{Duration, Instant};

use strata_helper::{Refusal, Stop, reason};
use strata_net::rule::{Ask, Failure, Missed, Rule, Way};

use crate::download::{Ended, Event, Outcome, StallClock, pause};
use crate::net::{Token, content_range};
use crate::pieces::{beside, claim, hold, single_ready, write_at};
use crate::tuning::Stream;

/// How one try of a stream ended without its answer's end.
enum Broke {
    /// The caller asked to stop.
    Stopped,
    /// The download ends here.
    Final(Outcome),
    /// The server could not be reached: final on the first try, tried again after it.
    Unreachable(Failure),
    /// A broken or stalled connection, or a source that failed to read: tried again while bytes keep coming.
    Again(String),
}

/// `full`, `quota` or `read_only` for a drive that has no room for the `.part`.
fn room(error: &io::Error) -> Option<&'static str> {
    match error.kind() {
        io::ErrorKind::StorageFull => Some("full"),
        io::ErrorKind::QuotaExceeded => Some("quota"),
        io::ErrorKind::ReadOnlyFilesystem => Some("read_only"),
        _ => None,
    }
}

/// An error that waiting cannot cure: the download ends at once.
fn lasting(error: &io::Error) -> bool {
    room(error).is_some()
        || matches!(
            error.kind(),
            io::ErrorKind::PermissionDenied
                | io::ErrorKind::NotFound
                | io::ErrorKind::IsADirectory
                | io::ErrorKind::NotADirectory
        )
}

/// A `.part` that cannot be written: final when waiting cannot cure it (a full, over-quota or read-only drive, no permission), else
/// tried again (a drive that hiccups).
fn unwritable(error: &io::Error) -> Broke {
    if lasting(error) {
        Broke::Final(Outcome::Disk(reason(error), room(error)))
    } else {
        Broke::Again(reason(error))
    }
}

fn size(file: &File) -> u64 {
    file.metadata().map_or(0, |meta| meta.len())
}

/// Fills the job's `.part` in one stream, resumed with a Range from its size, under the network rule: a server that does not answer
/// the first request, a refused certificate, an HTTP error, more bytes than the file has, or a `.part` that cannot be written end it
/// at once. A resumed answer is used only when it is a 206 that starts at the byte asked for (another range starts the file over,
/// a whole answer is written from the start). A broken or stalled connection is resumed while bytes keep coming: the rule's
/// `give_up` seconds without a new byte end it, and an answer that ends early with none. A job whose address is a path copies that
/// file the same way. The job's total 0: the length is not known, and the first answer's end is the file's. A `.part` that this call
/// made and that got no byte is not left behind.
pub fn single(
    job: &Stream,
    rule: &Rule,
    stopped: impl Fn() -> bool,
    event: impl Fn(Event) + Sync,
) -> Result<Ended, Refusal> {
    let part = job.path.as_path();
    let new = !part.exists();
    let file = match hold(part) {
        Ok(file) => file,
        Err(error) => return Ok((Outcome::Disk(reason(&error), room(&error)), 0)),
    };
    claim(&file, part, &job.url, None, &job.mirrors);
    single_ready(&file, part);
    let ended = fill(job, rule, &file, &stopped, &event);
    if new && size(&file) == 0 && !matches!(ended, Ok((Outcome::Done, _))) {
        drop(file);
        for path in [part.to_path_buf(), beside(part, ".src")] {
            let _ = fs::remove_file(path);
        }
    }
    ended
}

/// The stream's tries into the held `.part`.
fn fill(
    job: &Stream,
    rule: &Rule,
    file: &File,
    stopped: &dyn Fn() -> bool,
    event: &(dyn Fn(Event) + Sync),
) -> Result<Ended, Refusal> {
    let total = job.total;
    let say = |line: &str| event(Event::Waiting(line.to_owned()));
    let token = Token::from_env();
    let mut clock = StallClock::new(rule.times().give_up);
    let mut first = true;
    loop {
        let have = size(file);
        clock.progress(have);
        if total > 0 && have >= total {
            return Ok((Outcome::Done, have));
        }
        let pour = Pour {
            file,
            total,
            stopped,
            event,
        };
        let tried = if job.url.starts_with("http://") || job.url.starts_with("https://") {
            let way = Way {
                tries: None,
                check_memory: first,
                automatic: false,
                say: Some(&say),
            };
            fetch(job, rule, &way, &token, &pour, have)
        } else {
            copy(Path::new(&job.url), &pour, have)
        };
        match tried {
            Ok(got) if total == 0 || got >= total => return Ok((Outcome::Done, got)),
            Ok(got) if got <= have => return Ok((Outcome::Incomplete, got)),
            Ok(_) => {}
            Err(Broke::Stopped) => return Err(Stop::refusal()),
            Err(Broke::Final(outcome)) => return Ok((outcome, size(file))),
            Err(Broke::Unreachable(failure)) if first => {
                return Ok((Outcome::Unreachable(failure), size(file)));
            }
            Err(Broke::Unreachable(failure)) => event(Event::Retrying(failure.to_string())),
            Err(Broke::Again(words)) => event(Event::Retrying(words)),
        }
        first = false;
        clock.progress(size(file));
        if clock.expired() {
            return Ok((Outcome::Stalled(rule.times().give_up), size(file)));
        }
        if pause(rule.times().gap, &stopped) {
            return Err(Stop::refusal());
        }
    }
}

/// One request of the stream from byte `have`; the bytes on disk at its end.
fn fetch(
    job: &Stream,
    rule: &Rule,
    way: &Way<'_>,
    token: &Token,
    pour: &Pour<'_>,
    have: u64,
) -> Result<u64, Broke> {
    let range = format!("bytes={have}-");
    let auth = token.header(&job.url);
    let mut headers = vec![("User-Agent", job.user_agent.as_str())];
    if have > 0 {
        headers.push(("Range", &range));
    }
    if let Some(auth) = &auth {
        headers.push(("Authorization", auth));
    }
    let ask = Ask {
        url: &job.url,
        head: false,
        headers: &headers,
        https_only: false,
    };
    let answer = match rule.open(&ask, way) {
        Ok(answer) => answer,
        Err(Missed::Unreachable(failure)) => return Err(Broke::Unreachable(failure)),
        Err(Missed::Status(answer)) => {
            let status = answer.status().as_u16();
            if status == 416 && have > 0 {
                pour.file.set_len(0).map_err(|error| unwritable(&error))?;
            }
            return Err(Broke::Final(Outcome::Status(status)));
        }
        Err(Missed::Certificate(_)) => return Err(Broke::Final(Outcome::Certificate)),
        Err(Missed::Other(error)) => return Err(Broke::Again(error.to_string())),
    };
    let status = answer.status().as_u16();
    let resumed = have > 0
        && status == 206
        && answer
            .headers()
            .get("Content-Range")
            .and_then(|value| value.to_str().ok())
            .and_then(content_range)
            .is_some_and(|(first, _, size)| first == have && (job.total == 0 || size == job.total));
    if have > 0 && !resumed {
        pour.file.set_len(0).map_err(|error| unwritable(&error))?;
        if status == 206 {
            drop(answer);
            return fetch(job, rule, way, token, pour, 0);
        }
    }
    let start = if resumed { have } else { 0 };
    pour.pour(&mut answer.into_body().into_reader(), start)
}

/// The stream of a file on this computer from byte `have`: one that cannot be opened ends the download.
fn copy(path: &Path, pour: &Pour<'_>, have: u64) -> Result<u64, Broke> {
    let unopenable = |error: io::Error| {
        if lasting(&error) {
            Broke::Final(Outcome::Unopenable(reason(&error)))
        } else {
            Broke::Again(reason(&error))
        }
    };
    let mut source = File::open(path).map_err(unopenable)?;
    if source.metadata().is_ok_and(|meta| meta.is_dir()) {
        return Err(Broke::Final(Outcome::Unopenable(
            "Is a directory".to_owned(),
        )));
    }
    source
        .seek(SeekFrom::Start(have))
        .map_err(|error| Broke::Again(reason(&error)))?;
    pour.pour(&mut source, have)
}

/// Where a stream's bytes go.
struct Pour<'a> {
    file: &'a File,
    total: u64,
    stopped: &'a dyn Fn() -> bool,
    event: &'a (dyn Fn(Event) + Sync),
}

impl Pour<'_> {
    /// Writes what `source` delivers from byte `have` on; the bytes on disk once it ends.
    fn pour(&self, source: &mut impl Read, mut have: u64) -> Result<u64, Broke> {
        let mut buffer = vec![0; 8 << 20];
        let mut told = Instant::now();
        loop {
            if (self.stopped)() {
                let _ = self.file.sync_all();
                return Err(Broke::Stopped);
            }
            let count = match source.read(&mut buffer) {
                Ok(0) => break,
                Ok(count) => count,
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) => return Err(Broke::Again(reason(&error))),
            };
            if self.total > 0 && have + count as u64 > self.total {
                return Err(Broke::Final(Outcome::Oversized));
            }
            write_at(self.file, have, &buffer[..count]).map_err(|error| unwritable(&error))?;
            have += count as u64;
            if told.elapsed() >= Duration::from_millis(250) {
                told = Instant::now();
                (self.event)(Event::Have(have));
            }
        }
        (self.event)(Event::Have(have));
        self.file.sync_all().map_err(|error| unwritable(&error))?;
        Ok(have)
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::io::Write;
    use std::net::{TcpListener, TcpStream};
    use std::sync::Mutex;
    use std::thread;

    use strata_net::rule::{Gone, Times};

    use super::*;

    fn quick() -> Times {
        Times {
            tries: vec![0.3, 0.6],
            gap: 0.01,
            stall: 1.0,
            give_up: 2.0,
            ..Times::default()
        }
    }

    fn job(url: &str, path: &Path, total: u64) -> Stream {
        Stream {
            url: url.to_owned(),
            path: path.to_path_buf(),
            total,
            mirrors: Vec::new(),
            user_agent: "strata-test".to_owned(),
            given_up: Default::default(),
            times: quick(),
        }
    }

    fn run(job: &Stream) -> (Ended, Vec<Event>) {
        let events = Mutex::new(Vec::new());
        let rule = Rule::with(job.times.clone(), None);
        let ended = single(
            job,
            &rule,
            || false,
            |happened| events.lock().unwrap().push(happened),
        )
        .unwrap();
        (ended, events.into_inner().unwrap())
    }

    fn request(stream: &mut TcpStream) -> String {
        let mut seen = Vec::new();
        let mut byte = [0];
        while !seen.ends_with(b"\r\n\r\n") && stream.read(&mut byte).unwrap_or(0) == 1 {
            seen.push(byte[0]);
        }
        String::from_utf8_lossy(&seen).into_owned()
    }

    /// A server that answers each request with the next of `answers`, then closes; the requests it got, in lowercase.
    fn serve(answers: Vec<Vec<u8>>) -> (String, thread::JoinHandle<Vec<String>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/file.bin", listener.local_addr().unwrap());
        let server = thread::spawn(move || {
            let mut asked = Vec::new();
            for answer in answers {
                let (mut stream, _) = listener.accept().unwrap();
                asked.push(request(&mut stream).to_lowercase());
                let _ = stream.write_all(&answer);
            }
            asked
        });
        (url, server)
    }

    fn answer(head: String, body: &[u8]) -> Vec<u8> {
        let mut out = head.into_bytes();
        out.extend_from_slice(body);
        out
    }

    fn whole(body: &[u8]) -> Vec<u8> {
        cut(body, body.len())
    }

    fn cut(head: &[u8], total: usize) -> Vec<u8> {
        answer(
            format!("HTTP/1.1 200 OK\r\nContent-Length: {total}\r\nConnection: close\r\n\r\n"),
            head,
        )
    }

    fn from(at: usize, body: &[u8]) -> Vec<u8> {
        let (last, total) = (body.len() - 1, body.len());
        answer(
            format!(
                "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {at}-{last}/{total}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                total - at
            ),
            &body[at..],
        )
    }

    fn status(code: u16) -> Vec<u8> {
        answer(
            format!("HTTP/1.1 {code} No\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"),
            b"",
        )
    }

    const BODY: &[u8] = b"0123456789abcdefghij";

    #[test]
    fn a_broken_answer_is_resumed_where_it_stopped() {
        let folder = tempfile::tempdir().unwrap();
        let part = folder.path().join("f.part");
        let (url, server) = serve(vec![cut(&BODY[..8], BODY.len()), from(8, BODY)]);
        let ((outcome, have), events) = run(&job(&url, &part, BODY.len() as u64));
        assert_eq!((outcome, have), (Outcome::Done, BODY.len() as u64));
        assert_eq!(fs::read(&part).unwrap(), BODY);
        assert!(
            events
                .iter()
                .any(|happened| matches!(happened, Event::Retrying(_)))
        );
        let asked = server.join().unwrap();
        assert!(!asked[0].contains("range:"), "{}", asked[0]);
        assert!(asked[1].contains("range: bytes=8-"), "{}", asked[1]);
        assert!(asked[1].contains("user-agent: strata-test"), "{}", asked[1]);
    }

    #[test]
    fn a_whole_answer_to_a_resume_starts_the_file_over() {
        let folder = tempfile::tempdir().unwrap();
        let part = folder.path().join("f.part");
        fs::write(&part, b"XXXXXX").unwrap();
        let (url, server) = serve(vec![whole(BODY)]);
        let ((outcome, _), _) = run(&job(&url, &part, BODY.len() as u64));
        assert_eq!(outcome, Outcome::Done);
        assert_eq!(fs::read(&part).unwrap(), BODY);
        server.join().unwrap();
    }

    #[test]
    fn another_range_is_asked_again_from_the_start() {
        let folder = tempfile::tempdir().unwrap();
        let part = folder.path().join("f.part");
        fs::write(&part, b"012345").unwrap();
        let (url, server) = serve(vec![from(4, BODY), whole(BODY)]);
        let ((outcome, _), _) = run(&job(&url, &part, BODY.len() as u64));
        assert_eq!(outcome, Outcome::Done);
        assert_eq!(fs::read(&part).unwrap(), BODY);
        let asked = server.join().unwrap();
        assert!(!asked[1].contains("range:"), "{}", asked[1]);
    }

    #[test]
    fn clear_answers_end_the_stream_at_once() {
        let folder = tempfile::tempdir().unwrap();
        let part = folder.path().join("f.part");
        let (url, server) = serve(vec![status(404)]);
        assert_eq!(run(&job(&url, &part, 20)).0.0, Outcome::Status(404));
        server.join().unwrap();
        assert!(
            !part.exists() && !beside(&part, ".src").exists(),
            "a part made for nothing is not left"
        );
        fs::write(&part, b"0123").unwrap();
        let (url, server) = serve(vec![status(416)]);
        assert_eq!(run(&job(&url, &part, 20)).0, (Outcome::Status(416), 0));
        server.join().unwrap();
        assert!(part.exists(), "a part that was there stays");
        let (url, server) = serve(vec![whole(BODY)]);
        assert_eq!(run(&job(&url, &part, 5)).0.0, Outcome::Oversized);
        server.join().unwrap();
        let port = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let refused = format!("http://127.0.0.1:{port}/f");
        match run(&job(&refused, &part, 20)).0.0 {
            Outcome::Unreachable(failure) => assert_eq!(failure.kind, Gone::Offline),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn an_answer_that_ends_with_no_new_byte_is_incomplete() {
        let folder = tempfile::tempdir().unwrap();
        let part = folder.path().join("f.part");
        let (url, server) = serve(vec![cut(&BODY[..8], 8), cut(&BODY[..8], 8)]);
        assert_eq!(
            run(&job(&url, &part, BODY.len() as u64)).0,
            (Outcome::Incomplete, 8)
        );
        server.join().unwrap();
    }

    #[test]
    fn a_stream_without_a_length_ends_with_its_answer() {
        let folder = tempfile::tempdir().unwrap();
        let part = folder.path().join("f.part");
        let (url, server) = serve(vec![whole(BODY)]);
        assert_eq!(
            run(&job(&url, &part, 0)).0,
            (Outcome::Done, BODY.len() as u64)
        );
        server.join().unwrap();
    }

    #[test]
    fn a_file_on_this_computer_is_copied_and_resumed() {
        let folder = tempfile::tempdir().unwrap();
        let source = folder.path().join("source.bin");
        fs::write(&source, BODY).unwrap();
        let part = folder.path().join("f.part");
        fs::write(&part, &BODY[..5]).unwrap();
        let address = source.to_string_lossy().into_owned();
        assert_eq!(
            run(&job(&address, &part, BODY.len() as u64)).0,
            (Outcome::Done, BODY.len() as u64)
        );
        assert_eq!(fs::read(&part).unwrap(), BODY);
        let missing = folder.path().join("none").to_string_lossy().into_owned();
        assert!(matches!(
            run(&job(&missing, &part, 30)).0.0,
            Outcome::Unopenable(_)
        ));
        let folder_name = folder.path().to_string_lossy().into_owned();
        assert!(matches!(
            run(&job(&folder_name, &part, 30)).0.0,
            Outcome::Unopenable(_)
        ));
    }

    #[test]
    fn a_part_that_cannot_be_opened_is_a_disk_outcome() {
        let folder = tempfile::tempdir().unwrap();
        let blocked = folder.path().join("file");
        fs::write(&blocked, b"").unwrap();
        let part = blocked.join("f.part");
        assert!(matches!(
            run(&job("https://example.invalid/f", &part, 1)).0.0,
            Outcome::Disk(_, None)
        ));
        assert_eq!(room(&io::ErrorKind::StorageFull.into()), Some("full"));
        assert!(lasting(&io::ErrorKind::ReadOnlyFilesystem.into()));
        assert!(!lasting(&io::ErrorKind::Other.into()));
    }

    #[test]
    fn no_new_byte_for_the_rule_s_time_stalls_the_stream() {
        let folder = tempfile::tempdir().unwrap();
        let part = folder.path().join("f.part");
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/f", listener.local_addr().unwrap());
        thread::spawn(move || {
            for stream in listener.incoming() {
                let mut stream = stream.unwrap();
                request(&mut stream);
                let _ = stream.write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Length: 20\r\nConnection: close\r\n\r\n",
                );
            }
        });
        let mut slow = job(&url, &part, 20);
        slow.times.give_up = 0.3;
        let began = Instant::now();
        assert_eq!(run(&slow).0, (Outcome::Stalled(0.3), 0));
        assert!(began.elapsed() < Duration::from_secs(5));
    }
}
