use std::fs::{self, File};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use strata_helper::{Refusal, Stop, reason};

use crate::IO_ERROR;
use crate::engine::{Engine, Source, State, lock, probe};
use crate::net::{Client, Trouble, content_range, net, status_trouble};
use crate::pieces::{beside, claim, hold, load, save, single_ready, write_at};
use crate::tuning::{Job, Tuning, seconds};

/// What a download tells as it goes.
#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    /// The bytes on disk so far.
    Have(u64),
    /// A round, or one stream, failed: why. It is tried again after the tuning's wait.
    Retrying(String),
}

/// How a download ended.
#[derive(Debug, Clone, PartialEq)]
pub enum Outcome {
    /// Every byte is there (one stream with no known length: its answer ended) and the piece list is gone.
    Done,
    /// The server does not answer ranges, or stopped answering them, or no piece list can be kept: one stream reads the rest.
    NoRanges,
    /// The file on the server changed while it came: the `.part` and its records are deleted.
    Changed,
    /// The `.part` cannot be written: why.
    Disk(String),
    /// No new byte came for the tuning's `give_up` seconds.
    Stalled,
    /// The rounds, or one stream's tries, ran out without a new byte.
    Incomplete,
    /// The pace stayed under the switch floor: bytes a second; the finished pieces are kept for another source.
    TooSlow(f64),
}

/// How a download ended and the bytes on disk then.
pub type Ended = (Outcome, u64);

/// No new byte for `give_up` seconds, across every try, ends a download.
struct StallClock {
    have: Option<u64>,
    since: Instant,
    give_up: Duration,
}

impl StallClock {
    fn new(give_up: f64) -> Self {
        Self {
            have: None,
            since: Instant::now(),
            give_up: seconds(give_up),
        }
    }

    /// Notes the bytes so far; whether they are more than before.
    fn progress(&mut self, have: u64) -> bool {
        let more = self.have.is_none_or(|before| have > before);
        if more {
            self.have = Some(have);
            self.since = Instant::now();
        }
        more
    }

    fn expired(&self) -> bool {
        self.since.elapsed() >= self.give_up
    }
}

fn unwritable(path: &Path, error: &std::io::Error) -> Refusal {
    Refusal::new(
        IO_ERROR,
        format!("cannot write {}: {}", path.display(), reason(error)),
    )
}

/// Waits `time`, or less once `stopped` says so; whether it did.
fn pause(time: f64, stopped: &impl Fn() -> bool) -> bool {
    let until = Instant::now() + seconds(time);
    while !stopped() {
        let now = Instant::now();
        if now >= until {
            return false;
        }
        thread::sleep((until - now).min(Duration::from_millis(250)));
    }
    true
}

fn running(threads: &[JoinHandle<()>]) -> bool {
    threads.iter().any(|thread| !thread.is_finished())
}

/// The pace of the last `window` seconds, judged once `after` seconds of a round have passed.
struct Pace {
    began: Instant,
    track: Vec<(Instant, u64)>,
}

impl Pace {
    fn new() -> Self {
        Self {
            began: Instant::now(),
            track: Vec::new(),
        }
    }

    /// Notes the bytes so far; the pace (bytes a second) over the window once the round is old enough to judge it.
    fn note(&mut self, have: u64, tuning: &Tuning) -> Option<f64> {
        let now = Instant::now();
        self.track.push((now, have));
        while self.track.len() > 2 && now - self.track[1].0 >= seconds(tuning.switch_window) {
            self.track.remove(0);
        }
        let (since, had) = self.track[0];
        let window = (now - since).as_secs_f64();
        let judged = (now - self.began).as_secs_f64() >= tuning.switch_after
            && window >= tuning.switch_window * 0.9
            && window > 0.0;
        judged.then(|| have.saturating_sub(had) as f64 / window)
    }
}

/// Fills the job's `.part` over its ranged connections, with the finished pieces in `<part>.chunks` so a stopped download
/// continues. Rounds go on while bytes keep coming: the tuning's `rounds` in a row without a new byte, or `give_up` seconds without
/// one, end it. With `switch_below`, a pace under it over the tuning's window ends the download for a faster source. It stops
/// cleanly (the finished pieces kept) once `stopped` says so.
pub fn parallel(
    job: &Job,
    stopped: impl Fn() -> bool,
    mut event: impl FnMut(Event),
) -> Result<Ended, Refusal> {
    let tuning = &job.tuning;
    let (part, total) = (job.path.as_path(), job.total);
    let client = Client::new(tuning);
    let source = Source::new(&job.url, total);
    if !probe(|| source.resolve(&client, None), &tuning.probe_waits) {
        return Ok((Outcome::NoRanges, 0));
    }
    let file = hold(part).map_err(|error| unwritable(part, &error))?;
    claim(
        &file,
        part,
        &job.url,
        source.etag().as_deref(),
        &job.mirrors,
    );
    let done = load(&file, part, total, tuning.chunk);
    if !beside(part, ".chunks").is_file() && !save(&file, part, total, tuning.chunk, &done) {
        return Ok((Outcome::NoRanges, 0));
    }
    let state = State::new(total, tuning.chunk, job.connections, done);
    let engine = Arc::new(Engine::new(client, source, tuning.clone(), file, state));
    let save_now = || save(engine.file(), part, total, tuning.chunk, &engine.done());
    let mut clock = StallClock::new(tuning.give_up);
    let mut idle_rounds = 0;
    let mut last_save = Instant::now();
    while !engine.complete() {
        idle_rounds = if clock.progress(engine.state().have()) {
            0
        } else {
            idle_rounds + 1
        };
        if clock.expired() || idle_rounds >= tuning.rounds {
            break;
        }
        let threads = engine.round(job.connections);
        let mut pace = Pace::new();
        while running(&threads) {
            thread::sleep(Duration::from_millis(250));
            let have = engine.state().have();
            event(Event::Have(have));
            if last_save.elapsed() >= seconds(tuning.save_every) {
                last_save = Instant::now();
                save_now();
            }
            if stopped() {
                engine.halt();
                save_now();
                return Err(Stop::refusal());
            }
            if engine.complete() {
                engine.halt();
                break;
            }
            let slow = job.switch_below.and_then(|floor| {
                pace.note(have, tuning)
                    .filter(|pace| total - have > tuning.switch_min_left && *pace < floor)
            });
            if let Some(pace) = slow {
                engine.halt();
                let until = Instant::now() + Duration::from_millis(500);
                while Instant::now() < until && running(&threads) {
                    thread::sleep(Duration::from_millis(10));
                }
                save_now();
                return Ok((Outcome::TooSlow(pace), engine.state().have()));
            }
        }
        if engine.fatal().is_some() {
            break;
        }
        if let Some(failure) = engine.failed() {
            event(Event::Retrying(failure));
            save_now();
            if pause(tuning.round_wait, &stopped) {
                return Err(Stop::refusal());
            }
        }
    }
    let have = engine.state().have();
    let outcome = match engine.fatal() {
        Some(Trouble::Changed(_)) => {
            for path in [
                beside(part, ".chunks"),
                beside(part, ".src"),
                part.to_path_buf(),
            ] {
                let _ = fs::remove_file(path);
            }
            return Ok((Outcome::Changed, have));
        }
        Some(Trouble::Disk(words)) => Outcome::Disk(words),
        Some(Trouble::NoRange(_)) => Outcome::NoRanges,
        _ if engine.complete() => {
            let _ = engine.file().set_len(total);
            let _ = engine.file().sync_all();
            let _ = fs::remove_file(beside(part, ".chunks"));
            return Ok((Outcome::Done, have));
        }
        _ if clock.expired() => Outcome::Stalled,
        _ => Outcome::Incomplete,
    };
    save_now();
    Ok((outcome, have))
}

/// Fills the job's `.part` in one stream, resumed with a Range from its size (the way every download worked before the pieces):
/// a resumed answer is used only when it is a 206 that starts at the byte asked for, anything else starts the file over. Tried
/// again while bytes keep coming: the tuning's `idle_tries` tries in a row without a new byte, or `give_up` seconds without one,
/// end it. The job's total 0: the length is not known.
pub fn single(
    job: &Job,
    stopped: impl Fn() -> bool,
    mut event: impl FnMut(Event),
) -> Result<Ended, Refusal> {
    let tuning = &job.tuning;
    let (part, total) = (job.path.as_path(), job.total);
    let file = hold(part).map_err(|error| unwritable(part, &error))?;
    claim(&file, part, &job.url, None, &job.mirrors);
    single_ready(&file, part, tuning.chunk);
    let client = Client::new(tuning);
    let mut clock = StallClock::new(tuning.give_up);
    let mut idle = 0;
    loop {
        let have = file.metadata().map(|meta| meta.len()).unwrap_or(0);
        idle = if clock.progress(have) { 0 } else { idle + 1 };
        if clock.expired() {
            return Ok((Outcome::Stalled, have));
        }
        if idle >= tuning.idle_tries {
            return Ok((Outcome::Incomplete, have));
        }
        if total > 0 && have >= total {
            return Ok((Outcome::Done, have));
        }
        match stream(&client, &job.url, &file, have, total, &stopped, &mut event) {
            Ok(have) if total == 0 || have >= total => return Ok((Outcome::Done, have)),
            Ok(_) => {}
            Err(None) => return Err(Stop::refusal()),
            Err(Some(trouble)) => {
                if total > 0 && file.metadata().is_ok_and(|meta| meta.len() > total) {
                    let _ = file.set_len(0);
                }
                event(Event::Retrying(trouble.to_string()));
                if pause(tuning.round_wait, &stopped) {
                    return Err(Stop::refusal());
                }
            }
        }
    }
}

/// One request of a stream from byte `have`; the bytes on disk at its end. Err(None): stopped.
fn stream(
    client: &Client,
    url: &str,
    file: &File,
    mut have: u64,
    total: u64,
    stopped: &impl Fn() -> bool,
    event: &mut impl FnMut(Event),
) -> Result<u64, Option<Trouble>> {
    let disk = |error: std::io::Error| Some(Trouble::Disk(reason(&error)));
    let mut answer = client.get(url, &format!("bytes={have}-"))?;
    if let Some(trouble) = status_trouble(&answer) {
        return Err(Some(trouble));
    }
    if have > 0 {
        let resumed = answer.status == 206
            && content_range(answer.header("Content-Range").unwrap_or(""))
                .is_some_and(|(first, _, size)| first == have && (total == 0 || size == total));
        if !resumed {
            if answer.status != 200 {
                file.set_len(0).map_err(disk)?;
                return Err(Some(net(format!(
                    "the server answered another range than bytes {have}- (HTTP {})",
                    answer.status
                ))));
            }
            have = 0;
        }
    } else if !matches!(answer.status, 200 | 206) {
        return Err(Some(net(format!("HTTP {}", answer.status))));
    }
    if have == 0 {
        file.set_len(0).map_err(disk)?;
    }
    let mut buffer = vec![0; 8 << 20];
    let mut told = Instant::now();
    loop {
        if stopped() {
            let _ = file.sync_all();
            return Err(None);
        }
        let count = answer.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        if total > 0 && have + count as u64 > total {
            return Err(Some(net("the server sent more bytes than the file has")));
        }
        write_at(file, have, &buffer[..count]).map_err(disk)?;
        have += count as u64;
        if told.elapsed() >= Duration::from_millis(250) {
            told = Instant::now();
            event(Event::Have(have));
        }
    }
    event(Event::Have(have));
    file.sync_all().map_err(disk)?;
    Ok(have)
}

/// How a repair ended.
#[derive(Debug, Clone, PartialEq)]
pub enum Repair {
    /// Every piece was compared: the pieces that differed and were written again, and the pieces.
    Compared(u64, u64),
    /// The server cannot do it (no ranges, or the file there is another one): nothing was read.
    Unavailable,
    /// The comparison broke off: why.
    Failed(String),
}

/// A finished file whose SHA-256 is wrong is read again from the server piece by piece over the job's connections: each block is
/// compared with the disk and only the blocks that differ are written again.
pub fn repair(
    job: &Job,
    stopped: impl Fn() -> bool,
    mut event: impl FnMut(Event),
) -> Result<Repair, Refusal> {
    let (path, total) = (job.path.as_path(), job.total);
    if total == 0 || fs::metadata(path).map(|meta| meta.len()).ok() != Some(total) {
        return Ok(Repair::Unavailable);
    }
    let client = Client::new(&job.tuning);
    let source = Source::new(&job.url, total);
    if source.resolve(&client, None).is_err() {
        return Ok(Repair::Unavailable);
    }
    let file = hold(path).map_err(|error| unwritable(path, &error))?;
    let pieces = job.tuning.pieces(total);
    let state = State::new(total, job.tuning.chunk, job.connections, Default::default());
    let engine = Arc::new(Engine::new(client, source, job.tuning.clone(), file, state));
    let next = Arc::new(AtomicU64::new(0));
    let damaged = Arc::new(AtomicU64::new(0));
    let failure = Arc::new(std::sync::Mutex::new(None));
    let threads: Vec<_> = (0..pieces.min(job.connections as u64))
        .map(|_| {
            let (engine, next, damaged, failure) = (
                Arc::clone(&engine),
                Arc::clone(&next),
                Arc::clone(&damaged),
                Arc::clone(&failure),
            );
            thread::spawn(move || {
                while !engine.halted() {
                    let piece = next.fetch_add(1, Ordering::SeqCst);
                    if piece >= pieces {
                        return;
                    }
                    match engine.repair(piece) {
                        Ok(differed) => {
                            damaged.fetch_add(u64::from(differed), Ordering::SeqCst);
                            engine.finish(piece);
                        }
                        Err(trouble) => {
                            lock(&failure).get_or_insert(trouble.to_string());
                            engine.halt();
                        }
                    }
                }
            })
        })
        .collect();
    while running(&threads) {
        thread::sleep(Duration::from_millis(250));
        event(Event::Have(engine.state().have()));
        if stopped() {
            engine.halt();
            return Err(Stop::refusal());
        }
    }
    if let Some(words) = lock(&failure).take() {
        return Ok(Repair::Failed(words));
    }
    let _ = engine.file().sync_all();
    Ok(Repair::Compared(damaged.load(Ordering::SeqCst), pieces))
}

/// The file's length from a one-byte ranged GET (`Content-Range: bytes 0-0/N`), for a server whose HEAD gives none; 0 when it
/// does not say.
pub fn range_total(url: &str, tuning: &Tuning) -> u64 {
    let Ok(answer) = Client::new(tuning).get(url, "bytes=0-0") else {
        return 0;
    };
    match content_range(answer.header("Content-Range").unwrap_or("")) {
        Some((0, 0, total)) if answer.status == 206 => total,
        _ => 0,
    }
}
