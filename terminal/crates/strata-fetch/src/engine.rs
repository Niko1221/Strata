use std::collections::{BTreeSet, HashMap, VecDeque};
use std::fs::File;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant, SystemTime};

use strata_helper::reason;
use strata_net::rule::seconds;

use crate::net::{Answer, Client, Trouble, content_range, net, status_trouble, ttl};
use crate::pieces::{read_at, write_at};
use crate::tuning::Tuning;

/// A lock that a panicked holder did not spoil: the state it guards is still whole between two updates.
pub fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// A flag threads wait on: raised once, it stays raised.
#[derive(Default)]
pub struct Flag {
    raised: Mutex<bool>,
    changed: Condvar,
}

impl Flag {
    /// Raises the flag and wakes every waiter.
    pub fn raise(&self) {
        *lock(&self.raised) = true;
        self.changed.notify_all();
    }

    /// The flag is raised.
    pub fn is_raised(&self) -> bool {
        *lock(&self.raised)
    }

    /// Waits `time` at most, or until the flag is raised; whether it is.
    pub fn wait(&self, time: Duration) -> bool {
        let raised = lock(&self.raised);
        let (raised, _) = self
            .changed
            .wait_timeout_while(raised, time, |raised| !*raised)
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *raised
    }
}

#[derive(Default)]
struct Resolved {
    address: Option<String>,
    deadline: Option<Instant>,
    etag: Option<String>,
}

/// The address the pieces are read from: the redirect (Hugging Face answers with a signed, time-limited CDN address) is followed
/// once and reused, again a little before it expires and after a 401, 403 or 410.
pub struct Source {
    url: String,
    total: u64,
    resolved: Mutex<Resolved>,
}

fn first(text: &str) -> String {
    text.chars().take(12).collect()
}

impl Source {
    /// The source of the file of `total` bytes at `url`.
    pub fn new(url: &str, total: u64) -> Self {
        Self {
            url: url.to_owned(),
            total,
            resolved: Mutex::default(),
        }
    }

    /// The object the first answer named, which every later answer must name too.
    pub fn etag(&self) -> Option<String> {
        lock(&self.resolved).etag.clone()
    }

    /// Asks for the first byte and keeps the address that answered. `stale`: the address a request failed with; when another
    /// connection already has a newer one, that is taken.
    pub fn resolve(&self, client: &Client, stale: Option<&str>) -> Result<String, Trouble> {
        let mut resolved = lock(&self.resolved);
        if let (Some(stale), Some(current)) = (stale, &resolved.address)
            && current != stale
        {
            return Ok(current.clone());
        }
        let mut answer = client.get(&self.url, "bytes=0-0")?;
        if let Some(trouble) = status_trouble(&answer) {
            return Err(trouble);
        }
        let range = answer.header("Content-Range").unwrap_or("").trim();
        if answer.status != 206 || range != format!("bytes 0-0/{}", self.total) {
            return Err(Trouble::NoRange(format!(
                "HTTP {}, Content-Range {range:?}",
                answer.status
            )));
        }
        let tag = answer.etag();
        if let (Some(old), Some(new)) = (&resolved.etag, &tag)
            && old != new
        {
            return Err(Trouble::Changed(format!(
                "the file on the server changed while it was downloaded ({} -> {})",
                first(old),
                first(new)
            )));
        }
        if resolved.etag.is_none() {
            resolved.etag = tag;
        }
        let mut one = [0; 1];
        answer.read(&mut one)?;
        let address = answer.url.clone();
        resolved.deadline = ttl(&address, SystemTime::now())
            .map(|left| Instant::now() + seconds((left - 120.0).max(0.0)));
        resolved.address = Some(address.clone());
        Ok(address)
    }

    /// The address to read from now.
    pub fn get(&self, client: &Client) -> Result<String, Trouble> {
        let (current, expired) = {
            let resolved = lock(&self.resolved);
            let expired = resolved
                .deadline
                .is_some_and(|deadline| Instant::now() >= deadline);
            (resolved.address.clone(), expired)
        };
        match current {
            Some(address) if !expired => Ok(address),
            current => self.resolve(client, current.as_deref()),
        }
    }
}

/// The first range request (`resolve`), tried again after each of `waits` when it fails by a hiccup (a timeout, a reset, a busy
/// server): one failed probe used to make a 50-100 GB download a single stream. False: the server does not do ranges, or the probe
/// failed; no internet at all fails at once.
pub fn probe(mut resolve: impl FnMut() -> Result<String, Trouble>, waits: &[f64]) -> bool {
    for wait in waits.iter().map(Some).chain([None]) {
        match resolve() {
            Ok(_) => return true,
            Err(
                Trouble::Status(429 | 500 | 502 | 503 | 504, _) | Trouble::Net { hiccup: true, .. },
            ) => {}
            Err(_) => return false,
        }
        let Some(wait) = wait else {
            return false;
        };
        thread::sleep(seconds(*wait));
    }
    false
}

/// A ranged answer is trusted only when it is exactly the bytes asked for: status 206, Content-Range `first-last/total`, a
/// Content-Length that fits and the object (ETag) of the first answer. NoRange: this server cannot be used with ranges; another
/// trouble is worth asking again.
pub fn check_ranged(
    answer: &Answer,
    first: u64,
    last: u64,
    total: u64,
    etag: Option<&str>,
) -> Result<(), Trouble> {
    if answer.status != 206 {
        return Err(Trouble::NoRange(format!("HTTP {}", answer.status)));
    }
    let range = answer.header("Content-Range").unwrap_or("");
    if content_range(range) != Some((first, last, total)) {
        return Err(Trouble::NoRange(format!(
            "Content-Range {range:?} for bytes {first}-{last}/{total}"
        )));
    }
    let length = answer.header("Content-Length").unwrap_or("").trim();
    if !length.is_empty()
        && length.bytes().all(|byte| byte.is_ascii_digit())
        && length.parse::<u64>().ok() != Some(last - first + 1)
    {
        return Err(net(format!(
            "Content-Length {length} for {} bytes asked",
            last - first + 1
        )));
    }
    if let (Some(etag), Some(got)) = (etag, answer.etag())
        && etag != got
    {
        return Err(net("the server answered with another version of the file"));
    }
    Ok(())
}

/// One request in flight: the pieces it was asked for, when it began, the bytes it brought and its pace over the last window.
struct Reader {
    id: u64,
    pieces: Vec<u64>,
    began: f64,
    hedge: bool,
    got: u64,
    complete: bool,
    window_began: f64,
    window_got: u64,
    rate: f64,
    worker: u64,
}

impl Reader {
    fn speed(&self, now: f64) -> f64 {
        self.got as f64 / (now - self.began).max(0.05)
    }
}

/// The shared state of one download: finished pieces, bytes of the pieces in flight, the pieces still to hand out, the requests in
/// flight and their pace, and how the rounds end.
pub struct State {
    total: u64,
    chunk: u64,
    connections: usize,
    done: BTreeSet<u64>,
    flight: HashMap<u64, u64>,
    todo: VecDeque<u64>,
    readers: Vec<Reader>,
    next: u64,
    speeds: Vec<f64>,
    raced: HashMap<u64, Vec<f64>>,
    rates: HashMap<u64, (f64, f64)>,
    fatal: Option<Trouble>,
    errors: Vec<String>,
}

impl State {
    /// A download of `total` bytes in pieces of `chunk` over `connections`, with `done` already there.
    pub fn new(total: u64, chunk: u64, connections: usize, done: BTreeSet<u64>) -> Self {
        Self {
            total,
            chunk,
            connections,
            done,
            flight: HashMap::new(),
            todo: VecDeque::new(),
            readers: Vec::new(),
            next: 0,
            speeds: Vec::new(),
            raced: HashMap::new(),
            rates: HashMap::new(),
            fatal: None,
            errors: Vec::new(),
        }
    }

    fn pieces(&self) -> u64 {
        self.total.div_ceil(self.chunk)
    }

    fn size(&self, piece: u64) -> u64 {
        ((piece + 1) * self.chunk).min(self.total) - piece * self.chunk
    }

    /// A reader of `piece` has its first `bytes` down. Two connections may read the same piece (the end game): the furthest one
    /// counts, not the sum, so the progress never runs ahead of the file.
    fn reach(&mut self, piece: u64, bytes: u64) {
        if !self.done.contains(&piece) && bytes > self.flight.get(&piece).copied().unwrap_or(0) {
            self.flight.insert(piece, bytes);
        }
    }

    fn finish(&mut self, piece: u64) {
        self.flight.remove(&piece);
        self.done.insert(piece);
    }

    /// The bytes on disk: the finished pieces and the furthest reach into the others.
    pub fn have(&self) -> u64 {
        self.done.iter().map(|&piece| self.size(piece)).sum::<u64>()
            + self.flight.values().sum::<u64>()
    }

    /// The next request's pieces: up to `run` neighbours from the front of what is left; near the end each connection takes its
    /// equal share, so the connections finish together.
    fn take(&mut self, run: usize) -> Vec<u64> {
        let Some(first) = self.todo.pop_front() else {
            return Vec::new();
        };
        let count = run.min((self.todo.len() + 1) / self.connections).max(1);
        let mut taken = vec![first];
        while taken.len() < count && self.todo.front() == taken.last().map(|last| last + 1).as_ref()
        {
            taken.extend(self.todo.pop_front());
        }
        taken
    }

    fn attach(&mut self, pieces: &[u64], hedge: bool, now: f64, worker: u64) -> u64 {
        self.next += 1;
        self.readers.push(Reader {
            id: self.next,
            pieces: pieces.to_vec(),
            began: now,
            hedge,
            got: 0,
            complete: false,
            window_began: now,
            window_got: 0,
            rate: 0.0,
            worker,
        });
        self.next
    }

    fn reader(&mut self, id: u64) -> Option<&mut Reader> {
        self.readers.iter_mut().find(|reader| reader.id == id)
    }

    fn detach(&mut self, id: u64, now: f64) {
        let Some(at) = self.readers.iter().position(|reader| reader.id == id) else {
            return;
        };
        let reader = self.readers.remove(at);
        if reader.complete && reader.got > 0 && !reader.hedge {
            self.speeds.push(reader.speed(now));
            let extra = self.speeds.len().saturating_sub(64);
            self.speeds.drain(..extra);
        }
    }

    fn healthy_speed(&self) -> f64 {
        let mut speeds = self.speeds.clone();
        speeds.sort_by(f64::total_cmp);
        speeds.get(speeds.len() / 2).copied().unwrap_or(0.0)
    }

    /// The end game: the piece an idle connection should read as well, or None. The request that would end last (bytes still to
    /// read divided by the pace it has shown) is the slow one; its last unfinished piece is taken. Only when the wait is worth a
    /// second connection (longer than `hedge_min_wait` and than twice a healthy connection's time for a piece), and for at most
    /// `hedge_max_extra` more connections per piece, a new one every `hedge_min_wait`.
    fn hedge_pick(&mut self, now: f64, tuning: &Tuning) -> Option<u64> {
        let min_wait = tuning.hedge_min_wait;
        let healthy = self.healthy_speed();
        let mut worst = None;
        let mut worst_eta = 0.0;
        for (at, reader) in self.readers.iter().enumerate() {
            let left: Vec<u64> = reader
                .pieces
                .iter()
                .copied()
                .filter(|piece| !self.done.contains(piece))
                .collect();
            if left.is_empty() || reader.hedge || now - reader.began < min_wait {
                continue;
            }
            let rest: u64 = left
                .iter()
                .map(|&piece| {
                    let reached = if piece == left[0] {
                        self.flight.get(&piece).copied().unwrap_or(0)
                    } else {
                        0
                    };
                    self.size(piece).saturating_sub(reached)
                })
                .sum();
            let eta = rest as f64 / reader.speed(now).max(1.0);
            if eta > worst_eta {
                worst = Some(at);
                worst_eta = eta;
            }
        }
        let at = worst?;
        let floor = if healthy > 0.0 {
            2.0 * self.chunk as f64 / healthy
        } else {
            0.0
        };
        if worst_eta < min_wait.max(floor) {
            return None;
        }
        let pieces: Vec<u64> = self.readers[at]
            .pieces
            .iter()
            .rev()
            .copied()
            .filter(|piece| !self.done.contains(piece))
            .collect();
        for piece in pieces {
            let tried = self.raced.entry(piece).or_default();
            if tried.len() < tuning.hedge_max_extra
                && tried.last().is_none_or(|last| now - last >= min_wait)
            {
                tried.push(now);
                return Some(piece);
            }
        }
        None
    }

    fn in_flight(&self) -> bool {
        self.readers
            .iter()
            .any(|reader| reader.pieces.iter().any(|piece| !self.done.contains(piece)))
    }

    /// Is this request's connection crawling while the others are not? Judged on its last window against the median pace the other
    /// connections showed lately, only when at least three have one and that median is not slow itself (a thin line slows every
    /// connection alike: then nobody is cut).
    fn crawling(&self, id: u64, now: f64, tuning: &Tuning) -> bool {
        let Some(reader) = self.readers.iter().find(|reader| reader.id == id) else {
            return false;
        };
        let mut others: Vec<f64> = self
            .rates
            .iter()
            .filter(|(worker, (rate, at))| {
                **worker != reader.worker && *rate > 0.0 && now - at < 3.0 * tuning.crawl_window
            })
            .map(|(_, (rate, _))| *rate)
            .collect();
        if others.len() < 3 {
            return false;
        }
        others.sort_by(f64::total_cmp);
        let median = others[others.len() / 2];
        median >= tuning.crawl_min_median && reader.rate < tuning.crawl_fraction * median
    }

    /// Once a window has passed since the last one, the request's pace over it, kept for its connection too; whether one did.
    fn window(&mut self, id: u64, worker: u64, now: f64, tuning: &Tuning) -> bool {
        let Some(reader) = self.reader(id) else {
            return false;
        };
        if now - reader.window_began < tuning.crawl_window {
            return false;
        }
        reader.rate = (reader.got - reader.window_got) as f64 / (now - reader.window_began);
        reader.window_began = now;
        reader.window_got = reader.got;
        let rate = reader.rate;
        self.rates.insert(worker, (rate, now));
        true
    }
}

/// Why a connection gave up.
enum Halt {
    /// The whole download ends: the server cannot do ranges, its file changed, or the disk cannot be written.
    Fatal(Trouble),
    /// A request failed its tries in a row without a new byte: the round ends and the next one runs.
    Failed(Trouble),
}

/// How a request ended without a trouble.
enum Step {
    /// The connection is done with its pieces, or the download or round stops.
    Stop,
    /// Asked again from the byte reached.
    Again,
}

/// One download in progress: the source, the held file and the state its connections share.
pub struct Engine {
    client: Client,
    source: Source,
    tuning: Tuning,
    file: File,
    state: Mutex<State>,
    stop: Flag,
    abort_round: AtomicBool,
    workers: AtomicU64,
    origin: Instant,
}

impl Engine {
    /// A download from `source` into `file` (the held `.part`), with `state` as it is.
    pub fn new(client: Client, source: Source, tuning: Tuning, file: File, state: State) -> Self {
        Self {
            client,
            source,
            tuning,
            file,
            state: Mutex::new(state),
            stop: Flag::default(),
            abort_round: AtomicBool::new(false),
            workers: AtomicU64::new(0),
            origin: Instant::now(),
        }
    }

    fn now(&self) -> f64 {
        self.origin.elapsed().as_secs_f64()
    }

    /// The shared state.
    pub fn state(&self) -> MutexGuard<'_, State> {
        lock(&self.state)
    }

    /// The held file.
    pub fn file(&self) -> &File {
        &self.file
    }

    /// Stops every connection.
    pub fn halt(&self) {
        self.stop.raise();
    }

    /// The connections were told to stop.
    pub fn halted(&self) -> bool {
        self.stop.is_raised()
    }

    /// Starts one round: up to `connections` connections over the pieces still to come; their threads.
    pub fn round(self: &Arc<Self>, connections: usize) -> Vec<thread::JoinHandle<()>> {
        let count = {
            let mut state = self.state();
            state.todo = (0..state.pieces())
                .filter(|piece| !state.done.contains(piece))
                .collect();
            state.errors.clear();
            connections.min(state.todo.len())
        };
        self.abort_round.store(false, Ordering::SeqCst);
        (0..count)
            .map(|_| {
                let engine = Arc::clone(self);
                thread::spawn(move || engine.work())
            })
            .collect()
    }

    /// The trouble that ended the download, if any.
    pub fn fatal(&self) -> Option<Trouble> {
        self.state().fatal.clone()
    }

    /// The first failure of the round that just ended, if any.
    pub fn failed(&self) -> Option<String> {
        self.state().errors.first().cloned()
    }

    /// Every piece is finished.
    pub fn complete(&self) -> bool {
        let state = self.state();
        state.done.len() as u64 >= state.pieces()
    }

    /// The finished pieces.
    pub fn done(&self) -> BTreeSet<u64> {
        self.state().done.clone()
    }

    /// One connection: requests until nothing is left to hand out, then the end game, until every piece is finished or the round
    /// ends.
    fn work(&self) {
        let worker = self.workers.fetch_add(1, Ordering::Relaxed);
        let ended = loop {
            if self.stop.is_raised() || self.abort_round.load(Ordering::SeqCst) {
                break Ok(());
            }
            let run = self.state().take(self.tuning.run);
            if !run.is_empty() {
                if let Err(halt) = self.fetch(worker, &run, false) {
                    break Err(halt);
                }
                continue;
            }
            let picked = self.state().hedge_pick(self.now(), &self.tuning);
            match picked {
                Some(piece) => {
                    if let Err(halt) = self.fetch(worker, &[piece], true) {
                        break Err(halt);
                    }
                }
                None if !self.state().in_flight() => break Ok(()),
                None => {
                    self.stop.wait(seconds(self.tuning.hedge_poll));
                }
            }
        };
        match ended {
            Ok(()) => {}
            Err(Halt::Failed(trouble)) => {
                self.state().errors.push(trouble.to_string());
                self.abort_round.store(true, Ordering::SeqCst);
            }
            Err(Halt::Fatal(trouble)) => {
                self.state().fatal.get_or_insert(trouble);
                self.stop.raise();
            }
        }
    }

    /// Weighs a failed request: a fatal trouble ends the download, and the tuning's tries in a row without a new byte (`moved`: this
    /// one brought some) end the connection. Else it waits before the next try: twice as long after each failed one, not at all
    /// after a fresh address (a signed one that ran out: 401, 403, 410), and at least what a 429 or a 503 asked for.
    fn weigh(
        &self,
        trouble: Trouble,
        address: Option<&str>,
        tries: &mut u32,
        moved: bool,
    ) -> Result<(), Halt> {
        let mut wait = None;
        let mut asked = 0.0;
        match &trouble {
            Trouble::NoRange(_) | Trouble::Changed(_) | Trouble::Disk(_) => {
                return Err(Halt::Fatal(trouble));
            }
            Trouble::Status(code, retry_after) => {
                if matches!(code, 401 | 403 | 410)
                    && let Some(address) = address
                {
                    match self.source.resolve(&self.client, Some(address)) {
                        Ok(_) => wait = Some(0.0),
                        Err(fatal @ (Trouble::NoRange(_) | Trouble::Changed(_))) => {
                            return Err(Halt::Fatal(fatal));
                        }
                        Err(_) => {}
                    }
                }
                asked = *retry_after;
            }
            Trouble::Net { .. } => {}
        }
        *tries = if moved { 1 } else { *tries + 1 };
        if *tries >= self.tuning.tries {
            return Err(Halt::Failed(trouble));
        }
        let backoff = self.tuning.backoff * 2f64.powi(*tries as i32 - 1);
        self.stop
            .wait(seconds(wait.unwrap_or_else(|| backoff.max(asked))));
        Ok(())
    }

    /// One ranged request for the neighbouring pieces `run`, written at their offsets; a piece counts as finished when its last
    /// byte is down. A connection that breaks continues from the byte it reached. `hedge`: the end game, a second connection
    /// reading a piece another one has not finished (the same bytes at the same offsets: the first to reach the end counts it).
    fn fetch(&self, worker: u64, run: &[u64], hedge: bool) -> Result<(), Halt> {
        let chunk = self.tuning.chunk;
        let id = {
            let mut state = self.state();
            if !hedge {
                for piece in run {
                    state.flight.insert(*piece, 0);
                }
            }
            let now = self.now();
            state.attach(run, hedge, now, worker)
        };
        let first = run[0] * chunk;
        let last = ((run[run.len() - 1] + 1) * chunk).min(self.source.total) - 1;
        let ended = self.fetch_from(worker, id, run, hedge, first, last);
        let now = self.now();
        self.state().detach(id, now);
        ended
    }

    fn fetch_from(
        &self,
        worker: u64,
        id: u64,
        run: &[u64],
        hedge: bool,
        mut position: u64,
        last: u64,
    ) -> Result<(), Halt> {
        let chunk = self.tuning.chunk;
        let total = self.source.total;
        let mut tries = 0;
        let mut buffer = vec![0; 1 << 20];
        loop {
            if self.stop.is_raised() {
                return Ok(());
            }
            let mut until = last;
            {
                let mut state = self.state();
                while position <= last && state.done.contains(&(position / chunk)) {
                    position = ((position / chunk + 1) * chunk).min(total);
                }
                if position > last {
                    if let Some(reader) = state.reader(id) {
                        reader.complete = !hedge;
                    }
                    return Ok(());
                }
                while until > position && state.done.contains(&(until / chunk)) {
                    until = (until / chunk) * chunk - 1;
                }
            }
            let before = position;
            let mut address = None;
            let span = Span {
                id,
                run,
                hedge,
                until,
                last,
            };
            match self.request(worker, &span, &mut position, &mut address, &mut buffer) {
                Ok(Step::Stop) => return Ok(()),
                Ok(Step::Again) => {}
                Err(trouble) => {
                    self.weigh(trouble, address.as_deref(), &mut tries, position > before)?
                }
            }
        }
    }

    fn request(
        &self,
        worker: u64,
        span: &Span,
        position: &mut u64,
        address: &mut Option<String>,
        buffer: &mut [u8],
    ) -> Result<Step, Trouble> {
        let chunk = self.tuning.chunk;
        let total = self.source.total;
        let url = address.insert(self.source.get(&self.client)?);
        let mut answer = self
            .client
            .get(url, &format!("bytes={}-{}", *position, span.until))?;
        if let Some(trouble) = status_trouble(&answer) {
            return Err(trouble);
        }
        check_ranged(
            &answer,
            *position,
            span.until,
            total,
            self.source.etag().as_deref(),
        )?;
        while *position <= span.until {
            if self.stop.is_raised() {
                return Ok(Step::Stop);
            }
            let piece = *position / chunk;
            let piece_end = ((piece + 1) * chunk).min(total);
            if self.state().done.contains(&piece) {
                return Ok(Step::Again);
            }
            let want = (piece_end - *position).min(buffer.len() as u64) as usize;
            let count = answer.read(&mut buffer[..want])?;
            if count == 0 {
                return Err(net("the connection closed early"));
            }
            if self.stop.is_raised() {
                return Ok(Step::Stop);
            }
            write_at(&self.file, *position, &buffer[..count])
                .map_err(|error| Trouble::Disk(reason(&error)))?;
            *position += count as u64;
            let now = self.now();
            let mut state = self.state();
            state.reach(piece, *position - piece * chunk);
            if let Some(reader) = state.reader(span.id) {
                reader.got += count as u64;
            }
            if *position == piece_end {
                state.finish(piece);
                if *position <= span.until && self.abort_round.load(Ordering::SeqCst) {
                    if !span.hedge {
                        for piece in span.run {
                            if !state.done.contains(piece) && state.flight.get(piece) == Some(&0) {
                                state.flight.remove(piece);
                            }
                        }
                    }
                    return Ok(Step::Stop);
                }
            }
            if state.window(span.id, worker, now, &self.tuning)
                && *position <= span.until
                && state.crawling(span.id, now, &self.tuning)
            {
                if let Some(reader) = state.reader(span.id) {
                    reader.rate = 0.0;
                }
                state.rates.remove(&worker);
                return Ok(Step::Again);
            }
        }
        let complete = *position > span.last;
        if let Some(reader) = self.state().reader(span.id) {
            reader.complete = complete;
        }
        Ok(if complete { Step::Stop } else { Step::Again })
    }

    /// Reads piece `piece` from the server again and compares it with the disk block by block; a block that differs is written
    /// again. Whether one did. A broken connection asks again from the block it reached.
    pub fn repair(&self, piece: u64) -> Result<bool, Trouble> {
        let chunk = self.tuning.chunk;
        let mut position = piece * chunk;
        let last = ((piece + 1) * chunk).min(self.source.total) - 1;
        let mut tries = 0;
        let mut damaged = false;
        let mut buffers = (vec![0; 1 << 20], vec![0; 1 << 20]);
        while position <= last && !self.stop.is_raised() {
            let before = position;
            let mut address = None;
            if let Err(trouble) = self.compare(
                piece,
                &mut position,
                last,
                &mut address,
                &mut damaged,
                &mut buffers,
            ) {
                self.weigh(trouble, address.as_deref(), &mut tries, position > before)
                    .map_err(|(Halt::Fatal(trouble) | Halt::Failed(trouble))| trouble)?;
            }
        }
        Ok(damaged)
    }

    fn compare(
        &self,
        piece: u64,
        position: &mut u64,
        last: u64,
        address: &mut Option<String>,
        damaged: &mut bool,
        (server, disk): &mut (Vec<u8>, Vec<u8>),
    ) -> Result<(), Trouble> {
        let total = self.source.total;
        let url = address.insert(self.source.get(&self.client)?);
        let mut answer = self
            .client
            .get(url, &format!("bytes={}-{last}", *position))?;
        if let Some(trouble) = status_trouble(&answer) {
            return Err(trouble);
        }
        check_ranged(
            &answer,
            *position,
            last,
            total,
            self.source.etag().as_deref(),
        )?;
        while *position <= last && !self.stop.is_raised() {
            let want = (last + 1 - *position).min(server.len() as u64) as usize;
            let count = answer.read(&mut server[..want])?;
            if count == 0 {
                return Err(net("the connection closed early"));
            }
            let disk_trouble = |error: std::io::Error| Trouble::Disk(reason(&error));
            let read = read_at(&self.file, *position, &mut disk[..count]).map_err(disk_trouble)?;
            if read != count || disk[..count] != server[..count] {
                write_at(&self.file, *position, &server[..count]).map_err(disk_trouble)?;
                *damaged = true;
            }
            *position += count as u64;
            *self.state().flight.entry(piece).or_default() += count as u64;
        }
        Ok(())
    }

    /// Marks piece `piece` finished.
    pub fn finish(&self, piece: u64) {
        self.state().finish(piece);
    }
}

/// What one request reads: its reader, its pieces, whether it races another one, the last byte asked for and the last byte of its
/// pieces.
struct Span<'a> {
    id: u64,
    run: &'a [u64],
    hedge: bool,
    until: u64,
    last: u64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tuning::quick;

    const CHUNK: u64 = 64 << 10;

    #[test]
    fn the_last_pieces_are_asked_for_one_by_one() {
        let mut state = State::new(CHUNK * 100, CHUNK, 4, BTreeSet::new());
        state.todo = (0..100).collect();
        assert_eq!(state.take(4), [0, 1, 2, 3]);
        state.todo = (60..100).collect();
        assert_eq!(state.take(4), [60, 61, 62, 63]);
        state.todo = (93..100).collect();
        assert_eq!(state.take(4), [93]);
        state.todo = [5, 9, 10].into();
        assert_eq!(state.take(4), [5]);
        state.todo = [7].into();
        assert_eq!(state.take(4), [7]);
        assert_eq!(state.take(4), Vec::<u64>::new());
    }

    #[test]
    fn requests_stay_long_until_the_end_of_a_big_file() {
        let chunk = 32 << 20;
        let mut state = State::new(chunk * 930, chunk, 16, BTreeSet::new());
        state.todo = (0..930).collect();
        let mut sizes = Vec::new();
        loop {
            let run = state.take(32);
            if run.is_empty() {
                break;
            }
            sizes.push(run.len());
        }
        assert_eq!(sizes.iter().sum::<usize>(), 930);
        assert_eq!(sizes[0], 32);
        assert!(sizes.len() < 100, "{sizes:?}");
        let mut left = 930;
        for size in &sizes {
            if left >= 16 * 32 {
                assert_eq!(*size, 32);
            }
            left -= size;
        }
        assert!(sizes[sizes.len() / 2] >= 3);
    }

    #[test]
    fn hedge_pick_names_the_piece_that_ends_last_and_only_when_worth_it() {
        let tuning = quick(CHUNK);
        let mut state = State::new(CHUNK * 8, CHUNK, 4, BTreeSet::new());
        state.attach(&[5, 6], false, 100.0, 0);
        let fast = state.attach(&[7], false, 100.0, 0);
        state.reader(fast).unwrap().got = CHUNK;
        assert_eq!(state.hedge_pick(100.0, &tuning), None);
        state.reader(fast).unwrap().got = CHUNK * 40;
        assert_eq!(state.hedge_pick(105.0, &tuning), Some(6));
        assert_eq!(state.hedge_pick(105.0, &tuning), Some(5));
        assert_eq!(state.hedge_pick(105.0, &tuning), None);
        assert_eq!(state.hedge_pick(108.1, &tuning), Some(6));
        state.finish(6);
        state.finish(5);
        assert_eq!(state.hedge_pick(108.1, &tuning), None);
    }

    #[test]
    fn progress_never_counts_a_raced_piece_twice() {
        let mut state = State::new(CHUNK * 4, CHUNK, 2, BTreeSet::new());
        state.reach(1, CHUNK / 2);
        state.reach(1, CHUNK / 4);
        assert_eq!(state.have(), CHUNK / 2);
        state.reach(1, CHUNK);
        state.finish(1);
        state.reach(1, CHUNK);
        assert_eq!(state.have(), CHUNK);
    }

    #[test]
    fn nobody_is_cut_when_every_connection_is_equally_slow() {
        let tuning = quick(CHUNK);
        let now = 50.0;
        let mut state = State::new(CHUNK * 8, CHUNK, 4, BTreeSet::new());
        let readers: Vec<u64> = (0..4)
            .map(|worker| state.attach(&[worker], false, now, worker))
            .collect();
        for (worker, id) in readers.iter().enumerate() {
            state.reader(*id).unwrap().rate = 5000.0;
            state.rates.insert(worker as u64, (5000.0, now));
        }
        assert!(!state.crawling(readers[0], now, &tuning));
        for worker in 1..4 {
            state.rates.insert(worker, (5_000_000.0, now));
        }
        state.reader(readers[0]).unwrap().rate = 20_000.0;
        state.rates.insert(0, (20_000.0, now));
        assert!(state.crawling(readers[0], now, &tuning));
        state.reader(readers[1]).unwrap().rate = 5_000_000.0;
        assert!(!state.crawling(readers[1], now, &tuning));
        state.reader(readers[2]).unwrap().rate = 0.0;
        assert!(state.crawling(readers[0], now, &tuning));
        assert!(!state.crawling(readers[0], now + 3.0 * tuning.crawl_window, &tuning));
    }

    fn probed(troubles: &[Trouble]) -> (bool, usize) {
        let mut calls = 0;
        let found = probe(
            || {
                calls += 1;
                troubles
                    .get(calls - 1)
                    .map_or(Ok("https://cdn/x".to_owned()), |trouble| {
                        Err(trouble.clone())
                    })
            },
            &[0.0, 0.0],
        );
        (found, calls)
    }

    #[test]
    fn a_hiccup_is_tried_again_and_no_internet_is_not() {
        for hiccup in [
            net("reset"),
            Trouble::Status(503, 0.0),
            Trouble::Status(429, 0.0),
            Trouble::Status(502, 0.0),
        ] {
            assert_eq!(probed(&[hiccup]), (true, 2));
        }
        assert_eq!(probed(&[net("a"), net("b"), net("c")]), (false, 3));
        let offline = Trouble::Net {
            words: "no route".to_owned(),
            hiccup: false,
        };
        for refused in [
            offline,
            Trouble::Status(404, 0.0),
            Trouble::NoRange("HTTP 200".to_owned()),
        ] {
            assert_eq!(probed(&[refused]), (false, 1));
        }
    }

    #[test]
    fn a_flag_wakes_its_waiters() {
        let flag = Arc::new(Flag::default());
        let waiter = {
            let flag = Arc::clone(&flag);
            thread::spawn(move || flag.wait(Duration::from_secs(30)))
        };
        thread::sleep(Duration::from_millis(50));
        flag.raise();
        assert!(waiter.join().unwrap());
        assert!(flag.wait(Duration::ZERO));
    }
}
