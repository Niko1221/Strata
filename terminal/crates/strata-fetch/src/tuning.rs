use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::Deserialize;
use serde::de::DeserializeOwned;
use strata_net::rule::Times;

/// How setup downloads in pieces: their size, tries and waits (setup.py's `DL_*` constants), given on every call.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Tuning {
    /// Bytes per piece: what the piece list records.
    pub chunk: u64,
    /// Neighbouring pieces one request asks for at most.
    pub run: usize,
    /// Tries of a request that brings no byte before its round is given up.
    pub tries: u32,
    /// Seconds before a request's second try, doubled each time.
    pub backoff: f64,
    /// Rounds in a row without a new byte before the download is given up.
    pub rounds: u32,
    /// Seconds between a failed round and the next.
    pub round_wait: f64,
    /// Seconds between two writes of the piece list.
    pub save_every: f64,
    /// End game: seconds a request must still need before a second connection reads its piece too.
    pub hedge_min_wait: f64,
    /// End game: more connections that may read one piece.
    pub hedge_max_extra: usize,
    /// End game: seconds between two looks of an idle connection.
    pub hedge_poll: f64,
    /// Seconds over which a connection's pace is judged.
    pub crawl_window: f64,
    /// A connection under this share of the others' median pace crawls.
    pub crawl_fraction: f64,
    /// ... when that median is at least this many bytes a second.
    pub crawl_min_median: f64,
    /// Seconds before a download is judged for a source switch.
    pub switch_after: f64,
    /// Seconds of pace a source switch is judged on.
    pub switch_window: f64,
    /// Bytes still to come for a source switch to be worth it.
    pub switch_min_left: u64,
    /// Seconds before the second and later range probes.
    pub probe_waits: Vec<f64>,
}

impl Tuning {
    fn sound(&self) -> bool {
        let times = [
            self.backoff,
            self.round_wait,
            self.save_every,
            self.hedge_min_wait,
            self.hedge_poll,
            self.crawl_window,
            self.crawl_fraction,
            self.crawl_min_median,
            self.switch_after,
            self.switch_window,
        ];
        self.chunk > 0
            && self.run > 0
            && self.tries > 0
            && times
                .iter()
                .chain(&self.probe_waits)
                .all(|value| value.is_finite() && *value >= 0.0)
    }

    /// The pieces of a file of `total` bytes.
    pub fn pieces(&self, total: u64) -> u64 {
        total.div_ceil(self.chunk)
    }
}

fn parse<T: DeserializeOwned>(
    text: &str,
    what: &str,
    sound: impl Fn(&T) -> bool,
) -> Result<T, String> {
    let value = serde_json::from_str(text).map_err(|error| format!("bad {what}: {error}"))?;
    if sound(&value) {
        Ok(value)
    } else {
        Err(format!(
            "bad {what}: a size, a count or a time is out of range"
        ))
    }
}

fn ages(given_up: &BTreeMap<String, f64>) -> bool {
    given_up.values().all(|ago| ago.is_finite() && *ago >= 0.0)
}

/// One file to download in pieces, repair or measure the length of: where it comes from, where it goes and how.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Job {
    /// The address asked for.
    pub url: String,
    /// The `.part` it is written to (the finished file, for a repair).
    pub path: PathBuf,
    /// Its length in bytes; 0 when it is not known.
    pub total: u64,
    /// Ranged connections side by side.
    pub connections: usize,
    /// Other addresses of the same bytes, from which a `.part` is continued.
    pub mirrors: Vec<String>,
    /// Bytes a second under which the download ends for a faster source.
    pub switch_below: Option<f64>,
    /// How it downloads.
    pub tuning: Tuning,
    /// The network rule's times that differ from its own.
    pub times: Times,
}

impl Job {
    /// The job of a JSON text; the error says what is wrong.
    pub fn parse(text: &str) -> Result<Self, String> {
        parse(text, "download job", |job: &Self| {
            job.connections > 0
                && job
                    .switch_below
                    .is_none_or(|floor| floor.is_finite() && floor >= 0.0)
                && job.tuning.sound()
                && job.times.sound()
        })
    }
}

/// One file in one stream: an http(s) address or a file on this computer, the `.part` it goes to, and how.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Stream {
    /// The address, or the path of a file.
    pub url: String,
    /// The `.part` it is written to.
    pub path: PathBuf,
    /// Its length in bytes; 0 when it is not known.
    pub total: u64,
    /// Other addresses of the same bytes, from which a `.part` is continued.
    pub mirrors: Vec<String>,
    /// The User-Agent of its requests.
    pub user_agent: String,
    /// Hosts the caller gave up earlier in its run (seconds ago, by host and port).
    pub given_up: BTreeMap<String, f64>,
    /// The network rule's times that differ from its own.
    pub times: Times,
}

impl Stream {
    /// The job of a JSON text; the error says what is wrong.
    pub fn parse(text: &str) -> Result<Self, String> {
        parse(text, "download job", |job: &Self| {
            job.times.sound() && ages(&job.given_up)
        })
    }
}

/// One small request under the network rule: a document, a listing, or a HEAD.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Small {
    /// The address.
    pub url: String,
    /// A HEAD, not a GET.
    pub head: bool,
    /// Its headers, as name and value.
    pub headers: Vec<(String, String)>,
    /// The bytes of the answer kept at most; one more says it is longer.
    pub limit: u64,
    /// The limit of each try instead of the rule's.
    pub tries: Option<Vec<f64>>,
    /// A host given up earlier in this run fails at once.
    pub check_memory: bool,
    /// A read nobody asked for by name: a host in the note of refused hosts fails at once.
    pub automatic: bool,
    /// Every address it is redirected to must be https too.
    pub https_only: bool,
    /// Hosts the caller gave up earlier in its run (seconds ago, by host and port).
    pub given_up: BTreeMap<String, f64>,
    /// The network rule's times that differ from its own.
    pub times: Times,
}

impl Small {
    /// The request of a JSON text; the error says what is wrong.
    pub fn parse(text: &str) -> Result<Self, String> {
        parse(text, "request", |job: &Self| {
            job.times.sound()
                && ages(&job.given_up)
                && job.tries.as_ref().is_none_or(|tries| {
                    !tries.is_empty() && tries.iter().all(|limit| limit.is_finite() && *limit > 0.0)
                })
        })
    }
}

/// A speed test of a source: ranges read side by side for a few seconds.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Probe {
    /// The address of a big file.
    pub url: String,
    /// Its length in bytes; 0 when it is not known.
    pub size: u64,
    /// Ranges read side by side.
    pub connections: usize,
    /// Bytes asked of each.
    pub per: u64,
    /// Seconds the test may take at most.
    pub cap: f64,
    /// Seconds each request may wait for its answer.
    pub timeout: f64,
    /// Bytes each range reads before its pace is timed.
    pub warm: u64,
    /// The network rule's times that differ from its own.
    pub times: Times,
}

impl Probe {
    /// The test of a JSON text; the error says what is wrong.
    pub fn parse(text: &str) -> Result<Self, String> {
        parse(text, "speed test", |job: &Self| {
            job.connections > 0
                && job.per > 0
                && job.cap.is_finite()
                && job.cap >= 0.0
                && job.timeout.is_finite()
                && job.timeout > 0.0
                && job.times.sound()
        })
    }
}

/// The network rule's times of a JSON text (the ones that differ from its own); the error says what is wrong.
pub fn times(text: &str) -> Result<Times, String> {
    parse(text, "network times", Times::sound)
}

#[cfg(test)]
pub fn quick(chunk: u64) -> Tuning {
    Tuning {
        chunk,
        run: 1,
        tries: 5,
        backoff: 0.0,
        rounds: 30,
        round_wait: 0.0,
        save_every: 0.05,
        hedge_min_wait: 3.0,
        hedge_max_extra: 2,
        hedge_poll: 0.05,
        crawl_window: 20.0,
        crawl_fraction: 0.1,
        crawl_min_median: f64::from(256 << 10),
        switch_after: 45.0,
        switch_window: 30.0,
        switch_min_left: 256 << 20,
        probe_waits: vec![0.0, 0.0],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_job_is_checked() {
        let tuning = serde_json::to_string(&serde_json::json!({
            "chunk": 65536, "run": 1, "tries": 5, "backoff": 0.0, "rounds": 30, "round_wait": 0.0, "save_every": 0.05,
            "hedge_min_wait": 3.0, "hedge_max_extra": 2, "hedge_poll": 0.25, "crawl_window": 20.0, "crawl_fraction": 0.1,
            "crawl_min_median": 262144, "switch_after": 45.0, "switch_window": 30.0, "switch_min_left": 268435456,
            "probe_waits": [1.0, 3.0]
        }))
        .unwrap();
        let job = format!(
            r#"{{"url": "https://huggingface.co/f", "path": "/m/f.part", "total": 9, "connections": 4, "mirrors": [], "switch_below": null, "tuning": {tuning}, "times": {{}}}}"#
        );
        let parsed = Job::parse(&job).unwrap();
        assert_eq!(parsed.tuning.pieces(65536 * 40 + 1), 41);
        assert_eq!(parsed.times, Times::default());
        for broken in [
            job.replace("\"chunk\":65536", "\"chunk\":0"),
            job.replace("\"backoff\":0.0", "\"backoff\":-1.0"),
            job.replace("\"run\":1,", "\"run\":1,\"other\":1,"),
            job.replace("\"connections\": 4", "\"connections\": 0"),
            job.replace("\"times\": {}", "\"times\": {\"stall\": 0}"),
            job.replace(", \"times\": {}", ""),
        ] {
            assert!(Job::parse(&broken).is_err(), "{broken}");
        }
    }

    #[test]
    fn a_stream_a_request_and_a_test_are_checked() {
        let stream = r#"{"url": "https://h/f", "path": "/m/f.part", "total": 0, "mirrors": [], "user_agent": "strata-setup", "given_up": {"h": 3.5}, "times": {"give_up": 0}}"#;
        let parsed = Stream::parse(stream).unwrap();
        assert_eq!((parsed.times.give_up, parsed.given_up["h"]), (0.0, 3.5));
        assert!(Stream::parse(&stream.replace("3.5", "-1")).is_err());
        let small = r#"{"url": "https://h/f", "head": true, "headers": [["User-Agent", "strata-setup"]], "limit": 0, "tries": [5], "check_memory": false, "automatic": false, "https_only": false, "given_up": {}, "times": {}}"#;
        assert_eq!(
            Small::parse(small).unwrap().headers,
            [("User-Agent".to_owned(), "strata-setup".to_owned())]
        );
        assert!(Small::parse(&small.replace("[5]", "[]")).is_err());
        assert!(Small::parse(&small.replace("[5]", "[0]")).is_err());
        assert!(Small::parse(&small.replace("[5]", "null")).is_ok());
        let probe = r#"{"url": "https://h/f", "size": 0, "connections": 4, "per": 8388608, "cap": 5.0, "timeout": 12.0, "warm": 1048576, "times": {}}"#;
        assert_eq!(Probe::parse(probe).unwrap().connections, 4);
        assert!(Probe::parse(&probe.replace("\"connections\": 4", "\"connections\": 0")).is_err());
        assert!(times(r#"{"tries": [0.5]}"#).is_ok());
        assert!(times(r#"{"tries": []}"#).is_err());
    }
}
