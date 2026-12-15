use std::path::PathBuf;
use std::time::Duration;

use serde::Deserialize;

/// How setup downloads: its piece size, tries and waits (setup.py's `DL_*` constants and the network rule of netpolicy.py),
/// given on every call.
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
    /// Seconds between a failed round and the next, and between two tries of one stream.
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
    /// Seconds each phase of a request may take before its answer's headers (name lookup, connection, TLS, the answer).
    pub connect: f64,
    /// Seconds without a byte that end one connection.
    pub stall: f64,
    /// Seconds without a new byte, across every try, that end the download.
    pub give_up: f64,
    /// Tries in a row without a new byte that end one stream.
    pub idle_tries: u32,
}

/// Seconds as a duration; a negative or broken figure is none.
pub fn seconds(value: f64) -> Duration {
    Duration::try_from_secs_f64(value).unwrap_or_default()
}

impl Tuning {
    /// The tuning of a JSON text; the error says what is wrong.
    pub fn parse(text: &str) -> Result<Self, String> {
        serde_json::from_str::<Self>(text)
            .map_err(|error| format!("bad download tuning: {error}"))?
            .checked()
    }

    fn checked(self) -> Result<Self, String> {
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
            self.connect,
            self.stall,
            self.give_up,
        ];
        let sound = self.chunk > 0
            && self.run > 0
            && self.tries > 0
            && self.connect > 0.0
            && self.stall > 0.0
            && times
                .iter()
                .chain(&self.probe_waits)
                .all(|value| value.is_finite() && *value >= 0.0);
        if sound {
            Ok(self)
        } else {
            Err("bad download tuning: a size, a count or a time is out of range".to_owned())
        }
    }

    /// The pieces of a file of `total` bytes.
    pub fn pieces(&self, total: u64) -> u64 {
        total.div_ceil(self.chunk)
    }
}

/// One file to download, repair or measure: where it comes from, where it goes and how.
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
}

impl Job {
    /// The job of a JSON text; the error says what is wrong.
    pub fn parse(text: &str) -> Result<Self, String> {
        let mut job: Self =
            serde_json::from_str(text).map_err(|error| format!("bad download job: {error}"))?;
        if job.connections == 0
            || job
                .switch_below
                .is_some_and(|floor| !floor.is_finite() || floor < 0.0)
        {
            return Err("bad download job: a count or a pace is out of range".to_owned());
        }
        job.tuning = job.tuning.checked()?;
        Ok(job)
    }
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
        connect: 10.0,
        stall: 10.0,
        give_up: 300.0,
        idle_tries: 30,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tuning_is_checked() {
        let text = serde_json::to_string(&serde_json::json!({
            "chunk": 65536, "run": 1, "tries": 5, "backoff": 0.0, "rounds": 30, "round_wait": 0.0, "save_every": 0.05,
            "hedge_min_wait": 3.0, "hedge_max_extra": 2, "hedge_poll": 0.25, "crawl_window": 20.0, "crawl_fraction": 0.1,
            "crawl_min_median": 262144, "switch_after": 45.0, "switch_window": 30.0, "switch_min_left": 268435456,
            "probe_waits": [1.0, 3.0], "connect": 30.0, "stall": 60.0, "give_up": 300.0, "idle_tries": 30
        }))
        .unwrap();
        let tuning = Tuning::parse(&text).unwrap();
        assert_eq!(tuning.pieces(65536 * 40 + 1), 41);
        assert!(Tuning::parse(&text.replace("\"chunk\":65536", "\"chunk\":0")).is_err());
        assert!(Tuning::parse(&text.replace("\"backoff\":0.0", "\"backoff\":-1.0")).is_err());
        assert!(Tuning::parse(&text.replace("\"run\":1,", "\"run\":1,\"other\":1,")).is_err());
        assert_eq!(seconds(-1.0), Duration::ZERO);
        let job = format!(
            r#"{{"url": "https://huggingface.co/f", "path": "/m/f.part", "total": 9, "connections": 4, "mirrors": [], "switch_below": null, "tuning": {text}}}"#
        );
        assert_eq!(Job::parse(&job).unwrap().tuning, tuning);
        assert!(Job::parse(&job.replace("\"connections\": 4", "\"connections\": 0")).is_err());
        assert!(Job::parse(&job.replace("\"backoff\":0.0", "\"backoff\":-1.0")).is_err());
    }
}
