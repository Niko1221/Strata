use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use strata_net::rule::seconds;

use crate::engine::lock;
use crate::net::Client;
use crate::tuning::Probe;

/// What one range brought: its bytes, and when its first timed block and its latest block came (with the bytes then).
#[derive(Debug, Clone, Copy, Default)]
struct Range {
    got: u64,
    first: Option<(Instant, u64)>,
    last: Option<(Instant, u64)>,
}

impl Range {
    /// Its pace once its first `warm` bytes were there; over the whole test when too short to time.
    fn pace(&self, elapsed: f64) -> f64 {
        match (self.first, self.last) {
            (Some((began, had)), Some((ended, have)))
                if (ended - began).as_secs_f64() >= 0.03 && have > had =>
            {
                (have - had) as f64 / (ended - began).as_secs_f64()
            }
            _ => self.got as f64 / elapsed,
        }
    }
}

/// Bytes a second the source gives for the job's address: its ranges read side by side from places spread over the file (not its
/// start: that is what everybody reads and what a CDN has warm), stopped after its cap. None when nothing came (no answer, an
/// error, no ranges). The first bytes of each range (slow start, the redirect, a cold range) are not timed.
pub fn measure(job: &Probe) -> Option<f64> {
    let connections = job.connections as u64;
    let warm = job.warm.min(job.per / 4);
    let spread = job.size > job.per * connections * 2;
    let client = Client::new(job.timeout, job.times.stall);
    let ranges = Arc::new(Mutex::new(vec![Range::default(); job.connections]));
    let stop = Arc::new(AtomicBool::new(false));
    let began = Instant::now();
    let readers: Vec<_> = (0..connections)
        .map(|index| {
            let offset = if spread {
                (job.size - job.per) * (index + 1) / (connections + 1)
            } else {
                (256 << 20) * (index + 1)
            };
            let (client, ranges, stop) = (client.clone(), Arc::clone(&ranges), Arc::clone(&stop));
            let (url, per) = (job.url.clone(), job.per);
            thread::spawn(move || {
                let range = format!("bytes={offset}-{}", offset + per - 1);
                let Ok(mut answer) = client.get(&url, &range) else {
                    return;
                };
                if answer.status != 206 {
                    return;
                }
                let mut block = vec![0; 256 << 10];
                while !stop.load(Ordering::SeqCst) {
                    let Ok(count @ 1..) = answer.read(&mut block) else {
                        return;
                    };
                    let now = Instant::now();
                    let mut ranges = lock(&ranges);
                    let read = &mut ranges[index as usize];
                    read.got += count as u64;
                    if read.first.is_none() && read.got >= warm {
                        read.first = Some((now, read.got));
                    }
                    read.last = Some((now, read.got));
                }
            })
        })
        .collect();
    let cap = seconds(job.cap);
    while readers.iter().any(|reader| !reader.is_finished()) && began.elapsed() < cap {
        thread::sleep(Duration::from_millis(20));
    }
    stop.store(true, Ordering::SeqCst);
    let elapsed = began.elapsed().as_secs_f64().max(1e-3);
    let ranges = lock(&ranges);
    if ranges.iter().all(|range| range.got == 0) {
        return None;
    }
    Some(
        ranges
            .iter()
            .filter(|range| range.got > 0)
            .map(|range| range.pace(elapsed))
            .sum(),
    )
}

#[cfg(test)]
mod tests {
    use std::io::{Read, Write};
    use std::net::TcpListener;

    use strata_net::rule::Times;

    use super::*;

    fn job(url: String, size: u64) -> Probe {
        Probe {
            url,
            size,
            connections: 2,
            per: 1 << 20,
            cap: 2.0,
            timeout: 1.0,
            warm: 64 << 10,
            times: Times::default(),
        }
    }

    fn server(ranged: bool) -> (String, Arc<Mutex<Vec<String>>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/big.gguf", listener.local_addr().unwrap());
        let asked = Arc::new(Mutex::new(Vec::new()));
        let seen = Arc::clone(&asked);
        thread::spawn(move || {
            for stream in listener.incoming() {
                let mut stream = stream.unwrap();
                let seen = Arc::clone(&seen);
                thread::spawn(move || {
                    let mut text = Vec::new();
                    let mut byte = [0];
                    while !text.ends_with(b"\r\n\r\n") && stream.read(&mut byte).unwrap_or(0) == 1 {
                        text.push(byte[0]);
                    }
                    let text = String::from_utf8_lossy(&text).to_lowercase();
                    lock(&seen).push(text);
                    let body = vec![7u8; 1 << 20];
                    let head = if ranged {
                        "HTTP/1.1 206 Partial Content\r\nContent-Length: 1048576\r\nConnection: close\r\n\r\n"
                    } else {
                        "HTTP/1.1 200 OK\r\nContent-Length: 1048576\r\nConnection: close\r\n\r\n"
                    };
                    let _ = stream.write_all(head.as_bytes());
                    let _ = stream.write_all(&body);
                });
            }
        });
        (url, asked)
    }

    #[test]
    fn ranges_spread_over_the_file_are_timed() {
        let (url, asked) = server(true);
        let rate = measure(&job(url, 100 << 20)).unwrap();
        assert!(rate > 0.0);
        let mut ranges: Vec<String> = lock(&asked)
            .iter()
            .filter_map(|text| {
                text.lines()
                    .find(|line| line.starts_with("range:"))
                    .map(str::to_owned)
            })
            .collect();
        ranges.sort();
        assert_eq!(
            ranges,
            [
                "range: bytes=34603008-35651583",
                "range: bytes=69206016-70254591"
            ]
        );
    }

    #[test]
    fn a_source_without_ranges_or_an_answer_says_nothing() {
        let (url, _) = server(false);
        assert_eq!(measure(&job(url, 0)), None);
        let port = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        assert_eq!(measure(&job(format!("http://127.0.0.1:{port}/f"), 0)), None);
    }

    #[test]
    fn a_short_range_counts_over_the_whole_test() {
        let range = Range {
            got: 100,
            first: None,
            last: None,
        };
        assert_eq!(range.pace(2.0), 50.0);
    }
}
