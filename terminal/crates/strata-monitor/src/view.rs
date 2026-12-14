use std::collections::BTreeMap;

use serde_json::{Value, json};
use strata_client::telemetry::{card_link, complete_slots};
use strata_client::{Json, finite};

use crate::nav;
use crate::text::{
    clock, cut, display_width, field, left, num, number, right, safe, safe_value, shown,
};

/// The six views.
pub const VIEWS: [&str; 6] = [
    "overview", "serving", "requests", "engine", "hardware", "logs",
];

/// What a view draws besides the snapshot.
#[derive(Debug, Clone)]
pub struct ViewState<'a> {
    pub view: usize,
    pub width: usize,
    pub height: usize,
    pub selected: usize,
    pub frozen: bool,
    pub filter: &'a str,
    pub unicode: bool,
    pub connection: &'a str,
    pub pane: &'a str,
    pub detail: bool,
    pub state: Option<&'a str>,
    pub connect: bool,
    pub now: f64,
}

impl<'a> ViewState<'a> {
    /// The plain Overview of `strata status`: 80 by 24, no connection named.
    pub fn status(now: f64) -> Self {
        Self {
            view: 0,
            width: 80,
            height: 24,
            selected: 0,
            frozen: false,
            filter: "",
            unicode: false,
            connection: "",
            pane: "devices",
            detail: false,
            state: None,
            connect: false,
            now,
        }
    }
}

/// Missing transitions this monitor saw, apart from the server's events.
pub fn activity_continuity_notice(snapshot: &Value) -> Option<String> {
    let state = snapshot.key("activity_continuity");
    if state.is_true("regressed") {
        return Some("Activity sequence reset without an instance change".to_owned());
    }
    let gap = state.key("gap");
    if let (Some(start), Some(end)) = (gap.int("from_seq"), gap.int("to_seq")) {
        if 0 < start && start <= end {
            return Some(format!("Missed activity #{start}-{end} (retention gap)"));
        }
    }
    state
        .is_true("restarted")
        .then(|| "Serving restarted; activity sequence reset".to_owned())
}

/// Occupied and total slots per group, only from a complete, unambiguous slot report.
pub fn group_occupancy(work: &Value) -> Option<BTreeMap<i64, (usize, usize)>> {
    let slots = complete_slots(work)?;
    let reported = work.int("groups").filter(|g| *g > 0);
    let mut groups = BTreeMap::new();
    for row in slots {
        let group = row
            .int("group")
            .filter(|g| *g >= 0 && reported.is_none_or(|r| *g < r))?;
        let entry = groups.entry(group).or_insert((0, 0));
        entry.0 += usize::from(row.text("state") != Some("idle"));
        entry.1 += 1;
    }
    Some(groups)
}

/// Seconds a request waited before admission (until now when it still waits).
pub fn queue_wait(row: &Value, sampled_at: Option<f64>) -> Option<f64> {
    let queued = row.num("queued_at")?;
    let end = row.num("admitted_at").or(sampled_at)?;
    Some((end - queued).max(0.0))
}

/// What a live request is doing: reading its prompt or writing its answer.
fn request_work(row: &Value) -> String {
    if row.text("state") == Some("reading") {
        let read = row.key("prompt_read");
        if read.is_null() {
            "read --".to_owned()
        } else {
            format!("read {} new", num(read, "", 0))
        }
    } else {
        format!("out {}", num(row.key("generated"), "", 0))
    }
}

fn replica(row: &Value) -> Option<i64> {
    row.int("replica").filter(|r| (0..16).contains(r))
}

fn replica_prefix(row: &Value) -> String {
    replica(row).map_or_else(String::new, |r| format!("Replica {r}   "))
}

fn replica_short(row: &Value) -> String {
    replica(row).map_or_else(String::new, |r| format!("r{r} "))
}

fn cropped(text: &str, width: usize) -> String {
    safe(text, width)
}

pub fn request_detail_lines(row: &Value, sampled_at: Option<f64>, width: usize) -> Vec<String> {
    vec![
        String::new(),
        "REQUEST DETAIL  (read only)".to_owned(),
        cropped(
            &format!(
                "ID {}   State {}",
                safe_value(row.key("id"), 24),
                safe_value(row.key("state"), 16)
            ),
            width,
        ),
        cropped(
            &format!(
                "{}Slot {}   Group {}   Queue wait {}",
                replica_prefix(row),
                num(row.key("slot"), "", 0),
                num(row.key("group"), "", 0),
                number(queue_wait(row, sampled_at), " s", 1)
            ),
            width,
        ),
        cropped(
            &format!(
                "Prompt {} tokens   {}",
                num(row.key("prompt_tokens"), "", 0),
                request_work(row)
            ),
            width,
        ),
        cropped(
            &format!(
                "First engine token {} [since queue entry]  |  No prompt text",
                num(row.key("first_engine_token_s"), " s", 3)
            ),
            width,
        ),
    ]
}

pub fn recent_detail_lines(row: &Value, width: usize) -> Vec<String> {
    vec![
        String::new(),
        "RECENT REQUEST DETAIL  (read only)".to_owned(),
        cropped(
            &format!(
                "ID {}   Finish {}",
                safe_value(row.key("id"), 24),
                safe_value(row.key("finish"), 16)
            ),
            width,
        ),
        cropped(
            &format!(
                "Prompt {}   Cached {}   Output {} tokens",
                num(row.key("prompt_tokens"), "", 0),
                num(row.key("reused"), "", 0),
                num(row.key("output_tokens"), "", 0)
            ),
            width,
        ),
        cropped(
            &format!(
                "Duration {}   Prompt {}   Decode {}",
                num(row.key("duration_s"), " s", 2),
                num(row.key("prompt_ms"), " ms", 1),
                num(row.key("decode_ms"), " ms", 1)
            ),
            width,
        ),
        cropped(
            &format!(
                "First engine token {} [since queue entry]  |  No prompt text",
                num(row.key("first_engine_token_s"), " s", 3)
            ),
            width,
        ),
    ]
}

/// The live and the finished requests the screen lists, filtered by id, state and "live" or "done".
pub fn request_rows<'s>(
    snapshot: &'s Value,
    filter: &str,
    limit: Option<usize>,
) -> (Vec<&'s Value>, Vec<&'s Value>) {
    let take = limit.unwrap_or(usize::MAX);
    let needle = filter.to_lowercase();
    let live = snapshot
        .key("work")
        .list("requests")
        .iter()
        .take(take)
        .filter(|row| {
            needle.is_empty()
                || format!(
                    "{} {} live",
                    safe_value(row.key("id"), 80),
                    safe_value(row.key("state"), 80)
                )
                .to_lowercase()
                .contains(&needle)
        });
    let recent = snapshot.list("recent").iter().take(take).filter(|row| {
        needle.is_empty()
            || format!(
                "{} {} done",
                safe_value(row.key("id"), 80),
                safe_value(row.key("finish"), 80)
            )
            .to_lowercase()
            .contains(&needle)
    });
    (live.collect(), recent.collect())
}

/// The empty-list sentence; with a filter it names the filter.
pub fn no_requests_text(filter: &str) -> String {
    if filter.is_empty() {
        "No request summaries".to_owned()
    } else {
        format!(
            "No requests match this filter ({}). It looks at the id, the state, and live or done. Esc clears it.",
            safe(filter, 30)
        )
    }
}

/// The retained transitions, filtered by request id, event and outcome.
pub fn activity_rows<'s>(snapshot: &'s Value, filter: &str) -> Vec<&'s Value> {
    let needle = filter.to_lowercase();
    snapshot
        .key("activity")
        .list("events")
        .iter()
        .filter(|row| {
            row.is_object()
                && (needle.is_empty()
                    || format!(
                        "{} {} {}",
                        safe_value(row.key("request_id"), 80),
                        safe_value(row.key("event"), 80),
                        safe_value(row.key("outcome"), 80)
                    )
                    .to_lowercase()
                    .contains(&needle))
        })
        .collect()
}

/// One transition on one line.
pub fn activity_label(row: &Value, width: usize) -> String {
    let event = safe_value(row.key("event"), 16);
    let outcome = row.key("outcome");
    let label = if outcome.is_null() || outcome.as_str() == Some("") {
        event
    } else {
        format!("{event} ({})", safe_value(outcome, 12))
    };
    cropped(
        &format!(
            "#{} {}  {}  {label}",
            left(&num(row.key("seq"), "", 0), 6),
            clock(finite(row.key("at"))),
            field(row.key("request_id"), 12)
        ),
        width,
    )
}

/// The card's name without the maker's prefixes ("NVIDIA GeForce RTX 5070" gives "RTX 5070").
pub fn short_gpu(name: Option<&str>) -> String {
    let Some(mut name) = name.filter(|n| !n.is_empty()) else {
        return "graphics card".to_owned();
    };
    for prefix in [
        "NVIDIA GeForce ",
        "NVIDIA ",
        "AMD Radeon ",
        "AMD ",
        "Intel(R) ",
        "Intel ",
    ] {
        if let Some(rest) = name.strip_prefix(prefix) {
            name = rest;
        }
    }
    name.to_owned()
}

/// A graphics chip with no memory of its own (Apple silicon, the GB10 of a DGX Spark, a Ryzen AI Max).
pub fn shares_memory(name: &Value) -> bool {
    let low = name.as_str().map(str::to_lowercase).unwrap_or_default();
    [
        "apple",
        "gb10",
        "strix halo",
        "8060s",
        "8050s",
        "8040s",
        "gfx1151",
    ]
    .iter()
    .any(|k| low.contains(k))
}

fn gib(value: &Value) -> Option<f64> {
    finite(value).map(|v| v / 1_073_741_824.0)
}

fn device(row: &Value, width: usize) -> String {
    let index = row.key("index");
    let label = format!(
        "GPU {}",
        if index.is_null() {
            "?".to_owned()
        } else {
            shown(index)
        }
    );
    let (used, total) = (row.key("mem_used"), row.key("mem_total"));
    let unified = shares_memory(row.key("name")) && used.is_null() && total.is_null();
    let memory = if unified {
        "shared memory".to_owned()
    } else {
        format!(
            "{}/{}",
            number(gib(used), "", 1),
            number(gib(total), " GiB", 1)
        )
    };
    if width < 80 {
        return cropped(
            &format!(
                "{} {} util {}",
                left(&label, 7),
                left(&memory, 17),
                num(row.key("util"), "%", 0)
            ),
            width,
        );
    }
    let name = row
        .text("name")
        .filter(|n| !n.is_empty())
        .map(|n| short_gpu(Some(n)));
    let mut link = if shares_memory(row.key("name")) {
        String::new()
    } else {
        card_link(row, true, true)
    };
    let base = format!(
        "{} {} {} {}  {}  {}",
        left(&label, 7),
        field(&name.map_or(Value::Null, Value::String), 20),
        left(&memory, 17),
        right(&num(row.key("util"), "%", 0), 5),
        right(&num(row.key("temp"), " C", 0), 6),
        right(&num(row.key("power"), " W", 0), 7)
    );
    if !link.is_empty() && link.chars().count() + base.chars().count() + 2 > width {
        link = card_link(row, false, true);
    }
    let tail = if link.is_empty() {
        String::new()
    } else {
        format!("  {}", right(&link, 8))
    };
    cropped(&format!("{base}{tail}"), width)
}

pub fn device_stage_line(topology: &Value, index: &Value, width: usize) -> String {
    if topology.text("mode").unwrap_or("").starts_with("replicas") {
        for row in topology.list("replica_devices") {
            if !row.list("devices").contains(index) {
                continue;
            }
            let replica = row.key("replica");
            let plan = topology
                .list("replica_stages")
                .iter()
                .find(|entry| entry.key("replica") == replica);
            let assigned: Vec<&Value> = plan
                .map(|p| {
                    p.list("stages")
                        .iter()
                        .filter(|s| s.key("device_index") == index)
                        .collect()
                })
                .unwrap_or_default();
            if !assigned.is_empty() {
                let ranges: Vec<String> = assigned
                    .iter()
                    .map(|s| {
                        format!(
                            "{}:{}-{}",
                            shown(s.key("stage")),
                            shown(s.key("layer_start")),
                            shown(s.key("layer_end"))
                        )
                    })
                    .collect();
                return cropped(
                    &format!(
                        "Replica R{} stage/layers {} [engine log]",
                        shown(replica),
                        ranges.join(", ")
                    ),
                    width,
                );
            }
            let cards: Vec<String> = row.list("devices").iter().map(shown).collect();
            return cropped(
                &format!(
                    "Replica R{} [configured cards {}; stage map unavailable]",
                    shown(replica),
                    cards.join(",")
                ),
                width,
            );
        }
        return "Replica card assignment unavailable".to_owned();
    }
    let stages = topology.list("stages");
    if topology.is_true("resolved") && !stages.is_empty() {
        let assigned: Vec<&Value> = stages
            .iter()
            .filter(|s| s.key("device_index") == index)
            .collect();
        if !assigned.is_empty() {
            let ranges: Vec<String> = assigned
                .iter()
                .map(|s| {
                    format!(
                        "{}:{}-{}",
                        num(s.key("stage"), "", 0),
                        num(s.key("layer_start"), "", 0),
                        num(s.key("layer_end"), "", 0)
                    )
                })
                .collect();
            return cropped(
                &format!("Stage/layers {} [engine log]", ranges.join(", ")),
                width,
            );
        }
        return "Selected card is not an engine stage".to_owned();
    }
    if stages.is_empty() {
        "Stage/layer mapping unavailable".to_owned()
    } else {
        "Engine stage ranges reported; card mapping unavailable".to_owned()
    }
}

fn batch_window(work: &Value, width: usize) -> String {
    let replicas = work.list("replica_batches");
    if !replicas.is_empty() {
        let mut shown_rows: Vec<&Value> = replicas.iter().collect();
        shown_rows.sort_by_key(|row| row.int("replica").unwrap_or(0));
        let parts: Vec<String> = shown_rows
            .iter()
            .take(2)
            .map(|row| {
                let age = if width >= 80 {
                    format!(" age {}", num(row.key("batch_sample_age_s"), "s", 1))
                } else {
                    String::new()
                };
                format!(
                    "R{} {}/{}{age}",
                    shown(row.key("replica")),
                    num(row.key("effective_rows_window"), "", 1),
                    num(row.key("batch_active_rows_window"), "", 1)
                )
            })
            .collect();
        let extra = replicas.len().saturating_sub(2);
        let more = if extra > 0 {
            format!(" +{extra} replicas")
        } else {
            String::new()
        };
        return cropped(
            &format!(
                "Batch rows/window processed/active {}{more}",
                parts.join("  ")
            ),
            width,
        );
    }
    let Some(rows) = work.num("effective_rows_window") else {
        return cropped(
            if width < 60 {
                "Batch rows/window --"
            } else {
                "Batch rows/window -- [no engine batch sample]"
            },
            width,
        );
    };
    let active = work.key("batch_active_rows_window");
    if width < 60 {
        return cropped(
            &format!(
                "Batch {} processed / {} active",
                number(Some(rows), "", 1),
                num(active, "", 1)
            ),
            width,
        );
    }
    cropped(
        &format!(
            "Batch rows/window {} processed / {} active [{} windows/{}, {} old]",
            number(Some(rows), "", 1),
            num(active, "", 1),
            num(work.key("batch_sample_windows"), "", 0),
            num(work.key("batch_sample_span_s"), "s", 1),
            num(work.key("batch_sample_age_s"), "s", 1)
        ),
        width,
    )
}

fn stage_in_flight(work: &Value, width: usize) -> String {
    let samples = work.list("replica_stage_samples");
    if !samples.is_empty() {
        let parts: Vec<String> = samples
            .iter()
            .take(2)
            .map(|row| {
                let values: Vec<String> = row
                    .list("stage_in_flight")
                    .iter()
                    .map(|s| {
                        format!(
                            "S{} {}",
                            shown(s.key("stage")),
                            num(s.key("percent"), "%", 0)
                        )
                    })
                    .collect();
                let values = if values.is_empty() {
                    "--".to_owned()
                } else {
                    values.join(" ")
                };
                format!("R{} {values}", shown(row.key("replica")))
            })
            .collect();
        let extra = samples.len().saturating_sub(2);
        let more = if extra > 0 {
            format!(" +{extra} see Engine")
        } else {
            String::new()
        };
        return cropped(
            &format!(
                "Replica host span {}{more} [not GPU util]",
                parts.join("  ")
            ),
            width,
        );
    }
    let stages = work.list("stage_in_flight");
    if stages.is_empty() {
        return cropped("Stage in-flight -- [no pipeline sample]", width);
    }
    let values: Vec<String> = stages
        .iter()
        .map(|s| {
            format!(
                "S{} {}",
                shown(s.key("stage")),
                num(s.key("percent"), "%", 0)
            )
        })
        .collect();
    if width < 60 {
        let compact: Vec<String> = stages
            .iter()
            .map(|s| num(s.key("percent"), "", 0))
            .collect();
        return cropped(
            &format!("Stages {}% in-flight [host]", compact.join("/")),
            width,
        );
    }
    cropped(
        &format!(
            "Stage in-flight {} [host, {}, {} old]",
            values.join(" "),
            num(work.key("stage_sample_span_s"), "s", 1),
            num(work.key("stage_sample_age_s"), "s", 1)
        ),
        width,
    )
}

fn device_detail(row: &Value, topology: &Value, width: usize) -> Vec<String> {
    let used = gib(row.key("mem_used"));
    let total = gib(row.key("mem_total"));
    let unified = shares_memory(row.key("name"));
    let link = card_link(row, true, true);
    let memory = if unified && used.is_none() && total.is_none() {
        format!(
            "Memory shared with the computer   Util {}",
            num(row.key("util"), "%", 0)
        )
    } else {
        format!(
            "VRAM {} / {}   Util {}",
            number(used, " GiB", 1),
            number(total, " GiB", 1),
            num(row.key("util"), "%", 0)
        )
    };
    let limit = if row.key("power_limit").is_null() {
        String::new()
    } else {
        format!(" of {}", num(row.key("power_limit"), " W", 0))
    };
    let link_text = if unified {
        "   PCIe not used (memory is shared)".to_owned()
    } else if link.is_empty() {
        String::new()
    } else {
        format!("   Link {link}")
    };
    vec![
        "DEVICE DETAIL  (read only)".to_owned(),
        cropped(
            &format!(
                "GPU {}   {}",
                num(row.key("index"), "", 0),
                safe_value(row.key("name"), 30)
            ),
            width,
        ),
        cropped(&memory, width),
        cropped(
            &format!(
                "Temperature {}   Power {}{limit}{link_text}",
                num(row.key("temp"), " C", 0),
                num(row.key("power"), " W", 0)
            ),
            width,
        ),
        cropped(
            &format!(
                "Placement {}; split {}",
                safe_value(topology.key("mode"), 24),
                safe_value(topology.key("configured_split"), 24)
            ),
            width,
        ),
        device_stage_line(topology, row.key("index"), width),
    ]
}

pub fn slot_detail_lines(row: &Value, width: usize) -> Vec<String> {
    vec![
        String::new(),
        "SLOT DETAIL  (read only)".to_owned(),
        cropped(
            &format!(
                "{}Slot {}   Group {}   State {}",
                replica_prefix(row),
                num(row.key("slot"), "", 0),
                num(row.key("group"), "", 0),
                safe_value(row.key("state"), 16)
            ),
            width,
        ),
        cropped(
            &format!(
                "Request {}   Held {} tokens",
                safe_value(row.key("request_id"), 24),
                num(row.key("held_tokens"), "", 0)
            ),
            width,
        ),
        cropped(
            &format!(
                "Prompt {}   New read {}   Output {}",
                num(row.key("prompt_tokens"), "", 0),
                num(row.key("prompt_read"), "", 0),
                num(row.key("generated"), "", 0)
            ),
            width,
        ),
        cropped(
            &format!(
                "Elapsed {}   Slot rate {}",
                num(row.key("elapsed_s"), " s", 1),
                num(row.key("tok_s"), " tok/s", 1)
            ),
            width,
        ),
        "Group is a pipeline batch group, not a GPU assignment".to_owned(),
    ]
}

/// The selected row, clamped, and the window of `capacity` rows around it: (index, start, end).
fn row_window(rows: usize, selected: usize, capacity: usize) -> (usize, usize, usize) {
    let index = selected.min(rows.saturating_sub(1));
    let start = index
        .saturating_sub(capacity / 2)
        .min(rows.saturating_sub(capacity));
    (index, start, (start + capacity).min(rows))
}

/// The window start of `rows` rows around `selected` (Python's `min(max(0, s - c // 2), max(0, n - c))`).
fn window_start(rows: usize, selected: usize, capacity: usize) -> usize {
    selected
        .saturating_sub(capacity / 2)
        .min(rows.saturating_sub(capacity))
}

fn first_engine(recent: &[Value]) -> String {
    recent.first().map_or_else(
        || "--".to_owned(),
        |r| num(r.key("first_engine_token_s"), " s", 3),
    )
}

fn live_match(row: &Value, filter: &str) -> bool {
    filter.is_empty()
        || format!(
            "{} {} live",
            safe_value(row.key("id"), 80),
            safe_value(row.key("state"), 80)
        )
        .to_lowercase()
        .contains(&filter.to_lowercase())
}

fn wide_serving(mut lines: Vec<String>, snapshot: &Value, s: &ViewState<'_>) -> String {
    let (width, height) = (s.width, s.height);
    let work = snapshot.key("work");
    let rates = snapshot.key("rates");
    let topology = snapshot.key("topology");
    let devices = snapshot.list("devices");
    let recent = snapshot.list("recent");
    lines.extend([
        format!(
            "Topology {}  |  Requested {} / effective {} slots  |  Groups {}",
            safe_value(topology.key("mode"), 80),
            num(work.key("slots_requested"), "", 0),
            num(work.key("slots_effective"), "", 0),
            num(work.key("groups"), "", 0)
        ),
        format!(
            "Outside slots {}    Total output {} [common sample]    Disconnect cancels {}",
            num(work.key("outside_slots"), "", 0),
            num(rates.key("aggregate_output_tok_s"), " tok/s", 1),
            num(work.key("client_disconnect_cancels"), "", 0)
        ),
        format!(
            "Admission {}/{} reserved/limit    Queue cap {}    Rejected {}    Timed out {}",
            num(work.key("admission_reserved"), "", 0),
            num(work.key("admission_limit"), "", 0),
            num(work.key("max_queue"), "", 0),
            num(work.key("admission_rejected"), "", 0),
            num(work.key("queue_timeouts"), "", 0)
        ),
        format!(
            "Wait limit {}    Oldest wait {}",
            num(work.key("queue_timeout_s"), "s", 1),
            num(work.key("oldest_queue_s"), "s", 1)
        ),
        format!(
            "First engine token {} [last completed, since queue entry]",
            first_engine(recent)
        ),
        batch_window(work, width),
        stage_in_flight(work, width),
        "-".repeat(width.min(110)),
    ]);
    let left_width = 56.max(width.saturating_sub(47));
    let mut left_col = vec!["REQUEST FLOW  (no-slot first; wait = queue time)".to_owned()];
    let all = work.list("requests");
    let mut requests: Vec<&Value> = all.iter().filter(|r| live_match(r, s.filter)).collect();
    requests.sort_by_key(|row| !row.key("slot").is_null());
    let sampled = snapshot.num("sampled_at");
    if !requests.is_empty() {
        for row in &requests {
            let wait = queue_wait(row, sampled);
            left_col.push(cropped(
                &format!(
                    "{} {}s{} g{} {} wait {} {}",
                    field(row.key("id"), 12),
                    replica_short(row),
                    left(&num(row.key("slot"), "", 0), 2),
                    left(&num(row.key("group"), "", 0), 2),
                    field(row.key("state"), 9),
                    left(&number(wait, "s", 1), 6),
                    request_work(row)
                ),
                left_width,
            ));
        }
    } else if !all.is_empty() {
        left_col.push(if s.filter.is_empty() {
            "No matching request summaries".to_owned()
        } else {
            no_requests_text(s.filter)
        });
    } else {
        left_col.push("Request identity unavailable; showing engine slots".to_owned());
        for row in work.list("slots") {
            left_col.push(cropped(
                &format!(
                    "{}slot {} group {} {} in {} {}",
                    replica_short(row),
                    left(&num(row.key("slot"), "", 0), 2),
                    left(&num(row.key("group"), "", 0), 2),
                    field(row.key("state"), 10),
                    left(&num(row.key("prompt_tokens"), "", 0), 7),
                    request_work(row)
                ),
                left_width,
            ));
        }
    }
    let count = left_col
        .len()
        .max(devices.len() + 1)
        .min(1.max(height.saturating_sub(lines.len() + 8)));
    let right_width = width.saturating_sub(left_width + 2);
    let mut right_col = vec!["GPU SENSORS  (per card)".to_owned()];
    if devices.is_empty() {
        right_col.push("Per-device sensors unavailable".to_owned());
    } else {
        let capacity = 1.max(count.saturating_sub(1));
        let (_, start, end) = row_window(devices.len(), s.selected, capacity);
        if start > 0 {
            right_col[0] = format!("GPU SENSORS  ({}-{end}/{})", start + 1, devices.len());
        }
        for (i, row) in devices.iter().enumerate().take(end).skip(start) {
            let (used, total) = (row.key("mem_used"), row.key("mem_total"));
            let memory = if shares_memory(row.key("name")) && used.is_null() && total.is_null() {
                "shared".to_owned()
            } else {
                format!(
                    "{}/{}G",
                    number(gib(used), "", 1),
                    number(gib(total), "", 1)
                )
            };
            right_col.push(cropped(
                &format!(
                    "{} GPU {} {} {} {} {} {}",
                    if i == s.selected { ">" } else { " " },
                    left(&num(row.key("index"), "", 0), 2),
                    field(row.key("name"), 8),
                    left(&memory, 11),
                    right(&num(row.key("util"), "%", 0), 4),
                    right(&num(row.key("temp"), "C", 0), 4),
                    right(&num(row.key("power"), "W", 0), 5)
                ),
                right_width,
            ));
        }
    }
    for i in 0..count {
        let l = left_col.get(i).cloned().unwrap_or_default();
        let r = right_col.get(i).cloned().unwrap_or_default();
        let padded = format!(
            "{l}{}",
            " ".repeat(left_width.saturating_sub(display_width(&safe(&l, left_width))))
        );
        lines.push(
            format!(
                "{}  {}",
                safe(&padded, left_width),
                cropped(&r, right_width)
            )
            .trim_end()
            .to_owned(),
        );
    }
    if left_col.len() > count {
        lines.push(format!(
            "+{} more requests; use Requests view",
            left_col.len() - count
        ));
    }
    lines.push(String::new());
    lines.push(match group_occupancy(work) {
        Some(groups) => format!(
            "Occupied slots by group  {}",
            groups
                .iter()
                .map(|(g, (busy, total))| format!("G{g} {busy}/{total}"))
                .collect::<Vec<_>>()
                .join("   ")
        ),
        None => "Occupied slots by group -- (slot report incomplete)".to_owned(),
    });
    if topology.is_true("resolved") {
        let ranges: Vec<String> = topology
            .list("stages")
            .iter()
            .map(|r| {
                format!(
                    "GPU {}: {}-{}",
                    num(r.key("device_index"), "", 0),
                    num(r.key("layer_start"), "", 0),
                    num(r.key("layer_end"), "", 0)
                )
            })
            .collect();
        lines.push(cropped(
            &format!("Engine stage layers [start log]  {}", ranges.join("  ")),
            width,
        ));
    } else if topology
        .list("replica_stages")
        .iter()
        .any(|e| !e.list("stages").is_empty())
    {
        let ranges: Vec<String> = topology
            .list("replica_stages")
            .iter()
            .flat_map(|entry| {
                entry.list("stages").iter().map(move |stage| {
                    format!(
                        "R{} GPU {}: {}-{}",
                        shown(entry.key("replica")),
                        num(stage.key("device_index"), "", 0),
                        num(stage.key("layer_start"), "", 0),
                        num(stage.key("layer_end"), "", 0)
                    )
                })
            })
            .collect();
        lines.push(cropped(
            &format!("Replica stage layers [start log]  {}", ranges.join("  ")),
            width,
        ));
    } else if !topology.list("stages").is_empty() {
        lines.push("Engine stage ranges reported; card mapping unavailable".to_owned());
    } else {
        lines.push("Stage/layer mapping unavailable; groups are not GPU assignments".to_owned());
    }
    let age = sampled.map(|t| s.now - t);
    lines.push(String::new());
    lines.push(format!(
        "Sample age {}  |  Source {}",
        number(age, " s", 1),
        safe_value(snapshot.key("source"), 80)
    ));
    lines.push(format!(
        "{} views   / filter   Space freeze   r refresh   t theme   ? help   q quit",
        nav::keys(s.connect)
    ));
    lines
        .iter()
        .take(height)
        .map(|x| cropped(x, width))
        .collect::<Vec<_>>()
        .join("\n")
}

/// The text views (1-6) with explicit unavailable markers and no fake rates. Where the terminal shows Unicode, a line of
/// hyphens becomes the same rule as the other screens.
pub fn render_view(snapshot: &Value, s: &ViewState<'_>) -> String {
    let out = render(snapshot, s);
    if !s.unicode {
        return out;
    }
    out.split('\n')
        .map(|line| {
            let stripped = line.trim();
            if stripped.chars().count() >= 20 && stripped.chars().all(|c| c == '-') {
                "─".repeat(line.trim_end().chars().count())
            } else {
                line.to_owned()
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn state_labels(state: &str) -> &'static str {
    match state {
        "connecting" => "CONNECTING",
        "connected" => "LIVE",
        "auth_required" => "AUTH REQUIRED",
        "incompatible" => "INCOMPATIBLE",
        "disconnected" => "DISCONNECTED",
        _ => "STALE",
    }
}

fn render(snapshot_in: &Value, s: &ViewState<'_>) -> String {
    let width = s.width.max(30);
    let height = s.height.max(8);
    let tiny = width < 60 || height < 14;
    let view = s.view.min(5);
    let mut snapshot = snapshot_in.clone();
    let sampled = snapshot.num("sampled_at");
    let age = sampled.map(|t| s.now - t);
    let connection_state = s.state.map(str::to_owned);
    let mut state = String::new();
    let marker = match connection_state.as_deref() {
        None => {
            if s.frozen {
                "[FROZEN]".to_owned()
            } else if age.is_some_and(|a| a > 5.0) {
                "[STALE]".to_owned()
            } else {
                "[LIVE]".to_owned()
            }
        }
        Some(given) => {
            state = if state_labels(given) == "STALE" {
                "stale".to_owned()
            } else {
                given.to_owned()
            };
            if state == "connected" && age.is_none_or(|a| !(-5.0..=5.0).contains(&a)) {
                state = "stale".to_owned();
            }
            if state != "connected" {
                if let Some(rates) = snapshot.get_mut("rates").and_then(Value::as_object_mut) {
                    for key in [
                        "answer_tok_s",
                        "prefill_tok_s",
                        "aggregate_output_tok_s",
                        "answer_window_s",
                        "aggregate_window_s",
                    ] {
                        rates.insert(key.to_owned(), Value::Null);
                    }
                } else {
                    snapshot["rates"] = json!({});
                }
            }
            if s.frozen {
                let short = match state.as_str() {
                    "connecting" => "CONNECT",
                    "connected" => "",
                    "auth_required" => "AUTH",
                    "incompatible" => "SCHEMA",
                    "disconnected" => "OFFLINE",
                    _ => "STALE",
                };
                if short.is_empty() {
                    "[FROZEN]".to_owned()
                } else {
                    format!("[FROZEN/{short}]")
                }
            } else {
                format!("[{}]", state_labels(&state))
            }
        }
    };
    let model = snapshot.key("model").clone();
    let instance = snapshot.key("instance").clone();
    let model_state = if instance.text("state") == Some("draining") {
        "DRAINING"
    } else {
        match model.key("loaded").as_bool() {
            Some(true) => "READY",
            Some(false) => "NO MODEL LOADED",
            None => "UNKNOWN",
        }
    };
    let work = snapshot.key("work").clone();
    let rates = snapshot.key("rates").clone();
    let topology = snapshot.key("topology").clone();
    let devices = snapshot.list("devices").to_vec();
    let recent = snapshot.list("recent").to_vec();
    let totals = snapshot.key("totals").clone();
    let title = {
        let mut name = VIEWS[view].to_owned();
        name[..1].make_ascii_uppercase();
        name
    };
    let mut lines = vec![format!(
        "STRATA  {} {} {marker}",
        left(&title, 10),
        safe(s.connection, width.saturating_sub(42))
    )];
    if tiny {
        lines.push(nav::plain(view, width, s.connect));
        lines.push(cut(
            &format!("{} views  q quit  ? help", nav::keys(s.connect)),
            width,
        ));
    } else {
        let quit = "  q quit";
        let tabs = if width < 80 {
            format!("{}{quit}", nav::plain(view, width - quit.len(), s.connect))
        } else {
            nav::plain(view, width, s.connect)
        };
        lines.push(tabs);
        lines.push("-".repeat(width.min(100)));
    }
    let finish = |lines: Vec<String>| {
        lines
            .iter()
            .take(height)
            .map(|x| cropped(x, width))
            .collect::<Vec<_>>()
            .join("\n")
    };
    if let Some(blocked @ ("connecting" | "disconnected" | "auth_required" | "incompatible")) =
        connection_state.as_deref()
    {
        let (title, message, action) = match blocked {
            "connecting" => (
                "CONNECTING",
                "Waiting for the first telemetry snapshot.",
                "The monitor will update automatically.",
            ),
            "disconnected" => (
                "CONNECTION LOST",
                "Strata is not responding.",
                "Retrying automatically; press r now.",
            ),
            "auth_required" => (
                "AUTHORIZATION REQUIRED",
                "The telemetry credential was rejected.",
                "Update the saved connection; press r.",
            ),
            _ => (
                "INCOMPATIBLE SERVER",
                "This telemetry schema is unsupported.",
                "Connect to a compatible server; press r.",
            ),
        };
        let last_seen = match age.filter(|a| *a >= 0.0) {
            Some(a) => format!("Last snapshot {} ago", number(Some(a), " s", 1)),
            None => "No telemetry snapshot available".to_owned(),
        };
        lines.extend([
            title.to_owned(),
            message.to_owned(),
            action.to_owned(),
            last_seen,
        ]);
        if tiny {
            lines.truncate(height - 1);
            lines.push("More: strata status --json".to_owned());
        }
        return finish(lines);
    }
    if connection_state.is_some() && (state != "connected" || s.frozen) {
        lines.push(format!(
            "Sample age {}  |  Source {}",
            number(age, " s", 1),
            safe_value(snapshot.key("source"), 80)
        ));
    }
    let sampled_at = sampled;
    if width < 70 || height < 20 {
        lines.push(cropped(
            &format!(
                "Model {} {model_state}",
                safe_value(model.key("id"), width.saturating_sub(17))
            ),
            width,
        ));
        lines.push(format!(
            "In flight {}  Slots {}/{}",
            num(work.key("active"), "", 0),
            num(work.key("occupied_slots"), "", 0),
            num(work.key("slots_effective"), "", 0)
        ));
        lines.push(format!(
            "Engine waiting {}  Pre-admit {}",
            num(work.key("waiting"), "", 0),
            num(work.key("queued"), "", 0)
        ));
        if !tiny {
            let gpus = if devices.is_empty() {
                "--".to_owned()
            } else {
                devices.len().to_string()
            };
            lines.push(format!(
                "Answer {}  GPUs {gpus}",
                num(rates.key("answer_tok_s"), " tok/s", 1)
            ));
        }
        match VIEWS[view] {
            "requests" => {
                let (live, done) = request_rows(&snapshot, s.filter, None);
                let rows: Vec<(&str, &Value)> = live
                    .iter()
                    .map(|r| ("LIVE", *r))
                    .chain(done.iter().map(|r| ("DONE", *r)))
                    .collect();
                if rows.is_empty() {
                    lines.push(no_requests_text(s.filter));
                } else {
                    let index = s.selected.min(rows.len() - 1);
                    let (kind, row) = rows[index];
                    let label = if row.key("id").is_null() && kind == "DONE" {
                        Value::String(format!("#{}", index - live.len() + 1))
                    } else {
                        row.key("id").clone()
                    };
                    lines.push(format!(
                        "{}/{} {kind} {}",
                        index + 1,
                        rows.len(),
                        safe_value(&label, 12)
                    ));
                    if kind == "DONE" {
                        lines.push(format!(
                            "{} out {}  {}",
                            safe_value(row.key("finish"), 10),
                            num(row.key("output_tokens"), "", 0),
                            num(row.key("duration_s"), " s", 1)
                        ));
                        if s.detail {
                            lines.push(format!(
                                "Prompt {}  cached {}",
                                num(row.key("prompt_tokens"), "", 0),
                                num(row.key("reused"), "", 0)
                            ));
                            lines.push(format!(
                                "Engine first {}",
                                num(row.key("first_engine_token_s"), " s", 2)
                            ));
                        }
                    } else {
                        lines.push(format!(
                            "slot {} group {} {}",
                            num(row.key("slot"), "", 0),
                            num(row.key("group"), "", 0),
                            request_work(row)
                        ));
                        if s.detail {
                            lines.push(format!(
                                "Prompt {} tokens",
                                num(row.key("prompt_tokens"), "", 0)
                            ));
                            lines.push(format!(
                                "Wait {}  Engine first {}",
                                number(queue_wait(row, sampled_at), " s", 1),
                                num(row.key("first_engine_token_s"), " s", 2)
                            ));
                        }
                    }
                }
            }
            "serving" => {
                let optional = [batch_window(&work, width), stage_in_flight(&work, width)];
                if !tiny {
                    lines.extend(optional.iter().cloned());
                }
                let (live, _) = request_rows(&snapshot, s.filter, None);
                let rows: Vec<&Value> = match s.pane {
                    "groups" => work.list("slots").iter().collect(),
                    "devices" => devices.iter().collect(),
                    _ => live,
                };
                let mut pane = s.pane.to_owned();
                pane[..1].make_ascii_uppercase();
                if rows.is_empty() {
                    lines.push(format!("{pane} unavailable"));
                } else {
                    let index = s.selected.min(rows.len() - 1);
                    let row = rows[index];
                    lines.push(format!("{pane} {}/{}", index + 1, rows.len()));
                    if s.pane == "devices" {
                        lines.push(device(row, width));
                        if s.detail {
                            lines.push(format!(
                                "VRAM {}",
                                number(gib(row.key("mem_used")), " GiB", 1)
                            ));
                            lines.push(format!(
                                "Util {}  Temp {}  Power {}",
                                num(row.key("util"), "%", 0),
                                num(row.key("temp"), " C", 0),
                                num(row.key("power"), " W", 0)
                            ));
                            lines.push(device_stage_line(&topology, row.key("index"), width));
                        }
                    } else {
                        let ident = if row.key("id").is_null() {
                            row.key("request_id")
                        } else {
                            row.key("id")
                        };
                        lines.push(format!(
                            "{} {}",
                            safe_value(ident, 12),
                            safe_value(row.key("state"), 10)
                        ));
                        lines.push(format!(
                            "slot {} group {} {}",
                            num(row.key("slot"), "", 0),
                            num(row.key("group"), "", 0),
                            request_work(row)
                        ));
                        if s.detail && s.pane == "requests" {
                            lines.push(format!(
                                "Prompt {} tokens",
                                num(row.key("prompt_tokens"), "", 0)
                            ));
                            lines.push(format!(
                                "Wait {}  Engine first {}",
                                number(queue_wait(row, sampled_at), " s", 1),
                                num(row.key("first_engine_token_s"), " s", 2)
                            ));
                        } else if s.detail && s.pane == "groups" {
                            lines.push(format!(
                                "Held {}  Read {}  Out {}",
                                num(row.key("held_tokens"), "", 0),
                                num(row.key("prompt_read"), "", 0),
                                num(row.key("generated"), "", 0)
                            ));
                            lines.push(format!(
                                "Elapsed {}  Rate {}",
                                num(row.key("elapsed_s"), " s", 1),
                                num(row.key("tok_s"), " tok/s", 1)
                            ));
                        }
                    }
                }
                if tiny {
                    lines.extend(optional);
                }
            }
            "hardware" => {
                if devices.is_empty() {
                    lines.push("Per-device sensors unavailable".to_owned());
                } else {
                    let index = s.selected.min(devices.len() - 1);
                    let row = &devices[index];
                    lines.push(format!("Device {}/{}", index + 1, devices.len()));
                    lines.push(device(row, width));
                    if s.detail {
                        lines.push(format!(
                            "Temp {}  Power {}",
                            num(row.key("temp"), " C", 0),
                            num(row.key("power"), " W", 0)
                        ));
                        lines.push(device_stage_line(&topology, row.key("index"), width));
                    }
                }
            }
            "engine" => {
                lines.push(batch_window(&work, width));
                lines.push(stage_in_flight(&work, width));
            }
            "logs" => {
                let activity = snapshot.key("activity");
                if !activity.is_true("available") {
                    lines.push("Request activity unavailable on this server".to_owned());
                } else {
                    let events = activity_rows(&snapshot, s.filter);
                    lines.push("Recent request activity (redacted)".to_owned());
                    if let Some(notice) = activity_continuity_notice(&snapshot) {
                        lines.push(notice);
                    }
                    if events.is_empty() {
                        lines.push("No request transitions retained".to_owned());
                    } else {
                        let keep = 1.max(height.saturating_sub(lines.len() + 1));
                        let skip = events.len().saturating_sub(keep);
                        lines.extend(events[skip..].iter().map(|row| activity_label(row, width)));
                    }
                }
            }
            _ => {
                if !tiny {
                    lines.push("More: strata status --json".to_owned());
                }
            }
        }
        if tiny {
            lines.truncate(height - 1);
            lines.push("More: strata status --json".to_owned());
        }
        return finish(lines);
    }
    lines.push(format!(
        "Model {}  {model_state}",
        safe_value(model.key("id"), 10.max(width.saturating_sub(30)))
    ));
    lines.push(format!(
        "In flight {}   Slots occupied {}/{}   Engine waiting {}   Pre-admit {}",
        num(work.key("active"), "", 0),
        num(work.key("occupied_slots"), "", 0),
        num(work.key("slots_effective"), "", 0),
        num(work.key("waiting"), "", 0),
        num(work.key("queued"), "", 0)
    ));
    if VIEWS[view] == "serving" && width >= 100 && height >= 24 && s.pane == "devices" && !s.detail
    {
        return wide_serving(
            lines,
            &snapshot,
            &ViewState {
                width,
                height,
                ..s.clone()
            },
        );
    }
    match VIEWS[view] {
        "overview" => {
            lines.extend([
                format!(
                    "Answer speed  {} [engine, {} window]",
                    num(rates.key("answer_tok_s"), " tok/s", 1),
                    num(rates.key("answer_window_s"), " s", 1)
                ),
                format!(
                    "Prompt reading {} [reported mean]",
                    num(rates.key("prefill_tok_s"), " tok/s", 1)
                ),
                format!(
                    "First engine token {} [last completed, since queue entry]",
                    first_engine(&recent)
                ),
                format!(
                    "Completed     {} [server lifetime]",
                    num(totals.key("requests"), "", 0)
                ),
                String::new(),
                "Hardware".to_owned(),
            ]);
            if devices.is_empty() {
                lines.push("Per-device readings unavailable".to_owned());
            } else {
                lines.extend(devices.iter().take(4).map(|d| device(d, width)));
            }
            lines.push(String::new());
            lines.push(
                "Recent requests (finished; identities unavailable in legacy telemetry)".to_owned(),
            );
            let room = 1.max(height.saturating_sub(lines.len() + 3));
            for (i, r) in recent.iter().take(room).enumerate() {
                lines.push(cropped(
                    &format!(
                        "#{} {} in {} out {} {}",
                        left(&(i + 1).to_string(), 3),
                        field(r.key("finish"), 13),
                        left(&num(r.key("prompt_tokens"), "", 0), 8),
                        left(&num(r.key("output_tokens"), "", 0), 8),
                        num(r.key("duration_s"), " s", 1)
                    ),
                    width,
                ));
            }
        }
        "serving" => {
            lines.extend([
                format!(
                    "Topology {}  Devices {}  Groups {}",
                    safe_value(topology.key("mode"), 80),
                    number(Some(devices.len() as f64), "", 0),
                    num(work.key("groups"), "", 0)
                ),
                format!(
                    "Slots requested {} / effective {}",
                    num(work.key("slots_requested"), "", 0),
                    num(work.key("slots_effective"), "", 0)
                ),
                format!(
                    "Admission {}/{}  Cap {}  Rejected {}",
                    num(work.key("admission_reserved"), "", 0),
                    num(work.key("admission_limit"), "", 0),
                    num(work.key("max_queue"), "", 0),
                    num(work.key("admission_rejected"), "", 0)
                ),
                format!(
                    "Wait limit {}  Timed out {}  Oldest {}",
                    num(work.key("queue_timeout_s"), "s", 1),
                    num(work.key("queue_timeouts"), "", 0),
                    num(work.key("oldest_queue_s"), "s", 1)
                ),
                format!(
                    "Disconnect cancels {}  Output {} [common sample]",
                    num(work.key("client_disconnect_cancels"), "", 0),
                    num(rates.key("aggregate_output_tok_s"), " tok/s", 1)
                ),
                batch_window(&work, width),
            ]);
            let has_stage = !work.list("stage_in_flight").is_empty()
                || !work.list("replica_stage_samples").is_empty();
            if has_stage {
                lines.push(stage_in_flight(&work, width));
            }
            let mut pane = s.pane.to_owned();
            pane[..1].make_ascii_uppercase();
            lines.push(format!(
                "Pane: {pane}   Tab switches Devices / Requests / Groups"
            ));
            if !s.detail && s.pane == "requests" {
                let at = lines.len() - 1;
                lines.insert(
                    at,
                    format!(
                        "First engine token {} [last completed, since queue entry]",
                        first_engine(&recent)
                    ),
                );
            }
            if work.list("stage_in_flight").is_empty() && !(s.detail && s.pane == "requests") {
                lines.push(String::new());
            }
            match s.pane {
                "requests" => {
                    let rows: Vec<&Value> = work
                        .list("requests")
                        .iter()
                        .filter(|r| live_match(r, s.filter))
                        .collect();
                    let reserve = if s.detail && !rows.is_empty() { 10 } else { 4 };
                    let capacity = 1.max(height.saturating_sub(lines.len() + reserve));
                    let start = window_start(rows.len(), s.selected, capacity);
                    lines.push(format!(
                        "Requests {}-{} of {}  (Up/Down scroll; wait is queue time)",
                        if rows.is_empty() { 0 } else { start + 1 },
                        (start + capacity).min(rows.len()),
                        rows.len()
                    ));
                    for (i, row) in rows.iter().enumerate().skip(start).take(capacity) {
                        let wait = queue_wait(row, sampled_at);
                        lines.push(cropped(
                            &format!(
                                "{}{} {}s{} g{} {} wait {} {}",
                                if i == s.selected { ">" } else { " " },
                                field(row.key("id"), 12),
                                replica_short(row),
                                left(&num(row.key("slot"), "", 0), 3),
                                left(&num(row.key("group"), "", 0), 3),
                                field(row.key("state"), 9),
                                left(&number(wait, " s", 1), 8),
                                request_work(row)
                            ),
                            width,
                        ));
                    }
                    if rows.is_empty() {
                        lines.push("Request correlation unavailable".to_owned());
                    } else if s.detail {
                        lines.extend(request_detail_lines(
                            rows[s.selected.min(rows.len() - 1)],
                            sampled_at,
                            width,
                        ));
                    }
                }
                "groups" => {
                    let rows = work.list("slots");
                    let capacity =
                        1.max(height.saturating_sub(lines.len() + if s.detail { 10 } else { 4 }));
                    let start = window_start(rows.len(), s.selected, capacity);
                    let scope = if topology.text("mode").unwrap_or("").starts_with("replicas") {
                        "replica / pipeline group"
                    } else {
                        "pipeline group"
                    };
                    lines.push(format!(
                        "Slot / {scope} {}-{} of {}  (occupancy is not rows/window)",
                        if rows.is_empty() { 0 } else { start + 1 },
                        (start + capacity).min(rows.len()),
                        rows.len()
                    ));
                    for (i, row) in rows.iter().enumerate().skip(start).take(capacity) {
                        lines.push(cropped(
                            &format!(
                                "{}{}slot {} group {} {} req {} in {} {} {}",
                                if i == s.selected { ">" } else { " " },
                                replica_short(row),
                                left(&num(row.key("slot"), "", 0), 3),
                                left(&num(row.key("group"), "", 0), 3),
                                field(row.key("state"), 11),
                                field(row.key("request_id"), 12),
                                left(&num(row.key("prompt_tokens"), "", 0), 7),
                                request_work(row),
                                num(row.key("tok_s"), " tok/s", 1)
                            ),
                            width,
                        ));
                    }
                    if rows.is_empty() {
                        lines.push("Slot detail unavailable".to_owned());
                    } else if s.detail {
                        lines.extend(slot_detail_lines(
                            &rows[s.selected.min(rows.len() - 1)],
                            width,
                        ));
                    }
                }
                _ => {
                    lines.push(
                        if topology.text("mode").unwrap_or("").starts_with("replicas") {
                            "Per-card sensors; each request stays within one replica"
                        } else if topology.is_true("resolved") {
                            "Per-card sensors; requests traverse all stages"
                        } else {
                            "Stage/layer mapping unavailable; groups are not GPU assignments"
                        }
                        .to_owned(),
                    );
                    if devices.is_empty() {
                        lines.push("Per-device readings unavailable".to_owned());
                    } else {
                        let capacity = 1.max(
                            height.saturating_sub(lines.len() + if s.detail { 11 } else { 4 }),
                        );
                        let (index, start, end) = row_window(devices.len(), s.selected, capacity);
                        lines.push(format!(
                            "Devices {}-{end} of {}  (Up/Down scroll; Enter detail)",
                            start + 1,
                            devices.len()
                        ));
                        for (i, row) in devices.iter().enumerate().take(end).skip(start) {
                            lines.push(cropped(
                                &format!(
                                    "{}{}",
                                    if i == index { "> " } else { "  " },
                                    device(row, width - 2)
                                ),
                                width,
                            ));
                        }
                        if s.detail {
                            lines.extend(device_detail(&devices[index], &topology, width));
                        }
                    }
                }
            }
        }
        "requests" => {
            let (active, done) = request_rows(&snapshot, s.filter, None);
            let rows: Vec<(&str, &Value)> = active
                .iter()
                .map(|r| ("LIVE", *r))
                .chain(done.iter().map(|r| ("DONE", *r)))
                .collect();
            let filter_note = if s.filter.is_empty() {
                String::new()
            } else {
                format!("   Filter: {}  (Esc clears)", safe(s.filter, 20))
            };
            lines.push(format!(
                "Live {}  /  recent {}   No prompt bodies{filter_note}",
                active.len(),
                done.len()
            ));
            lines.push(String::new());
            if rows.is_empty() {
                lines.push(no_requests_text(s.filter));
            } else {
                let index = s.selected.min(rows.len() - 1);
                let capacity =
                    1.max(height.saturating_sub(lines.len() + if s.detail { 10 } else { 4 }));
                let start = window_start(rows.len(), index, capacity);
                lines.push(format!(
                    "Requests {}-{} of {}  (Up/Down scroll; Enter detail)",
                    start + 1,
                    (start + capacity).min(rows.len()),
                    rows.len()
                ));
                for (i, (kind, row)) in rows.iter().enumerate().skip(start).take(capacity) {
                    let summary = if *kind == "LIVE" {
                        format!(
                            "{} {} s{} g{} in {} {}",
                            field(row.key("id"), 12),
                            field(row.key("state"), 11),
                            left(&num(row.key("slot"), "", 0), 3),
                            left(&num(row.key("group"), "", 0), 3),
                            left(&num(row.key("prompt_tokens"), "", 0), 7),
                            request_work(row)
                        )
                    } else {
                        let id = if row.key("id").is_null() {
                            Value::String(format!("#{}", i - active.len() + 1))
                        } else {
                            row.key("id").clone()
                        };
                        format!(
                            "{} {} in {} cached {} out {} {}",
                            field(&id, 12),
                            field(row.key("finish"), 11),
                            left(&num(row.key("prompt_tokens"), "", 0), 7),
                            left(&num(row.key("reused"), "", 0), 7),
                            left(&num(row.key("output_tokens"), "", 0), 7),
                            num(row.key("duration_s"), " s", 1)
                        )
                    };
                    lines.push(cropped(
                        &format!(
                            "{} {} {summary}",
                            if i == index { ">" } else { " " },
                            left(kind, 4)
                        ),
                        width,
                    ));
                }
                if s.detail {
                    let (kind, row) = rows[index];
                    lines.extend(if kind == "LIVE" {
                        request_detail_lines(row, sampled_at, width)
                    } else {
                        recent_detail_lines(row, width)
                    });
                }
            }
        }
        "engine" => {
            lines.extend([
                format!(
                    "Context capacity {}",
                    num(model.key("context"), " tokens", 0)
                ),
                format!("Batch groups {}", num(work.key("groups"), "", 0)),
                batch_window(&work, width),
            ]);
            let samples = work.list("replica_stage_samples");
            if !work.list("stage_in_flight").is_empty() || !samples.is_empty() {
                lines.push(stage_in_flight(&work, width));
            }
            lines.extend([
                format!(
                    "Answer rate {} [engine window]",
                    num(rates.key("answer_tok_s"), " tok/s", 1)
                ),
                format!(
                    "Prompt rate {} [engine reported]",
                    num(rates.key("prefill_tok_s"), " tok/s", 1)
                ),
                String::new(),
            ]);
            let plans = topology.list("replica_stages");
            if !plans.is_empty() {
                lines.push("Replica layers [engine log]; in-flight [host span]; groups are not GPU assignments".to_owned());
                for entry in plans {
                    let meta = samples
                        .iter()
                        .find(|row| row.key("replica") == entry.key("replica"));
                    if let Some(meta) = meta.filter(|m| !m.list("stage_in_flight").is_empty()) {
                        lines.push(cropped(
                            &format!(
                                "R{} host sample {} span, {} old",
                                shown(entry.key("replica")),
                                num(meta.key("stage_sample_span_s"), "s", 1),
                                num(meta.key("stage_sample_age_s"), "s", 1)
                            ),
                            width,
                        ));
                    }
                    if entry.list("stages").is_empty() {
                        lines.push(format!(
                            "R{} stage ranges unavailable",
                            shown(entry.key("replica"))
                        ));
                    }
                    for stage in entry.list("stages") {
                        let sample = meta
                            .map(|m| m.list("stage_in_flight"))
                            .unwrap_or_default()
                            .iter()
                            .find(|row| row.key("stage") == stage.key("stage"));
                        lines.push(cropped(
                            &format!(
                                "R{} Stage {}  Device {}  Layers {}-{}  In-flight {}",
                                shown(entry.key("replica")),
                                num(stage.key("stage"), "", 0),
                                num(stage.key("device_index"), "", 0),
                                num(stage.key("layer_start"), "", 0),
                                num(stage.key("layer_end"), "", 0),
                                sample.map_or_else(
                                    || "--".to_owned(),
                                    |row| num(row.key("percent"), "%", 0)
                                )
                            ),
                            width,
                        ));
                    }
                }
            } else if !topology.list("stages").is_empty() {
                lines.push(
                    "Layer allocation [engine start log]; stage in-flight [host scheduling]"
                        .to_owned(),
                );
                for stage in topology.list("stages") {
                    let sample = work
                        .list("stage_in_flight")
                        .iter()
                        .find(|row| row.key("stage") == stage.key("stage"));
                    lines.push(cropped(
                        &format!(
                            "Stage {}  Engine GPU {}  Device {}  Layers {}-{}  In-flight {}",
                            num(stage.key("stage"), "", 0),
                            num(stage.key("engine_ordinal"), "", 0),
                            num(stage.key("device_index"), "", 0),
                            num(stage.key("layer_start"), "", 0),
                            num(stage.key("layer_end"), "", 0),
                            sample.map_or_else(
                                || "--".to_owned(),
                                |row| num(row.key("percent"), "%", 0)
                            )
                        ),
                        width,
                    ));
                }
            } else {
                lines.push("Stage/layer mapping unavailable".to_owned());
            }
            let measured = !work.list("stage_in_flight").is_empty()
                || samples
                    .iter()
                    .any(|row| !row.list("stage_in_flight").is_empty());
            lines.push(
                if measured {
                    "In-flight includes host poll delay; GPU kernel occupancy unavailable"
                } else {
                    "Live stage in-flight and GPU kernel occupancy unavailable"
                }
                .to_owned(),
            );
        }
        "hardware" => {
            lines.push("Device sensors; missing measurements are shown as --".to_owned());
            lines.push(String::new());
            if devices.is_empty() {
                lines.push("No per-device sensor readings".to_owned());
            } else {
                let capacity =
                    1.max(height.saturating_sub(lines.len() + if s.detail { 10 } else { 6 }));
                let (index, start, end) = row_window(devices.len(), s.selected, capacity);
                lines.push(format!(
                    "Devices {}-{end} of {}  (Up/Down scroll; Enter detail)",
                    start + 1,
                    devices.len()
                ));
                for (i, row) in devices.iter().enumerate().take(end).skip(start) {
                    lines.push(cropped(
                        &format!(
                            "{}{}",
                            if i == index { "> " } else { "  " },
                            device(row, width - 2)
                        ),
                        width,
                    ));
                }
                if s.detail {
                    lines.extend(device_detail(&devices[index], &topology, width));
                }
            }
            let ram = snapshot.key("ram");
            lines.push(String::new());
            lines.push(format!(
                "RAM {} / {}",
                number(gib(ram.key("used")), " GiB", 1),
                number(gib(ram.key("total")), " GiB", 1)
            ));
        }
        _ => {
            let activity = snapshot.key("activity");
            lines.push("Recent request activity (redacted; no prompt or tool content)".to_owned());
            lines.push(String::new());
            if !activity.is_true("available") {
                lines.push("Request activity unavailable on this server".to_owned());
            } else {
                let events = activity_rows(&snapshot, s.filter);
                let last_seq = activity.int("last_seq");
                let retained = activity.list("events").len();
                let older = if last_seq.is_some_and(|l| l > retained as i64) {
                    " | older omitted"
                } else {
                    ""
                };
                lines.push(format!(
                    "Recent {}/{retained} retained | sequence {}{older}",
                    events.len(),
                    num(activity.key("last_seq"), "", 0)
                ));
                if let Some(notice) = activity_continuity_notice(&snapshot) {
                    lines.push(notice);
                }
                if events.is_empty() {
                    lines.push(
                        if s.filter.is_empty() {
                            "No request transitions retained"
                        } else {
                            "No matching request transitions"
                        }
                        .to_owned(),
                    );
                } else {
                    let capacity = 1.max(height.saturating_sub(lines.len() + 4));
                    let skip = events.len().saturating_sub(capacity);
                    lines.extend(events[skip..].iter().map(|row| activity_label(row, width)));
                }
            }
        }
    }
    if !s.detail {
        lines.push(String::new());
    }
    lines.push(format!(
        "Sample age {}   Source {}",
        number(age, " s", 1),
        safe_value(snapshot.key("source"), 80)
    ));
    lines.push(format!(
        "{} views  / filter  Space freeze  r refresh  t theme  ? help  q quit",
        nav::keys(s.connect)
    ));
    finish(lines)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Value {
        json!({
            "schema_version": 1, "source": "server-v1", "sampled_at": 1000.0,
            "instance": {"id": "i1", "state": "ready"},
            "model": {"id": "qwen", "loaded": true, "context": 32768},
            "work": {"active": 1, "occupied_slots": 1, "slots_effective": 2, "waiting": 0, "queued": 0, "groups": 1,
                     "slots": [{"slot": 0, "group": 0, "state": "decoding", "request_id": "r1"},
                               {"slot": 1, "group": 0, "state": "idle"}],
                     "requests": [{"id": "r1", "state": "decoding", "slot": 0, "group": 0, "generated": 12}],
                     "replica_batches": [], "replica_stage_samples": [], "stage_in_flight": []},
            "rates": {"answer_tok_s": 42.5, "answer_window_s": 2.0, "prefill_tok_s": 1234.5},
            "topology": {"mode": "single", "stages": [], "replica_stages": [], "replica_devices": []},
            "devices": [{"index": 0, "name": "NVIDIA GeForce RTX 5090", "mem_used": 8589934592u64, "mem_total": 34359738368u64,
                         "util": 87, "temp": 61, "power": 410, "pcie_gen": 5, "pcie_width": 16, "pcie_width_max": 16}],
            "recent": [{"id": "r0", "finish": "stop", "prompt_tokens": 1200, "output_tokens": 300, "duration_s": 4.2,
                        "first_engine_token_s": 0.123}],
            "totals": {"requests": 17},
            "activity": {"available": true, "last_seq": 2, "events": [
                {"seq": 1, "at": 1000, "request_id": "0123456789ab", "event": "queued", "outcome": null},
                {"seq": 2, "at": 1001, "request_id": "0123456789ab", "event": "finished", "outcome": "stop"}]},
            "quality": {"telemetry": "available"},
        })
    }

    #[test]
    fn the_status_overview_reads_like_before() {
        let text = render_view(&sample(), &ViewState::status(1001.0));
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines[0], "STRATA  Overview    [LIVE]");
        assert_eq!(
            lines[1],
            "[1 Overview]  2 Serving  3 Requests  4 Engine  5 Hardware  6 Logs"
        );
        assert_eq!(lines[3], "Model qwen  READY");
        assert_eq!(
            lines[4],
            "In flight 1   Slots occupied 1/2   Engine waiting 0   Pre-admit 0"
        );
        assert_eq!(lines[5], "Answer speed  42.5 tok/s [engine, 2.0 s window]");
        assert_eq!(lines[6], "Prompt reading 1,234.5 tok/s [reported mean]");
        assert_eq!(
            lines[7],
            "First engine token 0.123 s [last completed, since queue entry]"
        );
        assert_eq!(lines[8], "Completed     17 [server lifetime]");
        assert_eq!(
            lines[11],
            "GPU 0   RTX 5090             8.0/32.0 GiB        87%    61 C    410 W  Gen5 x16"
        );
        assert!(text.contains("#1   stop          in 1,200    out 300      4.2 s"));
        assert!(
            text.ends_with("1-6 views  / filter  Space freeze  r refresh  t theme  ? help  q quit")
        );
        assert!(text.lines().count() <= 24);
    }

    #[test]
    fn a_stale_sample_and_a_lost_connection_say_so() {
        assert!(
            render_view(&sample(), &ViewState::status(1010.0))
                .starts_with("STRATA  Overview    [STALE]")
        );
        let state = ViewState {
            state: Some("disconnected"),
            ..ViewState::status(1001.0)
        };
        let text = render_view(&sample(), &state);
        assert!(text.contains("[DISCONNECTED]"));
        assert!(text.contains("CONNECTION LOST"));
    }

    #[test]
    fn every_view_fits_its_window() {
        for view in 0..6 {
            for (width, height) in [(40, 10), (64, 18), (80, 24), (120, 40)] {
                for pane in ["devices", "requests", "groups"] {
                    let state = ViewState {
                        view,
                        width,
                        height,
                        pane,
                        detail: view % 2 == 0,
                        unicode: true,
                        state: Some("connected"),
                        ..ViewState::status(1001.0)
                    };
                    let text = render_view(&sample(), &state);
                    assert!(text.lines().count() <= height, "{view} {width}x{height}");
                    assert!(
                        text.lines().all(|l| display_width(l) <= width),
                        "{view} {width}x{height}\n{text}"
                    );
                }
            }
        }
    }

    #[test]
    fn logs_show_the_retained_transitions() {
        let state = ViewState {
            view: 5,
            ..ViewState::status(1001.0)
        };
        let text = render_view(&sample(), &state);
        assert!(text.contains("Recent 2/2 retained | sequence 2"), "{text}");
        assert!(text.contains("finished (stop)"));
    }

    #[test]
    fn a_card_row_names_the_card_and_shrinks_its_link_whole() {
        let gib = 1_073_741_824.0;
        let mut row = json!({"index": 1, "name": "NVIDIA GeForce RTX 3090", "mem_used": 21.4 * gib, "mem_total": 24.0 * gib,
                             "util": 71, "temp": 58, "power": 201});
        let line = device(&row, 100);
        assert!(
            line.contains("RTX 3090") && !line.contains("NVIDIA"),
            "{line}"
        );
        for (key, value) in [
            ("pcie_gen", 5),
            ("pcie_gen_max", 5),
            ("pcie_width", 8),
            ("pcie_width_max", 16),
        ] {
            row[key] = json!(value);
        }
        assert!(device(&row, 100).contains("Gen5 x8 of x16"));
        let narrow = device(&row, 80);
        assert!(
            narrow.contains("Gen5 x8") && !narrow.contains("of x16"),
            "{narrow}"
        );
        assert!(display_width(&narrow) <= 80, "{narrow}");
    }
}
