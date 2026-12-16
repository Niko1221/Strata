//! Bounded, read-only transport and normalization for Strata telemetry.
//!
//! This is the Rust side of `strata_cli/client.py`: the versioned `/v1/telemetry` endpoint is fetched without redirects
//! and with the same 2 MiB limit, then sanitized field by field so a remote server cannot put arbitrary data into the
//! monitor.  Older servers without `/v1/telemetry` (the status-only and legacy fallbacks) and the human renderer keep
//! the Python path.

use std::collections::{HashMap, HashSet};
use std::io::Read;
use std::time::Duration;

use serde_json::{json, Map, Value};

const MAX_BODY: usize = 2 * 1024 * 1024;

/// A snapshot failure that the caller may report, or a request to use the Python path for a server shape this port does
/// not handle yet (today: an older server without `/v1/telemetry`).
pub(crate) enum SnapshotError {
    Fallback,
    Failure { message: String, code: u8 },
}

fn failure(message: impl Into<String>, code: u8) -> SnapshotError {
    SnapshotError::Failure {
        message: message.into(),
        code,
    }
}

fn is_local(root: &str, prefix: &str) -> bool {
    let Ok(url) = url::Url::parse(&format!("{root}{prefix}")) else {
        return false;
    };
    matches!(
        url.host_str(),
        Some("localhost") | Some("127.0.0.1") | Some("::1")
    )
}

/// Fetch and sanitize `/v1/telemetry`.  `root` and `prefix` are already normalized by `connection::resolve_config`.
pub(crate) fn snapshot(
    root: &str,
    prefix: &str,
    credential: Option<&str>,
    timeout: f64,
) -> Result<Value, SnapshotError> {
    let mut builder = ureq::AgentBuilder::new()
        .redirects(0)
        .timeout_connect(Duration::from_secs_f64(timeout))
        .timeout_read(Duration::from_secs_f64(timeout))
        .timeout_write(Duration::from_secs_f64(timeout))
        .timeout(Duration::from_secs_f64(timeout));
    if is_local(root, prefix) {
        builder = builder.try_proxy_from_env(false);
    }
    let agent = builder.build();
    let url = format!("{root}{prefix}/v1/telemetry");
    let mut request = agent
        .get(&url)
        .set("Accept", "application/json")
        .set("User-Agent", "Strata-Terminal/0.1");
    if let Some(credential) = credential.filter(|value| !value.is_empty()) {
        request = request.set("Authorization", &format!("Bearer {credential}"));
    }
    let response = match request.call() {
        Ok(response) => response,
        Err(ureq::Error::Status(code, _)) if code == 404 => return Err(SnapshotError::Fallback),
        Err(ureq::Error::Status(code, _)) if code == 401 || code == 403 => {
            return Err(failure("telemetry authentication or permission failed", 4))
        }
        Err(ureq::Error::Status(code, _)) if (301..=308).contains(&code) => {
            return Err(failure(
                "telemetry endpoint redirected; use the final server root",
                3,
            ))
        }
        Err(ureq::Error::Status(code, _)) => {
            return Err(failure(format!("telemetry request failed: HTTP {code}"), 3))
        }
        Err(ureq::Error::Transport(error)) => {
            return Err(failure(format!("cannot reach Strata server: {error}"), 3))
        }
    };
    let status = response.status();
    if status == 404 {
        return Err(SnapshotError::Fallback);
    }
    if status == 401 || status == 403 {
        return Err(failure("telemetry authentication or permission failed", 4));
    }
    if (301..=308).contains(&status) {
        return Err(failure(
            "telemetry endpoint redirected; use the final server root",
            3,
        ));
    }
    if !(200..300).contains(&status) {
        return Err(failure(
            format!("telemetry request failed: HTTP {status}"),
            3,
        ));
    }
    let content_type = response.header("content-type").unwrap_or("");
    if !content_type.contains("application/json") {
        return Err(failure("server did not return JSON telemetry", 3));
    }
    let mut body = Vec::new();
    response
        .into_reader()
        .take((MAX_BODY + 1) as u64)
        .read_to_end(&mut body)
        .map_err(|error| failure(format!("cannot reach Strata server: {error}"), 3))?;
    if body.len() > MAX_BODY {
        return Err(failure("telemetry response exceeds the 2 MiB limit", 3));
    }
    let data: Value = serde_json::from_slice(&body)
        .map_err(|_| failure("server returned malformed JSON telemetry", 3))?;
    let Value::Object(data) = data else {
        return Err(failure(
            "server returned a non-object telemetry response",
            3,
        ));
    };
    let version_ok = matches!(data.get("schema_version"), Some(Value::Number(number)) if number.as_f64() == Some(1.0))
        || matches!(data.get("schema_version"), Some(Value::Bool(true)));
    if !version_ok {
        return Err(failure("incompatible telemetry schema version", 5));
    }
    Ok(sanitize_telemetry(&data))
}

fn value_number(value: Option<&Value>) -> Value {
    match value {
        Some(Value::Number(number)) => Value::Number(number.clone()),
        _ => Value::Null,
    }
}

fn value_int(value: Option<&Value>) -> Option<i64> {
    match value {
        Some(Value::Number(number)) => {
            if let Some(value) = number.as_i64() {
                Some(value)
            } else {
                number.as_u64().and_then(|value| i64::try_from(value).ok())
            }
        }
        _ => None,
    }
}

fn value_f64(value: Option<&Value>) -> Option<f64> {
    match value {
        Some(Value::Number(number)) => number.as_f64().filter(|value| value.is_finite()),
        _ => None,
    }
}

fn is_format_char(c: char) -> bool {
    matches!(
        c as u32,
        0x00AD
            | 0x0600..=0x0605
            | 0x061C
            | 0x06DD
            | 0x070F
            | 0x0890..=0x0891
            | 0x08E2
            | 0x180E
            | 0x200B..=0x200F
            | 0x202A..=0x202E
            | 0x2060..=0x206F
            | 0xFEFF
            | 0xFFF9..=0xFFFB
            | 0x110BD
            | 0x110CD
            | 0x13430..=0x1343F
            | 0x1BCA0..=0x1BCA3
            | 0x1D173..=0x1D17A
            | 0xE0001
            | 0xE0020..=0xE007F
    )
}

fn is_printable_char(c: char) -> bool {
    if c == ' ' {
        return true;
    }
    if c.is_control() || c.is_whitespace() || is_format_char(c) {
        return false;
    }
    let code = c as u32;
    !matches!(code, 0xE000..=0xF8FF | 0xF0000..=0xFFFFD | 0x100000..=0x10FFFD)
}

fn short(value: Option<&Value>, limit: usize) -> Value {
    match value {
        Some(Value::String(text)) => {
            let mut out = String::new();
            for c in text.chars() {
                if out.chars().count() >= limit {
                    break;
                }
                out.push(if is_printable_char(c) { c } else { ' ' });
            }
            Value::String(out)
        }
        _ => Value::Null,
    }
}

fn output_number<'a>(source: &Map<String, Value>, key: &str) -> Option<i64> {
    value_int(source.get(key))
}

fn number_field<'a>(source: &Map<String, Value>, key: &str) -> Value {
    value_number(source.get(key))
}

fn object_at<'a>(value: Option<&'a Value>) -> Option<&'a Map<String, Value>> {
    value.and_then(Value::as_object)
}

fn rows(value: Option<&Value>, fields: &[&str], limit: usize) -> Vec<Map<String, Value>> {
    let Some(Value::Array(items)) = value else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for item in items.iter().take(limit) {
        let Some(row) = item.as_object() else {
            continue;
        };
        let mut safe = Map::new();
        for field in fields {
            let value = if matches!(*field, "id" | "request_id" | "state" | "name" | "finish") {
                short(row.get(*field), 120)
            } else {
                value_number(row.get(*field))
            };
            safe.insert((*field).to_string(), value);
        }
        out.push(safe);
    }
    out
}

fn array_of_maps(maps: Vec<Map<String, Value>>) -> Value {
    Value::Array(maps.into_iter().map(Value::Object).collect())
}

fn selected_devices(value: Option<&Value>) -> Vec<i64> {
    let Some(Value::Array(items)) = value else {
        return Vec::new();
    };
    let mut selected = Vec::new();
    for item in items.iter().take(16) {
        let Some(index) = value_int(Some(item)) else {
            continue;
        };
        if (0..=65535).contains(&index) && !selected.contains(&index) {
            selected.push(index);
        }
    }
    selected
}

fn replica_devices(value: Option<&Value>) -> Vec<Map<String, Value>> {
    let Some(Value::Array(items)) = value else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut seen_replicas = HashSet::new();
    let mut seen_devices = HashSet::new();
    for item in items.iter().take(16) {
        let Some(entry) = item.as_object() else {
            continue;
        };
        let Some(replica) = value_int(entry.get("replica")) else {
            continue;
        };
        if !(0..=15).contains(&replica) || seen_replicas.contains(&replica) {
            continue;
        }
        let Some(raw) = entry.get("devices") else {
            continue;
        };
        let Some(raw_items) = raw.as_array() else {
            continue;
        };
        let devices = selected_devices(Some(raw));
        if devices.is_empty() || devices.len() != raw_items.len() {
            continue;
        }
        if devices.iter().any(|device| seen_devices.contains(device)) {
            continue;
        }
        let mut row = Map::new();
        row.insert("replica".to_string(), json!(replica));
        row.insert(
            "devices".to_string(),
            Value::Array(devices.iter().map(|device| json!(device)).collect()),
        );
        out.push(row);
        seen_replicas.insert(replica);
        seen_devices.extend(devices);
    }
    out
}

fn stage_rows(value: Option<&Value>) -> Vec<Map<String, Value>> {
    let Some(Value::Array(items)) = value else {
        return Vec::new();
    };
    if items.len() < 2 || items.len() > 16 {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut next_layer = 0i64;
    for (index, item) in items.iter().enumerate() {
        let Some(row) = item.as_object() else {
            return Vec::new();
        };
        let Some(stage) = value_int(row.get("stage")) else {
            return Vec::new();
        };
        let Some(first) = value_int(row.get("layer_start")) else {
            return Vec::new();
        };
        let Some(last) = value_int(row.get("layer_end")) else {
            return Vec::new();
        };
        let Some(ordinal) = value_int(row.get("engine_ordinal")) else {
            return Vec::new();
        };
        let device = match row.get("device_index") {
            None | Some(Value::Null) => None,
            Some(value) => match value_int(Some(value)) {
                Some(device) => Some(device),
                None => return Vec::new(),
            },
        };
        if stage != index as i64
            || first != next_layer
            || last < first
            || last > 65535
            || !(0..=15).contains(&ordinal)
        {
            return Vec::new();
        }
        if let Some(device) = device {
            if !(0..=65535).contains(&device) {
                return Vec::new();
            }
        }
        let mut safe = Map::new();
        safe.insert("stage".to_string(), json!(stage));
        safe.insert("layer_start".to_string(), json!(first));
        safe.insert("layer_end".to_string(), json!(last));
        safe.insert("engine_ordinal".to_string(), json!(ordinal));
        safe.insert(
            "device_index".to_string(),
            device.map(|value| json!(value)).unwrap_or(Value::Null),
        );
        out.push(safe);
        next_layer = last + 1;
    }
    out
}

fn replica_stages(
    value: Option<&Value>,
    devices: &[Map<String, Value>],
) -> Vec<Map<String, Value>> {
    let mut cards: HashMap<i64, HashSet<i64>> = HashMap::new();
    for device in devices {
        let Some(replica) = value_int(device.get("replica")) else {
            continue;
        };
        let Some(raw) = device.get("devices").and_then(Value::as_array) else {
            continue;
        };
        cards.insert(
            replica,
            raw.iter()
                .filter_map(|item| value_int(Some(item)))
                .collect(),
        );
    }
    let Some(Value::Array(items)) = value else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for item in items.iter().take(16) {
        let Some(raw) = item.as_object() else {
            continue;
        };
        let Some(replica) = value_int(raw.get("replica")) else {
            continue;
        };
        if !(0..=15).contains(&replica) || seen.contains(&replica) {
            continue;
        }
        seen.insert(replica);
        let allowed = cards.get(&replica).cloned().unwrap_or_default();
        let stages = stage_rows(raw.get("stages"));
        let mut safe_stages = Vec::new();
        for mut stage in stages {
            let device = value_int(stage.get("device_index"));
            if !device.is_some_and(|device| allowed.contains(&device)) {
                stage.insert("device_index".to_string(), Value::Null);
            }
            safe_stages.push(stage);
        }
        let resolved = !safe_stages.is_empty()
            && safe_stages.iter().all(|stage| {
                stage
                    .get("device_index")
                    .is_some_and(|value| !value.is_null())
            });
        let mut row = Map::new();
        row.insert("replica".to_string(), json!(replica));
        row.insert("stages".to_string(), array_of_maps(safe_stages));
        row.insert("resolved".to_string(), Value::Bool(resolved));
        out.push(row);
    }
    out
}

const ACTIVITY_EVENTS: &[&str] = &[
    "queued",
    "admitted",
    "reading",
    "first_token",
    "finished",
    "cancelled",
    "disconnected",
    "timeout",
    "error",
];
const ACTIVITY_OUTCOMES: &[&str] = &["stop", "length", "cancel", "disconnect", "timeout", "error"];

fn is_hex12(value: &str) -> bool {
    value.len() == 12
        && value
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
}

fn absent_activity() -> Value {
    json!({"available": false, "last_seq": null, "events": []})
}

fn activity(value: Option<&Value>) -> Value {
    let Some(Value::Object(source)) = value else {
        return absent_activity();
    };
    let Some(last_seq) = value_int(source.get("last_seq")) else {
        return absent_activity();
    };
    if last_seq < 0 {
        return absent_activity();
    }
    let Some(Value::Array(items)) = source.get("events") else {
        return absent_activity();
    };
    let start = items.len().saturating_sub(32);
    let mut events = Vec::new();
    let mut previous = 0i64;
    for item in &items[start..] {
        let Some(row) = item.as_object() else {
            continue;
        };
        let Some(seq) = value_int(row.get("seq")) else {
            continue;
        };
        let Some(at) = row.get("at") else {
            continue;
        };
        let Some(at_value) = value_f64(Some(at)) else {
            continue;
        };
        let Some(request_id) = row.get("request_id").and_then(Value::as_str) else {
            continue;
        };
        let Some(event) = row.get("event").and_then(Value::as_str) else {
            continue;
        };
        if seq <= previous
            || seq > last_seq
            || at_value < 0.0
            || at_value > 4_102_444_800.0
            || !is_hex12(request_id)
            || !ACTIVITY_EVENTS.contains(&event)
        {
            continue;
        }
        let outcome = row.get("outcome").cloned().unwrap_or(Value::Null);
        if !outcome.is_null() {
            let Some(name) = outcome.as_str() else {
                continue;
            };
            if !ACTIVITY_OUTCOMES.contains(&name) {
                continue;
            }
        }
        let mut safe = Map::new();
        safe.insert("seq".to_string(), json!(seq));
        safe.insert("at".to_string(), at.clone());
        safe.insert("request_id".to_string(), json!(request_id));
        safe.insert("event".to_string(), json!(event));
        safe.insert("outcome".to_string(), outcome);
        events.push(Value::Object(safe));
        previous = seq;
    }
    json!({"available": true, "last_seq": last_seq, "events": events})
}

fn batch_sample(source: &Map<String, Value>) -> Option<Map<String, Value>> {
    let windows = output_number(source, "batch_sample_windows")?;
    let rows = output_number(source, "batch_sample_rows")?;
    let active = output_number(source, "batch_sample_active_rows")?;
    let age = value_f64(source.get("batch_sample_age_s"))?;
    let span = value_f64(source.get("batch_sample_span_s"))?;
    if !(1..=1_000_000_000).contains(&windows)
        || active < 1
        || active > rows
        || rows < 1
        || rows > windows * 8
        || !(0.0..=86_400.0).contains(&age)
        || !(span > 0.0 && span <= 86_400.0)
    {
        return None;
    }
    let mut out = Map::new();
    out.insert(
        "effective_rows_window".to_string(),
        Value::from(rows as f64 / windows as f64),
    );
    out.insert(
        "batch_active_rows_window".to_string(),
        Value::from(active as f64 / windows as f64),
    );
    out.insert("batch_sample_windows".to_string(), json!(windows));
    out.insert("batch_sample_rows".to_string(), json!(rows));
    out.insert("batch_sample_active_rows".to_string(), json!(active));
    out.insert(
        "batch_sample_span_s".to_string(),
        source
            .get("batch_sample_span_s")
            .cloned()
            .unwrap_or(Value::Null),
    );
    out.insert(
        "batch_sample_age_s".to_string(),
        source
            .get("batch_sample_age_s")
            .cloned()
            .unwrap_or(Value::Null),
    );
    Some(out)
}

fn replica_batches(value: Option<&Value>) -> Vec<Map<String, Value>> {
    let Some(Value::Array(items)) = value else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for item in items.iter().take(16) {
        let Some(raw) = item.as_object() else {
            continue;
        };
        let Some(replica) = value_int(raw.get("replica")) else {
            continue;
        };
        if !(0..=15).contains(&replica) || seen.contains(&replica) {
            continue;
        }
        seen.insert(replica);
        let mut row = Map::new();
        row.insert("replica".to_string(), json!(replica));
        if let Some(batch) = batch_sample(raw) {
            for (key, value) in batch {
                row.insert(key, value);
            }
        }
        out.push(row);
    }
    out
}

fn round_to(value: f64, places: usize) -> f64 {
    let text = format!("{value:.places$}");
    text.parse().unwrap_or(value)
}

fn stage_sample(source: &Map<String, Value>, known_stages: usize) -> Option<Map<String, Value>> {
    let elapsed = output_number(source, "stage_sample_elapsed_us")?;
    let Some(Value::Array(busy)) = source.get("stage_in_flight_us") else {
        return None;
    };
    let age = value_f64(source.get("stage_sample_age_s"))?;
    if !(1..=86_400_000_000).contains(&elapsed)
        || busy.len() < 2
        || busy.len() > 16
        || (known_stages > 0 && busy.len() != known_stages)
        || !(0.0..=86_400.0).contains(&age)
    {
        return None;
    }
    let mut samples = Vec::new();
    for (index, item) in busy.iter().enumerate() {
        let value = value_int(Some(item))?;
        if value < 0 || value > elapsed {
            return None;
        }
        let percent = round_to(100.0 * value as f64 / elapsed as f64, 1);
        let in_flight_ms = round_to(value as f64 / 1000.0, 3);
        samples.push(json!({"stage": index, "percent": percent, "in_flight_ms": in_flight_ms}));
    }
    let mut out = Map::new();
    out.insert("stage_in_flight".to_string(), Value::Array(samples));
    out.insert(
        "stage_sample_span_s".to_string(),
        Value::from(elapsed as f64 / 1_000_000.0),
    );
    out.insert(
        "stage_sample_age_s".to_string(),
        source
            .get("stage_sample_age_s")
            .cloned()
            .unwrap_or(Value::Null),
    );
    Some(out)
}

fn replica_stage_samples(
    value: Option<&Value>,
    replica_stages: &[Map<String, Value>],
) -> Vec<Map<String, Value>> {
    let Some(Value::Array(items)) = value else {
        return Vec::new();
    };
    let counts: HashMap<i64, usize> = replica_stages
        .iter()
        .filter_map(|row| {
            let replica = value_int(row.get("replica"))?;
            let count = row
                .get("stages")
                .and_then(Value::as_array)
                .map(|s| s.len())?;
            Some((replica, count))
        })
        .collect();
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for item in items.iter().take(16) {
        let Some(raw) = item.as_object() else {
            continue;
        };
        let Some(replica) = value_int(raw.get("replica")) else {
            continue;
        };
        if !(0..=15).contains(&replica) || seen.contains(&replica) {
            continue;
        }
        seen.insert(replica);
        let mut row = Map::new();
        row.insert("replica".to_string(), json!(replica));
        if let Some(sample) = stage_sample(raw, counts.get(&replica).copied().unwrap_or(0)) {
            for (key, value) in sample {
                row.insert(key, value);
            }
        }
        out.push(row);
    }
    out
}

fn complete_slots(slots: &[Map<String, Value>], effective: Option<&Value>) -> bool {
    let Some(effective) = value_int(effective) else {
        return false;
    };
    if effective <= 0 || slots.len() as i64 != effective {
        return false;
    }
    let mut seen = HashSet::new();
    for row in slots {
        let Some(index) = value_int(row.get("slot")) else {
            return false;
        };
        let Some(state) = row.get("state").and_then(Value::as_str) else {
            return false;
        };
        if !(0..effective).contains(&index)
            || seen.contains(&index)
            || !matches!(state, "idle" | "reading" | "decoding")
        {
            return false;
        }
        seen.insert(index);
    }
    true
}

fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(value) => *value,
        Value::Number(number) => number.as_f64().unwrap_or(0.0) != 0.0,
        Value::String(value) => !value.is_empty(),
        Value::Array(value) => !value.is_empty(),
        Value::Object(value) => !value.is_empty(),
    }
}

/// The Python sanitize_telemetry, field for field: only fixed, bounded, privacy-safe fields of the server's snapshot
/// reach the monitor.
fn sanitize_telemetry(raw: &Map<String, Value>) -> Value {
    let instance = object_at(raw.get("instance"));
    let model = object_at(raw.get("model"));
    let work = object_at(raw.get("work"));
    let rates = object_at(raw.get("rates"));
    let topology = object_at(raw.get("topology"));
    let ram = object_at(raw.get("ram"));
    let quality = object_at(raw.get("quality"));
    let totals = object_at(raw.get("totals"));

    let mut safe_slots = rows(
        work.and_then(|source| source.get("slots")),
        &[
            "slot",
            "group",
            "replica",
            "request_id",
            "state",
            "held_tokens",
            "prompt_tokens",
            "prompt_read",
            "generated",
            "elapsed_s",
            "tok_s",
        ],
        64,
    );
    for row in &mut safe_slots {
        let replica = row.get("replica").cloned().unwrap_or(Value::Null);
        let safe = match value_int(Some(&replica)) {
            Some(value) if (0..=15).contains(&value) => json!(value),
            _ => Value::Null,
        };
        row.insert("replica".to_string(), safe);
    }
    let mut safe_requests = rows(
        work.and_then(|source| source.get("requests")),
        &[
            "id",
            "state",
            "queued_at",
            "admitted_at",
            "slot",
            "group",
            "replica",
            "prompt_tokens",
            "prompt_read",
            "generated",
            "first_engine_token_s",
        ],
        50,
    );
    for row in &mut safe_requests {
        let replica = row.get("replica").cloned().unwrap_or(Value::Null);
        let safe = match value_int(Some(&replica)) {
            Some(value) if (0..=15).contains(&value) => json!(value),
            _ => Value::Null,
        };
        row.insert("replica".to_string(), safe);
    }

    let slots_effective = work.and_then(|source| source.get("slots_effective"));
    let reported = complete_slots(&safe_slots, slots_effective);
    let occupied_slots = reported.then(|| {
        safe_slots
            .iter()
            .filter(|row| row.get("state").and_then(Value::as_str) != Some("idle"))
            .count() as i64
    });

    let stages = stage_rows(topology.and_then(|source| source.get("stages")));
    let replica_devices =
        replica_devices(topology.and_then(|source| source.get("replica_devices")));
    let replica_stages = replica_stages(
        topology.and_then(|source| source.get("replica_stages")),
        &replica_devices,
    );
    let replica_batches = replica_batches(work.and_then(|source| source.get("replica_batches")));
    let mode_is_replicas = topology
        .and_then(|source| source.get("mode"))
        .and_then(Value::as_str)
        .is_some_and(|mode| mode.starts_with("replicas"));
    let replica_mode =
        mode_is_replicas || !replica_batches.is_empty() || !replica_stages.is_empty();
    let batch = if replica_mode {
        None
    } else {
        work.and_then(batch_sample)
    };
    let stages = if replica_mode { Vec::new() } else { stages };
    let replica_stage_samples = if replica_mode {
        replica_stage_samples(
            work.and_then(|source| source.get("replica_stage_samples")),
            &replica_stages,
        )
    } else {
        Vec::new()
    };
    let stage_sample = if replica_mode {
        None
    } else {
        work.and_then(|source| stage_sample(source, stages.len()))
    };
    let placement_resolved = topology
        .and_then(|source| source.get("resolved"))
        .is_some_and(|value| matches!(value, Value::Bool(true)))
        && !stages.is_empty()
        && stages.iter().all(|stage| {
            stage
                .get("device_index")
                .is_some_and(|value| !value.is_null())
        });

    let mut work_out = Map::new();
    for key in [
        "slots_requested",
        "slots_effective",
        "active",
        "queued",
        "waiting",
        "outside_slots",
        "groups",
        "requests_omitted",
        "max_queue",
        "admission_limit",
        "admission_reserved",
        "admission_rejected",
        "oldest_queue_s",
        "queue_timeout_s",
        "queue_timeouts",
        "client_disconnect_cancels",
    ] {
        work_out.insert(
            key.to_string(),
            work.map(|source| number_field(source, key))
                .unwrap_or(Value::Null),
        );
    }
    if let Some(batch) = &batch {
        for (key, value) in batch {
            work_out.insert(key.clone(), value.clone());
        }
    } else {
        for key in [
            "effective_rows_window",
            "batch_active_rows_window",
            "batch_sample_windows",
            "batch_sample_rows",
            "batch_sample_active_rows",
            "batch_sample_span_s",
            "batch_sample_age_s",
        ] {
            work_out.insert(key.to_string(), Value::Null);
        }
    }
    if let Some(sample) = &stage_sample {
        for (key, value) in sample {
            work_out.insert(key.clone(), value.clone());
        }
    } else {
        work_out.insert("stage_in_flight".to_string(), json!([]));
        work_out.insert("stage_sample_span_s".to_string(), Value::Null);
        work_out.insert("stage_sample_age_s".to_string(), Value::Null);
    }
    work_out.insert(
        "occupied_slots".to_string(),
        occupied_slots
            .map(|value| json!(value))
            .unwrap_or(Value::Null),
    );
    work_out.insert(
        "replica_batches".to_string(),
        array_of_maps(replica_batches),
    );
    work_out.insert(
        "replica_stage_samples".to_string(),
        array_of_maps(replica_stage_samples.clone()),
    );
    work_out.insert("slots".to_string(), array_of_maps(safe_slots));
    work_out.insert("requests".to_string(), array_of_maps(safe_requests));

    let mut model_out = Map::new();
    model_out.insert(
        "id".to_string(),
        short(model.and_then(|source| source.get("id")), 120),
    );
    model_out.insert(
        "loaded".to_string(),
        model
            .and_then(|source| source.get("loaded"))
            .filter(|value| value.is_boolean())
            .cloned()
            .unwrap_or(Value::Null),
    );
    model_out.insert(
        "context".to_string(),
        value_number(model.and_then(|source| source.get("context"))),
    );
    if let Some(vision) = model
        .and_then(|source| source.get("vision"))
        .filter(|value| value.is_boolean())
    {
        model_out.insert("vision".to_string(), vision.clone());
    }

    let state = instance
        .and_then(|source| source.get("state"))
        .and_then(Value::as_str)
        .filter(|state| matches!(*state, "ready" | "draining"));
    let instance_out = json!({
        "id": short(instance.and_then(|source| source.get("id")), 64),
        "boot_time": value_number(instance.and_then(|source| source.get("boot_time"))),
        "server": short(instance.and_then(|source| source.get("server")), 120),
        "state": state,
    });

    let rates_out = json!({
        "answer_tok_s": value_number(rates.and_then(|source| source.get("answer_tok_s"))),
        "answer_window_s": value_number(rates.and_then(|source| source.get("answer_window_s"))),
        "prefill_tok_s": value_number(rates.and_then(|source| source.get("prefill_tok_s"))),
        "output_tokens_server_counter": value_number(rates.and_then(|source| source.get("output_tokens_server_counter"))),
    });

    let topology_out = json!({
        "mode": short(topology.and_then(|source| source.get("mode")), 120),
        "configured_split": short(topology.and_then(|source| source.get("configured_split")), 120),
        "selected_devices": Value::Array(selected_devices(topology.and_then(|source| source.get("selected_devices"))).iter().map(|value| json!(value)).collect()),
        "replica_devices": array_of_maps(replica_devices),
        "replica_stages": array_of_maps(replica_stages),
        "resolved": Value::Bool(placement_resolved),
        "stages": array_of_maps(stages.clone()),
        "source": short(topology.and_then(|source| source.get("source")), 40),
    });

    let devices = rows(
        raw.get("devices"),
        &[
            "index",
            "name",
            "mem_used",
            "mem_total",
            "util",
            "temp",
            "power",
            "power_limit",
            "pcie_gen",
            "pcie_gen_max",
            "pcie_width",
            "pcie_width_max",
        ],
        16,
    );
    let ram_out = json!({
        "used": value_number(ram.and_then(|source| source.get("used"))),
        "total": value_number(ram.and_then(|source| source.get("total"))),
    });
    let recent = rows(
        raw.get("recent"),
        &[
            "id",
            "time",
            "duration_s",
            "finish",
            "prompt_tokens",
            "reused",
            "output_tokens",
            "prompt_ms",
            "decode_ms",
            "first_engine_token_s",
        ],
        50,
    );
    let totals_out = json!({
        "since": value_number(totals.and_then(|source| source.get("since"))),
        "requests": value_number(totals.and_then(|source| source.get("requests"))),
        "prompt_tokens": value_number(totals.and_then(|source| source.get("prompt_tokens"))),
        "output_tokens": value_number(totals.and_then(|source| source.get("output_tokens"))),
    });
    let replica_stage_in_flight = replica_stage_samples
        .iter()
        .any(|row| row.get("stage_in_flight").is_some_and(truthy));
    let placement = if placement_resolved {
        "reported"
    } else if !stages.is_empty() {
        "partial"
    } else {
        "unavailable"
    };
    let quality_out = json!({
        "request_correlation": short(quality.and_then(|source| source.get("request_correlation")), 120),
        "per_device": short(quality.and_then(|source| source.get("per_device")), 120),
        "telemetry": if raw.get("source").and_then(Value::as_str) == Some("status-only") { "unavailable" } else { "available" },
        "batch_window_rows": if batch.is_some() { "measured" } else { "unavailable" },
        "batch_window_source": if batch.is_some() { Value::String("engine_bstat".to_string()) } else { Value::Null },
        "stage_in_flight": if stage_sample.is_some() { "measured_host_span" } else { "unavailable" },
        "stage_in_flight_source": if stage_sample.is_some() { Value::String("engine_pstat_host_span".to_string()) } else { Value::Null },
        "replica_stage_in_flight": if replica_stage_in_flight { "measured_host_span" } else { "unavailable" },
        "replica_stage_in_flight_source": if replica_stage_in_flight { Value::String("engine_pstat_host_span".to_string()) } else { Value::Null },
        "placement": placement,
    });

    json!({
        "schema_version": 1,
        "source": short(raw.get("source"), 120),
        "sampled_at": value_number(raw.get("sampled_at")),
        "instance": instance_out,
        "model": Value::Object(model_out),
        "work": Value::Object(work_out),
        "rates": rates_out,
        "topology": topology_out,
        "devices": array_of_maps(devices),
        "ram": ram_out,
        "recent": array_of_maps(recent),
        "totals": totals_out,
        "activity": activity(raw.get("activity")),
        "quality": quality_out,
    })
}
