use std::collections::{HashMap, HashSet};

use serde_json::{Map, Value, json};

use crate::value::{Json, number, short};

/// The text fields of a telemetry row; every other field is a number.
const TEXT_FIELDS: [&str; 5] = ["id", "request_id", "state", "name", "finish"];

const ACTIVITY_EVENTS: [&str; 9] = [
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
const ACTIVITY_OUTCOMES: [&str; 6] = ["stop", "length", "cancel", "disconnect", "timeout", "error"];

/// A JSON integer within `range`, never a float or a boolean.
fn int_in(value: &Value, low: i64, high: i64) -> Option<i64> {
    value.as_i64().filter(|n| (low..=high).contains(n))
}

/// The effective slot set, only when its identities and states are sound.
pub fn complete_slots(work: &Value) -> Option<&Vec<Value>> {
    let slots = work.key("slots").as_array()?;
    let effective = work.int("slots_effective").filter(|n| *n > 0)?;
    if slots.len() as i64 != effective {
        return None;
    }
    let mut seen = HashSet::new();
    for row in slots {
        row.as_object()?;
        let index = int_in(row.key("slot"), 0, effective - 1)?;
        if !seen.insert(index)
            || !matches!(row.text("state"), Some("idle" | "reading" | "decoding"))
        {
            return None;
        }
    }
    Some(slots)
}

/// One card's own PCIe link as the Terminal words it ("Gen5 x8", "Gen5 x8 of x16"); "" when the server does not report it. The
/// generation is the current one, else the highest the card reaches. `gap` false leaves out the second width, `show_gen` false
/// leaves only the width.
pub fn card_link(row: &Value, gap: bool, show_gen: bool) -> String {
    if !row.is_object() {
        return String::new();
    }
    let Some(generation) = row.num("pcie_gen").or_else(|| row.num("pcie_gen_max")) else {
        return String::new();
    };
    let width = row.num("pcie_width").filter(|w| *w != 0.0);
    let cap = row.num("pcie_width_max").filter(|c| *c != 0.0);
    if !show_gen {
        return width.map_or_else(String::new, |w| format!("x{}", w.trunc() as i64));
    }
    let mut link = format!("Gen{}", generation.trunc() as i64);
    if let Some(w) = width {
        link.push_str(&format!(" x{}", w.trunc() as i64));
        if let Some(c) = cap.filter(|c| gap && *c > w) {
            link.push_str(&format!(" of x{}", c.trunc() as i64));
        }
    }
    link
}

/// Rows of `value` (at most `limit`) with only `fields`: text fields made safe, every other field a number or null.
fn rows(value: &Value, fields: &[&str], limit: usize) -> Vec<Value> {
    value
        .as_array()
        .map(|items| {
            items
                .iter()
                .take(limit)
                .filter(|item| item.is_object())
                .map(|item| {
                    let mut row = Map::new();
                    for field in fields {
                        let raw = item.key(field);
                        let kept = if TEXT_FIELDS.contains(field) {
                            short(raw, 120)
                        } else {
                            number(raw)
                        };
                        row.insert((*field).to_owned(), kept);
                    }
                    Value::Object(row)
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Card indices in their declared serving order, without duplicates.
fn selected_devices(value: &Value) -> Vec<i64> {
    let mut selected = Vec::new();
    for item in value
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or_default()
        .iter()
        .take(16)
    {
        if let Some(index) = int_in(item, 0, 65535).filter(|i| !selected.contains(i)) {
            selected.push(index);
        }
    }
    selected
}

/// A bounded, unambiguous card assignment per replica.
fn replica_devices(value: &Value) -> Vec<(i64, Vec<i64>)> {
    let mut out: Vec<(i64, Vec<i64>)> = Vec::new();
    let mut seen_devices = HashSet::new();
    for entry in value
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or_default()
        .iter()
        .take(16)
    {
        if !entry.is_object() {
            continue;
        }
        let Some(replica) = int_in(entry.key("replica"), 0, 15) else {
            continue;
        };
        let Some(raw) = entry.key("devices").as_array() else {
            continue;
        };
        let devices = selected_devices(entry.key("devices"));
        if out.iter().any(|(r, _)| *r == replica)
            || devices.is_empty()
            || devices.len() != raw.len()
            || devices.iter().any(|d| seen_devices.contains(d))
        {
            continue;
        }
        seen_devices.extend(devices.iter().copied());
        out.push((replica, devices));
    }
    out
}

/// A bounded, contiguous stage plan, or nothing.
fn stage_rows(value: &Value) -> Vec<Value> {
    let Some(items) = value
        .as_array()
        .filter(|items| (2..=16).contains(&items.len()))
    else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut next_layer = 0;
    for (i, row) in items.iter().enumerate() {
        if !row.is_object() {
            return Vec::new();
        }
        let (Some(stage), Some(first), Some(last), Some(ordinal)) = (
            row.int("stage"),
            row.int("layer_start"),
            row.int("layer_end"),
            row.int("engine_ordinal"),
        ) else {
            return Vec::new();
        };
        let device = row.key("device_index");
        let device_ok = device.is_null() || int_in(device, 0, 65535).is_some();
        if stage != i as i64
            || first != next_layer
            || last < first
            || last > 65535
            || !(0..=15).contains(&ordinal)
            || !device_ok
        {
            return Vec::new();
        }
        out.push(
            json!({"stage": stage, "layer_start": first, "layer_end": last,
                        "engine_ordinal": ordinal, "device_index": device.clone()}),
        );
        next_layer = last + 1;
    }
    out
}

/// Each replica's stage plan, with a card kept only when it is in that replica's configured set.
fn replica_stages(value: &Value, devices: &[(i64, Vec<i64>)]) -> Vec<Value> {
    let cards: HashMap<i64, &Vec<i64>> = devices.iter().map(|(r, d)| (*r, d)).collect();
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for raw in value
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or_default()
        .iter()
        .take(16)
    {
        if !raw.is_object() {
            continue;
        }
        let Some(replica) = int_in(raw.key("replica"), 0, 15) else {
            continue;
        };
        if !seen.insert(replica) {
            continue;
        }
        let mut stages = stage_rows(raw.key("stages"));
        for stage in &mut stages {
            let allowed = stage["device_index"]
                .as_i64()
                .is_some_and(|d| cards.get(&replica).is_some_and(|set| set.contains(&d)));
            if !allowed {
                stage["device_index"] = Value::Null;
            }
        }
        let resolved = !stages.is_empty() && stages.iter().all(|s| !s["device_index"].is_null());
        out.push(json!({"replica": replica, "stages": stages, "resolved": resolved}));
    }
    out
}

/// The server's fixed-shape, bounded request transitions.
fn activity(value: &Value) -> Value {
    let unavailable = json!({"available": false, "last_seq": null, "events": []});
    let Some(last_seq) = value.key("last_seq").as_i64().filter(|n| *n >= 0) else {
        return unavailable;
    };
    let Some(items) = value.key("events").as_array() else {
        return unavailable;
    };
    let mut events = Vec::new();
    let mut previous = 0;
    for row in &items[items.len().saturating_sub(32)..] {
        if !row.is_object() {
            continue;
        }
        let (Some(seq), Some(at), Some(request_id), Some(event)) = (
            row.int("seq"),
            row.num("at"),
            row.text("request_id"),
            row.text("event"),
        ) else {
            continue;
        };
        let id_ok = request_id.len() == 12
            && request_id
                .chars()
                .all(|c| matches!(c, '0'..='9' | 'a'..='f'));
        if seq <= previous
            || seq > last_seq
            || !(0.0..=4_102_444_800.0).contains(&at)
            || !id_ok
            || !ACTIVITY_EVENTS.contains(&event)
        {
            continue;
        }
        let outcome = row.key("outcome");
        if !outcome.is_null()
            && !outcome
                .as_str()
                .is_some_and(|o| ACTIVITY_OUTCOMES.contains(&o))
        {
            continue;
        }
        events.push(
            json!({"seq": seq, "at": row.key("at").clone(), "request_id": request_id,
                           "event": event, "outcome": outcome.clone()}),
        );
        previous = seq;
    }
    json!({"available": true, "last_seq": last_seq, "events": events})
}

/// A remote batch average, trusted only with bounded, consistent engine counts.
fn batch_sample(work: &Value) -> Option<Map<String, Value>> {
    let windows = work.int("batch_sample_windows")?;
    let rows = work.int("batch_sample_rows")?;
    let active = work.int("batch_sample_active_rows")?;
    let age = work.num("batch_sample_age_s")?;
    let span = work.num("batch_sample_span_s")?;
    let plausible = (1..=1_000_000_000).contains(&windows)
        && 1 <= active
        && active <= rows
        && rows <= windows * 8
        && (0.0..=86_400.0).contains(&age)
        && span > 0.0
        && span <= 86_400.0;
    if !plausible {
        return None;
    }
    let sample = json!({
        "effective_rows_window": rows as f64 / windows as f64,
        "batch_active_rows_window": active as f64 / windows as f64,
        "batch_sample_windows": windows, "batch_sample_rows": rows,
        "batch_sample_active_rows": active, "batch_sample_span_s": work.key("batch_sample_span_s").clone(),
        "batch_sample_age_s": work.key("batch_sample_age_s").clone(),
    });
    sample.as_object().cloned()
}

/// Separate bounded engine samples per replica, never combined.
fn replica_batches(value: &Value) -> Vec<Value> {
    per_replica(value, |raw, _| batch_sample(raw))
}

/// One bounded, consistent pipeline host-time sample.
fn stage_sample(work: &Value, known_stages: usize) -> Option<Map<String, Value>> {
    let elapsed = work
        .int("stage_sample_elapsed_us")
        .filter(|e| (1..=86_400_000_000).contains(e))?;
    let busy = work.key("stage_in_flight_us").as_array()?;
    work.num("stage_sample_age_s")
        .filter(|a| (0.0..=86_400.0).contains(a))?;
    if !(2..=16).contains(&busy.len()) || (known_stages != 0 && busy.len() != known_stages) {
        return None;
    }
    let mut stages = Vec::new();
    for (i, value) in busy.iter().enumerate() {
        let value = int_in(value, 0, elapsed)?;
        stages.push(
            json!({"stage": i, "percent": round(100.0 * value as f64 / elapsed as f64, 1),
                           "in_flight_ms": round(value as f64 / 1000.0, 3)}),
        );
    }
    let sample = json!({"stage_in_flight": stages,
                        "stage_sample_span_s": elapsed as f64 / 1_000_000.0,
                        "stage_sample_age_s": work.key("stage_sample_age_s").clone()});
    sample.as_object().cloned()
}

/// Child host-span samples, each checked against its own stage plan.
fn replica_stage_samples(value: &Value, plans: &[Value]) -> Vec<Value> {
    let counts: HashMap<i64, usize> = plans
        .iter()
        .filter_map(|row| Some((row["replica"].as_i64()?, row["stages"].as_array()?.len())))
        .collect();
    per_replica(value, |raw, replica| {
        stage_sample(raw, counts.get(&replica).copied().unwrap_or(0))
    })
}

/// One row per replica (the first of each, at most 16), with the fields `sample` accepts.
fn per_replica(
    value: &Value,
    sample: impl Fn(&Value, i64) -> Option<Map<String, Value>>,
) -> Vec<Value> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for raw in value
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or_default()
        .iter()
        .take(16)
    {
        if !raw.is_object() {
            continue;
        }
        let Some(replica) = int_in(raw.key("replica"), 0, 15) else {
            continue;
        };
        if !seen.insert(replica) {
            continue;
        }
        let mut row = Map::new();
        row.insert("replica".to_owned(), json!(replica));
        row.extend(sample(raw, replica).unwrap_or_default());
        out.push(Value::Object(row));
    }
    out
}

/// `value` rounded to `digits` decimals, half away from zero.
fn round(value: f64, digits: i32) -> f64 {
    let scale = 10f64.powi(digits);
    (value * scale).round() / scale
}

/// Only bounded, privacy-safe v1 fields from a server that may be remote.
pub fn sanitize(raw: &Value) -> Value {
    let instance = raw.key("instance");
    let model = raw.key("model");
    let work = raw.key("work");
    let rates = raw.key("rates");
    let topology = raw.key("topology");
    let ram = raw.key("ram");
    let quality = raw.key("quality");
    let totals = raw.key("totals");
    let activity = activity(raw.key("activity"));
    let mut stages = stage_rows(topology.key("stages"));
    let devices = replica_devices(topology.key("replica_devices"));
    let plans = replica_stages(topology.key("replica_stages"), &devices);
    let mut batch = batch_sample(work);
    let batches = replica_batches(work.key("replica_batches"));
    let replica_mode = topology.text("mode").unwrap_or("").starts_with("replicas")
        || !batches.is_empty()
        || !plans.is_empty();
    let replica_samples = if replica_mode {
        replica_stage_samples(work.key("replica_stage_samples"), &plans)
    } else {
        Vec::new()
    };
    if replica_mode {
        batch = None;
        stages.clear();
    }
    let stage = if replica_mode {
        None
    } else {
        stage_sample(work, stages.len())
    };
    let mut slots = rows(
        work.key("slots"),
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
    let mut requests = rows(
        work.key("requests"),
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
    for row in slots.iter_mut().chain(requests.iter_mut()) {
        if int_in(&row["replica"], 0, 15).is_none() {
            row["replica"] = Value::Null;
        }
    }
    let slot_work = json!({"slots": slots, "slots_effective": number(work.key("slots_effective"))});
    let occupied = complete_slots(&slot_work)
        .map(|rows| {
            json!(
                rows.iter()
                    .filter(|r| r.text("state") != Some("idle"))
                    .count()
            )
        })
        .unwrap_or(Value::Null);
    let placement = topology.key("resolved").as_bool() == Some(true)
        && !stages.is_empty()
        && stages.iter().all(|s| !s["device_index"].is_null());
    let instance_state = match instance.text("state") {
        Some(state @ ("ready" | "draining")) => json!(state),
        _ => Value::Null,
    };
    let mut model_out = json!({"id": short(model.key("id"), 120),
                               "loaded": model.key("loaded").as_bool(),
                               "context": number(model.key("context"))});
    if let Some(vision) = model.key("vision").as_bool() {
        model_out["vision"] = json!(vision);
    }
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
        work_out.insert(key.to_owned(), number(work.key(key)));
    }
    work_out.extend(batch.clone().unwrap_or_else(|| {
        [
            "effective_rows_window",
            "batch_active_rows_window",
            "batch_sample_windows",
            "batch_sample_rows",
            "batch_sample_active_rows",
            "batch_sample_span_s",
            "batch_sample_age_s",
        ]
        .into_iter()
        .map(|k| (k.to_owned(), Value::Null))
        .collect()
    }));
    work_out.extend(stage.clone().unwrap_or_else(|| {
        let empty =
            json!({"stage_in_flight": [], "stage_sample_span_s": null, "stage_sample_age_s": null});
        empty.as_object().cloned().unwrap_or_default()
    }));
    let replica_in_flight = replica_samples
        .iter()
        .any(|row| !row.list("stage_in_flight").is_empty());
    work_out.insert("occupied_slots".to_owned(), occupied);
    work_out.insert("replica_batches".to_owned(), json!(batches));
    work_out.insert("replica_stage_samples".to_owned(), json!(replica_samples));
    work_out.insert("slots".to_owned(), json!(slots));
    work_out.insert("requests".to_owned(), json!(requests));
    let mut rates_out = Map::new();
    for key in [
        "answer_tok_s",
        "answer_window_s",
        "prefill_tok_s",
        "output_tokens_server_counter",
    ] {
        rates_out.insert(key.to_owned(), number(rates.key(key)));
    }
    let mut totals_out = Map::new();
    for key in ["since", "requests", "prompt_tokens", "output_tokens"] {
        totals_out.insert(key.to_owned(), number(totals.key(key)));
    }
    let replica_devices: Vec<Value> = devices
        .iter()
        .map(|(replica, cards)| json!({"replica": replica, "devices": cards}))
        .collect();
    let has_stages = !stages.is_empty();
    json!({
        "schema_version": 1,
        "source": short(raw.key("source"), 120),
        "sampled_at": number(raw.key("sampled_at")),
        "instance": {"id": short(instance.key("id"), 64), "boot_time": number(instance.key("boot_time")),
                     "server": short(instance.key("server"), 120), "state": instance_state},
        "model": model_out,
        "work": work_out,
        "rates": rates_out,
        "topology": {"mode": short(topology.key("mode"), 120),
                     "configured_split": short(topology.key("configured_split"), 120),
                     "selected_devices": selected_devices(topology.key("selected_devices")),
                     "replica_devices": replica_devices, "replica_stages": plans,
                     "resolved": placement, "stages": stages,
                     "source": short(topology.key("source"), 40)},
        "devices": rows(raw.key("devices"),
                        &["index", "name", "mem_used", "mem_total", "util", "temp", "power", "power_limit",
                          "pcie_gen", "pcie_gen_max", "pcie_width", "pcie_width_max"], 16),
        "ram": {"used": number(ram.key("used")), "total": number(ram.key("total"))},
        "recent": rows(raw.key("recent"),
                       &["id", "time", "duration_s", "finish", "prompt_tokens", "reused", "output_tokens",
                         "prompt_ms", "decode_ms", "first_engine_token_s"], 50),
        "totals": totals_out,
        "activity": activity,
        "quality": {
            "request_correlation": short(quality.key("request_correlation"), 120),
            "per_device": short(quality.key("per_device"), 120),
            "telemetry": "available",
            "batch_window_rows": if batch.is_some() { "measured" } else { "unavailable" },
            "batch_window_source": if batch.is_some() { json!("engine_bstat") } else { Value::Null },
            "stage_in_flight": if stage.is_some() { "measured_host_span" } else { "unavailable" },
            "stage_in_flight_source": if stage.is_some() { json!("engine_pstat_host_span") } else { Value::Null },
            "replica_stage_in_flight": if replica_in_flight { "measured_host_span" } else { "unavailable" },
            "replica_stage_in_flight_source": if replica_in_flight { json!("engine_pstat_host_span") } else { Value::Null },
            "placement": if placement { "reported" } else if has_stages { "partial" } else { "unavailable" },
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slots(states: &[&str]) -> Value {
        Value::Array(
            states
                .iter()
                .enumerate()
                .map(|(i, s)| json!({"slot": i, "state": s}))
                .collect(),
        )
    }

    #[test]
    fn a_slot_set_is_complete_only_when_sound() {
        let work = json!({"slots": slots(&["idle", "reading"]), "slots_effective": 2});
        assert_eq!(complete_slots(&work).map(Vec::len), Some(2));
        for bad in [
            json!({"slots": slots(&["idle"]), "slots_effective": 2}),
            json!({"slots": slots(&["idle", "busy"]), "slots_effective": 2}),
            json!({"slots": [{"slot": 0, "state": "idle"}, {"slot": 0, "state": "idle"}], "slots_effective": 2}),
            json!({"slots": slots(&["idle"]), "slots_effective": 1.0}),
            json!({"slots": slots(&["idle"]), "slots_effective": true}),
            json!({"slots": [{"slot": true, "state": "idle"}], "slots_effective": 1}),
        ] {
            assert_eq!(complete_slots(&bad), None, "{bad}");
        }
    }

    #[test]
    fn a_link_names_the_cap_only_when_narrower() {
        let row = json!({"pcie_gen": 5, "pcie_width": 8, "pcie_width_max": 16});
        assert_eq!(card_link(&row, true, true), "Gen5 x8 of x16");
        assert_eq!(card_link(&row, false, true), "Gen5 x8");
        assert_eq!(card_link(&row, true, false), "x8");
        assert_eq!(card_link(&json!({"pcie_gen_max": 4.0}), true, true), "Gen4");
        assert_eq!(card_link(&json!({"pcie_width": 8}), true, true), "");
        assert_eq!(card_link(&json!(null), true, true), "");
    }

    #[test]
    fn untrusted_fields_are_bounded() {
        let raw = json!({
            "schema_version": 1, "source": "server-v1", "sampled_at": 100.5,
            "instance": {"id": "abc", "state": "weird", "boot_time": true},
            "model": {"id": "m", "loaded": "yes", "context": 32768, "vision": false},
            "work": {"slots_effective": 2, "active": 1,
                     "slots": [{"slot": 0, "state": "decoding", "replica": 99, "secret": 1},
                               {"slot": 1, "state": "idle"}],
                     "requests": [{"id": "r1", "state": "queued", "prompt": "never"}],
                     "batch_sample_windows": 10, "batch_sample_rows": 20, "batch_sample_active_rows": 15,
                     "batch_sample_span_s": 2.0, "batch_sample_age_s": 0.5,
                     "stage_sample_elapsed_us": 1000, "stage_in_flight_us": [500, 250], "stage_sample_age_s": 1},
            "topology": {"mode": "pipeline", "resolved": true,
                         "stages": [{"stage": 0, "layer_start": 0, "layer_end": 9, "engine_ordinal": 0, "device_index": 0},
                                    {"stage": 1, "layer_start": 10, "layer_end": 19, "engine_ordinal": 1, "device_index": 1}]},
            "activity": {"last_seq": 3, "events": [
                {"seq": 1, "at": 10, "request_id": "0123456789ab", "event": "queued"},
                {"seq": 1, "at": 11, "request_id": "0123456789ab", "event": "admitted"},
                {"seq": 2, "at": 12, "request_id": "bad", "event": "admitted"},
                {"seq": 3, "at": 13, "request_id": "0123456789ab", "event": "finished", "outcome": "stop"}]},
        });
        let clean = sanitize(&raw);
        assert_eq!(clean["instance"]["state"], Value::Null);
        assert_eq!(clean["instance"]["boot_time"], Value::Null);
        assert_eq!(clean["model"]["loaded"], Value::Null);
        assert_eq!(clean["model"]["vision"], false);
        assert_eq!(clean["work"]["occupied_slots"], 1);
        assert_eq!(clean["work"]["slots"][0]["replica"], Value::Null);
        assert!(clean["work"]["slots"][0].get("secret").is_none());
        assert!(clean["work"]["requests"][0].get("prompt").is_none());
        assert_eq!(clean["work"]["effective_rows_window"], 2.0);
        assert_eq!(clean["work"]["batch_active_rows_window"], 1.5);
        assert_eq!(clean["work"]["stage_in_flight"][0]["percent"], 50.0);
        assert_eq!(clean["work"]["stage_in_flight"][1]["in_flight_ms"], 0.25);
        assert_eq!(clean["topology"]["resolved"], true);
        assert_eq!(clean["quality"]["placement"], "reported");
        assert_eq!(clean["quality"]["batch_window_rows"], "measured");
        let seqs: Vec<i64> = clean["activity"]["events"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| e["seq"].as_i64().unwrap())
            .collect();
        assert_eq!(seqs, vec![1, 3]);
    }

    #[test]
    fn replica_mode_keeps_samples_apart() {
        let raw = json!({
            "topology": {"mode": "replicas x2",
                         "replica_devices": [{"replica": 0, "devices": [0]}, {"replica": 1, "devices": [1, 1]}],
                         "replica_stages": [{"replica": 0, "stages": [
                             {"stage": 0, "layer_start": 0, "layer_end": 4, "engine_ordinal": 0, "device_index": 0},
                             {"stage": 1, "layer_start": 5, "layer_end": 9, "engine_ordinal": 1, "device_index": 3}]}]},
            "work": {"batch_sample_windows": 1, "batch_sample_rows": 1, "batch_sample_active_rows": 1,
                     "batch_sample_span_s": 1, "batch_sample_age_s": 0,
                     "replica_batches": [{"replica": 0, "batch_sample_windows": 2, "batch_sample_rows": 4,
                                          "batch_sample_active_rows": 2, "batch_sample_span_s": 1, "batch_sample_age_s": 0},
                                         {"replica": 0}],
                     "replica_stage_samples": [{"replica": 0, "stage_sample_elapsed_us": 100,
                                                "stage_in_flight_us": [10, 20], "stage_sample_age_s": 0}]},
        });
        let clean = sanitize(&raw);
        assert_eq!(
            clean["topology"]["replica_devices"],
            json!([{"replica": 0, "devices": [0]}])
        );
        assert_eq!(
            clean["topology"]["replica_stages"][0]["stages"][1]["device_index"],
            Value::Null
        );
        assert_eq!(clean["topology"]["replica_stages"][0]["resolved"], false);
        assert_eq!(clean["work"]["effective_rows_window"], Value::Null);
        assert_eq!(
            clean["work"]["replica_batches"].as_array().unwrap().len(),
            1
        );
        assert_eq!(
            clean["work"]["replica_batches"][0]["effective_rows_window"],
            2.0
        );
        assert_eq!(
            clean["work"]["replica_stage_samples"][0]["stage_in_flight"][1]["percent"],
            20.0
        );
        assert_eq!(
            clean["quality"]["replica_stage_in_flight"],
            "measured_host_span"
        );
    }
}
