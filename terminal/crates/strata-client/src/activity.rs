use serde_json::{Map, Value, json};

use crate::error::ClientError;
use crate::value::Json;

/// New transitions and explicit sequence gaps in one sanitized snapshot, after `cursor` of instance `instance_id`; with the
/// snapshot's instance ID and latest sequence number.
pub fn activity_delta(
    snapshot: &Value,
    instance_id: Option<&str>,
    cursor: Option<i64>,
) -> Result<(Vec<Value>, String, i64), ClientError> {
    let current_id = snapshot
        .key("instance")
        .text("id")
        .filter(|id| !id.is_empty());
    let activity = snapshot.key("activity");
    let (Some(current_id), true) = (current_id, activity.is_true("available")) else {
        return Err(ClientError::new(
            "request activity is unavailable on this server",
            5,
        ));
    };
    let Some(latest) = activity.int("last_seq") else {
        return Err(ClientError::new("invalid request activity sequence", 5));
    };
    let changed = instance_id.is_some_and(|id| id != current_id);
    let cursor = if changed { None } else { cursor };
    if cursor.is_some_and(|c| latest < c) {
        return Err(ClientError::new(
            "request activity sequence moved backwards without an instance change",
            5,
        ));
    }
    let mut out = Vec::new();
    if changed {
        out.push(
            json!({"type": "instance_change", "from_instance_id": instance_id,
                        "instance_id": current_id}),
        );
    }
    let mut next = cursor.map_or(1, |c| c + 1);
    for row in activity.list("events") {
        let Some(seq) = row.int("seq") else {
            continue;
        };
        if seq < next {
            continue;
        }
        if seq > next {
            out.push(json!({"type": "gap", "instance_id": current_id, "from_seq": next, "to_seq": seq - 1}));
        }
        let mut record = Map::new();
        record.insert("type".to_owned(), json!("activity"));
        record.insert("instance_id".to_owned(), json!(current_id));
        if let Some(fields) = row.as_object() {
            record.extend(fields.clone());
        }
        out.push(Value::Object(record));
        next = seq + 1;
    }
    if latest >= next {
        out.push(
            json!({"type": "gap", "instance_id": current_id, "from_seq": next, "to_seq": latest}),
        );
    }
    Ok((out, current_id.to_owned(), latest))
}

/// The gaps one monitor saw in the activity feed, without keeping request history.
#[derive(Debug, Default, Clone)]
pub struct ActivityContinuity {
    instance_id: Option<String>,
    cursor: Option<i64>,
    gap: Option<(i64, i64)>,
    restarted: bool,
    regressed: bool,
}

impl ActivityContinuity {
    /// Takes in one snapshot.
    pub fn add(&mut self, snapshot: &Value) {
        let Some(instance_id) = snapshot
            .key("instance")
            .text("id")
            .filter(|id| !id.is_empty())
        else {
            return;
        };
        let activity = snapshot.key("activity");
        if !activity.is_true("available") {
            return;
        }
        let Some(latest) = activity.int("last_seq") else {
            return;
        };
        if self.instance_id.is_none() {
            self.instance_id = Some(instance_id.to_owned());
            self.cursor = Some(latest);
            return;
        }
        match activity_delta(snapshot, self.instance_id.as_deref(), self.cursor) {
            Ok((events, current_id, cursor)) => {
                if Some(current_id.as_str()) != self.instance_id.as_deref() {
                    self.gap = None;
                    self.restarted = true;
                    self.regressed = false;
                }
                if let Some(gap) = events.iter().rev().find(|e| e.text("type") == Some("gap")) {
                    self.gap = gap.int("from_seq").zip(gap.int("to_seq"));
                }
                self.instance_id = Some(current_id);
                self.cursor = Some(cursor);
            }
            Err(_) => self.regressed = true,
        }
    }

    /// What the views show: the last gap, a restart, a sequence that went back.
    pub fn status(&self) -> Value {
        json!({
            "gap": self.gap.map(|(from, to)| json!({"from_seq": from, "to_seq": to})),
            "restarted": self.restarted,
            "regressed": self.regressed,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snapshot(id: &str, last: i64, seqs: &[i64]) -> Value {
        let events: Vec<Value> = seqs
            .iter()
            .map(|s| json!({"seq": s, "at": 1, "request_id": "0123456789ab", "event": "queued", "outcome": null}))
            .collect();
        json!({"instance": {"id": id}, "activity": {"available": true, "last_seq": last, "events": events}})
    }

    #[test]
    fn gaps_and_restarts_are_explicit() {
        let (events, id, last) = activity_delta(&snapshot("a", 5, &[3, 4]), None, None).unwrap();
        let kinds: Vec<&str> = events.iter().map(|e| e["type"].as_str().unwrap()).collect();
        assert_eq!(kinds, ["gap", "activity", "activity", "gap"]);
        assert_eq!(events[0]["to_seq"], 2);
        assert_eq!(events[3]["from_seq"], 5);
        assert_eq!((id.as_str(), last), ("a", 5));
        let (events, _, _) = activity_delta(&snapshot("b", 1, &[1]), Some("a"), Some(5)).unwrap();
        assert_eq!(events[0]["type"], "instance_change");
        let error = activity_delta(&snapshot("a", 2, &[]), Some("a"), Some(5)).unwrap_err();
        assert_eq!(error.exit_code, 5);
        assert!(activity_delta(&json!({"instance": {"id": "a"}}), None, None).is_err());
    }

    #[test]
    fn continuity_reports_gaps_after_it_started() {
        let mut seen = ActivityContinuity::default();
        seen.add(&snapshot("a", 10, &[9, 10]));
        assert_eq!(seen.status()["gap"], Value::Null);
        seen.add(&snapshot("a", 15, &[14, 15]));
        assert_eq!(seen.status()["gap"], json!({"from_seq": 11, "to_seq": 13}));
        seen.add(&snapshot("a", 3, &[3]));
        assert_eq!(seen.status()["regressed"], true);
        seen.add(&snapshot("b", 1, &[1]));
        assert_eq!(seen.status()["restarted"], true);
        assert_eq!(seen.status()["regressed"], false);
    }
}
